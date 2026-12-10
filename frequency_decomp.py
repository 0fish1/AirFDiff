import torch
import torch.nn as nn
import torch.nn.functional as F


class CausalMultiScaleFrequencyDecomposition(nn.Module):
    """Learnable leakage-free low/high frequency splitter.

    The low branch is a convex mixture of causal low-pass filters. The high
    branch is the complementary residual, so low + high reconstructs the raw
    input in the same normalized scale.
    """

    def __init__(
        self,
        kernel_sizes=(4, 8, 16),
        init='ema',
        pad_mode='replicate',
        high_freq_cutoff=0.35,
        fft_bins=64,
        freq_reg_weight=0.001,
        smooth_reg_weight=0.001,
        decorrelation_reg_weight=0.0001,
        eps=1e-6,
    ):
        super().__init__()
        kernel_sizes = [int(size) for size in kernel_sizes]
        if not kernel_sizes or min(kernel_sizes) < 1:
            raise ValueError('kernel_sizes must contain positive integers.')
        if pad_mode not in {'replicate', 'zero'}:
            raise ValueError("pad_mode must be either 'replicate' or 'zero'.")

        self.kernel_sizes = tuple(kernel_sizes)
        self.pad_mode = pad_mode
        self.high_freq_cutoff = float(high_freq_cutoff)
        self.fft_bins = int(max(fft_bins, max(kernel_sizes)))
        self.freq_reg_weight = float(freq_reg_weight)
        self.smooth_reg_weight = float(smooth_reg_weight)
        self.decorrelation_reg_weight = float(decorrelation_reg_weight)
        self.eps = float(eps)

        self.kernel_logits = nn.ParameterList(
            [nn.Parameter(self._init_kernel_logits(size, init)) for size in self.kernel_sizes]
        )
        self.scale_logits = nn.Parameter(torch.zeros(len(self.kernel_sizes)))

    @property
    def max_context(self):
        return max(self.kernel_sizes) - 1

    @staticmethod
    def _init_kernel_logits(size, init):
        if init == 'uniform':
            weights = torch.ones(size, dtype=torch.float32) / size
        elif init == 'ema':
            alpha = 2.0 / (size + 1.0)
            lags = torch.arange(size, dtype=torch.float32)
            weights = alpha * torch.pow(torch.tensor(1.0 - alpha), lags)
            weights = weights / weights.sum()
        else:
            raise ValueError("init must be either 'ema' or 'uniform'.")
        return torch.log(weights.clamp_min(1e-8))

    def _kernels(self):
        return [torch.softmax(logits, dim=0) for logits in self.kernel_logits]

    def _causal_filter(self, x, kernel):
        # x: B x T x N, kernel: current-to-past lag weights.
        batch_size, steps, num_nodes = x.shape
        width = kernel.numel()
        x_bn = x.permute(0, 2, 1).reshape(batch_size * num_nodes, 1, steps)

        if width > 1:
            if self.pad_mode == 'replicate':
                x_bn = F.pad(x_bn, (width - 1, 0), mode='replicate')
            else:
                x_bn = F.pad(x_bn, (width - 1, 0))

        weight = kernel.flip(0).to(dtype=x.dtype, device=x.device).view(1, 1, width)
        filtered = F.conv1d(x_bn, weight)
        return filtered.reshape(batch_size, num_nodes, steps).permute(0, 2, 1)

    def forward(self, x):
        # x: B x T x N
        scale_weights = torch.softmax(self.scale_logits, dim=0).to(dtype=x.dtype, device=x.device)
        low = torch.zeros_like(x)
        for scale_weight, kernel in zip(scale_weights, self._kernels()):
            low = low + scale_weight * self._causal_filter(x, kernel)
        high = x - low
        return low, high

    def decompose_future(self, history, future):
        """Decompose future labels with past context and causal filtering.

        The returned target at future step t uses history and future labels up
        to t only. It is intended for training supervision, not test-time input.
        """
        if self.max_context > 0:
            prefix = history[:, -self.max_context:, :]
            sequence = torch.cat([prefix, future], dim=1)
        else:
            sequence = future
        low, high = self(sequence)
        return low[:, -future.size(1):], high[:, -future.size(1):]

    def filter_frequency_penalty(self, device, dtype):
        if self.freq_reg_weight <= 0:
            return torch.zeros((), device=device, dtype=dtype)

        penalties = []
        for kernel in self._kernels():
            kernel = kernel.to(device=device, dtype=torch.float32)
            padded = F.pad(kernel, (0, self.fft_bins - kernel.numel()))
            response = torch.fft.rfft(padded, n=self.fft_bins)
            magnitude = response.real.pow(2) + response.imag.pow(2)
            freqs = torch.linspace(0.0, 1.0, magnitude.numel(), device=device)
            high_band = (freqs >= self.high_freq_cutoff).to(magnitude.dtype)
            penalties.append((magnitude * high_band).sum() / high_band.sum().clamp_min(self.eps))

        return torch.stack(penalties).mean().to(dtype=dtype) * self.freq_reg_weight

    def regularization_loss(self, raw, low, high):
        loss = raw.new_zeros(())

        if self.smooth_reg_weight > 0 and low.size(1) > 1:
            low_diff = low[:, 1:] - low[:, :-1]
            loss = loss + self.smooth_reg_weight * low_diff.pow(2).mean()

        if self.decorrelation_reg_weight > 0:
            low_centered = low - low.mean(dim=1, keepdim=True)
            high_centered = high - high.mean(dim=1, keepdim=True)
            covariance = (low_centered * high_centered).mean(dim=1)
            low_var = low_centered.pow(2).mean(dim=1)
            high_var = high_centered.pow(2).mean(dim=1)
            corr = covariance / torch.sqrt(low_var * high_var + self.eps)
            loss = loss + self.decorrelation_reg_weight * corr.pow(2).mean()

        loss = loss + self.filter_frequency_penalty(raw.device, raw.dtype)
        return torch.nan_to_num(loss, nan=0.0, posinf=0.0, neginf=0.0)

    def response_summary(self):
        with torch.no_grad():
            scale_weights = torch.softmax(self.scale_logits, dim=0).detach().cpu()
            kernels = [torch.softmax(logits, dim=0).detach().cpu() for logits in self.kernel_logits]
            effective_span = []
            for kernel in kernels:
                lags = torch.arange(kernel.numel(), dtype=kernel.dtype)
                effective_span.append(float((kernel * lags).sum().item()))
        return {
            'scale_weights': [float(v) for v in scale_weights],
            'effective_lags': effective_span,
        }


class PeriodAwareStructuredDecomposition(nn.Module):
    """Causal trend-period-event decomposition for PM2.5 sequences.

    The module decomposes a sequence into:
        raw = trend + periodic + event_residual

    Fre keeps a two-branch interface by returning:
        low = trend + periodic
        high = event_residual

    The daily periodic term is estimated only from previous same-phase
    residuals, e.g. t-8 and t-16 for 3h data with a 24h period.
    """

    def __init__(
        self,
        trend_kernel_sizes=(8, 16, 24),
        init='ema',
        pad_mode='replicate',
        daily_period=8,
        periodic_lags=2,
        high_freq_cutoff=0.35,
        fft_bins=64,
        freq_reg_weight=0.001,
        smooth_reg_weight=0.001,
        decorrelation_reg_weight=0.0001,
        periodic_reg_weight=0.001,
        event_sparsity_reg_weight=0.0,
        eps=1e-6,
    ):
        super().__init__()
        daily_period = int(daily_period)
        periodic_lags = int(periodic_lags)
        if daily_period < 1:
            raise ValueError('daily_period must be positive.')
        if periodic_lags < 1:
            raise ValueError('periodic_lags must be positive.')

        self.trend_decomp = CausalMultiScaleFrequencyDecomposition(
            kernel_sizes=trend_kernel_sizes,
            init=init,
            pad_mode=pad_mode,
            high_freq_cutoff=high_freq_cutoff,
            fft_bins=fft_bins,
            freq_reg_weight=freq_reg_weight,
            smooth_reg_weight=smooth_reg_weight,
            decorrelation_reg_weight=decorrelation_reg_weight,
            eps=eps,
        )
        self.daily_period = daily_period
        self.periodic_lags = periodic_lags
        self.periodic_reg_weight = float(periodic_reg_weight)
        self.event_sparsity_reg_weight = float(event_sparsity_reg_weight)
        self.eps = float(eps)

        self.period_lag_logits = nn.Parameter(torch.zeros(periodic_lags))
        self.periodic_strength_logit = nn.Parameter(torch.zeros(1))
        self._last_trend = None
        self._last_periodic = None

    @property
    def max_context(self):
        return max(self.trend_decomp.max_context, self.daily_period * self.periodic_lags)

    def _causal_periodic_component(self, detrended):
        # detrended: B x T x N. Uses only previous same-phase values.
        _, steps, _ = detrended.shape
        lag_weights = torch.softmax(self.period_lag_logits, dim=0).to(
            device=detrended.device,
            dtype=detrended.dtype,
        )
        periodic = torch.zeros_like(detrended)
        denom = torch.zeros(1, steps, 1, device=detrended.device, dtype=detrended.dtype)

        for lag_idx, lag_weight in enumerate(lag_weights, start=1):
            shift = lag_idx * self.daily_period
            if shift >= steps:
                continue
            shifted = F.pad(detrended[:, :-shift, :], (0, 0, shift, 0))
            valid = torch.zeros(steps, device=detrended.device, dtype=detrended.dtype)
            valid[shift:] = 1.0
            valid = valid.view(1, steps, 1)
            periodic = periodic + lag_weight * shifted
            denom = denom + lag_weight * valid

        periodic = torch.where(denom > 0, periodic / denom.clamp_min(self.eps), periodic)
        strength = torch.sigmoid(self.periodic_strength_logit).to(dtype=detrended.dtype)
        return strength * periodic

    def forward(self, x):
        # x: B x T x N
        trend, _ = self.trend_decomp(x)
        detrended = x - trend
        periodic = self._causal_periodic_component(detrended)
        low = trend + periodic
        high = x - low

        self._last_trend = trend
        self._last_periodic = periodic
        return low, high

    def decompose_future(self, history, future):
        """Decompose future labels with historical context and causal periods."""
        if self.max_context > 0:
            prefix = history[:, -self.max_context:, :]
            sequence = torch.cat([prefix, future], dim=1)
        else:
            sequence = future
        low, high = self(sequence)
        return low[:, -future.size(1):], high[:, -future.size(1):]

    def regularization_loss(self, raw, low, high):
        trend = self._last_trend if self._last_trend is not None else low
        loss = self.trend_decomp.regularization_loss(raw, trend, raw - trend)

        periodic = self._last_periodic
        if (
            periodic is not None
            and self.periodic_reg_weight > 0
            and periodic.size(1) > self.daily_period
        ):
            seasonal_diff = periodic[:, self.daily_period:] - periodic[:, :-self.daily_period]
            loss = loss + self.periodic_reg_weight * seasonal_diff.pow(2).mean()

        if self.event_sparsity_reg_weight > 0:
            loss = loss + self.event_sparsity_reg_weight * F.smooth_l1_loss(
                high,
                torch.zeros_like(high),
            )

        return torch.nan_to_num(loss, nan=0.0, posinf=0.0, neginf=0.0)

    def response_summary(self):
        summary = self.trend_decomp.response_summary()
        with torch.no_grad():
            lag_weights = torch.softmax(self.period_lag_logits, dim=0).detach().cpu()
            strength = torch.sigmoid(self.periodic_strength_logit).detach().cpu()
        summary.update(
            {
                'daily_period': self.daily_period,
                'periodic_lags': self.periodic_lags,
                'period_lag_weights': [float(v) for v in lag_weights],
                'periodic_strength': float(strength.item()),
            }
        )
        return summary
