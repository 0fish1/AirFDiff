from contextlib import nullcontext

import torch
import torch.nn as nn

from diffusion import DDIMSampler, GaussianDiffusion
from frequency_decomp import (
    CausalMultiScaleFrequencyDecomposition,
    PeriodAwareStructuredDecomposition,
)
from graph_module import DualStreamEncoder
from unet import UNetDenoiser


class GatedCrossFreqAttention(nn.Module):
    """Zero-initialized gated cross-attention between low/high frequency branches."""

    def __init__(self, dim, num_heads=4):
        super().__init__()
        self.cross_attn_l2h = nn.MultiheadAttention(dim, num_heads, batch_first=True)
        self.cross_attn_h2l = nn.MultiheadAttention(dim, num_heads, batch_first=True)
        self.gate_low = nn.Parameter(torch.zeros(1))
        self.gate_high = nn.Parameter(torch.zeros(1))

    def forward(self, h_low, h_high):
        # h_low, h_high: (B, N, dim)
        delta_low, _ = self.cross_attn_h2l(h_low, h_high, h_high)
        delta_high, _ = self.cross_attn_l2h(h_high, h_low, h_low)
        return h_low + self.gate_low * delta_low, h_high + self.gate_high * delta_high


class FreModel(nn.Module):
    WIND_FEATURE_SLICE = slice(6, 8)

    def __init__(
        self,
        adj_mx,
        edge_index,
        edge_attr,
        node_attr,
        wind_mean,
        wind_std,
        num_nodes,
        input_dim,
        output_dim,
        horizon,
        rnn_units,
        gnn_out=13,
        cheb_k=3,
        seq_len=24,
        d_model=64,
        diff_timesteps=1000,
        beta_start=1e-4,
        beta_end=0.02,
        diff_schedule='linear',
        ddim_steps=50,
        ddim_eta=0.0,
        train_sampling_requires_grad=True,
        lambda1=0.01,
        lambda2=0.01,
        num_down_layers=4,
        num_up_layers=4,
        num_res_blocks=2,
        decomp_method='learnable_causal_multiscale',
        decomp_kernel_sizes=(4, 8, 16),
        decomp_trend_kernel_sizes=None,
        decomp_init='ema',
        decomp_pad_mode='replicate',
        decomp_target_detach=True,
        decomp_daily_period=8,
        decomp_periodic_lags=2,
        decomp_high_freq_cutoff=0.35,
        decomp_fft_bins=64,
        decomp_freq_reg_weight=0.001,
        decomp_smooth_reg_weight=0.001,
        decomp_decorrelation_reg_weight=0.0001,
        decomp_periodic_reg_weight=0.001,
        decomp_event_sparsity_reg_weight=0.0,
        physics_enabled=False,
        physics_diff_coeff=0.1,
        physics_adv_coeff=0.1,
        device=None,
    ):
        super().__init__()
        self._device = device if device is not None else torch.device(
            'cuda' if torch.cuda.is_available() else 'cpu'
        )
        self.num_nodes = num_nodes
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.horizon = horizon
        self.rnn_units = rnn_units
        self.seq_len = seq_len
        self.d_model = d_model
        self.lambda1 = lambda1
        self.lambda2 = lambda2
        self.train_sampling_requires_grad = train_sampling_requires_grad
        self.decomp_method = decomp_method
        self.decomp_target_detach = decomp_target_detach
        self.decomp_reg_loss = torch.tensor(0.0)
        self.physics_enabled = bool(physics_enabled)
        self.physics_diff_coeff = float(physics_diff_coeff)
        self.physics_adv_coeff = float(physics_adv_coeff)
        self.physics_reg_loss = torch.tensor(0.0)

        wind_mean = wind_mean[self.WIND_FEATURE_SLICE]
        wind_std = wind_std[self.WIND_FEATURE_SLICE]
        self.register_buffer('wind_mean', torch.as_tensor(wind_mean, dtype=torch.float32))
        self.register_buffer('wind_std', torch.as_tensor(wind_std, dtype=torch.float32))

        edge_index_tensor = torch.as_tensor(edge_index, dtype=torch.long)
        edge_attr_tensor = torch.as_tensor(edge_attr, dtype=torch.float32)
        self.register_buffer('phy_edge_index', edge_index_tensor)
        self.register_buffer('phy_edge_attr', edge_attr_tensor)

        if edge_attr_tensor.size(-1) >= 3:
            phy_diff_weight = edge_attr_tensor[:, 0]
            phy_edge_dist = edge_attr_tensor[:, 1]
            phy_edge_dir = edge_attr_tensor[:, 2]
        else:
            phy_edge_dist = edge_attr_tensor[:, 0]
            phy_edge_dir = edge_attr_tensor[:, 1]
            phy_diff_weight = 1.0 / phy_edge_dist.clamp_min(1e-6)

        self.register_buffer('phy_diff_weight', phy_diff_weight.float().clamp_min(0.0))
        self.register_buffer('phy_edge_dist', phy_edge_dist.float().clamp_min(1e-6))
        self.register_buffer('phy_edge_dir', phy_edge_dir.float())

        effective_decomp_method = decomp_method
        if effective_decomp_method in {'learnable_causal', 'learnable_causal_multiscale'}:
            trend_kernel_sizes = (
                decomp_trend_kernel_sizes
                if decomp_trend_kernel_sizes is not None
                else decomp_kernel_sizes
            )
            self.frequency_decomp = CausalMultiScaleFrequencyDecomposition(
                kernel_sizes=trend_kernel_sizes,
                init=decomp_init,
                pad_mode=decomp_pad_mode,
                high_freq_cutoff=decomp_high_freq_cutoff,
                fft_bins=decomp_fft_bins,
                freq_reg_weight=decomp_freq_reg_weight,
                smooth_reg_weight=decomp_smooth_reg_weight,
                decorrelation_reg_weight=decomp_decorrelation_reg_weight,
            )
        elif effective_decomp_method in {'period_aware_structured', 'trend_period_event'}:
            trend_kernel_sizes = (
                decomp_trend_kernel_sizes
                if decomp_trend_kernel_sizes is not None
                else decomp_kernel_sizes
            )
            self.frequency_decomp = PeriodAwareStructuredDecomposition(
                trend_kernel_sizes=trend_kernel_sizes,
                init=decomp_init,
                pad_mode=decomp_pad_mode,
                daily_period=decomp_daily_period,
                periodic_lags=decomp_periodic_lags,
                high_freq_cutoff=decomp_high_freq_cutoff,
                fft_bins=decomp_fft_bins,
                freq_reg_weight=decomp_freq_reg_weight,
                smooth_reg_weight=decomp_smooth_reg_weight,
                decorrelation_reg_weight=decomp_decorrelation_reg_weight,
                periodic_reg_weight=decomp_periodic_reg_weight,
                event_sparsity_reg_weight=decomp_event_sparsity_reg_weight,
            )
        elif effective_decomp_method in {'precomputed', 'causal_ma', 'raw_copy'}:
            self.frequency_decomp = None
        else:
            raise ValueError(f'Unsupported decomposition method: {effective_decomp_method}')
        self.effective_decomp_method = effective_decomp_method

        self.encoder = DualStreamEncoder(
            hist_len=seq_len,
            in_dim=6,
            hid_dim=rnn_units,
            gnn_out=gnn_out,
            city_num=num_nodes,
            device=self._device,
            edge_index=edge_index,
            edge_attr=edge_attr,
        )

        self.cross_freq = GatedCrossFreqAttention(rnn_units)

        self.diffusion = GaussianDiffusion(
            timesteps=diff_timesteps,
            beta_start=beta_start,
            beta_end=beta_end,
            schedule=diff_schedule,
            d_model=d_model,
        )
        self.sampler = DDIMSampler(self.diffusion, ddim_steps, ddim_eta)

        self.unet_low = UNetDenoiser(
            d_model=d_model,
            cond_dim=rnn_units,
            num_down_layers=num_down_layers,
            num_up_layers=num_up_layers,
            num_res_blocks=num_res_blocks,
        )
        self.unet_high = UNetDenoiser(
            d_model=d_model,
            cond_dim=rnn_units,
            num_down_layers=num_down_layers,
            num_up_layers=num_up_layers,
            num_res_blocks=num_res_blocks,
        )
        self.fusion_mlp = nn.Sequential(
            nn.Linear(d_model * 2 + rnn_units * 2, d_model),
            nn.GELU(),
            nn.Linear(d_model, output_dim),
        )
        self.periodic_proj = nn.Linear(1, d_model)
        self.sudden_proj = nn.Linear(1, d_model)
        self.recon_weight_low = nn.Parameter(torch.ones(1))
        self.recon_weight_high = nn.Parameter(torch.ones(1))
        self.setting = self.get_setting()

    def _decompose_history(self, x):
        raw = x[:, :, :, 0]
        if self.frequency_decomp is None:
            low = x[:, :, :, 1]
            high = x[:, :, :, 2]
            self.decomp_reg_loss = raw.new_zeros(())
            return low, high

        low, high = self.frequency_decomp(raw)
        self.decomp_reg_loss = self.frequency_decomp.regularization_loss(raw, low, high)
        return low, high

    def _decompose_future_targets(self, x, y):
        if self.frequency_decomp is None:
            return y[:, :, :, 1], y[:, :, :, 2]

        raw_history = x[:, :, :, 0]
        raw_future = y[:, :, :, 0]
        low, high = self.frequency_decomp.decompose_future(raw_history, raw_future)
        if self.decomp_target_detach:
            low = low.detach()
            high = high.detach()
        return low, high

    def forward(self, x, y=None, mode='train'):
        batch_size = x.size(0) if x.dim() == 4 else x.size(1)
        if x.dim() == 3:
            x = x.reshape(self.seq_len, batch_size, self.num_nodes, -1).permute(1, 0, 2, 3)

        pm25_low_hist, pm25_high_hist = self._decompose_history(x)
        feature = x[:, :, :, 3:]
        h_periodic, h_sudden = self.encoder(pm25_low_hist, pm25_high_hist, feature)
        h_periodic, h_sudden = self.cross_freq(h_periodic, h_sudden)

        if mode == 'train' and y is not None:
            if y.dim() == 3:
                y = y.reshape(self.horizon, batch_size, self.num_nodes, -1).permute(1, 0, 2, 3)

            y_pm25_low, y_pm25_high = self._decompose_future_targets(x, y)

            loss_gen_low = self.diffusion.training_losses(
                self.unet_low, y_pm25_low, h_periodic, mode='person_wise'
            )
            loss_gen_high = self.diffusion.training_losses(
                self.unet_high, y_pm25_high, h_sudden, mode='token_wise'
            )

            sample_context = nullcontext() if self.train_sampling_requires_grad else torch.no_grad()
            with sample_context:
                x_hat_periodic = self.sampler.sample(
                    self.unet_low, y_pm25_low.shape, h_periodic, mode='person_wise'
                )
                x_hat_sudden = self.sampler.sample(
                    self.unet_high, y_pm25_high.shape, h_sudden, mode='token_wise'
                )

            output = self._forecast_head(x_hat_periodic, x_hat_sudden, h_periodic, h_sudden)
            loss_phy = self._low_frequency_physics_loss(x_hat_periodic, pm25_low_hist, x)
            return output, loss_gen_low, loss_gen_high, self.decomp_reg_loss, loss_phy

        shape = (batch_size, self.horizon, self.num_nodes)
        x_hat_periodic = self.sampler.sample(
            self.unet_low, shape, h_periodic, mode='person_wise'
        )
        x_hat_sudden = self.sampler.sample(
            self.unet_high, shape, h_sudden, mode='token_wise'
        )
        return self._forecast_head(x_hat_periodic, x_hat_sudden, h_periodic, h_sudden)

    def _forecast_head(self, x_hat_periodic, x_hat_sudden, h_periodic, h_sudden):
        x_hat_periodic = torch.nan_to_num(x_hat_periodic, nan=0.0, posinf=1e4, neginf=-1e4)
        x_hat_sudden = torch.nan_to_num(x_hat_sudden, nan=0.0, posinf=1e4, neginf=-1e4)

        x_hat_base = self.recon_weight_low * x_hat_periodic + self.recon_weight_high * x_hat_sudden

        x_hat_periodic_d = self.periodic_proj(x_hat_periodic.unsqueeze(-1))
        x_hat_sudden_d = self.sudden_proj(x_hat_sudden.unsqueeze(-1))
        h_concat = torch.cat([h_periodic, h_sudden], dim=-1)
        fused = torch.cat([x_hat_periodic_d, x_hat_sudden_d], dim=-1)
        h_expand = h_concat.unsqueeze(1).expand(-1, self.horizon, -1, -1)
        fused_full = torch.cat([fused, h_expand], dim=-1)
        correction = self.fusion_mlp(fused_full).squeeze(-1)

        output = x_hat_base + correction
        return torch.nan_to_num(output, nan=0.0, posinf=1e4, neginf=-1e4)

    def _low_frequency_physics_loss(self, x_hat_low, low_history, x):
        if not self.physics_enabled or x_hat_low.size(1) < 1:
            return x_hat_low.new_zeros(())

        last_low = low_history[:, -1:, :]
        state_prev = torch.cat([last_low, x_hat_low[:, :-1, :]], dim=1)
        derivative = x_hat_low - state_prev

        last_wind = x[:, -1, :, self.WIND_FEATURE_SLICE]
        physics_grad = self._advection_diffusion_operator(state_prev, last_wind)
        residual = derivative - physics_grad
        loss = nn.functional.smooth_l1_loss(residual, torch.zeros_like(residual))
        return torch.nan_to_num(loss, nan=0.0, posinf=0.0, neginf=0.0)

    def _advection_diffusion_operator(self, state, last_wind):
        # state: B x H x N, last_wind: B x N x 2 in normalized scale.
        batch_size, horizon, num_nodes = state.shape
        edge_src, edge_target = self.phy_edge_index

        state_src = state[:, :, edge_src]
        state_target = state[:, :, edge_target]
        edge_delta = state_src - state_target

        diff_weight = self.phy_diff_weight.to(dtype=state.dtype, device=state.device)
        diff_messages = edge_delta * diff_weight.view(1, 1, -1)
        diff_grad = state.new_zeros(batch_size, horizon, num_nodes)
        diff_grad.index_add_(2, edge_target, diff_messages)

        diff_norm = state.new_zeros(num_nodes)
        diff_norm.index_add_(0, edge_target, diff_weight)
        diff_grad = diff_grad / diff_norm.clamp_min(1e-6).view(1, 1, -1)

        wind = last_wind * self.wind_std.view(1, 1, -1) + self.wind_mean.view(1, 1, -1)
        src_wind = wind[:, edge_src, :]
        src_wind_speed = src_wind[:, :, 0].clamp_min(0.0)
        src_wind_dir = src_wind[:, :, 1]

        theta_deg = torch.abs(self.phy_edge_dir.view(1, -1) - src_wind_dir)
        theta_deg = torch.minimum(theta_deg, 360.0 - theta_deg)
        theta = torch.deg2rad(theta_deg)
        adv_weight = torch.relu(
            src_wind_speed * torch.cos(theta) / self.phy_edge_dist.view(1, -1)
        ).to(dtype=state.dtype)

        adv_messages = edge_delta * adv_weight.unsqueeze(1)
        adv_grad = state.new_zeros(batch_size, horizon, num_nodes)
        adv_grad.index_add_(2, edge_target, adv_messages)

        adv_norm = state.new_zeros(batch_size, num_nodes)
        adv_norm.index_add_(1, edge_target, adv_weight)
        adv_grad = adv_grad / adv_norm.clamp_min(1e-6).unsqueeze(1)

        return (
            self.physics_diff_coeff * diff_grad
            + self.physics_adv_coeff * adv_grad
        )

    def get_setting(self):
        if self.frequency_decomp is None:
            decomp_part = self.effective_decomp_method
        elif self.effective_decomp_method in {'period_aware_structured', 'trend_period_event'}:
            decomp_part = 'period_aware_structured'
        else:
            decomp_part = 'learnable_causal'

        parts = ['airfdiff', decomp_part, 'dual', 'person-token']
        return '_'.join(parts)
