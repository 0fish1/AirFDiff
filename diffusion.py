import torch
import torch.nn as nn
import numpy as np


def linear_beta_schedule(timesteps, beta_start=1e-4, beta_end=0.02):
    return torch.linspace(beta_start, beta_end, timesteps)


def extract(a, t, x_shape):
    bsz, *_ = t.shape
    out = a.gather(-1, t)
    return out.reshape(bsz, *((1,) * (len(x_shape) - 1)))


class GaussianDiffusion(nn.Module):
    def __init__(self, timesteps=1000, beta_start=1e-4, beta_end=0.02,
                 schedule='linear', d_model=64):
        super().__init__()
        self.timesteps = timesteps

        if schedule == 'linear':
            betas = linear_beta_schedule(timesteps, beta_start, beta_end)
        else:
            betas = linear_beta_schedule(timesteps, beta_start, beta_end)

        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        alphas_cumprod_prev = torch.cat([torch.ones(1), alphas_cumprod[:-1]])

        self.register_buffer('betas', betas)
        self.register_buffer('alphas', alphas)
        self.register_buffer('alphas_cumprod', alphas_cumprod)
        self.register_buffer('alphas_cumprod_prev', alphas_cumprod_prev)

        posterior_variance = betas * (1.0 - alphas_cumprod_prev) / (1.0 - alphas_cumprod)
        self.register_buffer('posterior_variance', posterior_variance)
        self.register_buffer(
            'posterior_log_variance_clipped',
            torch.log(posterior_variance.clamp(min=1e-20)),
        )
        self.register_buffer(
            'posterior_mean_coef1',
            betas * torch.sqrt(alphas_cumprod_prev) / (1.0 - alphas_cumprod),
        )
        self.register_buffer(
            'posterior_mean_coef2',
            (1.0 - alphas_cumprod_prev) * torch.sqrt(alphas) / (1.0 - alphas_cumprod),
        )
        self.register_buffer('sqrt_alphas_cumprod', torch.sqrt(alphas_cumprod))
        self.register_buffer('sqrt_one_minus_alphas_cumprod', torch.sqrt(1.0 - alphas_cumprod))
        self.register_buffer('sqrt_recip_alphas_cumprod', torch.sqrt(1.0 / alphas_cumprod))
        self.register_buffer('sqrt_recipm1_alphas_cumprod', torch.sqrt(1.0 / alphas_cumprod - 1))

    def q_sample_person_wise(self, x_start, t, noise=None):
        if noise is None:
            noise = torch.randn_like(x_start)

        sqrt_alpha = extract(self.sqrt_alphas_cumprod, t, x_start.shape)
        sqrt_one_minus_alpha = extract(self.sqrt_one_minus_alphas_cumprod, t, x_start.shape)
        return sqrt_alpha * x_start + sqrt_one_minus_alpha * noise

    def q_sample_token_wise(self, x_start, t_tokens, noise=None):
        if noise is None:
            noise = torch.randn_like(x_start)

        sqrt_alpha = self.sqrt_alphas_cumprod[t_tokens].unsqueeze(-1)
        sqrt_one_minus_alpha = self.sqrt_one_minus_alphas_cumprod[t_tokens].unsqueeze(-1)
        return sqrt_alpha * x_start + sqrt_one_minus_alpha * noise

    def q_sample(self, x_start, t, noise=None, mode='person_wise'):
        if mode == 'person_wise':
            return self.q_sample_person_wise(x_start, t, noise)
        return self.q_sample_token_wise(x_start, t, noise)

    def training_losses(self, denoiser, x_start, cond, mode='person_wise'):
        bsz, horizon, _ = x_start.shape
        noise = torch.randn_like(x_start)

        if mode == 'token_wise':
            t = torch.randint(0, self.timesteps, (bsz, horizon), device=x_start.device).long()
            x_noisy = self.q_sample_token_wise(x_start, t, noise=noise)
            noise_pred = denoiser(x_noisy, t, cond)
        else:
            t = torch.randint(0, self.timesteps, (bsz,), device=x_start.device).long()
            x_noisy = self.q_sample_person_wise(x_start, t, noise=noise)
            noise_pred = denoiser(x_noisy, t, cond)

        return nn.functional.mse_loss(noise_pred, noise)

    def p_mean_variance(self, denoiser, x, t, cond):
        bsz = x.shape[0]
        t_batch = torch.full((bsz,), t, device=x.device, dtype=torch.long)
        noise_pred = denoiser(x, t_batch, cond)

        model_mean = extract(self.posterior_mean_coef1, t_batch, x.shape) * \
                     self._predict_x0_from_noise(x, t_batch, noise_pred) + \
                     extract(self.posterior_mean_coef2, t_batch, x.shape) * x

        posterior_variance = extract(self.posterior_variance, t_batch, x.shape)
        posterior_log_variance = extract(self.posterior_log_variance_clipped, t_batch, x.shape)
        return model_mean, posterior_variance, posterior_log_variance

    def _predict_x0_from_noise(self, x_t, t, noise_pred):
        return extract(self.sqrt_recip_alphas_cumprod, t, x_t.shape) * x_t - \
               extract(self.sqrt_recipm1_alphas_cumprod, t, x_t.shape) * noise_pred

    def p_sample(self, denoiser, x, t, cond):
        model_mean, _, posterior_log_variance = self.p_mean_variance(denoiser, x, t, cond)
        noise = torch.randn_like(x) if t > 0 else torch.zeros_like(x)
        nonzero_mask = (1 - (t == 0).float()).reshape(x.shape[0], *((1,) * (len(x.shape) - 1)))
        return model_mean + nonzero_mask * torch.exp(0.5 * posterior_log_variance) * noise

    def p_sample_loop(self, denoiser, shape, cond):
        device = next(denoiser.parameters()).device
        x = torch.randn(shape, device=device)
        for t in reversed(range(self.timesteps)):
            x = self.p_sample(denoiser, x, t, cond)
        return x


class DDIMSampler:
    def __init__(self, diffusion, ddim_steps=20, ddim_eta=0.0):
        self.diffusion = diffusion
        self.ddim_steps = ddim_steps
        self.ddim_eta = ddim_eta
        self.ddim_timesteps = self._make_ddim_timesteps()

    def _make_ddim_timesteps(self):
        stride = self.diffusion.timesteps // self.ddim_steps
        return np.asarray(list(range(0, self.diffusion.timesteps, stride)))

    def sample(self, denoiser, shape, cond, mode='person_wise'):
        device = next(denoiser.parameters()).device
        x = torch.randn(shape, device=device)
        timesteps = self.ddim_timesteps
        timesteps_prev = np.concatenate(([0], timesteps[:-1]))

        for i in reversed(range(len(timesteps))):
            t = timesteps[i]
            t_prev = timesteps_prev[i]

            if mode == 'token_wise':
                t_batch = torch.full((shape[0], shape[1]), t, device=device, dtype=torch.long)
            else:
                t_batch = torch.full((shape[0],), t, device=device, dtype=torch.long)

            noise_pred = denoiser(x, t_batch, cond)
            alpha_t = self.diffusion.alphas_cumprod[t]
            alpha_prev = self.diffusion.alphas_cumprod[t_prev] if t_prev >= 0 else 1.0
            x0_pred = (x - torch.sqrt(1 - alpha_t) * noise_pred) / torch.sqrt(alpha_t)

            sigma = self.ddim_eta * torch.sqrt(
                (1 - alpha_prev) / (1 - alpha_t) * (1 - alpha_t / alpha_prev)
            )
            direction = torch.sqrt(1 - alpha_prev - sigma ** 2) * noise_pred
            noise = torch.randn_like(x) if self.ddim_eta > 0 and t > 0 else torch.zeros_like(x)
            x = torch.sqrt(alpha_prev) * x0_pred + direction + sigma * noise

        return x
