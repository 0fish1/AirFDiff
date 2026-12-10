import math
import torch
import torch.nn as nn


class SinusoidalTimeEmbedding(nn.Module):
    def __init__(self, d_model):
        super().__init__()
        self.d_model = d_model

    def forward(self, t):
        t_shape = t.shape
        t = t.reshape(-1).float()
        half_dim = self.d_model // 2
        emb = math.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=t.device) * -emb)
        emb = t[:, None] * emb[None, :]
        emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=-1)
        if self.d_model % 2 == 1:
            emb = torch.cat([emb, emb[:, :1]], dim=-1)
        return emb.reshape(*t_shape, -1)


class AdaptiveLayerNorm(nn.Module):
    def __init__(self, d_model, cond_dim):
        super().__init__()
        self.norm = nn.LayerNorm(d_model, elementwise_affine=False)
        self.gamma_proj = nn.Linear(cond_dim, d_model)
        self.beta_proj = nn.Linear(cond_dim, d_model)
        nn.init.zeros_(self.gamma_proj.weight)
        nn.init.zeros_(self.beta_proj.weight)

    def forward(self, x, cond):
        normed = self.norm(x)
        gamma = self.gamma_proj(cond)
        beta = self.beta_proj(cond)

        if x.dim() == 4:
            if gamma.dim() == 2:
                gamma = gamma.unsqueeze(1).unsqueeze(1)
                beta = beta.unsqueeze(1).unsqueeze(1)
            elif gamma.dim() == 3:
                gamma = gamma.unsqueeze(2)
                beta = beta.unsqueeze(2)
        elif x.dim() == 3 and gamma.dim() == 2:
            gamma = gamma.unsqueeze(1)
            beta = beta.unsqueeze(1)

        return normed * (1 + gamma) + beta


class ResidualBlock(nn.Module):
    def __init__(self, d_model, cond_dim, time_dim):
        super().__init__()
        self.conv1 = nn.Conv1d(d_model, d_model, kernel_size=3, padding=1)
        self.adaln1 = AdaptiveLayerNorm(d_model, cond_dim + time_dim)
        self.conv2 = nn.Conv1d(d_model, d_model, kernel_size=3, padding=1)
        self.adaln2 = AdaptiveLayerNorm(d_model, cond_dim + time_dim)
        self.act = nn.GELU()

    def forward(self, x, cond, t_emb):
        bsz, steps, num_nodes, width = x.shape
        if t_emb.dim() == 3:
            if t_emb.size(1) != steps:
                t_emb = torch.nn.functional.interpolate(
                    t_emb.permute(0, 2, 1),
                    size=steps,
                    mode='linear',
                    align_corners=False,
                ).permute(0, 2, 1)
            cond_t = torch.cat([cond.unsqueeze(1).expand(-1, steps, -1), t_emb], dim=-1)
        else:
            cond_t = torch.cat([cond, t_emb], dim=-1)

        h = x.permute(0, 2, 3, 1).reshape(bsz * num_nodes, width, steps)
        h = self.conv1(h)
        h = h.reshape(bsz, num_nodes, width, h.size(-1)).permute(0, 3, 1, 2)
        h = self.adaln1(h, cond_t)
        h = self.act(h)

        h2 = h.permute(0, 2, 3, 1).reshape(bsz * num_nodes, width, h.size(1))
        h2 = self.conv2(h2)
        h2 = h2.reshape(bsz, num_nodes, width, h2.size(-1)).permute(0, 3, 1, 2)
        h2 = self.adaln2(h2, cond_t)
        h2 = self.act(h2)

        if x.size(1) != h2.size(1):
            x = x[:, :h2.size(1)]
        return x + h2


class DownBlock(nn.Module):
    def __init__(self, d_model, cond_dim, time_dim, num_res_blocks=2):
        super().__init__()
        self.blocks = nn.ModuleList([
            ResidualBlock(d_model, cond_dim, time_dim) for _ in range(num_res_blocks)
        ])
        self.downsample = nn.Conv1d(d_model, d_model, kernel_size=3, stride=2, padding=1)

    def forward(self, x, cond, t_emb):
        for block in self.blocks:
            x = block(x, cond, t_emb)
        bsz, steps, num_nodes, width = x.shape
        h = x.permute(0, 2, 3, 1).reshape(bsz * num_nodes, width, steps)
        h = self.downsample(h)
        steps_new = h.size(-1)
        x_down = h.reshape(bsz, num_nodes, width, steps_new).permute(0, 3, 1, 2)
        return x_down, x


class UpBlock(nn.Module):
    def __init__(self, d_model, cond_dim, time_dim, num_res_blocks=2):
        super().__init__()
        self.upsample = nn.ConvTranspose1d(d_model, d_model, kernel_size=4, stride=2, padding=1)
        self.blocks = nn.ModuleList([
            ResidualBlock(d_model, cond_dim, time_dim) for _ in range(num_res_blocks)
        ])

    def forward(self, x, skip, cond, t_emb):
        bsz, steps, num_nodes, width = x.shape
        h = x.permute(0, 2, 3, 1).reshape(bsz * num_nodes, width, steps)
        h = self.upsample(h)
        steps_new = h.size(-1)
        x_up = h.reshape(bsz, num_nodes, width, steps_new).permute(0, 3, 1, 2)

        if skip is not None:
            steps_skip = skip.size(1)
            if x_up.size(1) > steps_skip:
                x_up = x_up[:, :steps_skip]
            elif x_up.size(1) < steps_skip:
                skip = skip[:, :x_up.size(1)]
            x_up = x_up + skip

        for block in self.blocks:
            x_up = block(x_up, cond, t_emb)

        return x_up


class UNetDenoiser(nn.Module):
    def __init__(self, d_model=64, cond_dim=64, num_down_layers=4, num_up_layers=4,
                 num_res_blocks=2, time_dim=128):
        super().__init__()
        self.input_proj = nn.Linear(1, d_model)
        self.time_embed = SinusoidalTimeEmbedding(time_dim)
        self.time_mlp = nn.Sequential(
            nn.Linear(time_dim, time_dim),
            nn.GELU(),
            nn.Linear(time_dim, time_dim),
        )
        self.node_cond_proj = nn.Sequential(
            nn.Linear(cond_dim, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.down_blocks = nn.ModuleList([
            DownBlock(d_model, cond_dim, time_dim, num_res_blocks)
            for _ in range(num_down_layers)
        ])
        self.mid_block = ResidualBlock(d_model, cond_dim, time_dim)
        self.up_blocks = nn.ModuleList([
            UpBlock(d_model, cond_dim, time_dim, num_res_blocks)
            for _ in range(num_up_layers)
        ])
        self.output_proj = nn.Linear(d_model, 1)

    def forward(self, x_noisy, t, cond):
        _, horizon, _ = x_noisy.shape
        h = self.input_proj(x_noisy.unsqueeze(-1))
        t_emb = self.time_mlp(self.time_embed(t))
        cond_global = cond.mean(dim=1)

        cond_node = self.node_cond_proj(cond)
        h = h + cond_node.unsqueeze(1)

        skips = []
        for down_block in self.down_blocks:
            h, skip = down_block(h, cond_global, t_emb)
            skips.append(skip)

        h = self.mid_block(h, cond_global, t_emb)

        for up_block in self.up_blocks:
            skip = skips.pop() if skips else None
            h = up_block(h, skip, cond_global, t_emb)

        if h.size(1) > horizon:
            h = h[:, :horizon]
        elif h.size(1) < horizon:
            h = torch.nn.functional.interpolate(
                h.permute(0, 2, 3, 1),
                size=horizon,
                mode='linear',
                align_corners=False,
            ).permute(0, 3, 2, 1)

        h = h + cond_node.unsqueeze(1)

        return self.output_proj(h).squeeze(-1)
