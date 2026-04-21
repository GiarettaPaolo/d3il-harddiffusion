from __future__ import annotations

import math

import torch
from torch import nn


def sinusoidal_embedding(timesteps: torch.Tensor, dim: int) -> torch.Tensor:
    half_dim = dim // 2
    device = timesteps.device
    exponent = -math.log(10000.0) * torch.arange(half_dim, device=device) / max(half_dim - 1, 1)
    freqs = torch.exp(exponent)
    args = timesteps[:, None] * freqs[None]
    embedding = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
    if dim % 2 == 1:
        embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
    return embedding


class ResidualBlock1D(nn.Module):
    def __init__(self, channels: int, cond_dim: int, kernel_size: int, n_groups: int):
        super().__init__()
        padding = kernel_size // 2
        self.block1 = nn.Sequential(
            nn.GroupNorm(n_groups, channels),
            nn.SiLU(),
            nn.Conv1d(channels, channels, kernel_size, padding=padding),
        )
        self.block2 = nn.Sequential(
            nn.GroupNorm(n_groups, channels),
            nn.SiLU(),
            nn.Conv1d(channels, channels, kernel_size, padding=padding),
        )
        self.cond_proj = nn.Linear(cond_dim, channels)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        residual = x
        h = self.block1(x)
        h = h + self.cond_proj(cond).unsqueeze(-1)
        h = self.block2(h)
        return h + residual


class ConditionalUnet1D(nn.Module):
    def __init__(
        self,
        input_dim: int,
        global_cond_dim: int | None = None,
        diffusion_step_embed_dim: int = 256,
        down_dims: list[int] | tuple[int, ...] = (256, 512, 512),
        kernel_size: int = 5,
        n_groups: int = 8,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.global_cond_dim = global_cond_dim or 0
        self.time_dim = diffusion_step_embed_dim
        cond_dim = self.time_dim + self.global_cond_dim

        dims = [input_dim, *down_dims]
        self.input_proj = nn.Conv1d(dims[0], dims[1], kernel_size=1)
        self.time_mlp = nn.Sequential(
            nn.Linear(self.time_dim, self.time_dim),
            nn.SiLU(),
            nn.Linear(self.time_dim, self.time_dim),
        )
        self.global_mlp = None
        if self.global_cond_dim > 0:
            self.global_mlp = nn.Sequential(
                nn.Linear(self.global_cond_dim, self.global_cond_dim),
                nn.SiLU(),
                nn.Linear(self.global_cond_dim, self.global_cond_dim),
            )

        channels = dims[1]
        self.res_blocks = nn.ModuleList(
            [ResidualBlock1D(channels, cond_dim, kernel_size, n_groups) for _ in range(4)]
        )
        self.output_proj = nn.Sequential(
            nn.GroupNorm(n_groups, channels),
            nn.SiLU(),
            nn.Conv1d(channels, input_dim, kernel_size=1),
        )

    def forward(
        self,
        sample: torch.Tensor,
        timestep: torch.Tensor,
        global_cond: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if timestep.ndim == 0:
            timestep = timestep.unsqueeze(0)
        if timestep.ndim > 1:
            timestep = timestep.reshape(timestep.shape[0])
        if timestep.shape[0] == 1 and sample.shape[0] > 1:
            timestep = timestep.expand(sample.shape[0])

        cond = self.time_mlp(sinusoidal_embedding(timestep, self.time_dim))
        if self.global_mlp is not None:
            if global_cond is None:
                raise ValueError("global_cond is required for this model")
            cond = torch.cat([cond, self.global_mlp(global_cond)], dim=-1)

        x = sample.transpose(1, 2)
        x = self.input_proj(x)
        for block in self.res_blocks:
            x = block(x, cond)
        x = self.output_proj(x)
        return x.transpose(1, 2)
