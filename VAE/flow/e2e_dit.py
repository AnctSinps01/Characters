"""End-to-end DiT flow model with paired-reference style encoder and CFG."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
from torch import Tensor

from VAE.flow.dit import JointBlock, modulate, timestep_embedding


@dataclass
class E2EDiTConfig:
    latent_size: int = 8
    latent_channels: int = 4
    d_model: int = 128
    depth: int = 24
    heads: int = 8
    ffn: int = 512
    time_dim: int = 256
    ref_hidden: int = 128
    ref_blocks: int = 3
    cfg_drop_prob: float = 0.15

    @property
    def target_channels(self) -> int:
        return self.latent_channels

    @property
    def spatial_tokens(self) -> int:
        return self.latent_size * self.latent_size

    @property
    def input_channels(self) -> int:
        return 2 * self.latent_channels


class RefResBlock(nn.Module):
    """Residual block using GroupNorm only so per-pair encoding is batch-independent."""

    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.norm1 = nn.GroupNorm(8, in_ch)
        self.act1 = nn.SiLU()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.norm2 = nn.GroupNorm(8, out_ch)
        self.act2 = nn.SiLU()
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.skip = nn.Identity() if in_ch == out_ch else nn.Conv2d(in_ch, out_ch, 1)

    def forward(self, x: Tensor) -> Tensor:
        h = self.conv1(self.act1(self.norm1(x)))
        h = self.conv2(self.act2(self.norm2(h)))
        return h + self.skip(x)


class RefEncoder(nn.Module):
    """Encodes paired (ref_hw, ref_std) latent codes into a position-free style token."""

    def __init__(self, in_channels: int = 8, hidden: int = 128, d_model: int = 128, blocks: int = 3):
        super().__init__()
        if blocks < 1:
            raise ValueError("blocks must be >= 1")
        layers: list[nn.Module] = [
            nn.Conv2d(in_channels, 64, 3, padding=1),
            RefResBlock(64, 64),
            RefResBlock(64, hidden),
        ]
        for _ in range(blocks - 1):
            layers.append(RefResBlock(hidden, hidden))
        self.trunk = nn.Sequential(*layers)
        self.proj = nn.Sequential(
            nn.LayerNorm(2 * hidden),
            nn.Linear(2 * hidden, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )

    def forward(self, pairs: Tensor) -> Tensor:
        h = self.trunk(pairs)
        mean = h.mean(dim=(2, 3))
        std = h.var(dim=(2, 3), unbiased=False).clamp_min(1e-6).sqrt()
        return self.proj(torch.cat([mean, std], dim=1))


class E2EDiTFlow(nn.Module):
    """DiT flow conditioned on target standard code and paired (ref_hw, ref_std) style."""

    def __init__(self, config: E2EDiTConfig):
        super().__init__()
        self.config = config
        d = config.d_model
        self.ref_encoder = RefEncoder(
            in_channels=config.input_channels,
            hidden=config.ref_hidden,
            d_model=d,
            blocks=config.ref_blocks,
        )
        self.null_style = nn.Parameter(torch.randn(1, 1, d) * 0.02)
        self.style_mlp = nn.Sequential(nn.Linear(d, d), nn.SiLU(), nn.Linear(d, d))
        self.spatial_embed = nn.Linear(config.input_channels, d)
        self.pos = nn.Parameter(torch.zeros(1, config.spatial_tokens, d))
        nn.init.trunc_normal_(self.pos, std=0.02)
        self.time_mlp = nn.Sequential(nn.Linear(config.time_dim, d), nn.SiLU(), nn.Linear(d, d))
        self.blocks = nn.ModuleList([JointBlock(config) for _ in range(config.depth)])
        self.norm_out = nn.LayerNorm(d, elementwise_affine=False)
        self.head = nn.Linear(d, config.target_channels)
        self.modulation_out = nn.Sequential(nn.SiLU(), nn.Linear(d, d * 2))
        nn.init.zeros_(self.modulation_out[1].weight)
        nn.init.zeros_(self.modulation_out[1].bias)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def encode_refs(self, ref_hw: Tensor, ref_std: Tensor) -> Tensor:
        if ref_hw.shape != ref_std.shape:
            raise ValueError(f"ref_hw {tuple(ref_hw.shape)} and ref_std {tuple(ref_std.shape)} differ")
        leading = ref_hw.shape[:-3]
        pairs = torch.cat([ref_hw, ref_std], dim=-3).reshape(-1, self.config.input_channels,
                                                              self.config.latent_size, self.config.latent_size)
        return self.ref_encoder(pairs).reshape(*leading, self.config.d_model)

    def forward_from_ref_tokens(
        self,
        ref_tokens: Tensor,
        standard: Tensor,
        x_t: Tensor,
        t: Tensor,
        ref_mask: Tensor | None = None,
        drop_mask: Tensor | None = None,
    ) -> Tensor:
        batch, n_ref, _ = ref_tokens.shape
        if ref_mask is None:
            ref_mask = torch.ones((batch, n_ref), dtype=torch.bool, device=ref_tokens.device)
        if drop_mask is not None:
            drop_col = drop_mask[:, None]
            slot0 = torch.zeros_like(ref_mask)
            slot0[:, 0] = True
            ref_mask = torch.where(drop_col, slot0, ref_mask)
            null_tok = self.null_style.to(dtype=ref_tokens.dtype).expand(batch, 1, -1)
            first = torch.where(drop_col[:, :, None], null_tok, ref_tokens[:, :1])
            ref_tokens = torch.cat([first, ref_tokens[:, 1:]], dim=1) if n_ref > 1 else first

        weights = ref_mask[:, :, None].to(dtype=ref_tokens.dtype)
        denom = ref_mask.sum(dim=1, keepdim=True).clamp_min(1).to(dtype=ref_tokens.dtype)
        style_global = (ref_tokens * weights).sum(dim=1) / denom

        t_emb = self.time_mlp(timestep_embedding(t, self.config.time_dim))
        embedding = t_emb + self.style_mlp(style_global)

        spatial = torch.cat([standard, x_t], dim=1)
        tokens = self.spatial_embed(spatial.flatten(2).transpose(1, 2)) + self.pos

        for block in self.blocks:
            tokens, ref_tokens = block(tokens, ref_tokens, embedding, ref_mask)

        shift, scale = self.modulation_out(embedding)[:, None].chunk(2, dim=-1)
        out = self.head(modulate(self.norm_out(tokens), shift, scale))
        return out.transpose(1, 2).reshape(
            batch, self.config.target_channels, self.config.latent_size, self.config.latent_size
        )

    def forward(
        self,
        ref_hw: Tensor,
        ref_std: Tensor,
        standard: Tensor,
        x_t: Tensor,
        t: Tensor,
        ref_mask: Tensor | None = None,
        drop_mask: Tensor | None = None,
    ) -> Tensor:
        ref_tokens = self.encode_refs(ref_hw, ref_std)
        return self.forward_from_ref_tokens(ref_tokens, standard, x_t, t, ref_mask=ref_mask, drop_mask=drop_mask)


@torch.no_grad()
def sample_cfg(
    model: E2EDiTFlow,
    ref_hw: Tensor,
    ref_std: Tensor,
    standard: Tensor,
    steps: int = 16,
    ref_mask: Tensor | None = None,
    cfg_scale: float = 2.0,
    generator: torch.Generator | None = None,
) -> Tensor:
    """Euler integration with optional classifier-free guidance over style references."""
    batch, n_ref = ref_hw.shape[0], ref_hw.shape[1]
    device = standard.device
    shape = (batch, model.config.target_channels, model.config.latent_size, model.config.latent_size)
    x = torch.randn(shape, device=device, dtype=standard.dtype, generator=generator)
    ref_tokens = model.encode_refs(ref_hw, ref_std)

    if cfg_scale == 1.0:
        for index in range(steps):
            t0 = index / steps
            t1 = (index + 1) / steps
            current = torch.full((batch,), t0, device=device)
            v = model.forward_from_ref_tokens(ref_tokens, standard, x, current, ref_mask=ref_mask)
            x = x + (t1 - t0) * v
        return x

    if ref_mask is None:
        ref_mask = torch.ones((batch, n_ref), dtype=torch.bool, device=device)
    ref_both = torch.cat([ref_tokens, ref_tokens], dim=0)
    std_both = torch.cat([standard, standard], dim=0)
    mask_both = torch.cat([ref_mask, ref_mask], dim=0)
    drop_mask = torch.cat([
        torch.zeros(batch, dtype=torch.bool, device=device),
        torch.ones(batch, dtype=torch.bool, device=device),
    ], dim=0)

    for index in range(steps):
        t0 = index / steps
        t1 = (index + 1) / steps
        current = torch.full((2 * batch,), t0, device=device)
        v_both = model.forward_from_ref_tokens(
            ref_both, std_both, torch.cat([x, x], dim=0), current, ref_mask=mask_both, drop_mask=drop_mask
        )
        v_cond, v_uncond = v_both.chunk(2, dim=0)
        v = v_uncond + cfg_scale * (v_cond - v_uncond)
        x = x + (t1 - t0) * v
    return x
