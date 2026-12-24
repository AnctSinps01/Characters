"""End-to-end DiT flow model with paired-reference style encoder and CFG."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
from torch import Tensor

from VAE.flow.dit import JointBlock, modulate, timestep_embedding
from VAE.flow.paired_local import PairedLocal, reference_bias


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
    paired_local: bool = False
    no_local_null: bool = False
    local_only: bool = False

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

    def __init__(self, in_channels: int = 8, hidden: int = 128, d_model: int = 128, blocks: int = 3,
                 *, local_only: bool = False):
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
        self.proj = None if local_only else nn.Sequential(
            nn.LayerNorm(2 * hidden),
            nn.Linear(2 * hidden, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )

    def forward(self, pairs: Tensor) -> Tensor:
        return self.pool(self.trunk(pairs))

    def pool(self, h: Tensor) -> Tensor:
        if self.proj is None:
            raise ValueError("local-only references use encode_memory, without pooling")
        mean = h.mean(dim=(2, 3))
        std = h.var(dim=(2, 3), unbiased=False).clamp_min(1e-6).sqrt()
        return self.proj(torch.cat([mean, std], dim=1))


class E2EDiTFlow(nn.Module):
    """DiT flow conditioned on target standard code and paired (ref_hw, ref_std) style."""

    def __init__(self, config: E2EDiTConfig):
        super().__init__()
        self.config = config
        if config.local_only and not (config.paired_local and config.no_local_null):
            raise ValueError("local-only conditioning needs paired real keys")
        d = config.d_model
        self.ref_encoder = RefEncoder(
            in_channels=config.input_channels,
            hidden=config.ref_hidden,
            d_model=d,
            blocks=config.ref_blocks,
            local_only=config.local_only,
        )
        if not config.local_only:
            self.null_style = nn.Parameter(torch.randn(1, 1, d) * 0.02)
            self.style_mlp = nn.Sequential(nn.Linear(d, d), nn.SiLU(), nn.Linear(d, d))
        self.spatial_embed = nn.Linear(config.input_channels, d)
        self.pos = nn.Parameter(torch.zeros(1, config.spatial_tokens, d))
        nn.init.trunc_normal_(self.pos, std=0.02)
        self.time_mlp = nn.Sequential(nn.Linear(config.time_dim, d), nn.SiLU(), nn.Linear(d, d))
        self.blocks = nn.ModuleList([JointBlock(config, spatial_only=config.local_only) for _ in range(config.depth)])
        self.norm_out = nn.LayerNorm(d, elementwise_affine=False)
        self.head = nn.Linear(d, config.target_channels)
        self.modulation_out = nn.Sequential(nn.SiLU(), nn.Linear(d, d * 2))
        nn.init.zeros_(self.modulation_out[1].weight)
        nn.init.zeros_(self.modulation_out[1].bias)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)
        self.paired = PairedLocal(config) if config.paired_local else None

    def encode_refs(self, ref_hw: Tensor, ref_std: Tensor) -> Tensor:
        if ref_hw.shape != ref_std.shape:
            raise ValueError(f"ref_hw {tuple(ref_hw.shape)} and ref_std {tuple(ref_std.shape)} differ")
        leading = ref_hw.shape[:-3]
        pairs = torch.cat([ref_hw, ref_std], dim=-3).reshape(-1, self.config.input_channels,
                                                              self.config.latent_size, self.config.latent_size)
        return self.ref_encoder(pairs).reshape(*leading, self.config.d_model)

    def encode_memory(self, ref_hw: Tensor, ref_std: Tensor):
        """Cacheable per writer. All inputs are normalized VAE posterior means."""
        if self.paired is None:
            return self.encode_refs(ref_hw, ref_std), None, None
        if ref_hw.shape != ref_std.shape:
            raise ValueError("paired latent shapes differ")
        batch, count = ref_hw.shape[:2]
        pairs = torch.cat((ref_hw, ref_std), 2).flatten(0, 1)
        h = self.ref_encoder.trunk(pairs)
        tokens = None if self.config.local_only else self.ref_encoder.pool(h)
        keys, values = self.paired.memory(ref_std.flatten(0, 1), h)
        return tuple(None if x is None else x.unflatten(0, (batch, count)) for x in (tokens, keys, values))

    def forward_from_ref_tokens(
        self,
        ref_tokens: Tensor | None,
        standard: Tensor,
        x_t: Tensor,
        t: Tensor,
        ref_mask: Tensor | None = None,
        drop_mask: Tensor | None = None,
        residuals: dict[int, Tensor] | None = None,
    ) -> Tensor:
        if self.paired is not None and residuals is None:
            raise ValueError("f9 requires content and local residuals")
        t_emb = self.time_mlp(timestep_embedding(t, self.config.time_dim))
        if self.config.local_only:
            # CFG has already zeroed the writer-dependent part of the residuals.
            if ref_tokens is not None:
                raise ValueError("unexpected pooled references")
            return self._spatial(standard, x_t, t_emb, None, None, residuals)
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

        embedding = t_emb + self.style_mlp(style_global)
        return self._spatial(standard, x_t, embedding, ref_tokens, ref_mask, residuals, drop_mask)

    def _spatial(self, standard, x_t, embedding, ref_tokens, ref_mask, residuals, drop_mask=None):
        spatial = torch.cat([standard, x_t], dim=1)
        tokens = self.spatial_embed(spatial.flatten(2).transpose(1, 2)) + self.pos

        if self.paired is not None and ref_tokens is not None:
            ref_mask = reference_bias(ref_mask, drop_mask, tokens.dtype)
        for index, block in enumerate(self.blocks):
            if residuals is not None and index in residuals:
                tokens = tokens + residuals[index]
            tokens, ref_tokens = block(tokens, ref_tokens, embedding, ref_mask)

        shift, scale = self.modulation_out(embedding)[:, None].chunk(2, dim=-1)
        out = self.head(modulate(self.norm_out(tokens), shift, scale))
        return out.transpose(1, 2).reshape(
            standard.shape[0], self.config.target_channels, self.config.latent_size, self.config.latent_size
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
        tokens, keys, values = self.encode_memory(ref_hw, ref_std)
        residuals = None
        if self.paired is not None:
            content, local = self.paired.read(standard, keys, values, ref_mask)
            residuals = self.paired.residuals(content, local, drop_mask)
        return self.forward_from_ref_tokens(tokens, standard, x_t, t, ref_mask, drop_mask, residuals)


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
    initial_noise: Tensor | None = None,
    local_mode: str = "on",
) -> Tensor:
    """Euler integration with optional classifier-free guidance over style references."""
    batch, n_ref = ref_hw.shape[0], ref_hw.shape[1]
    device = standard.device
    shape = (batch, model.config.target_channels, model.config.latent_size, model.config.latent_size)
    x = initial_noise
    if x is None:
        x = torch.randn(shape, device=device, dtype=standard.dtype, generator=generator)
    elif x.shape != shape:
        raise ValueError(f"initial noise shape must be {shape}")
    memory = model.encode_memory(ref_hw, ref_std)
    return sample_memory(model, memory, standard, x, steps, ref_mask, cfg_scale, local_mode)


@torch.no_grad()
def sample_memory(model, memory, standard, x, steps=16, ref_mask=None, cfg_scale=2.0, local_mode="on"):
    """Use previously encoded references with new targets. Compute residuals once per solve."""
    ref_tokens, keys, values = memory
    batch = standard.shape[0]
    device = standard.device
    residuals = None
    if local_mode not in ("on", "off", "shuffle"):
        raise ValueError("invalid local_mode")
    if model.paired is not None:
        if local_mode == "shuffle":
            if ref_mask is not None:
                raise ValueError("shuffle requires unpadded inputs")
            values = values.roll(1, dims=1)
        content, local = model.paired.read(standard, keys, values, ref_mask)
        if local_mode == "off":
            local = torch.zeros_like(local)
        if cfg_scale != 1.0:
            content = torch.cat((content, content))
            local = torch.cat((local, torch.zeros_like(local)))
        residuals = model.paired.residuals(content, local, None)

    if cfg_scale == 1.0:
        for index in range(steps):
            t0 = index / steps
            t1 = (index + 1) / steps
            current = torch.full((batch,), t0, device=device)
            v = model.forward_from_ref_tokens(ref_tokens, standard, x, current, ref_mask=ref_mask,
                                              residuals=residuals)
            x = x + (t1 - t0) * v
        return x

    ref_both = None if ref_tokens is None else torch.cat([ref_tokens, ref_tokens], dim=0)
    std_both = torch.cat([standard, standard], dim=0)
    mask_both = None if ref_mask is None else torch.cat([ref_mask, ref_mask], dim=0)
    drop_mask = torch.cat([
        torch.zeros(batch, dtype=torch.bool, device=device),
        torch.ones(batch, dtype=torch.bool, device=device),
    ], dim=0)

    for index in range(steps):
        t0 = index / steps
        t1 = (index + 1) / steps
        current = torch.full((2 * batch,), t0, device=device)
        v_both = model.forward_from_ref_tokens(
            ref_both, std_both, torch.cat([x, x], dim=0), current, ref_mask=mask_both, drop_mask=drop_mask,
            residuals=residuals,
        )
        v_cond, v_uncond = v_both.chunk(2, dim=0)
        v = v_uncond + cfg_scale * (v_cond - v_uncond)
        x = x + (t1 - t0) * v
    return x
