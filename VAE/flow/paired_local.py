"""Local writing features addressed exclusively by normalized p0 standard latents."""

from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn import functional as F


def reference_bias(valid: Tensor, drop: Tensor | None, dtype: torch.dtype) -> Tensor:
    """Bias for *both* query types in all joint blocks. Never rebalance the CFG null."""
    n = valid.sum(1, keepdim=True).clamp_min(1)
    bias = -(n.float() / 8).log()
    if drop is not None:
        bias = bias.masked_fill(drop[:, None], 0)
    return bias.expand_as(valid).to(dtype).masked_fill(~valid, -torch.inf)


class PairedLocal(nn.Module):
    width = 128
    heads = 4

    def __init__(self, config):
        super().__init__()
        self.blocks = tuple(i for i in (0, 4, 8) if i < config.depth)
        d = self.width
        self.standard = nn.Sequential(
            nn.Conv2d(config.latent_channels, 64, 3, padding=1),
            nn.GroupNorm(8, 64), nn.SiLU(),
            nn.Conv2d(64, d, 3, padding=1),
            nn.GroupNorm(8, d), nn.SiLU(),
        )
        self.query = nn.Linear(d, d)
        self.key = nn.Linear(d, d)
        self.value = nn.Conv2d(config.ref_hidden, d, 1)
        self.null_score = None if config.no_local_null else nn.Parameter(torch.zeros(self.heads))
        self.content_out = nn.ModuleList(nn.Linear(d, config.d_model, bias=False) for _ in self.blocks)
        self.local_out = nn.ModuleList(nn.Linear(d, config.d_model, bias=False) for _ in self.blocks)
        for layer in (*self.content_out, *self.local_out):
            nn.init.zeros_(layer.weight)

    def memory(self, standards: Tensor, paired: Tensor) -> tuple[Tensor, Tensor]:
        # Same 4x4 ordering for keys and values. Encode once per distinct pair before gathering.
        keys = F.avg_pool2d(self.standard(standards), 2)
        values = F.avg_pool2d(self.value(paired), 2)
        return self.key(keys.flatten(2).transpose(1, 2)), values.flatten(2).transpose(1, 2)

    def read(self, standard: Tensor, keys: Tensor, values: Tensor, mask: Tensor | None):
        batch, n, cells, d = keys.shape
        content = self.standard(standard).flatten(2).transpose(1, 2)

        def split_heads(x):
            return x.reshape(batch, -1, self.heads, d // self.heads).transpose(1, 2)

        q, k, v = map(split_heads, (self.query(content), keys, values))
        scores = (q @ k.transpose(-1, -2)) * (q.shape[-1] ** -0.5)
        if self.null_score is None:
            if mask is None:
                prob = scores.softmax(-1)
            else:
                valid = mask.repeat_interleave(cells, dim=1)[:, None, None, :]
                # Avoid softmax(-inf, ..., -inf) for an entirely padded row.
                scores = scores.masked_fill(~valid, -torch.inf)
                scores = scores.masked_fill(~valid.any(-1, keepdim=True), 0)
                prob = scores.softmax(-1).masked_fill(~valid, 0)
            return content, (prob @ v).transpose(1, 2).reshape_as(content)
        if mask is None:
            mask = torch.ones((batch, n), dtype=torch.bool, device=keys.device)
        valid = mask.repeat_interleave(cells, dim=1)
        scores = scores.masked_fill(~valid[:, None, None, :], -torch.inf)
        # Adding log(valid_count) to the null logit is equivalent to subtracting
        # it from all real logits. The implicit final value vector is zero.
        count = valid.sum(1).clamp_min(1).float()
        null = self.null_score[None, :] + count.log()[:, None]
        null = null.to(scores.dtype)[:, :, None, None].expand(-1, -1, q.size(2), 1)
        prob = torch.cat((scores, null), dim=-1).softmax(-1)[..., :-1]
        local = (prob @ v).transpose(1, 2).reshape_as(content)
        return content, local

    def residuals(self, content: Tensor, local: Tensor, drop: Tensor | None) -> dict[int, Tensor]:
        if drop is not None:
            local = local.masked_fill(drop[:, None, None], 0)
        return {i: u(content) + r(local)
                for i, u, r in zip(self.blocks, self.content_out, self.local_out)}
