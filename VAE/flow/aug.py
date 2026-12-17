"""GPU-vectorized synchronized pseudo-writer augmentation for handwriting glyphs."""

from __future__ import annotations

from dataclasses import dataclass
import math

import torch
import torch.nn.functional as F
from torch import Tensor


@dataclass
class PseudoWriterAugConfig:
    p_aug: float = 0.8
    scale: tuple[float, float] = (0.82, 1.12)
    aspect: tuple[float, float] = (0.80, 1.25)
    shear_x: float = 0.22
    shear_y: float = 0.08
    rot_deg: float = 8.0
    shift: float = 0.06
    thick: tuple[float, float] = (-0.35, 0.45)
    ink_gain: tuple[float, float] = (0.70, 1.30)


def _uniform(shape: tuple[int, ...], low: float, high: float, device: torch.device,
             generator: torch.Generator | None) -> Tensor:
    return torch.empty(shape, device=device, dtype=torch.float32).uniform_(low, high, generator=generator)


def apply_pseudo_writer_aug(images: Tensor, config: PseudoWriterAugConfig,
                            generator: torch.Generator | None = None) -> Tensor:
    """Apply one random global style transform per writer across all its images.

    Args:
        images: `[W, C, 1, H, W_img]` tensor in `[-1, 1]` where `+1` is white
            background and `-1` is black ink.
        config: Augmentation parameters.
        generator: Optional random generator on `images.device`.
    """
    if images.ndim != 5 or images.shape[2] != 1:
        raise ValueError(f"expected [W, C, 1, H, W_img], got {tuple(images.shape)}")
    if config.p_aug <= 0.0:
        return images

    writers, chars, _, height, width = images.shape
    device = images.device
    orig_dtype = images.dtype

    active = torch.rand((writers,), device=device, generator=generator) < config.p_aug
    scale = _uniform((writers,), config.scale[0], config.scale[1], device, generator)
    aspect = _uniform((writers,), config.aspect[0], config.aspect[1], device, generator)
    sx = scale * aspect.sqrt()
    sy = scale / aspect.sqrt()
    shx = _uniform((writers,), -config.shear_x, config.shear_x, device, generator)
    shy = _uniform((writers,), -config.shear_y, config.shear_y, device, generator)
    angle = _uniform((writers,), -config.rot_deg, config.rot_deg, device, generator) * (math.pi / 180.0)
    tx = _uniform((writers,), -config.shift, config.shift, device, generator)
    ty = _uniform((writers,), -config.shift, config.shift, device, generator)
    thick = _uniform((writers,), config.thick[0], config.thick[1], device, generator)
    gain = _uniform((writers,), config.ink_gain[0], config.ink_gain[1], device, generator)

    cos_a, sin_a = angle.cos(), angle.sin()
    # Forward linear map: R(angle) @ Shear(shx, shy) @ Diag(sx, sy), then invert for grid_sample.
    m00 = cos_a * sx - sin_a * shy * sx
    m01 = cos_a * shx * sy - sin_a * sy
    m10 = sin_a * sx + cos_a * shy * sx
    m11 = sin_a * shx * sy + cos_a * sy
    lin = torch.stack([torch.stack([m00, m01], dim=-1),
                       torch.stack([m10, m11], dim=-1)], dim=1)
    inv_lin = torch.linalg.inv(lin)
    trans = torch.stack([-tx, -ty], dim=-1).unsqueeze(-1)
    theta = torch.cat([inv_lin, trans], dim=-1)  # [W, 2, 3]

    # Convert to ink density in [0, 1] (0 = white background) before zero-padded grid_sample.
    ink = (1.0 - images.float()) * 0.5
    ink_flat = ink.reshape(writers * chars, 1, height, width)
    theta_wc = theta[:, None].expand(writers, chars, 2, 3).reshape(writers * chars, 2, 3)
    grid = F.affine_grid(theta_wc, ink_flat.shape, align_corners=False)
    warped = F.grid_sample(ink_flat, grid, mode="bilinear", padding_mode="zeros", align_corners=False)

    # Branchless continuous morphology for stroke thickness.
    dilated = F.max_pool2d(warped, kernel_size=3, stride=1, padding=1)
    eroded = -F.max_pool2d(-warped, kernel_size=3, stride=1, padding=1)
    thick_wc = thick[:, None, None, None, None].expand(writers, chars, 1, 1, 1).reshape(writers * chars, 1, 1, 1)
    target_m = torch.where(thick_wc > 0.0, dilated, eroded)
    morphed = warped + thick_wc.abs() * (target_m - warped)

    gain_wc = gain[:, None, None, None, None].expand(writers, chars, 1, 1, 1).reshape(writers * chars, 1, 1, 1)
    ink_out = (morphed * gain_wc).clamp_(0.0, 1.0)
    out = (1.0 - 2.0 * ink_out).reshape(writers, chars, 1, height, width).to(orig_dtype)
    return torch.where(active[:, None, None, None, None], out, images)
