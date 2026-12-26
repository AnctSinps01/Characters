"""Fast GPU-native trainer for end-to-end p0-b1e3 DiT flow with pseudo-writer aug & CFG."""

from __future__ import annotations

import argparse
import copy
from dataclasses import asdict, dataclass
import json
import math
import os
import random
from pathlib import Path
import signal
import time

import numpy as np
from PIL import Image, ImageDraw
import torch
import torch.nn.functional as F

from VAE.data import GlyphStore
from VAE.flow.aug import PseudoWriterAugConfig, apply_pseudo_writer_aug
from VAE.flow.data import LatentStats
from VAE.flow.e2e_dit import E2EDiTConfig, E2EDiTFlow, sample_cfg
from VAE.flow.latent_cache import cache_key, load_cache, save_cache
from VAE.model import GlyphVAE, VAEConfig


REFSWAP_CHARS = ["\u8d66", "\u83bd", "\u8d4b", "\u5e08", "\u6167", "\u6e34"]
REFSWAP_VAL_WRITERS = [0, 3, 7, 12, 18]
DEFAULT_LATENT_CACHE = Path("runs/flow/cache/p0-hwdb1-all-bf16-v1.npz")


@dataclass
class TrainE2EConfig:
    steps: int = 1_000_000
    writers_per_batch: int = 64
    chars_per_writer: int = 16
    lr: float = 4e-4
    warmup: int = 2_000
    weight_decay: float = 1e-4
    ema_decay: float = 0.999
    clip: float = 1.0
    depth: int = 24
    d_model: int = 128
    heads: int = 8
    ffn: int = 512
    time_dim: int = 256
    ref_hidden: int = 128
    ref_blocks: int = 3
    cfg_drop_prob: float = 0.15
    ref_min: int = 1
    ref_max: int = 8
    p_aug: float = 0.8
    sample_steps: int = 16
    validate_every: int = 5_000
    save_every: int = 5_000
    log_every: int = 100
    precision: str = "bf16"
    gpu_cache: bool = True
    seed: int = 0
    device: str = "cuda"
    f9_init: str = ""  # f8 EMA for a new f9 run, retained in checkpoints for provenance
    f9_scratch: bool = False
    backbone_scale: float = 0.1
    local_dropout: float = 0.1
    no_local_null: bool = False
    local_only: bool = False

    @property
    def is_f9(self) -> bool:
        return self.f9_scratch or bool(self.f9_init)


class FastEMA:
    """EMA using fused _foreach_lerp_ for minimal kernel launch overhead."""

    def __init__(self, model: torch.nn.Module, decay: float):
        self.decay = decay
        self.shadow = {k: v.detach().clone() for k, v in model.state_dict().items()}
        self._shadow_floats: list[torch.Tensor] = []
        self._model_floats: list[torch.Tensor] = []
        self._shadow_other: list[torch.Tensor] = []
        self._model_other: list[torch.Tensor] = []
        state = model.state_dict()
        for key, value in state.items():
            target = self.shadow[key]
            if value.is_floating_point():
                self._shadow_floats.append(target)
                self._model_floats.append(value)
            else:
                self._shadow_other.append(target)
                self._model_other.append(value)

    @torch.no_grad()
    def update(self, model: torch.nn.Module | None = None):
        if model is not None:
            state = model.state_dict()
            # Keep fallback path if called with a different model instance.
            if state[next(iter(state))].data_ptr() != (
                self._model_floats[0].data_ptr() if self._model_floats else self._model_other[0].data_ptr()
            ):
                for key, value in state.items():
                    if value.is_floating_point():
                        self.shadow[key].mul_(self.decay).add_(value.detach(), alpha=1.0 - self.decay)
                    else:
                        self.shadow[key].copy_(value.detach())
                return
        if self._shadow_floats:
            torch._foreach_lerp_(self._shadow_floats, self._model_floats, 1.0 - self.decay)
        for s_buf, m_buf in zip(self._shadow_other, self._model_other):
            s_buf.copy_(m_buf)

    def copy_to(self, model: torch.nn.Module):
        model.load_state_dict(self.shadow)


class SplitTensorStore:
    """Contiguous image/label/writer-range tables for one split."""

    def __init__(self, store: GlyphStore, split: str, device: torch.device, on_gpu: bool,
                 pin_images: bool = True, *, load_images: bool = True):
        writers = [w for w in store.writers if w["split"] == split]
        self.store, self.writers = store, writers
        total = sum(len(w["labels"]) for w in writers)
        size = store.image_size
        img_np = np.empty((total, size, size), dtype=np.uint8) if load_images else None
        labels, starts, lengths = [], [], []
        offset = 0
        for writer in writers:
            n = len(writer["labels"])
            # Copy immediately before GlyphStore's bounded LRU cache closes old mmaps.
            if load_images:
                img_np[offset:offset + n] = store.writer_images(writer)
            labels.append(np.asarray(writer["labels"], dtype=np.int64))
            starts.append(offset)
            lengths.append(n)
            offset += n

        lab_np = np.concatenate(labels, axis=0)
        img_t = torch.from_numpy(img_np) if load_images else None
        lab_t = torch.from_numpy(lab_np)
        if not load_images:
            self.images = None
            self.labels = lab_t.to(device)
        elif on_gpu and device.type == "cuda":
            self.images = img_t.to(device)
            self.labels = lab_t.to(device)
        else:
            if device.type == "cuda" and pin_images:
                img_t = img_t.pin_memory()
            self.images = img_t
            self.labels = lab_t.to(device) if device.type == "cuda" else lab_t

        self.starts = torch.tensor(starts, dtype=torch.long, device=device)
        self.lengths = torch.tensor(lengths, dtype=torch.long, device=device)
        self.max_len = int(max(lengths))
        self.num_writers = len(writers)
        self.col_index = torch.arange(self.max_len, dtype=torch.long, device=device)[None, :]
        # CPU copies for deterministic validation/preview indexing without device syncs.
        self.starts_np = np.asarray(starts, dtype=np.int64)
        self.lengths_np = np.asarray(lengths, dtype=np.int64)
        self.labels_np = lab_np
        self.images_np = img_np


def learning_rate(step: int, config: TrainE2EConfig) -> float:
    if step < config.warmup:
        return config.lr * (step + 1) / max(1, config.warmup)
    progress = (step - config.warmup) / max(1, config.steps - config.warmup)
    return config.lr * 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0)))


@torch.no_grad()
def encode_vae_images(vae: GlyphVAE, images: torch.Tensor, use_amp: bool) -> torch.Tensor:
    """Encode contiguous [-1, 1] images [N, 1, 64, 64]; uses pure bf16 when use_amp is enabled."""
    x = images.bfloat16() if use_amp else images.float()
    mean, _ = vae.encode(x)
    return mean


@torch.no_grad()
def preencode_train_latents(
    vae: GlyphVAE, train_data: SplitTensorStore, device: torch.device, use_amp: bool,
) -> torch.Tensor:
    total = len(train_data.images_np)
    cached = torch.empty((total, 4, 8, 8), dtype=torch.float16, device=device)
    print(f"Precomputing p0 posterior means for {total} training images", flush=True)
    for start in range(0, total, 2048):
        end = min(start + 2048, total)
        batch_u8 = train_data.images[start:end].to(device, non_blocking=True)
        x = batch_u8[:, None].float().mul_(1.0 / 127.5).sub_(1.0)
        cached[start:end] = encode_vae_images(vae, x, use_amp).to(torch.float16)
        if end % (2048 * 256) == 0 or end == total:
            print(f"Cached {end}/{total} latents", flush=True)
    if not torch.isfinite(cached.amin()) or not torch.isfinite(cached.amax()):
        raise FloatingPointError("Non-finite p0 latent cache")
    print(f"Ready: {cached.nbytes / 2**30:.3f} GiB latent cache on {device}", flush=True)
    return cached


@torch.no_grad()
def compute_latent_stats(vae: GlyphVAE, train_data: SplitTensorStore, device: torch.device,
                         use_amp: bool, count: int = 65_536,
                         cached_latents: torch.Tensor | None = None) -> LatentStats:
    total = len(cached_latents) if cached_latents is not None else len(train_data.images_np)
    pick = np.linspace(0, total - 1, min(count, total), dtype=np.int64)
    if cached_latents is not None:
        all_codes = cached_latents[torch.as_tensor(pick, device=cached_latents.device)].float().cpu()
    else:
        chunks = []
        for start in range(0, len(pick), 1024):
            idx = pick[start:start + 1024]
            batch_u8 = train_data.images[torch.as_tensor(idx, device=train_data.images.device)]
            x = batch_u8.to(device, non_blocking=True)[:, None].float().mul_(1.0 / 127.5).sub_(1.0)
            chunks.append(encode_vae_images(vae, x, use_amp).float().cpu())
        all_codes = torch.cat(chunks, dim=0)
    return LatentStats(
        mean=all_codes.mean(dim=(0, 2, 3)),
        std=all_codes.std(dim=(0, 2, 3)).clamp_min(1e-3),
    )


@torch.no_grad()
def encode_standards(vae: GlyphVAE, store: GlyphStore, stats: LatentStats,
                     device: torch.device, use_amp: bool) -> torch.Tensor:
    stds = np.asarray(store.standards, dtype=np.uint8)
    mean_b = stats.mean.to(device).view(1, 4, 1, 1)
    std_b = stats.std.to(device).view(1, 4, 1, 1)
    out = []
    for start in range(0, len(stds), 512):
        chunk = torch.from_numpy(stds[start:start + 512].copy()).to(device)[:, None].float()
        chunk = chunk.mul_(1.0 / 127.5).sub_(1.0)
        code = encode_vae_images(vae, chunk, use_amp)
        out.append((code.float() - mean_b) / std_b)
    return torch.cat(out, dim=0)


def sample_grid_batch(
    train_data: SplitTensorStore,
    w_count: int,
    c_count: int,
    device: torch.device,
    writer_pool: torch.Tensor | None = None,
    char_pool: torch.Tensor | None = None,
    generator: torch.Generator | None = None,
    ordered_draw: bool = False,
    include_images: bool = True,
) -> tuple[torch.Tensor | None, torch.Tensor, torch.Tensor]:
    """Sample a writer grid. Sort random scores when only a prefix will be targets."""
    if writer_pool is None:
        if w_count <= train_data.num_writers:
            writers = torch.randperm(train_data.num_writers, device=device, generator=generator)[:w_count]
        else:
            writers = torch.randint(0, train_data.num_writers, (w_count,), device=device, generator=generator)
    else:
        perm_w = torch.randperm(len(writer_pool), device=device, generator=generator)[:w_count]
        writers = writer_pool[perm_w]

    if char_pool is None:
        w_len = train_data.lengths[writers]
        scores = torch.rand((w_count, train_data.max_len), device=device, generator=generator)
        scores.masked_fill_(train_data.col_index >= w_len[:, None], -1.0)
        local_idx = scores.topk(c_count, dim=1, sorted=ordered_draw).indices
    else:
        scores = torch.rand((w_count, char_pool.shape[1]), device=device, generator=generator)
        pick = scores.topk(c_count, dim=1, sorted=ordered_draw).indices
        local_idx = char_pool[perm_w].gather(1, pick)

    global_idx = train_data.starts[writers][:, None] + local_idx
    if not include_images:
        imgs_u8 = None
    elif train_data.images.device != device:
        imgs_u8 = train_data.images[global_idx.cpu()].to(device, non_blocking=True)
    else:
        imgs_u8 = train_data.images[global_idx]
    labels = train_data.labels[global_idx]
    return imgs_u8, labels, global_idx


def build_ref_gather_indices(
    writers: int,
    chars: int,
    ref_min: int,
    ref_max: int,
    device: torch.device,
    diag_eye: torch.Tensor,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return [W, C, ref_max] ref char indices, writer grid, and [W*C, ref_max] bool mask."""
    scores = torch.rand((writers, chars, chars), device=device, generator=generator)
    scores.masked_fill_(diag_eye, -1.0)
    ref_idx = scores.topk(ref_max, dim=2, sorted=False).indices
    w_grid = torch.arange(writers, device=device)[:, None, None].expand(writers, chars, ref_max)
    counts = torch.randint(ref_min, ref_max + 1, (writers * chars,), device=device, generator=generator)
    ref_mask = torch.arange(ref_max, device=device)[None, :] < counts[:, None]
    return w_grid, ref_idx, ref_mask


def prepare_val_items(val_data: SplitTensorStore, count: int = 128, n_refs: int = 4, seed: int = 0):
    rng = np.random.default_rng(seed)
    rows = rng.choice(len(val_data.images_np), count, replace=False)
    owners = np.searchsorted(val_data.starts_np, rows, side="right") - 1
    ref_rows, ref_labels, tgt_labels = [], [], []
    for row, owner in zip(rows, owners):
        s, l = int(val_data.starts_np[owner]), int(val_data.lengths_np[owner])
        pool = np.arange(s, s + l)
        c = int(val_data.labels_np[row])
        others = pool[val_data.labels_np[pool] != c]
        take = rng.choice(others, size=n_refs, replace=False)
        ref_rows.append(take)
        ref_labels.append(val_data.labels_np[take])
        tgt_labels.append(c)
    return {
        "rows": np.asarray(rows, dtype=np.int64),
        "tgt_imgs": val_data.images_np[rows],
        "tgt_labels": np.asarray(tgt_labels, dtype=np.int64),
        "ref_imgs": val_data.images_np[np.stack(ref_rows)],
        "ref_labels": np.asarray(ref_labels, dtype=np.int64),
    }


def prepare_refswap_suite(
    split_data: SplitTensorStore,
    characters: list[str],
    writers: list[int],
    n_refs: int = 8,
    seed: int = 0,
):
    rng = np.random.default_rng(seed)
    char_ids = [characters.index(ch) for ch in REFSWAP_CHARS]
    suite = []
    for c in char_ids:
        per_writer = []
        for w in writers:
            s, l = int(split_data.starts_np[w]), int(split_data.lengths_np[w])
            pool = np.arange(s, s + l)
            labs = split_data.labels_np[pool]
            match = pool[labs == c]
            # A disk cache hit only needs original pixels for the five preview writers.
            if split_data.images_np is None:
                images = split_data.store.writer_images(split_data.writers[w])
            else:
                images = split_data.images_np[s:s + l]
            real_img = images[match[0] - s].copy() if len(match) else np.full((64, 64), 255, np.uint8)
            others = pool[labs != c]
            take = rng.choice(others, size=n_refs, replace=False)
            per_writer.append({
                "writer": w,
                "real_img": real_img,
                "ref_imgs": images[take - s],
                "ref_labels": split_data.labels_np[take],
            })
        suite.append({"char_id": c, "writers": per_writer})
    return suite


def pick_diverse_train_writers(train_data: SplitTensorStore, characters: list[str], count: int = 5) -> list[int]:
    char_ids = [characters.index(ch) for ch in REFSWAP_CHARS]
    valid = []
    for w in range(train_data.num_writers):
        s, l = int(train_data.starts_np[w]), int(train_data.lengths_np[w])
        labs = set(train_data.labels_np[s:s + l].tolist())
        if all(c in labs for c in char_ids):
            valid.append(w)
    # Deterministic spread across valid writers.
    picks = np.linspace(0, len(valid) - 1, count, dtype=np.int64)
    return [valid[int(i)] for i in picks]


def _render_grid(columns: list[str], rows: list[list[np.ndarray]], path: Path, cell: int = 128):
    sheet = Image.new("RGB", (len(columns) * (cell + 4), 20 + len(rows) * (cell + 4)), "white")
    draw = ImageDraw.Draw(sheet)
    for col_idx, title in enumerate(columns):
        draw.text((col_idx * (cell + 4) + 2, 4), title, fill="black")
    for row_idx, tiles in enumerate(rows):
        for col_idx, tile in enumerate(tiles):
            im = Image.fromarray(tile).resize((cell, cell), Image.Resampling.NEAREST)
            sheet.paste(im, (col_idx * (cell + 4), 20 + row_idx * (cell + 4)))
    sheet.save(path)


@torch.no_grad()
def _eval_refswap(
    model: E2EDiTFlow,
    vae: GlyphVAE,
    standards_norm: torch.Tensor,
    stats: LatentStats,
    suite: list[dict],
    device: torch.device,
    steps: int,
    use_amp: bool,
    cfg_scales: tuple[float, ...],
    sheet_path: Path | None = None,
    label_prefix: str = "w",
    return_details: bool = False,
) -> dict[float, float] | tuple[dict[float, float], dict[str, float]]:
    mean_b = stats.mean.to(device).view(1, 4, 1, 1)
    std_b = stats.std.to(device).view(1, 4, 1, 1)
    u8 = lambda t: ((t.detach().cpu().squeeze().clamp(-1, 1) + 1.0) * 127.5).numpy().round().astype(np.uint8)

    variances = {w: [] for w in cfg_scales}
    latent_mses, inks = [], []
    sheet_rows = []
    writers_list = [entry["writer"] for entry in suite[0]["writers"]]

    for item in suite:
        c = item["char_id"]
        n_w = len(item["writers"])
        n_r = len(item["writers"][0]["ref_imgs"])
        ref_imgs_u8 = np.stack([e["ref_imgs"] for e in item["writers"]])
        ref_labs = np.stack([e["ref_labels"] for e in item["writers"]])

        ref_t = torch.from_numpy(ref_imgs_u8).to(device)[:, :, None].float().mul_(1.0 / 127.5).sub_(1.0)
        ref_raw = encode_vae_images(vae, ref_t.reshape(n_w * n_r, 1, 64, 64), use_amp)
        ref_hw = ((ref_raw.float() - mean_b) / std_b).reshape(n_w, n_r, 4, 8, 8)
        ref_std = standards_norm[torch.as_tensor(ref_labs, device=device)]
        tgt_std = standards_norm[c:c + 1].expand(n_w, 4, 8, 8)

        tgt_norm = None
        if return_details:
            real_u8 = np.stack([e["real_img"] for e in item["writers"]])
            real_t = torch.from_numpy(real_u8).to(device)[:, None].float().mul_(1.0 / 127.5).sub_(1.0)
            tgt_norm = (encode_vae_images(vae, real_t, use_amp).float() - mean_b) / std_b

        decoded_by_scale = {}
        for scale in cfg_scales:
            gen_noise = torch.Generator(device=device).manual_seed(1000 + c)
            # Tile identical per-character noise across all writers for pure style comparison.
            noise_one = torch.randn((1, 4, 8, 8), device=device, generator=gen_noise)
            x = noise_one.expand(n_w, 4, 8, 8).clone()
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_amp):
                x = sample_cfg(model, ref_hw, ref_std, tgt_std, steps=steps,
                               cfg_scale=scale, initial_noise=x)
            codes = (x.float() * std_b + mean_b)
            imgs = vae.decode(codes).float().clamp(-1.0, 1.0)
            decoded_by_scale[scale] = imgs
            variances[scale].append(((imgs - imgs.mean(dim=0, keepdim=True)) ** 2).mean().item())
            if return_details and scale == 1.0 and tgt_norm is not None:
                latent_mses.append((x.float() - tgt_norm).square().mean().item())
                inks.append(((1.0 - imgs) * 0.5).mean().item())

        if sheet_path is not None:
            row_tiles = []
            for j, entry in enumerate(item["writers"]):
                row_tiles.append(entry["real_img"])
                for scale in cfg_scales:
                    row_tiles.append(u8(decoded_by_scale[scale][j]))
            sheet_rows.append(row_tiles)

    if sheet_path is not None:
        cols = []
        for w in writers_list:
            cols.append(f"{label_prefix}{w}:real")
            for scale in cfg_scales:
                cols.append(f"w={scale:g}")
        _render_grid(cols, sheet_rows, sheet_path, cell=128)

    out_vars = {scale: float(np.mean(vals)) for scale, vals in variances.items()}
    if return_details:
        return out_vars, {
            "sample_latent_mse_w1": float(np.mean(latent_mses)),
            "mean_ink": float(np.mean(inks)),
        }
    return out_vars


@torch.no_grad()
def validate(
    model: E2EDiTFlow,
    ema: FastEMA,
    vae: GlyphVAE,
    standards_norm: torch.Tensor,
    stats: LatentStats,
    val_items: dict,
    val_suite: list[dict],
    train_suite: list[dict],
    device: torch.device,
    config: TrainE2EConfig,
    use_amp: bool,
    preview_dir: Path | None,
    step: int,
) -> dict[str, float]:
    live = {k: v.detach().clone() for k, v in model.state_dict().items()}
    ema.copy_to(model)
    model.eval()

    mean_b = stats.mean.to(device).view(1, 4, 1, 1)
    std_b = stats.std.to(device).view(1, 4, 1, 1)
    n_val, n_ref = val_items["ref_imgs"].shape[0], val_items["ref_imgs"].shape[1]

    tgt_img = torch.from_numpy(val_items["tgt_imgs"]).to(device)[:, None].float().mul_(1.0 / 127.5).sub_(1.0)
    ref_img = torch.from_numpy(val_items["ref_imgs"]).to(device)[:, :, None].float().mul_(1.0 / 127.5).sub_(1.0)
    tgt_raw = encode_vae_images(vae, tgt_img, use_amp)
    ref_raw = encode_vae_images(vae, ref_img.reshape(n_val * n_ref, 1, 64, 64), use_amp)
    oracle_img = vae.decode(tgt_raw.float()).float().clamp(-1.0, 1.0)

    tgt_norm = (tgt_raw.float() - mean_b) / std_b
    ref_hw = ((ref_raw.float() - mean_b) / std_b).reshape(n_val, n_ref, 4, 8, 8)
    ref_std = standards_norm[torch.as_tensor(val_items["ref_labels"], device=device)]
    tgt_std = standards_norm[torch.as_tensor(val_items["tgt_labels"], device=device)]

    with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_amp):
        gen_w1 = sample_cfg(model, ref_hw, ref_std, tgt_std, steps=config.sample_steps, cfg_scale=1.0,
                            generator=torch.Generator(device=device).manual_seed(config.seed))
        gen_w2 = sample_cfg(model, ref_hw, ref_std, tgt_std, steps=config.sample_steps, cfg_scale=2.0,
                            generator=torch.Generator(device=device).manual_seed(config.seed))
        gen_w3 = sample_cfg(model, ref_hw[:8], ref_std[:8], tgt_std[:8], steps=config.sample_steps, cfg_scale=3.0,
                            generator=torch.Generator(device=device).manual_seed(config.seed))

    dec_w1 = vae.decode(gen_w1.float() * std_b + mean_b).float().clamp(-1.0, 1.0)
    dec_w2 = vae.decode(gen_w2.float() * std_b + mean_b).float().clamp(-1.0, 1.0)
    dec_w3 = vae.decode(gen_w3.float() * std_b + mean_b).float().clamp(-1.0, 1.0)

    val_latent_mse_w1 = float((gen_w1.float() - tgt_norm).square().mean().item())
    val_mae_w1 = float((dec_w1 - tgt_img).abs().mean().item() * 127.5)
    val_mae_w2 = float((dec_w2 - tgt_img).abs().mean().item() * 127.5)
    oracle_mae = float((oracle_img - tgt_img).abs().mean().item() * 127.5)

    if preview_dir is not None:
        u8 = lambda t: ((t.detach().cpu().squeeze().clamp(-1, 1) + 1.0) * 127.5).numpy().round().astype(np.uint8)
        rows = [
            [u8(tgt_img[i]), u8(dec_w1[i]), u8(dec_w2[i]), u8(dec_w3[i]), u8(oracle_img[i])]
            for i in range(min(8, n_val))
        ]
        _render_grid(["real", "w=1", "w=2", "w=3", "oracle"], rows, preview_dir / f"val_{step:07d}.png", cell=128)

    val_var = _eval_refswap(
        model, vae, standards_norm, stats, val_suite, device, config.sample_steps, use_amp, (1.0, 2.0),
        sheet_path=(preview_dir / f"refswap_val_{step:07d}.png") if preview_dir is not None else None,
        label_prefix="val_w",
    )
    train_var = _eval_refswap(
        model, vae, standards_norm, stats, train_suite, device, config.sample_steps, use_amp, (1.0, 2.0),
        sheet_path=None,
    )

    model.load_state_dict(live)
    model.train()
    return {
        "val_latent_mse_w1": val_latent_mse_w1,
        "val_mae_w1": val_mae_w1,
        "val_mae_w2": val_mae_w2,
        "oracle_mae": oracle_mae,
        "val_refswap_var_w1": val_var[1.0],
        "val_refswap_var_w2": val_var[2.0],
        "train_refswap_var_w1": train_var[1.0],
        "train_refswap_var_w2": train_var[2.0],
    }


def save(path: Path, model: E2EDiTFlow, config: TrainE2EConfig, flow_config: E2EDiTConfig,
         stats: LatentStats, step: int, best: float, optimizer: torch.optim.Optimizer, ema: FastEMA):
    payload = {
        "model": model.state_dict(),
        "flow_config": asdict(flow_config),
        "train_config": asdict(config),
        "latent_stats": stats.to_dict(),
        "step": step,
        "score": best,
        "optimizer": optimizer.state_dict(),
        "ema": ema.shadow,
        "version": 1,
    }
    temporary = str(path) + ".tmp"
    try:
        torch.save(payload, temporary)
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def f9_count(step: int, seed: int) -> int:
    """One physical sequence length per batch. Step is zero-based, including on resume."""
    block, offset = divmod(step, 10)
    schedule = [8] * 6 + [16] * 3 + [32]
    random.Random(seed + block).shuffle(schedule)
    return schedule[offset]


def f9_indices(writers, targets, n, device):
    # Each writer has targets+1 distinct pairs. Exclude each target before drawing.
    i = torch.arange(targets, device=device)
    scores = torch.rand(writers, targets, targets + 1, device=device)
    scores[:, i, i] = -1
    idx = scores.topk(n, dim=-1, sorted=False).indices
    rows = torch.arange(writers, device=device)[:, None, None]
    return rows, idx


def f9_batch(model, hw, std, n, config):
    writers, chars = hw.shape[:2]
    rows, idx = f9_indices(writers, chars - 1, n, hw.device)
    tokens, keys, values = (None if x is None else x[rows, idx].flatten(0, 1)
                            for x in model.encode_memory(hw, std))
    target = hw[:, :-1].flatten(0, 1)
    standard = std[:, :-1].flatten(0, 1)
    drop = torch.rand(len(target), device=hw.device) < config.cfg_drop_prob
    local_drop = drop
    if config.local_dropout:
        local_drop = drop | (torch.rand(len(target), device=hw.device) < config.local_dropout)
    content, local = model.paired.read(standard, keys, values, None)
    return target, standard, tokens, drop, model.paired.residuals(content, local, local_drop)


def make_optimizer(model, config, device):
    params = list(model.parameters())
    if model.paired is not None:
        old, new = [], []
        for name, param in model.named_parameters():
            (new if name.startswith("paired.") else old).append(param)
        params = [dict(params=old, lr_scale=config.backbone_scale, lr=config.lr * config.backbone_scale),
                  dict(params=new, lr_scale=1.0)]
    return torch.optim.AdamW(params, lr=config.lr, weight_decay=config.weight_decay,
                             fused=(device.type == "cuda"))


def _train_step(
    model: E2EDiTFlow,
    vae: GlyphVAE,
    train_data: SplitTensorStore,
    standards_norm: torch.Tensor,
    mean_b: torch.Tensor,
    std_b: torch.Tensor,
    aug_config: PseudoWriterAugConfig,
    config: TrainE2EConfig,
    optimizer: torch.optim.Optimizer,
    ema: FastEMA,
    diag_eye: torch.Tensor,
    device: torch.device,
    use_amp: bool,
    cached_latents: torch.Tensor | None = None,
    writer_pool: torch.Tensor | None = None,
    char_pool: torch.Tensor | None = None,
    events: dict[str, torch.cuda.Event] | None = None,
    step_index: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    if events is not None:
        events["t0"].record()
    latent_only = cached_latents is not None and aug_config.p_aug <= 0.0
    imgs_u8, labels, global_idx = sample_grid_batch(
        train_data, config.writers_per_batch, config.chars_per_writer + int(config.is_f9), device,
        writer_pool=writer_pool, char_pool=char_pool, ordered_draw=config.is_f9,
        include_images=not latent_only,
    )
    writers, chars = global_idx.shape
    batch = writers * chars

    if cached_latents is not None and 0.0 < aug_config.p_aug < 1.0 and writers > 1:
        w_aug = max(1, min(writers - 1, round(writers * aug_config.p_aug)))
        imgs_aug_in = imgs_u8[:w_aug].unsqueeze(2).float().mul_(1.0 / 127.5).sub_(1.0)
        imgs_aug = apply_pseudo_writer_aug(imgs_aug_in, PseudoWriterAugConfig(p_aug=1.0))
        if events is not None:
            events["t1"].record()
        hw_aug_raw = encode_vae_images(vae, imgs_aug.reshape(w_aug * chars, 1, 64, 64), use_amp)
        hw_clean_raw = cached_latents[global_idx[w_aug:]].reshape((writers - w_aug) * chars, 4, 8, 8).float()
        hw_raw = torch.cat([hw_aug_raw, hw_clean_raw], dim=0)
    elif latent_only:
        if events is not None:
            events["t1"].record()
        hw_raw = cached_latents[global_idx].reshape(batch, 4, 8, 8).float()
    else:
        imgs = imgs_u8.unsqueeze(2).float().mul_(1.0 / 127.5).sub_(1.0)
        imgs_aug = apply_pseudo_writer_aug(imgs, aug_config)
        if events is not None:
            events["t1"].record()
        hw_raw = encode_vae_images(vae, imgs_aug.reshape(batch, 1, 64, 64), use_amp)

    hw_norm = ((hw_raw.float() - mean_b) / std_b).reshape(writers, chars, 4, 8, 8)
    std_norm = standards_norm[labels]
    if events is not None:
        events["t2"].record()

    with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_amp):
        ref_mask = residuals = None
        if model.paired is not None:
            n = f9_count(step_index, config.seed)
            target, std_target, ref_tokens, drop_mask, residuals = f9_batch(model, hw_norm, std_norm, n, config)
            batch = len(target)
        else:
            ref_all = model.encode_refs(hw_norm, std_norm)
            w_grid, ref_idx, ref_mask = build_ref_gather_indices(
                writers, chars, config.ref_min, config.ref_max, device, diag_eye
            )
            ref_tokens = ref_all[w_grid, ref_idx].reshape(batch, config.ref_max, model.config.d_model)
            drop_mask = torch.rand((batch,), device=device) < config.cfg_drop_prob
            target = hw_norm.reshape(batch, 4, 8, 8)
            std_target = std_norm.reshape(batch, 4, 8, 8)
        noise = torch.randn_like(target)
        t = torch.rand((batch,), device=device)
        x_t = (1.0 - t)[:, None, None, None] * noise + t[:, None, None, None] * target
        v_pred = model.forward_from_ref_tokens(
            ref_tokens, std_target, x_t, t, ref_mask=ref_mask, drop_mask=drop_mask, residuals=residuals,
        )
        loss = F.mse_loss(v_pred, target - noise)

    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    grad = torch.nn.utils.clip_grad_norm_(model.parameters(), config.clip, error_if_nonfinite=False)
    if events is not None:
        events["t3"].record()

    optimizer.step()
    ema.update()
    if events is not None:
        events["t4"].record()
    return loss, grad


def run_benchmark(
    model: E2EDiTFlow, vae: GlyphVAE, train_data: SplitTensorStore, standards_norm: torch.Tensor,
    stats: LatentStats, config: TrainE2EConfig, device: torch.device, use_amp: bool, bench_steps: int,
    cached_latents: torch.Tensor | None = None,
):
    optimizer = make_optimizer(model, config, device)
    ema = FastEMA(model, config.ema_decay)
    aug_config = PseudoWriterAugConfig(p_aug=config.p_aug)
    mean_b = stats.mean.to(device).view(1, 4, 1, 1)
    std_b = stats.std.to(device).view(1, 4, 1, 1)
    diag_eye = torch.eye(config.chars_per_writer, device=device, dtype=torch.bool)[None, :, :]
    events = {k: torch.cuda.Event(enable_timing=True) for k in ("t0", "t1", "t2", "t3", "t4")}
    warmup = min(15, max(2, bench_steps // 5))
    stage_ms = {"aug": 0.0, "vae_encode": 0.0, "dit_fwd_bwd": 0.0, "opt_ema": 0.0}

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    t_start = 0.0
    for idx in range(warmup + bench_steps):
        if idx == warmup:
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            t_start = time.perf_counter()
        loss, grad = _train_step(
            model, vae, train_data, standards_norm, mean_b, std_b, aug_config, config,
            optimizer, ema, diag_eye, device, use_amp, cached_latents=cached_latents,
            events=events if (idx >= warmup and device.type == "cuda") else None,
            step_index=idx,
        )
        if idx >= warmup and device.type == "cuda":
            events["t4"].synchronize()
            stage_ms["aug"] += events["t0"].elapsed_time(events["t1"])
            stage_ms["vae_encode"] += events["t1"].elapsed_time(events["t2"])
            stage_ms["dit_fwd_bwd"] += events["t2"].elapsed_time(events["t3"])
            stage_ms["opt_ema"] += events["t3"].elapsed_time(events["t4"])

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - t_start
    batch = config.writers_per_batch * config.chars_per_writer
    total_ms = sum(stage_ms.values()) or 1.0
    report = {
        "writers_per_batch": config.writers_per_batch,
        "chars_per_writer": config.chars_per_writer,
        "batch_size": batch,
        "bench_steps": bench_steps,
        "steps_per_sec": round(bench_steps / elapsed, 3),
        "samples_per_sec": round(bench_steps * batch / elapsed, 1),
        "step_ms": round(elapsed * 1000.0 / bench_steps, 2),
        "stage_ms": {k: round(v / bench_steps, 2) for k, v in stage_ms.items()},
        "stage_pct": {k: round(100.0 * v / total_ms, 1) for k, v in stage_ms.items()},
        "peak_vram_gib": round(torch.cuda.max_memory_allocated(device) / (1024 ** 3), 2) if device.type == "cuda" else 0.0,
        "last_loss": round(float(loss.item()), 5),
        "last_grad": round(float(grad), 5),
    }
    print("BENCHMARK " + json.dumps(report), flush=True)
    if not math.isfinite(report["last_loss"]) or not math.isfinite(report["last_grad"]):
        raise FloatingPointError("Non-finite benchmark result")


def run_overfit(
    model: E2EDiTFlow, vae: GlyphVAE, train_data: SplitTensorStore, standards_norm: torch.Tensor,
    stats: LatentStats, store: GlyphStore, config: TrainE2EConfig, device: torch.device,
    use_amp: bool, overfit_steps: int,
):
    n_writers = min(16, train_data.num_writers)
    n_chars = config.chars_per_writer + int(config.is_f9)
    rng = np.random.default_rng(config.seed)
    char_ids = [store.characters.index(ch) for ch in REFSWAP_CHARS]
    chosen_writers, chosen_locals = [], []
    for w in range(train_data.num_writers):
        s, l = int(train_data.starts_np[w]), int(train_data.lengths_np[w])
        labs = train_data.labels_np[s:s + l]
        if all(int(c) in set(labs.tolist()) for c in char_ids):
            chosen_writers.append(w)
            must = [int(np.nonzero(labs == c)[0][0]) for c in char_ids]
            rest = [i for i in range(l) if i not in set(must)]
            extra = rng.choice(rest, size=max(0, n_chars - len(must)), replace=False).tolist()
            chosen_locals.append((must + extra)[:n_chars])
            if len(chosen_writers) == n_writers:
                break
    writer_pool = torch.tensor(chosen_writers, dtype=torch.long, device=device)
    char_pool = torch.tensor(chosen_locals, dtype=torch.long, device=device)

    overfit_cfg = TrainE2EConfig(**asdict(config))
    overfit_cfg.steps = overfit_steps
    overfit_cfg.writers_per_batch = n_writers
    overfit_cfg.p_aug = 0.0
    overfit_cfg.weight_decay = 0.0
    optimizer = make_optimizer(model, overfit_cfg, device)
    ema = FastEMA(model, overfit_cfg.ema_decay)
    aug_config = PseudoWriterAugConfig(p_aug=0.0)
    mean_b = stats.mean.to(device).view(1, 4, 1, 1)
    std_b = stats.std.to(device).view(1, 4, 1, 1)
    diag_eye = torch.eye(n_chars, device=device, dtype=torch.bool)[None, :, :]

    # Build ref-swap suite strictly from each writer's 16-char overfit pool.
    suite = []
    for c in char_ids:
        per_writer = []
        for w_idx, w in enumerate(chosen_writers[:5]):
            s = int(train_data.starts_np[w])
            pool = np.asarray([s + loc for loc in chosen_locals[w_idx]], dtype=np.int64)
            labs = train_data.labels_np[pool]
            match = pool[labs == c]
            others = pool[labs != c]
            take = rng.choice(others, size=min(8, len(others)), replace=False)
            per_writer.append({
                "writer": w,
                "real_img": train_data.images_np[match[0]],
                "ref_imgs": train_data.images_np[take],
                "ref_labels": train_data.labels_np[take],
            })
        suite.append({"char_id": c, "writers": per_writer})

    first_loss = None
    for step in range(1, overfit_steps + 1):
        lr = learning_rate(step - 1, overfit_cfg)
        for group in optimizer.param_groups:
            group["lr"] = lr * group.get("lr_scale", 1.0)
        loss, grad = _train_step(
            model, vae, train_data, standards_norm, mean_b, std_b, aug_config, overfit_cfg,
            optimizer, ema, diag_eye, device, use_amp, writer_pool=writer_pool, char_pool=char_pool, step_index=step-1,
        )
        if step == 1:
            first_loss = float(loss.item())
        if step % 300 == 0 or step == overfit_steps:
            val = float(loss.item())
            if not math.isfinite(val):
                raise FloatingPointError(f"non-finite overfit loss at step {step}")
            print(f"overfit step {step}/{overfit_steps} loss={val:.5f}", flush=True)

    model.eval()
    refswap_var, details = _eval_refswap(
        model, vae, standards_norm, stats, suite, device, overfit_cfg.sample_steps, use_amp, (1.0, 2.0),
        return_details=True,
    )
    print("OVERFIT " + json.dumps({
        "steps": overfit_steps,
        "first_loss": round(first_loss, 5),
        "final_loss": round(float(loss.item()), 5),
        "sample_latent_mse_w1": round(details["sample_latent_mse_w1"], 5),
        "mean_ink": round(details["mean_ink"], 5),
        "refswap_var_w1": round(refswap_var[1.0], 5),
        "refswap_var_w2": round(refswap_var[2.0], 5),
    }), flush=True)


def init_f9(model, base):
    """Accept only the exact f8 backbone. All new output projections start at zero."""
    if model.paired is None or base["flow_config"].get("paired_local", False):
        raise ValueError("expected an f8 EMA and an f9 destination")
    missing, unexpected = model.load_state_dict(base["ema"], strict=False)
    if unexpected or set(missing) != {"paired." + k for k in model.paired.state_dict()}:
        raise ValueError(f"unexpected f8 state: {unexpected}, missing: {missing}")
    if E2EDiTConfig(**{**base["flow_config"], "paired_local": True}) != model.config:
        raise ValueError("f8 flow configuration mismatch")


def train_cache_path(args, config, latent_only):
    option = getattr(args, "latent_cache", "auto")
    if option == "off":
        return None
    if option == "auto":
        if (latent_only and config.is_f9 and config.precision == "bf16"
                and Path(args.data).resolve() == Path("data/prepared_hwdb1_all").resolve()
                and Path(args.vae).resolve() == Path("runs/VAE/p0-b1e3/last.pt").resolve()):
            return DEFAULT_LATENT_CACHE
        return None
    if not latent_only:
        raise ValueError("--latent-cache needs CUDA, gpu_cache, no augmentation and no overfit diagnostic")
    return Path(option)


def run(args):
    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available()) else args.device)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True

    config = TrainE2EConfig(**{k: getattr(args, k) for k in TrainE2EConfig.__dataclass_fields__})
    warm = torch.load(args.resume, map_location="cpu", weights_only=False) if args.resume else None
    if warm is not None and warm["flow_config"].get("paired_local", False):
        config = TrainE2EConfig(**warm["train_config"])
        config.device = args.device
    if config.f9_scratch and config.f9_init:
        raise ValueError("scratch and f8 initialization are mutually exclusive")
    if config.is_f9 and config.chars_per_writer < 32:
        raise ValueError("f9 needs at least 32 target slots plus a separate reference slot")
    if config.local_only and config.local_dropout:
        raise ValueError("local-only references should be dropped only by CFG")
    flow_config = E2EDiTConfig(
        depth=config.depth, d_model=config.d_model, heads=config.heads, ffn=config.ffn,
        time_dim=config.time_dim, ref_hidden=config.ref_hidden, ref_blocks=config.ref_blocks,
        cfg_drop_prob=config.cfg_drop_prob, paired_local=config.is_f9,
        no_local_null=config.no_local_null, local_only=config.local_only,
    )
    torch.manual_seed(config.seed)
    np.random.seed(config.seed)
    use_amp = config.precision == "bf16" and device.type == "cuda"

    is_diag = args.bench_steps > 0 or args.overfit_steps > 0
    out = Path(args.output).resolve() if args.output else None
    if not is_diag:
        if out is None:
            raise ValueError("--output is required for training")
        if not args.resume and out.exists() and any(out.iterdir()):
            raise FileExistsError(f"output directory {out} already exists and is not empty")

    vae_ckpt = torch.load(args.vae, map_location="cpu", weights_only=False)
    vae = GlyphVAE(VAEConfig(**vae_ckpt["model_config"])).to(device).eval()
    vae.load_state_dict(vae_ckpt["model"])
    if use_amp:
        vae.encoder.bfloat16()
    for param in vae.parameters():
        param.requires_grad_(False)

    store = GlyphStore(args.data)
    # With no augmentation, keep only latents and indexing tables on the GPU.
    use_cache = config.gpu_cache and device.type == "cuda" and config.p_aug < 1.0 and args.overfit_steps == 0
    latent_only = use_cache and config.p_aug == 0.0
    cache_path = train_cache_path(args, config, latent_only)
    if cache_path:
        key = cache_key(store, args.vae, use_amp)
    hit = cache_path is not None and cache_path.exists()
    train_data = SplitTensorStore(store, "train", device, on_gpu=config.gpu_cache and not latent_only,
                                  pin_images=not latent_only, load_images=not hit)

    cached_latents = None
    if hit:
        cached_latents = load_cache(cache_path, key, device)
    elif use_cache:
        cached_latents = preencode_train_latents(vae, train_data, device, use_amp)
        if cache_path:
            save_cache(cache_path, key, cached_latents)

    base = None
    if config.f9_init and warm is None:
        base = torch.load(config.f9_init, map_location="cpu", weights_only=False)
    source = warm if warm is not None else base
    if source is not None and "latent_stats" in source:
        stats = LatentStats(
            mean=torch.tensor(source["latent_stats"]["mean"], dtype=torch.float32),
            std=torch.tensor(source["latent_stats"]["std"], dtype=torch.float32),
        )
    else:
        stats = compute_latent_stats(
            vae, train_data, device, use_amp,
            cached_latents=cached_latents,
        )
    standards_norm = encode_standards(vae, store, stats, device, use_amp)

    model = E2EDiTFlow(flow_config).to(device)
    if base is not None:
        init_f9(model, base)
        print(f"f9 initialized from EMA step {base['step']}, N=8/16/32 mix=6/3/1", flush=True)
        del source, base
    elif config.f9_scratch and warm is None:
        print("f9 initialized from scratch, frozen p0, N=8/16/32 mix=6/3/1", flush=True)
    param_count = sum(p.numel() for p in model.parameters())
    print(f"E2EDiTFlow params={param_count:,} gpu_cache={config.gpu_cache} amp={use_amp}", flush=True)

    if getattr(args, "benchmark_first", 0) > 0:
        # Reuse the full cache, but keep the initial weights and random streams pristine.
        with torch.random.fork_rng(devices=[device] if device.type == "cuda" else []):
            run_benchmark(copy.deepcopy(model), vae, train_data, standards_norm, stats, config, device,
                          use_amp, args.benchmark_first, cached_latents=cached_latents)
    if args.bench_steps > 0:
        run_benchmark(model, vae, train_data, standards_norm, stats, config, device, use_amp,
                      args.bench_steps, cached_latents=cached_latents)
        store.close()
        return
    if args.overfit_steps > 0:
        run_overfit(model, vae, train_data, standards_norm, stats, store, config, device, use_amp, args.overfit_steps)
        store.close()
        return

    val_data = SplitTensorStore(store, "val", device, on_gpu=False)
    val_items = prepare_val_items(val_data, count=128, n_refs=8 if config.is_f9 else 4, seed=config.seed)
    val_suite = prepare_refswap_suite(val_data, store.characters, REFSWAP_VAL_WRITERS, n_refs=8, seed=config.seed)
    train_writers = pick_diverse_train_writers(train_data, store.characters, count=5)
    train_suite = prepare_refswap_suite(train_data, store.characters, train_writers, n_refs=8, seed=config.seed)
    if latent_only:
        train_data.images = train_data.images_np = None

    optimizer = make_optimizer(model, config, device)
    ema = FastEMA(model, config.ema_decay)
    start_step, best = 0, math.inf
    if warm is not None:
        model.load_state_dict(warm["model"])
        ema = FastEMA(model, config.ema_decay)
        start_step = int(warm.get("step", 0))
        best = float(warm.get("score", math.inf))
        if "optimizer" in warm:
            optimizer.load_state_dict(warm["optimizer"])
        if "ema" in warm:
            for k, v in warm["ema"].items():
                ema.shadow[k].copy_(v.to(device))
        print(f"resumed from {args.resume} at step {start_step}", flush=True)

    out.mkdir(parents=True, exist_ok=True)
    (out / "previews").mkdir(exist_ok=True)
    (out / "run.json").write_text(json.dumps({
        "flow_config": asdict(flow_config),
        "train_config": asdict(config),
        "aug_config": asdict(PseudoWriterAugConfig(p_aug=config.p_aug)),
        "vae": str(Path(args.vae).resolve()),
        "latent_stats": stats.to_dict(),
        "params": param_count,
    }, indent=2), encoding="utf-8")

    aug_config = PseudoWriterAugConfig(p_aug=config.p_aug)
    mean_b = stats.mean.to(device).view(1, 4, 1, 1)
    std_b = stats.std.to(device).view(1, 4, 1, 1)
    diag_eye = torch.eye(config.chars_per_writer, device=device, dtype=torch.bool)[None, :, :]
    started = time.monotonic()
    last_log_t = started
    last_log_step = start_step
    step = start_step
    previous = {}

    def stop(signum, _frame):
        raise KeyboardInterrupt

    for signum in (signal.SIGINT, signal.SIGTERM):
        previous[signum] = signal.signal(signum, stop)

    try:
        while step < config.steps:
            step += 1
            lr = learning_rate(step - 1, config)
            for group in optimizer.param_groups:
                group["lr"] = lr * group.get("lr_scale", 1.0)
            loss, grad = _train_step(
                model, vae, train_data, standards_norm, mean_b, std_b, aug_config, config,
                optimizer, ema, diag_eye, device, use_amp, cached_latents=cached_latents, step_index=step-1,
            )
            is_log = step % config.log_every == 0 or step == config.steps
            is_val = step % config.validate_every == 0 or step == config.steps
            is_save = step % config.save_every == 0 or step == config.steps
            if is_log or is_val or is_save:
                loss_val = float(loss.item())
                grad_val = float(grad)
                if not (math.isfinite(loss_val) and math.isfinite(grad_val)):
                    raise FloatingPointError(f"non-finite loss={loss_val} grad={grad_val} at step {step}")
                now = time.monotonic()
                dt = max(now - last_log_t, 1e-6)
                record = {
                    "step": step,
                    "loss": loss_val,
                    "lr": lr,
                    "grad_norm": grad_val,
                    "steps_per_sec": (step - last_log_step) / dt,
                    "elapsed_seconds": now - started,
                }
                if config.is_f9:
                    record.update(n_refs=f9_count(step-1, config.seed), backbone_lr=optimizer.param_groups[0]["lr"])
                if is_log:
                    last_log_t, last_log_step = now, step
                if is_val:
                    record.update(validate(
                        model, ema, vae, standards_norm, stats, val_items, val_suite, train_suite,
                        device, config, use_amp, out / "previews", step,
                    ))
                    if record["val_mae_w1"] < best:
                        best = record["val_mae_w1"]
                        save(out / "best.pt", model, config, flow_config, stats, step, best, optimizer, ema)
                if is_save:
                    save(out / "last.pt", model, config, flow_config, stats, step, best, optimizer, ema)
                if is_log or is_val:
                    with (out / "metrics.jsonl").open("a", encoding="utf-8") as handle:
                        handle.write(json.dumps(record) + "\n")
                    print(json.dumps({k: (round(v, 5) if isinstance(v, float) else v)
                                      for k, v in record.items()}), flush=True)
    except KeyboardInterrupt:
        save(out / "last.pt", model, config, flow_config, stats, step, best, optimizer, ema)
        print(f"interrupted at step {step}; saved {out / 'last.pt'}", flush=True)
    finally:
        for signum, handler in previous.items():
            signal.signal(signum, handler)
    store.close()
    print(f"finished: {out}")


def parse_args(f9=False, argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/prepared")
    parser.add_argument("--vae", default="runs/VAE/p0-b1e3/last.pt")
    parser.add_argument("--output", default="")
    parser.add_argument("--latent-cache", default="auto", help="auto, off or a path for frozen train means (.npz)")
    for field in TrainE2EConfig.__dataclass_fields__.values():
        if field.name in ("gpu_cache", "f9_scratch", "no_local_null", "local_only"):
            continue
        parser.add_argument(f"--{field.name.replace('_', '-')}", type=type(field.default), default=field.default)
    parser.add_argument("--no-gpu-cache", dest="gpu_cache", action="store_false",
                        help="keep uint8 training images in pinned RAM instead of GPU VRAM")
    parser.add_argument("--resume", default="", help="checkpoint to resume model/optimizer/ema/step/stats from")
    parser.add_argument("--bench-steps", type=int, default=0, help="run timed benchmark and exit (no files written)")
    parser.add_argument("--overfit-steps", type=int, default=0, help="run small overfit check and exit (no files written)")
    parser.set_defaults(f9_scratch=False, no_local_null=False, local_only=False)
    if f9:
        parser.add_argument("--from-scratch", dest="f9_scratch", action="store_true",
                            help="randomly initialize all flow weights and train both groups at full lr")
        parser.set_defaults(data="data/prepared_hwdb1_all",
                            writers_per_batch=24, chars_per_writer=32, lr=3e-4,
                            depth=16, d_model=256, heads=8, ffn=1024, ref_hidden=256,
                            ref_min=8, ref_max=32, gpu_cache=False,
                            f9_init=None)
    args = parser.parse_args(argv)
    if f9:
        default_out = "runs/flow/f9/warm/train"
        if args.f9_scratch:
            if args.f9_init is not None or args.resume:
                parser.error("--from-scratch cannot be combined with --resume or --f9-init")
            args.f9_init = ""
            args.backbone_scale = 1.0
            default_out = "runs/flow/f9/large"
        else:
            args.f9_init = args.f9_init or "runs/flow/f8/last.pt"
        args.output = args.output or (str(Path(args.resume).parent) if args.resume else default_out)
    return args


def main(f9=False):
    run(parse_args(f9))


if __name__ == "__main__":
    main()
