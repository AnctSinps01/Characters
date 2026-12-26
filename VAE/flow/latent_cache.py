"""On-disk, unnormalized train posterior means for frozen-p0 runs."""

import hashlib
import json
import os
from pathlib import Path
import tempfile

import numpy as np
import torch


def cache_key(store, vae_path, use_amp):
    """Bind rows to manifest order, source file versions and the exact VAE."""
    files = hashlib.sha256()
    count = 0
    for w in store.writers:
        if w["split"] == "train":
            st = (store.root / w["file"]).stat()
            files.update(f"{st.st_size}:{st.st_mtime_ns}\n".encode())
            count += len(w["labels"])
    vae = hashlib.sha256()
    with open(vae_path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            vae.update(block)
    return dict(format="p0-raw-mu-v1", manifest=store.fingerprint, train_files=files.hexdigest(),
                vae=vae.hexdigest(), encoder="bf16" if use_amp else "fp32", count=count)


def _validate(array, key):
    if array.shape != (key["count"], 4, 8, 8) or array.dtype != np.float16:
        raise ValueError("Wrong latent cache shape or dtype")
    for i in range(0, len(array), 16384):
        if not np.isfinite(array[i:i+16384]).all():
            raise ValueError("Non-finite latent cache")


def save_cache(path, key, latents):
    """Publish only a complete archive. A concurrent writer cannot be overwritten."""
    path = Path(path)
    array = latents.detach().cpu().contiguous().numpy()
    _validate(array, key)
    path.parent.mkdir(parents=True, exist_ok=True)
    meta = dict(key=key, torch=str(torch.__version__), device=str(latents.device),
                sha256=hashlib.sha256(array).hexdigest())
    if latents.is_cuda:
        meta["gpu"] = torch.cuda.get_device_name(latents.device)
    with tempfile.TemporaryDirectory(dir=path.parent, prefix=".building-") as tmp:
        archive = Path(tmp) / "latents.npz"
        with archive.open("xb") as f:
            np.savez(f, metadata=json.dumps(meta), train=array)
            f.flush()
            os.fsync(f.fileno())
        if os.name == "nt":
            # Windows rename refuses to replace an existing destination.
            os.rename(archive, path)
        else:
            os.link(archive, path)
    print(f"Saved {path} {meta}", flush=True)


def load_cache(path, key, device):
    with np.load(path, allow_pickle=False) as data:
        meta = json.loads(data["metadata"].item())
        if meta["key"] != key:
            raise ValueError(f"Latent cache mismatch for {path}. Choose a new --latent-cache path.")
        array = data["train"]
    _validate(array, key)
    if hashlib.sha256(array).hexdigest() != meta["sha256"]:
        raise ValueError("Latent cache checksum mismatch")
    print(f"Loaded {path} {meta}", flush=True)
    return torch.from_numpy(array).to(device)
