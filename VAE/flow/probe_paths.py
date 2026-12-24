"""Frozen f8: isolate query rows in joint attention and log reference probability."""
import argparse
from contextlib import contextmanager
import json
import math
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F

from VAE.flow.probe_mass_grid import (OUT as GRID, SEEDS, SOURCE, inputs, judges,
                                     load_models, make_panels, result_file, sample, score)

OUT = Path("runs/flow/evaluations/f8/paths-1217")
MODES = ("raw", "image", "ref", "both")


@contextmanager
def route(n, mode, trace=None):
    """Rows are queries, columns are keys. The one-token null branch is untouched."""
    if mode not in MODES or n not in (8, 16, 32):
        raise ValueError((mode, n))
    native = F.scaled_dot_product_attention

    def adjusted(q, k, v, attn_mask=None, **kw):
        if k.size(-2) == 65:
            return native(q, k, v, attn_mask=attn_mask, **kw)
        if (q.size(-2) != n+64 or k.size(-2) != n+64 or
                attn_mask is None or attn_mask.dtype != torch.bool or kw):
            raise ValueError("expected frozen f8 joint attention")
        bias = q.new_zeros((1, 1, n+64, n+64))
        if mode in ("ref", "both"):
            bias[..., :n, :n] = -math.log(n/8)
        if mode in ("image", "both"):
            bias[..., n:, :n] = -math.log(n/8)
        bias = bias.masked_fill(~attn_mask, -torch.inf)
        if trace is not None:
            logits = q @ k.transpose(-2, -1) / math.sqrt(q.size(-1))
            mass = (logits+bias).softmax(-1)[..., :n].sum(-1)
            trace.append(torch.stack([mass[..., n:].mean((0, 2)), mass[..., :n].mean((0, 2))]))
        return native(q, k, v, attn_mask=bias if mode != "raw" else attn_mask)

    with patch.object(F, "scaled_dot_product_attention", adjusted):
        yield


def output_file(root, n, mode, seed, panel, part):
    if mode in ("raw", "both"):
        return result_file(GRID, n, int(mode == "both"), seed, panel, part)
    return root/f"n{n}_{mode}_{seed}_{panel}_{part}.npz"


def generate(models, x, s, refs, mode, collect=False, cfg=2., batch=144):
    net, vae, mu, sd = models
    trace = [] if collect else None
    imgs = []
    with route(refs.size(1), mode, trace):
        for b, t, r in zip(x.split(batch), s.split(batch), refs.split(batch)):
            z = sample(net, b, t, r, [cfg]*16)
            imgs.append(vae.decode(z*sd+mu).clamp(-1, 1))
    if collect:
        assert len(x) % batch == 0
        trace = torch.stack(trace).view(len(imgs), 16, len(net.blocks), 2, -1).mean(0)
        trace = trace.cpu().numpy()
    return torch.cat(imgs), trace


@torch.inference_mode()
def run(root, device):
    if device == "cuda":
        torch.cuda.set_per_process_memory_fraction(.23)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    refs, meta = make_panels()
    meta.update(device=device, torch=str(torch.__version__))
    assert json.loads(json.dumps(meta)) == json.loads((GRID/"panel.json").read_text())
    root.mkdir(parents=True)
    (root/"panel.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf8")
    models = load_models(device)
    judge = judges(device, meta["targets"])
    refs = refs.to(device)
    for n in (32, 16, 8):
        for seed in SEEDS:
            names, std, _, noise = inputs(SOURCE, None, "test", seed, 0)
            assert names == meta["targets"]
            s, x = (a.flatten(0, 1).to(device) for a in (std, noise))
            for panel in range(4):
                log = seed == SEEDS[0] and panel == 0
                modes = MODES if log else ("image", "ref")
                if n == 8:
                    modes = ("raw",) if log else ()
                for part in range(32//n):
                    r = refs[:, panel, part*n:(part+1)*n].repeat_interleave(24, 0)
                    for mode in modes:
                        file = output_file(root, n, mode, seed, panel, part)
                        imgs, trace = generate(models, x, s, r, mode, log)
                        if mode in ("raw", "both"):
                            with np.load(file) as saved:
                                old = saved["images"].astype(float)
                            err = np.abs(old-((imgs+1)*127.5).round().cpu().numpy().reshape(old.shape))
                            print("replay", file.name, err.mean(), err.max())
                            assert err.mean() < .01
                        else:
                            res = score(imgs, s, models, judge, 144)
                            with file.open("xb") as f:
                                np.savez_compressed(f, **res)
                            print("done", file.name, res["hit"].mean())
                        if log:
                            np.save(root/f"mass_{n}_{mode}_{part}.npy", trace)
        if device == "cuda":
            print("peak GB", torch.cuda.max_memory_reserved()/1e9)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=OUT)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    run(args.out, args.device)
