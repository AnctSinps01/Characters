"""Matched-writer, frozen-checkpoint diagnostics. Run from the project root.

python -m VAE.flow.probe_e2e --out runs/flow/evaluations/f8/new-name
The output directory must be new. No training, downloads or checkpoint edits.
"""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from VAE.data import GlyphStore
from VAE.model import GlyphVAE, VAEConfig
from VAE.flow.e2e_dit import E2EDiTConfig, E2EDiTFlow

FLOW = Path("runs/flow/f8/last.pt")
VAE = Path("runs/VAE/p0-b1e3/last.pt")
DATA = Path("data/prepared_hwdb1_all")
TIMES = (0., .1, .25, .4, .55, .7, .85, .95)
CASES = ("correct", "other", "null", "mismatch", "alternate", "attn_B", "adaln_B", "near", "far")


def load_models(device, flow=FLOW):
    ck = torch.load(flow, map_location="cpu", weights_only=True)
    net = E2EDiTFlow(E2EDiTConfig(**ck["flow_config"]))
    net.load_state_dict(ck["ema"])
    mu, sd = (torch.tensor(ck["latent_stats"][k], device=device).view(1, 4, 1, 1)
              for k in ("mean", "std"))
    print("EMA", flow, ck["step"], flush=True)
    del ck
    ck = torch.load(VAE, map_location="cpu", weights_only=True)
    vae = GlyphVAE(VAEConfig(**ck["model_config"]))
    vae.load_state_dict(ck["model"])
    return net.eval().to(device), vae.eval().to(device), mu, sd


def select_panel(store, rng, count, targets, pool, source):
    def group(split):
        return [w for w in store.writers if w["split"] == split and
                (w["source"] == "gnt" if source == "gnt" else w["source"].startswith(source))]
    train, val = group("train"), group("val")
    if count % 2 or count < 2 or min(len(train), len(val)) < count:
        raise ValueError("Need an even number of available writers in each split")
    writers = [g[i] for g in (train, val) for i in rng.permutation(len(g))[:count]]
    shared = sorted(set.intersection(*(set(w["labels"]) for w in writers)))
    labels = rng.choice(shared, targets + pool, replace=False)
    prints = store.standards[labels].copy()
    # Select reference glyphs using printed shapes alone, never target handwriting.
    ink = 1 - torch.from_numpy(prints).float()[:, None] / 255
    vec = F.normalize(F.avg_pool2d(ink, 4).flatten(1))
    scores = (vec[:targets] @ vec[targets:].T).numpy()
    random_sets = np.stack([rng.choice(pool, 16, replace=False) for _ in range(targets)])
    nearest = scores.argsort(1)[:, -8:]
    farthest = scores.argsort(1)[:, :8]
    sets = dict(correct=random_sets[:, :8], alternate=random_sets[:, 8:], near=nearest, far=farthest)
    pics = []
    for w in writers:
        at = {c: i for i, c in enumerate(w["labels"])}
        pics.append(store.writer_images(w)[[at[c] for c in labels]].copy())
    meta = dict(writers=[w["id"] for w in writers], sources=[w["source"] for w in writers],
                split=[w["split"] for w in writers], shared=len(shared), fingerprint=store.fingerprint,
                targets=[store.characters[i] for i in labels[:targets]],
                pool=[store.characters[i] for i in labels[targets:]],
                sets={k: v.tolist() for k, v in sets.items()},
                similarity={k: float(np.take_along_axis(scores, v, 1).mean()) for k, v in sets.items()})
    return np.stack(pics), prints, sets, meta


def encode_panel(net, vae, mu, sd, pics, prints, sets, device, batch):
    w, c = pics.shape[:2]
    n = len(sets["correct"])
    def encode(x):
        blocks = torch.from_numpy(x.reshape(-1, 1, 64, 64)).split(batch)
        return torch.cat([(vae.encode(z.to(device).float()/127.5-1)[0]-mu)/sd for z in blocks])
    std = encode(prints)
    hw = encode(pics).reshape(w, c, 4, 8, 8)
    real = hw[:, :n].contiguous()
    standard = std[:n].expand(w, -1, -1, -1, -1).contiguous()
    hw_ref = hw[:, n:].contiguous()
    std_ref = std[n:].expand_as(hw_ref)
    def tokenize(s):
        h = hw_ref.flatten(0, 1)
        return torch.cat([net.encode_refs(x, y) for x, y in
                          zip(h.split(batch), s.flatten(0, 1).split(batch))]).reshape(w, c-n, -1)
    tok = tokenize(std_ref)
    result = {k: tok[:, torch.as_tensor(idx.copy(), device=device)] for k, idx in sets.items()}
    # Shuffle only the printed partners inside each set, preserving both marginal sets.
    idx = torch.as_tensor(sets["correct"], device=device)
    mismatch_h = hw_ref[:, idx].reshape(-1, 4, 8, 8)
    mismatch_s = std_ref[:, idx.roll(1, 1)].reshape_as(mismatch_h)
    result["mismatch"] = torch.cat([net.encode_refs(x, y) for x, y in
                                    zip(mismatch_h.split(batch), mismatch_s.split(batch))]).reshape_as(result["correct"])
    return real, standard, result


def predict(net, x, std, t, tokens, global_tokens=None, null=False):
    # Only change the source of the global style vector. Use the production forward.
    mask = torch.ones(len(x), dtype=torch.bool, device=x.device) if null else None
    hook = None
    if global_tokens is not None:
        hook = net.style_mlp.register_forward_pre_hook(lambda mod, args: (global_tokens.mean(1),))
    try:
        return net.forward_from_ref_tokens(tokens, std, x, t, drop_mask=mask)
    finally:
        if hook is not None:
            hook.remove()


def conditions(refs):
    a = refs["correct"]
    b = a[torch.arange(len(a), device=a.device) ^ 1]
    return {**{k: (v, None, False) for k, v in refs.items()},
            "other": (b, None, False), "null": (a, None, True),
            "attn_B": (b, a, False), "adaln_B": (a, b, False)}


def velocity_probe(net, target, std, refs, noise, out, batch, times=TIMES):
    w, n = target.shape[:2]
    conds = conditions(refs)
    truth = target - noise
    losses, changes = [], []
    for t in times:
        started = time.monotonic()
        x = noise + t*truth
        step = x.new_full((w*n,), t)
        preds = {}
        for name in CASES:
            tok, glob, null = conds[name]
            def flat(v, i):
                return v.flatten(0, 1)[i:i+batch]
            preds[name] = torch.cat([predict(net, flat(x, i), flat(std, i), step[i:i+batch], flat(tok, i),
                                             flat(glob, i) if glob is not None else None, null)
                                     for i in range(0, w*n, batch)]).reshape_as(target)
        def mse(a, b):
            return (a-b).square().mean((-3, -2, -1)).cpu().numpy()
        losses.append(np.stack([mse(preds[k], truth) for k in CASES]))
        changes.append(np.stack([mse(preds[k], preds["correct"]) for k in CASES]))
        print("t", t, "seconds", round(time.monotonic()-started, 2),
              "delta other", (losses[-1][1]-losses[-1][0]).reshape(2,-1).mean(1), flush=True)
        np.savez(out/"velocity.npz", losses=losses, changes=changes, cases=CASES, times=times[:len(losses)])


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, default=1701)
    p.add_argument("--writers", type=int, default=24)
    p.add_argument("--targets", type=int, default=24)
    p.add_argument("--pool", type=int, default=128)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--source", default="gnt")
    p.add_argument("--device", default="cpu")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)
    net, vae, mu, sd = load_models(args.device)
    store = GlyphStore(DATA)
    try:
        pics, prints, sets, meta = select_panel(store, rng, args.writers, args.targets, args.pool, args.source)
    finally:
        store.close()
    meta.update(seed=args.seed, flow=str(FLOW), vae=str(VAE), torch=str(torch.__version__),
                script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (args.out/"panel.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print("panel", pics.shape, meta["shared"], meta["similarity"], flush=True)
    target, std, refs = encode_panel(net, vae, mu, sd, pics, prints, sets, args.device, args.batch)
    # Same noise for both writers of a pair and corresponding train/val pairs.
    noise = torch.randn_like(target[:args.writers//2]).repeat_interleave(2, 0).repeat(2,1,1,1,1)
    np.savez(args.out/"inputs.npz", target=target.cpu().numpy(), std=std.cpu().numpy(),
             noise=noise.cpu().numpy(), real=pics[:, :args.targets],
             **{k: v.cpu().numpy() for k, v in refs.items()})
    print("encoded", flush=True)
    velocity_probe(net, target, std, refs, noise, args.out, args.batch)


if __name__ == "__main__":
    main()
