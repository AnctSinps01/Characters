"""Generate paired samples and score content + writer retrieval using frozen external models."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from VAE.flow.probe_e2e import conditions, load_models, predict
from VAE.model import GlyphVAE, VAEConfig
from ocr.model import ViTConfig, VisionTransformerOCR


def generate(net, vae, mu, sd, std, noise, condition, steps, batch, cfg=1.0):
    toks, glob, null = condition
    rows = []
    for i in range(0, len(std), batch):
        sl = slice(i, i+batch)
        x = noise[sl]
        for j in range(steps):
            t = x.new_full((len(x),), j/steps)
            v = predict(net, x, std[sl], t, toks[sl], None if glob is None else glob[sl], null)
            if cfg != 1.0:
                u = predict(net, x, std[sl], t, toks[sl], null=True)
                v = u + cfg*(v-u)
            x = x + v/steps
        rows.append(vae.decode(x*sd+mu).clamp(-1, 1))
    return torch.cat(rows)


def judges(device, targets):
    ck = torch.load("runs/ocr/vit-s8-12x384/best.pt", map_location="cpu", weights_only=True)
    ocr = VisionTransformerOCR(ViTConfig(**ck["model_config"]))
    ocr.load_state_dict(ck["model"])
    vocab = {c: i for i, c in enumerate(ck["characters"])}
    labels = torch.tensor([vocab.get(c, -1) for c in targets], device=device)
    del ck
    ck = torch.load("runs/VAE/blocked/last.pt", map_location="cpu", weights_only=True)
    blocked = GlyphVAE(VAEConfig(**ck["model_config"]))
    blocked.load_state_dict(ck["model"])
    return ocr.eval().to(device), blocked.eval().to(device), labels


def evaluate(images, judges_, batch, dest):
    ocr, blocked, labels = judges_
    cols = len(labels)
    hits, ids = [], []
    for x in images.split(batch):
        hits.append(ocr(x).argmax(-1))
        ids.append(blocked.encode(x)[0][:, 2].flatten(1))
    preds = torch.cat(hits).view(-1, cols)
    acc = (preds[:, labels >= 0] == labels[labels >= 0]).float()
    out = dict(images=((images[:, 0]+1)*127.5).round().byte().cpu().numpy().reshape(-1,cols,64,64),
               ids=torch.cat(ids).cpu().numpy().reshape(-1,cols,64),
               pred=preds.cpu().numpy(), labels=labels.cpu().numpy())
    with dest.open("xb") as handle:
        np.savez_compressed(handle, **out)
    print(dest.stem, "OCR", acc.reshape(2, -1).mean(1).tolist(), flush=True)


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--panel", type=Path, required=True)
    p.add_argument("--steps", type=int, default=16)
    p.add_argument("--targets", type=int, default=8)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--device", default="cpu")
    p.add_argument("--cases", nargs="+", default=["correct","attn_B","alternate","cfg2","mismatch","near","far","noise2"])
    args = p.parse_args()
    meta = json.loads((args.panel/"panel.json").read_text(encoding="utf-8"))
    dest = args.panel/f"gen-{args.steps}x{args.targets}"
    dest.mkdir(exist_ok=True)
    torch.manual_seed(meta["seed"])
    n = args.targets
    if n > len(meta["targets"]) or n < 2:
        raise ValueError("target count outside panel")
    net, vae, mu, sd = load_models(args.device)
    judge = judges(args.device, meta["targets"][:n])
    with np.load(args.panel/"inputs.npz") as saved:
        def read(k):
            return torch.from_numpy(saved[k][:,:n].copy()).to(args.device)
        std, noise = read("std"), read("noise")
        refs = {k: read(k) for k in ["correct","alternate","near","far","mismatch"]}
        real = read("real").flatten(0, 1).unsqueeze(1).float()/127.5-1
    assert torch.equal(noise[::2], noise[1::2]) and torch.equal(std[::2], std[1::2])
    variants = conditions(refs)
    if not (dest/"real.npz").exists():
        evaluate(real, judge, args.batch, dest/"real.npz")
    for name in args.cases:
        if (dest/f"{name}.npz").exists():
            raise FileExistsError(name)
        start = time.monotonic()
        tok, glob, null = variants["correct" if name in ("cfg2", "noise2") else name]
        init = noise
        if name == "noise2":
            torch.manual_seed(meta["seed"]+1)
            init = torch.randn_like(noise[:len(noise)//4]).repeat_interleave(2, 0).repeat(2,1,1,1,1)
        condition = (tok.flatten(0,1), None if glob is None else glob.flatten(0,1), null)
        imgs = generate(net, vae, mu, sd, std.flatten(0,1), init.flatten(0,1), condition,
                        args.steps, args.batch, 2.0 if name == "cfg2" else 1.0)
        evaluate(imgs, judge, args.batch, dest/f"{name}.npz")
        print(name, "elapsed", round(time.monotonic()-start, 2), flush=True)
    # With pairwise shared noise, attn_B on each partner equals adaln_B on the original.


if __name__ == "__main__":
    main()
