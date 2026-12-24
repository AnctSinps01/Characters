"""Summarize paired f8 probes. Pair bootstrap conditions on the sampled characters."""
import argparse
import json
from pathlib import Path

import numpy as np


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def interval(x):
    # Writers are dependent within each swap pair. Preserve pairs and all t/characters.
    pair_means = x.reshape(len(x)//2, -1).mean(1)
    draw = np.random.default_rng(2026).choice(pair_means, (10000, len(pair_means)))
    return [float(x.mean()), *np.quantile(draw.mean(1), [.025, .975]).tolist()]


def ref_summary(panel):
    with np.load(panel/"inputs.npz") as arrays:
        a, b, m = (arrays[k] for k in ["correct", "alternate", "mismatch"])
    result = {}
    for split, x, y, z in zip(("train", "val"), np.split(a, 2), np.split(b, 2), np.split(m, 2)):
        result[split] = {}
        for name, tok in [("matched", x), ("mismatch", z)]:
            for k in [1, 4, 8]:
                u, v = unit(tok[:,:,:k].mean(2)), unit(y[:,:,:k].mean(2))
                sim = np.einsum("wtd,vtd->twv", u, v)
                hit = (sim.argmax(2) == np.arange(len(x))[None,:])
                result[split][f"{name}_{k}"] = float(hit.mean())
    return result


def vel_summary(panel):
    with np.load(panel/"velocity.npz") as v:
        loss, diff, cases, times = v["losses"], v["changes"], list(v["cases"]), v["times"]
    out = dict(times=times.tolist())
    for split, s, d in zip(("train","val"), np.split(loss, 2, axis=2), np.split(diff, 2, axis=2)):
        delta = s - s[:, :1]
        out[split] = dict(base=s[:,0].mean((1,2)).tolist(), cases={})
        for i, case in enumerate(cases):
            values = delta[:,i].mean(0)
            out[split]["cases"][case] = dict(delta=interval(values),
                by_t=delta[:,i].mean((1,2)).tolist(), prediction_mse=float(d[:,i].mean()))
        for a,b in (("other","null"), ("other","alternate"), ("near","far"), ("attn_B","adaln_B")):
            out[split][a+"-"+b] = interval((s[:,cases.index(a)]-s[:,cases.index(b)]).mean(0))
    return out


def writer_scores(query, gallery):
    # Alternate odd/even target characters. The real gallery uses disjoint characters.
    stats = []
    for i in (0, 1):
        def centroid(ids):
            return unit(unit(ids).mean(1))
        sim = centroid(query[:, i::2]) @ centroid(gallery[:, 1-i::2]).T
        idx = np.arange(len(query))
        stats.append([(sim.argmax(1) == idx).mean(), (sim.argmax(1) == (idx^1)).mean(),
                      (sim[idx,idx] - sim[idx,idx^1]).mean()])
    return np.mean(stats, 0).tolist()


def image_summary(folder):
    data = {}
    for f in sorted(folder.glob("*.npz")):
        with np.load(f) as a:
            data[f.stem] = {k:a[k] for k in a.files}
    out = {}
    for split, idx in [("train", 0), ("val", 1)]:
        part = lambda arr: np.split(arr, 2)[idx]
        ids = part(data["real"]["ids"])
        imgs = {k: part(a["images"]).astype(float)/255 for k, a in data.items()}
        pair = np.arange(len(ids)) ^ 1
        def mae(a, b):
            return np.abs(a-b).mean((1,2,3))
        ref = imgs["correct"]
        result = {}
        for k, a in data.items():
            img = imgs[k]
            valid = a["labels"] >= 0
            hit = part(a["pred"])[:,valid] == a["labels"][valid]
            writer = writer_scores(part(a["ids"]), ids)
            result[k] = dict(ocr=interval(hit) if valid.any() else None, retrieval=writer,
                             swap_mae=interval(mae(img,img[pair])),
                             vs_A=interval(mae(img,ref)), vs_B=interval(mae(img,ref[pair])))
        if "attn_B" in data:
            result["distance_to_A_minus_B"] = interval(mae(imgs["attn_B"],ref)-mae(imgs["attn_B"],ref[pair]))
        out[split] = result
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("panel", type=Path)
    args = parser.parse_args()
    result = {}
    if (args.panel/"inputs.npz").exists():
        result["refs"] = ref_summary(args.panel)
    if (args.panel/"velocity.npz").exists():
        result["velocity"] = vel_summary(args.panel)
    for path in sorted(args.panel.glob("gen-*")):
        result[path.name] = image_summary(path)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
