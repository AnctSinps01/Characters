"""Paired path effects, keeping the unit of replication at the writer-pair level."""
import json

import numpy as np

from VAE.flow.cfg_summary import distance
from VAE.flow.mass_grid_summary import average, display, metrics
from VAE.flow.probe_paths import MODES, OUT, SEEDS, SOURCE, output_file
from VAE.flow.probe_summary import interval


def effects(y):
    a, i, r, b = [y[m] for m in MODES]
    return {"image": ((i-a)+(b-r))/2, "ref": ((r-a)+(b-i))/2,
            "interaction": (b-r)-(i-a), "image_only": i-a, "ref_only": r-a,
            "both_minus_ref": b-r, "both_minus_image": b-i, "both": b-a}


def collect(n, mode, gallery, fp, real):
    summaries = []
    for part in range(32//n):
        rows, imgs = {}, {}
        for panel in range(4):
            for seed in SEEDS:
                file = output_file(OUT, n, mode, seed, panel, part)
                row, imgs[panel, seed] = metrics(file, gallery, fp, real)
                with np.load(file) as data:
                    row["xing"] = data["hit"][:, 1].astype(float)
                rows[panel, seed] = row
        parts = []
        for panel in range(4):
            a, b = SEEDS
            row = average([rows[panel, s] for s in SEEDS])
            row["within"] = np.mean([distance(imgs[panel, s], imgs[panel^1, s]) for s in SEEDS], 0)
            row["noise"] = distance(imgs[panel, a], imgs[panel, b])
            row["separation"] = row["between"]-row["within"]
            parts.append(row)
        summaries.append(parts)
    panels = [average(p) for p in zip(*summaries)]
    return average(panels), [float(p["blocked_all"].mean()) for p in panels]


def summarize():
    with np.load(SOURCE/"gallery.npz") as f:
        gallery = dict(f)
    with np.load(SOURCE/"gallery_fp32.npz") as f:
        fp = f["blocked"]
    with np.load(SOURCE/"real.npz") as f:
        real = 1-f["images"].mean((2, 3))/255
    result = {}
    for n in (32, 16, 8):
        cases = {}
        panels = {}
        mass = {}
        diff = {}
        for mode in MODES if n != 8 else ("raw",):
            cases[mode], panels[mode] = collect(n, mode, gallery, fp, real)
            p = np.mean([np.load(OUT/f"mass_{n}_{mode}_{j}.npy") for j in range(32//n)], 0)
            assert p.shape == (16, 16, 2, 8)
            mass[mode] = dict(mean=p.mean((0, 1, 3)).tolist(), layer=p.mean((0, 3)).tolist(),
                              step=p.mean((1, 3)).tolist())
        if n != 8:
            for metric in ("blocked_all", "blocked_eight", "ref_all", "blocked_margin",
                           "ocr", "between", "within", "noise", "fp_all"):
                d = effects({mode: row[metric] for mode, row in cases.items()})
                diff[metric] = {k:interval(v) for k, v in d.items()}
        result[n] = dict(cases={m:display(y) for m, y in cases.items()},
                         diff=diff, panels=panels, mass=mass)
    return result


if __name__ == "__main__":
    print(json.dumps(summarize(), allow_nan=False))
