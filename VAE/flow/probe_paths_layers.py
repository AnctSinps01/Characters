"""Explore the first two blocks against the remaining blocks, with paired f8 inputs."""
from contextlib import ExitStack, contextmanager
import json
from unittest.mock import patch

import numpy as np
import torch

from VAE.flow.cfg_summary import read_rows
from VAE.flow.probe_paths import (GRID, OUT, SOURCE, SEEDS, inputs, judges, load_models,
                                  make_panels, output_file, route, sample, score)
from VAE.flow.probe_summary import interval


@contextmanager
def layer_route(net, early, late):
    def wrapped(fn, mode):
        def run(*args, **kwargs):
            with route(32, mode):
                return fn(*args, **kwargs)
        return run
    with ExitStack() as stack:
        for j, block in enumerate(net.blocks):
            mode = early if j < 2 else late
            if mode != "raw":
                stack.enter_context(patch.object(block, "forward", wrapped(block.forward, mode)))
        yield


@torch.inference_mode()
def main():
    torch.cuda.set_per_process_memory_fraction(.23)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    refs, meta = make_panels()
    assert len(meta["targets"]) == 24
    refs = refs.cuda()
    models = load_models("cuda")
    net, vae, mu, sd = models
    assert len(net.blocks) == 16
    judge = judges("cuda", meta["targets"])
    with np.load(SOURCE/"gallery.npz") as f:
        gallery = dict(f)
    dest = OUT/"layers"
    dest.mkdir()
    groups = [("raw", "raw"), ("both", "both"), ("both", "raw"), ("raw", "both"),
              ("image", "raw"), ("ref", "raw")]
    keys = ("blocked_all", "ref_all", "ocr", "ink", "between", "blocked_margin")
    result = {}
    for early, late in groups:
        rows = []
        for seed in SEEDS:
            _, std, _, noise = inputs(SOURCE, None, "test", seed, 0)
            s, x = (a.flatten(0, 1).cuda() for a in (std, noise))
            for g in range(4):
                if early == late:
                    path = output_file(OUT, 32, early, seed, g, 0)
                else:
                    path = dest/f"{early}_{late}_{seed}_{g}.npz"
                    r = refs[:, g].repeat_interleave(24, 0)
                    imgs = []
                    with layer_route(net, early, late):
                        for b, t, h in zip(x.split(144), s.split(144), r.split(144)):
                            z = sample(net, b, t, h, [2.]*16)
                            imgs.append(vae.decode(z*sd+mu).clamp(-1, 1))
                    v = score(torch.cat(imgs), s, models, judge, 144)
                    with path.open("xb") as f:
                        np.savez_compressed(f, **v)
                rows.append(read_rows(path, gallery, None)[0])
        result[early+"_"+late] = {k:np.mean([row[k] for row in rows], 0) for k in keys}
        print(early, late, result[early+"_"+late]["blocked_all"].mean())
    out = {case: {k:float(v.mean()) for k, v in row.items()} for case, row in result.items()}
    out["diff"] = {case:{base:interval(row["blocked_all"]-result[base]["blocked_all"])
                         for base in ("raw_raw", "both_both")} for case, row in result.items()}
    with (dest/"summary.json").open("x") as f:
        json.dump(out, f)
    print(json.dumps(out))


if __name__ == "__main__":
    main()
