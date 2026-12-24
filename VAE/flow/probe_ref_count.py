"""Nested, disjoint reference panels at the peak time found by the velocity probe."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from VAE.flow.probe_e2e import load_models, predict
from VAE.flow.probe_summary import interval, unit


def expand_refs(panel, saved):
    # Tokens are encoded independently. Reuse exact 8-ref panels, then draw without
    # replacement from the other printed labels already encoded for these writers.
    sets = panel["sets"]
    pool = {}
    for name in ("correct", "alternate"):
        tok = saved[name]
        for i, group in enumerate(sets[name]):
            for j, idx in enumerate(group):
                pool[idx] = tok[:, i, j]
    rng = np.random.default_rng(panel["seed"]+17)
    groups = []
    for a, b in zip(sets["correct"], sets["alternate"]):
        others = sorted(set(pool).difference(a, b))
        tail = rng.choice(others, 48, replace=False).tolist()
        groups.append([a+tail[:24], b+tail[24:]])
    idx = np.array(groups)
    tokens = np.stack([np.stack([pool[k] for k in row], 1) for row in idx.reshape(-1,32)], 1)
    result = tokens.reshape(len(tokens), len(groups), 2, 32, -1)
    for i, name in enumerate(("correct", "alternate")):
        np.testing.assert_allclose(result[:,:,i,:8], saved[name], atol=1e-5)
    return torch.from_numpy(result)


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("panel", type=Path)
    args = p.parse_args()
    panel = json.loads((args.panel/"panel.json").read_text(encoding="utf-8"))
    net = load_models("cpu")[0]
    with np.load(args.panel/"inputs.npz") as s:
        tokens = expand_refs(panel, s)
        target, std, noise = (torch.from_numpy(s[k]) for k in ("target","std","noise"))
    w, n = target.shape[:2]
    t = .4
    x = (noise+t*(target-noise)).flatten(0,1)
    std = std.flatten(0,1)
    truth = target-noise

    def pred(tok, glob=None):
        outs = []
        for start in range(0, w*n, 64):
            sl = slice(start,start+64)
            outs.append(predict(net, x[sl], std[sl], x.new_full((len(x[sl]),),t),
                                tok.flatten(0,1)[sl], None if glob is None else glob.flatten(0,1)[sl]))
        return torch.cat(outs).reshape_as(truth)

    def mse(a,b):
        return (a-b).square().mean((-3,-2,-1)).numpy()

    def swap(a):
        return a[torch.arange(w)^1]

    baseline = (mse(pred(tokens[:,:,0,:8]), truth)+mse(pred(tokens[:,:,1,:8]), truth))/2
    result = {}
    for k in (1,4,8,16,32):
        a,b = tokens[:,:,0,:k],tokens[:,:,1,:k]
        pa,pb = pred(a),pred(b)
        loss = (mse(pa, truth)+mse(pb, truth))/2
        # The wrong writer must be evaluated at the original writer's x_t.
        other = mse(pred(swap(a)),truth)
        metrics = dict(loss_minus_8=loss-baseline, other_minus_A=other-mse(pa,truth),
                       same_writer=mse(pa,pb), other_writer=mse(pa,pred(swap(b))))
        if k==8:
            metrics.update(only_attn=mse(pa,pred(b,a)),only_global=mse(pa,pred(a,b)))
        result[k] = {}
        for split, sl in [("train",slice(0,w//2)),("val",slice(w//2,w))]:
            row = {key:interval(x[sl]) for key,x in metrics.items()}
            u,v = unit(a[sl].mean(2).numpy()),unit(b[sl].mean(2).numpy())
            row["cosine"] = float((u*v).sum(-1).mean())
            result[k][split] = row
            print(k,split,{name:round(val[0],5) for name,val in row.items() if isinstance(val,list)},flush=True)
    with (args.panel/"counts.json").open("x") as f:
        json.dump(result,f,indent=2)


if __name__ == "__main__":
    main()
