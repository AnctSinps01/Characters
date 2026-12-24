"""Frozen f8 paired 8/16 reference ablation. See cross_summary.py for contrasts."""
import argparse
from pathlib import Path
import time

import numpy as np
import torch

from VAE.flow.probe_cfg import inputs, judges, load_models, save_result, score
from VAE.flow.probe_e2e import predict

SOURCE = Path("runs/flow/evaluations/f8/cfg-1217")
DEFAULT = Path("runs/flow/evaluations/f8/cross-1217")
NEW_CASES = ("C0", "D0", "E", "A1", "C1", "D1")
ALL_CASES = ("A0", "A1", "B", "C0", "C1", "D0", "D1", "E")


def result_path(root, case, seed, group):
    if case in ("A0", "B"):
        count = 8 if case == "A0" else 16
        return SOURCE/f"test_{seed}_{group}_{count}_2.npz"
    return root/f"{case}_{seed}_{group}.npz"


def conditional(net, x, std, t, refs, case):
    if refs.shape[1] != 16 or case not in ALL_CASES:
        raise ValueError("expected 16 reference tokens and a known case")
    left, right = refs.chunk(2, dim=1)
    half = right if case.endswith("1") else left
    if case == "E":
        # Both predictions are evaluated at exactly the same latent state.
        return (predict(net, x, std, t, left) + predict(net, x, std, t, right)) * .5
    if case.startswith("C"):
        return predict(net, x, std, t, half, refs)
    if case.startswith("D"):
        return predict(net, x, std, t, refs, half)
    return predict(net, x, std, t, refs if case == "B" else half)


def solve(net, x, std, refs, case, steps=16):
    null = net.null_style.expand(len(x), 1, -1)
    for j in range(steps):
        t = x.new_full((len(x),), j/steps)
        v = conditional(net, x, std, t, refs, case)
        u = net.forward_from_ref_tokens(null, std, x, t)
        x = x+(u+2*(v-u))/steps
    return x


@torch.inference_mode()
def run(args):
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    names, std, refs, noise = inputs(SOURCE, None, "test", args.seed, args.group)
    assert refs.shape[:3] == (24,24,16)
    assert torch.equal(noise[::2], noise[1::2])
    models = load_models("cpu")
    net, vae, mu, sd = models
    judge = judges("cpu", names)
    assert judge[2].min() >= 0
    xs, ss, rs = (a.flatten(0,1) for a in (noise,std,refs))
    for key in ("A0","B"):
        with np.load(result_path(out,key,args.seed,args.group)) as f:
            assert np.array_equal(f["weights"],np.full(16,2.0))
            code = solve(net,xs[:48],ss[:48],rs[:48],key)
            im = ((vae.decode(code*sd+mu).clamp(-1,1)+1)*127.5).round().byte()
            error = np.abs(im.numpy().reshape(48,64,64).astype(float)-f["images"][:2].reshape(48,64,64))
            assert error.max() <= 1 and error.mean() < .001
            print("replay",key,"max",error.max(),"MAE",error.mean(),flush=True)
    for key in args.cases:
        start = time.monotonic()
        path = result_path(out,key,args.seed,args.group)
        if path.exists():
            raise FileExistsError(path)
        rows = []
        for x,s,r in zip(xs.split(48),ss.split(48),rs.split(48)):
            z = solve(net,x,s,r,key)
            rows.append(vae.decode(z*sd+mu).clamp(-1,1))
        images = torch.cat(rows).reshape(24,24,1,64,64)
        result = score(images,std,judge,models,48)
        save_result(out,path.stem,result,weights=np.full(16,2.0),seconds=time.monotonic()-start)
        print(key, "seconds",round(time.monotonic()-start,1),flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seed",type=int,required=True,choices=(4001,4002))
    p.add_argument("--group",type=int,required=True,choices=(0,1))
    p.add_argument("--cases",nargs="+",choices=NEW_CASES,default=NEW_CASES)
    p.add_argument("--out",type=Path,default=DEFAULT)
    run(p.parse_args())
