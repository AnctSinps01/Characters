"""Trace f8 Euler states, endpoint estimates and initial-noise sensitivity."""
from pathlib import Path
import argparse

import numpy as np
import torch

from VAE.flow.probe_paths import (OUT as PRIOR, SOURCE, generate, inputs,
                                  load_models, make_panels, route)

OUT = Path("runs/flow/evaluations/f8/trace-1217")
CASES = [(22,4001,5119), (1,4001,5117), (3,5107,5117), (22,5107,5119), (1,5107,5117)]
LEVELS = ("1", "unit", "0.875", "0.75", "0.5", "0.25", "0")


def scale_noise(x, key):
    if key == "unit":
        return x / x.square().mean((-1,-2,-3), keepdim=True).sqrt().clamp_min(1e-8)
    return x * float(key)


def trajectory(net, x, s, r, steps):
    """At k=0..steps-1 log the forecast before the update and state after it."""
    null = net.null_style.expand(len(x), 1, -1)
    states, endpoints, cond, uncond = [], [], [], []
    for k in range(steps):
        t = x.new_full((len(x),), k/steps)
        c = net.forward_from_ref_tokens(r, s, x, t)
        u = net.forward_from_ref_tokens(null, s, x, t)
        v = u+2*(c-u)
        endpoints.append(x+(1-k/steps)*v)
        cond.append(x+(1-k/steps)*c)
        uncond.append(x+(1-k/steps)*u)
        x = x+v/steps
        states.append(x)
    return {k:torch.stack(z, 1) for k,z in zip(("state","forecast","cond","null"),
                                            (states,endpoints,cond,uncond))}


def u8(imgs):
    return ((imgs.clamp(-1, 1)+1)*127.5).round().byte().cpu().numpy()


def decode(models, z):
    _, vae, mu, sd = models
    imgs = torch.cat([vae.decode(y*sd+mu) for y in z.flatten(0,1).split(144)])
    return u8(imgs).reshape(*z.shape[:2],64,64)


def shared(seed):
    return torch.randn(4,8,8,generator=torch.Generator().manual_seed(seed))


def batch_outputs(models, s, r, x, levels):
    data = []
    for key in levels:
        imgs, _ = generate(models, scale_noise(x,key), s, r, "both")
        data.append(u8(imgs)[:,0])
    return np.stack(data)


@torch.inference_mode()
def run(root, device):
    if device == "cuda":
        torch.cuda.set_per_process_memory_fraction(.23)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    refs, meta = make_panels()
    names, std, _, original = inputs(SOURCE, None, "test", 4001, 0)
    j = names.index("\u60fa")
    assert meta["targets"] == names and j == 1
    writers = [i-1 for i,_,_ in CASES for _ in range(2)]
    seeds = [k for _, bad, good in CASES for k in (bad, good)]
    z = torch.stack([original[w,j] if k == 4001 else shared(k)
                     for w,k in zip(writers,seeds)]).to(device)
    s = std[writers,j].to(device)
    r = refs[writers,0].to(device)
    key = "n32_both_g2_p0"
    with np.load(PRIOR/"xing.npz") as old:
        old_shared = old[key]
        old_final = np.stack([old["32_both_4001"][w] if k == 4001 else old_shared[k-5101,w]
                              for w,k in zip(writers,seeds)])
        baseline = old["real"][writers]
    models = load_models(device)
    data = dict(writers=np.array(writers)+1, seeds=seeds, real=baseline,
                noise=z.cpu().numpy(), levels=LEVELS, original=old_final)
    for steps in (16,32,64):
        with route(32,"both"):
            traj = trajectory(models[0],z,s,r,steps)
        torch.testing.assert_close(traj["forecast"][:,-1],traj["state"][:,-1])
        for name, value in traj.items():
            if name in ("cond","null") and steps > 16:
                continue
            data[f"{name}{steps}"] = decode(models,value)
            if steps == 16:
                data["latent_"+name] = value.cpu().numpy()
        if steps == 16:
            diff = np.abs(data["forecast16"][:,-1].astype(float)-old_final)
            print("replay MAE and max",diff.mean(),diff.max())
            assert diff.mean() < .02
    data["scales"] = batch_outputs(models, s, r, z, LEVELS)
    # Give each direction the other seed's radius, preserving the direction.
    radius = z.square().mean((1,2,3),keepdim=True).sqrt()
    swapped = scale_noise(z, "unit")*radius[torch.arange(len(z),device=device)^1]
    data["swap_radius"] = batch_outputs(models,s,r,swapped,["1"])[0]
    root.mkdir(parents=True)
    with (root/"trace.npz").open("xb") as f:
        np.savez_compressed(f, **data)
    print("trace saved")
    # Cross the same 32 directions with all writers. No new noise during Euler updates.
    shared_z = torch.stack([shared(k) for k in range(5101,5133)]).to(device)
    x = shared_z.repeat_interleave(24,0)
    s = std[:,j].to(device).repeat(32,1,1,1)
    r = refs[:,0].to(device).repeat(32,1,1)
    all_imgs = batch_outputs(models,s,r,x,LEVELS).reshape(len(LEVELS),32,24,64,64)
    difference = np.abs(all_imgs[0].astype(float)-old_shared)
    print("cross replay", difference.mean(), difference.max())
    assert difference.mean() < .02
    with (root/"directions.npz").open("xb") as f:
        np.savez_compressed(f, levels=LEVELS, images=all_imgs, z=shared_z.cpu().numpy())
    print("done",torch.cuda.max_memory_reserved()/1e9 if device=="cuda" else "cpu")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    run(args.out, args.device)
