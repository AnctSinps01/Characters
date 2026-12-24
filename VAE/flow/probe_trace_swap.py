"""Counterfactual continuation and a paired multi-character noise-scale sanity check."""
import json

import numpy as np
import torch

from VAE.flow.cfg_summary import retrieval
from VAE.flow.probe_cfg import sample
from VAE.flow.probe_mass_grid import result_file, OUT as GRID
from VAE.flow.probe_trace import OUT, LEVELS, SOURCE, generate, inputs, load_models, make_panels, route, scale_noise, u8
from VAE.model import GlyphVAE, VAEConfig


def mix(x, endpoint, t, donor):
    # z_hat = (x_t - t * endpoint)/(1-t). Only the weighted residual is needed.
    residual = x-t*endpoint
    return t*endpoint+residual[donor]


def continue_from(net, x, s, r, start, steps=16):
    null = net.null_style.expand(len(x), 1, -1)
    for k in range(start, steps):
        t = x.new_full((len(x),), k/steps)
        c = net.forward_from_ref_tokens(r, s, x, t)
        u = net.forward_from_ref_tokens(null, s, x, t)
        x = x+(u+2*(c-u))/steps
    return x


@torch.inference_mode()
def swap(models, refs):
    net, vae, mu, sd = models
    with np.load(OUT/"trace.npz") as f:
        w = f["writers"]-1
        assert np.array_equal(w[0::2],w[1::2])
        z, states, pred = [torch.from_numpy(f[k]).cuda() for k in ("noise","latent_state","latent_forecast")]
        orig = f["original"]
    names, std, _, _ = inputs(SOURCE,None,"test",4001,0)
    s = std[w,names.index("\u60fa")].cuda()
    r = refs[w,0]
    donor = torch.arange(len(w),device="cuda")^1
    res = []
    with route(32,"both"):
        for k in range(16):
            x = states[:,k-1] if k else z
            mixed = mix(x, pred[:,k], k/16, donor)
            res.append(continue_from(net,mixed,s,r,k))
    res.append(states[:,-1])
    final = torch.stack(res,1)
    imgs = u8(vae.decode(final.flatten(0,1)*sd+mu)).reshape(len(w),17,64,64)
    assert np.abs(imgs[:,0].astype(float)-orig[np.arange(len(w))^1]).mean()<.02
    assert np.abs(imgs[:,-1].astype(float)-orig).mean()<.02
    with (OUT/"swap.npz").open("xb") as f:
        np.savez_compressed(f, images=imgs, latent=final.cpu().numpy())
    print("swap complete")


@torch.inference_mode()
def panel(models, refs):
    # External writer features only. No character recognizer.
    ck = torch.load("runs/VAE/blocked/last.pt",map_location="cpu",weights_only=True)
    judge = GlyphVAE(VAEConfig(**ck["model_config"]))
    judge.load_state_dict(ck["model"])
    judge.eval().cuda()
    del ck
    with np.load(SOURCE/"gallery.npz") as f:
        gallery = f["blocked"]
    rows = {}
    examples = []
    for level in LEVELS:
        scores = []
        frames = []
        for seed in (4001,4002):
            names, std, _, noise = inputs(SOURCE,None,"test",seed,0)
            s = std.flatten(0,1).cuda()
            x = scale_noise(noise.flatten(0,1).cuda(), level)
            for p in (0,1):
                if level == "1":
                    with np.load(result_file(GRID,32,1,seed,p,0)) as previous:
                        arr = previous["images"]
                else:
                    imgs, _ = generate(models,x,s,refs[:,p].repeat_interleave(24,0),"both")
                    arr = u8(imgs).reshape(24,24,64,64)
                y = torch.from_numpy(arr).cuda().reshape(-1,1,64,64)/127.5-1
                features = torch.cat([judge.encode(t)[0][:,2].flatten(1) for t in y.split(144)])
                score = retrieval(features.cpu().numpy().reshape(24,24,-1),gallery,True)
                scores.append([score["all"].mean(), score["margin"].mean()])
                frames.append(arr)
        x = np.stack(frames).astype(np.float32)/255
        examples.append(frames[0][[21,0,2]][:,[1,3,5,9,10,17]])
        rows[level] = dict(top1=float(np.mean(scores,0)[0]), margin=float(np.mean(scores,0)[1]),
                           by_run=[float(u[0]) for u in scores], ink=float(1-x.mean()),
                           noise=float(np.abs(x[:2]-x[2:]).mean()),
                           between=float(np.abs(x-x[:,np.arange(24)^1]).mean()))
        print(level, rows[level])
    with (OUT/"panel.json").open("x") as f:
        json.dump(rows,f,indent=2)
    with (OUT/"examples.npz").open("xb") as f:
        np.savez_compressed(f,images=np.stack(examples), levels=LEVELS)


if __name__ == "__main__":
    torch.cuda.set_per_process_memory_fraction(.23)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    refs = make_panels()[0].cuda()
    models = load_models("cuda")
    swap(models,refs)
    panel(models,refs)
