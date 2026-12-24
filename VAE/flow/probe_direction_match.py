"""Match unprotected perturbations to the realized changes in width and slant."""
import numpy as np
import torch

from VAE.flow.probe_sensitivity import OUT, features
from VAE.flow.probe_paths import generate, load_models
from VAE.flow.probe_trace import u8
from VAE.model import GlyphVAE, VAEConfig


def extract(imgs):
    f = features(imgs)
    idx = torch.arange(len(f))//2%2
    return f, f[torch.arange(len(f)),idx]


@torch.inference_mode()
def run():
    models = load_models("cpu")
    with np.load(OUT/"test_result.npz") as f:
        dirs = torch.from_numpy(f["dirs"][:,[0,2]])
        protected = torch.from_numpy(f["values"][:,:,[1,3]])
        angles = f["angles"]
        images = f["images"]
    with np.load(OUT/"test.npz") as f:
        z,s,r,base = [torch.from_numpy(f[k]) for k in ("z","std","r","f")]
        baseline = f["base"]
    steps = len(angles)
    # Flatten order is angle, sample, attribute, sign.
    dims = (steps,len(z),2,2)
    d = dirs[None,:,:,None].expand(*dims,256).reshape(-1,4,8,8)
    z,s,r = [v.repeat(steps,*([1]*(v.dim()-1))).repeat_interleave(4,0) for v in (z,s,r)]
    idx = torch.arange(len(z))//2%2
    target = protected.flatten(0,3)[torch.arange(len(z)),idx]
    baseline_f = base.repeat(steps,1).repeat_interleave(4,0)[torch.arange(len(z)),idx]
    signs = torch.tensor([-1.,1.]).repeat(len(z)//2)
    wanted = (target-baseline_f)*signs
    lo = torch.zeros_like(wanted)
    hi = torch.as_tensor(angles,dtype=torch.float32).repeat_interleave(len(z)//steps)
    y = z.flatten(1).norm(dim=1)[:,None,None,None]*d
    best_err = wanted.abs()
    best_img = torch.from_numpy(baseline).repeat(steps,1,1).repeat_interleave(4,0)
    best_f = base.repeat(steps,1).repeat_interleave(4,0)
    best_theta = lo.clone()
    for j in range(5):
        theta = hi.clone() if j==0 else (lo+hi)/2
        a = (theta*signs)[:,None,None,None]
        imgs,_ = generate(models,z*a.cos()+y*a.sin(),s,r,"both",batch=48)
        feats,got = extract(imgs)
        change = (got-baseline_f)*signs
        err = (change-wanted).abs()
        improve = err<best_err
        best_err[improve] = err[improve]
        best_img[improve] = torch.from_numpy(u8(imgs)[:,0])[improve]
        best_f[improve] = feats[improve]
        best_theta[improve] = theta[improve]
        if j:
            lo = torch.where(change<wanted,theta,lo)
            hi = torch.where(change>=wanted,theta,hi)
        print("matched",j, (best_err/(wanted.abs()+1e-6)).median().item())
    out = dict(images=best_img.numpy().reshape(*dims,64,64),
               values=best_f.numpy().reshape(*dims,-1),theta=best_theta.numpy().reshape(dims),
               wanted=wanted.numpy().reshape(dims),err=best_err.numpy().reshape(dims))
    ck = torch.load("runs/VAE/blocked/last.pt",map_location="cpu",weights_only=True)
    judge = GlyphVAE(VAEConfig(**ck["model_config"]))
    judge.load_state_dict(ck["model"])
    judge.eval()
    for name,arr in (("base",baseline),("all",images),("matched",out["images"])):
        v = torch.from_numpy(arr).reshape(-1,1,64,64).float()/127.5-1
        h = torch.cat([judge.encode(x)[0][:,2].flatten(1) for x in v.split(96)])
        out[name+"_writer"] = torch.nn.functional.normalize(h).numpy().reshape(*arr.shape[:-2],-1)
    with (OUT/"matched.npz").open("xb") as fd:
        np.savez_compressed(fd,**out)


if __name__=="__main__":
    run()
