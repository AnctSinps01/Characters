"""Validate local and transferred noise directions using real Euler continuations."""
from pathlib import Path
import argparse
import time

import numpy as np
import torch

from VAE.flow.probe_paths import generate, load_models
from VAE.flow.probe_sensitivity import OUT, features
from VAE.flow.probe_trace import u8

ANGLES = np.array([.02,.1])
NAMES = ("width_raw","width","slant_raw","slant","shape","global_width","global_slant",
         "global_shape","random1","random2")


def norm(x):
    return np.linalg.norm(x,axis=-1,keepdims=True)


def unit(x):
    return x/np.maximum(norm(x),1e-12)


def strip(v, rows):
    # Orthogonal projection off the row span, including rank-deficient cases.
    _,s,b = np.linalg.svd(rows,full_matrices=False)
    b = b[s>s[0]*1e-7]
    return v-(v@b.T)@b


def tangent(g,z):
    a = unit(z.reshape(len(z),1,-1).astype(float))
    return g-(g*a).sum(-1,keepdims=True)*a


def principal(g):
    return np.linalg.svd(g,full_matrices=False)[2][0]


def fit_shared(fit):
    g = unit(tangent(fit["g"],fit["z"]))
    # Use only fit data. Shared coefficients are fixed before loading the test cases.
    width,slant = [unit(np.mean([unit(strip(a[j],a[3:11])) for a in g],0)) for j in (0,1)]
    shapes = np.concatenate([strip(a[3:11],a[:3]) for a in g])
    return np.stack([width,slant,principal(shapes)])


def directions(data,shared,xing=False):
    z = data["z"].reshape(len(data["z"]),-1).astype(float)
    g = unit(tangent(data["g"],z))
    fixed = np.concatenate([shared,np.random.default_rng(121707).standard_normal((2,256))])
    dirs = []
    for i,a in enumerate(g):
        protect = a[3:] if xing else a[3:11]
        controls = [a[0],strip(a[0],protect),a[1],strip(a[1],protect),
                    principal(strip(a[3:11],a[:3]))]
        controls.extend(strip(fixed,unit(z[i:i+1])))
        if xing:
            controls.extend([strip(a[11],a[:3]),strip(a[12],a[:3])])
        dirs.append(unit(np.stack(controls)))
    dirs = np.stack(dirs)
    assert np.abs((dirs*unit(z)[:,None]).sum(-1)).max()<1e-5
    return dirs


def rotate(z,dirs,angle):
    x = z.reshape(len(z),1,-1).astype(float)
    return (np.cos(angle)*x + np.sin(angle)*norm(x)*dirs).reshape(len(z),-1,4,8,8)


@torch.inference_mode()
def evaluate(models, data, shared, xing, dest):
    start = time.monotonic()
    dirs = directions(data,shared,xing)
    names = NAMES+(("bottom","frame") if xing else ())
    r,s = (torch.from_numpy(data[key]) for key in ("r","std"))
    arr,values = [],[]
    for theta in ANGLES:
        x = np.stack([rotate(data["z"],dirs,k*theta) for k in (-1,1)],2)
        assert np.allclose(norm(x.reshape(len(x),-1,256)),norm(data["z"].reshape(len(x),1,256)))
        z = torch.from_numpy(x.reshape(-1,4,8,8)).float()
        h = s.repeat_interleave(len(names)*2,0)
        ref = r.repeat_interleave(len(names)*2,0)
        imgs,_ = generate(models,z,h,ref,"both",batch=48)
        arr.append(u8(imgs).reshape(*x.shape[:3],64,64))
        values.append(features(imgs).numpy().reshape(*x.shape[:3],-1))
        print(dest.name,theta,round(time.monotonic()-start,1))
    with dest.open("xb") as f:
        np.savez_compressed(f,images=np.stack(arr),values=np.stack(values),names=names,
                            dirs=dirs.astype("f"),angles=ANGLES,shared=shared)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--root",type=Path,default=OUT)
    root=parser.parse_args().root
    with np.load(root/"fit.npz") as f:
        shared=fit_shared(f)
    models=load_models("cpu")
    for name in ("xing","test"):
        with np.load(root/(name+".npz")) as f:
            data=dict(f)
        evaluate(models,data,shared,name=="xing",root/(name+"_result.npz"))
