"""Per-sample noise Jacobians through frozen f8 + VAE. No OCR or parameter updates."""
import argparse
from pathlib import Path
import time

import numpy as np
import torch

from VAE.flow.probe_paths import SOURCE, inputs, load_models, make_panels, route
from VAE.flow.probe_trace import OUT as TRACE, u8

OUT = Path("runs/flow/evaluations/f8/sensitivity-1217")
FREQ = ((3,0),(0,3),(2,1),(1,2),(2,2),(3,1),(1,3),(3,3))
FEATURES = ["width","slant","ink"]+[f"shape_{i}{j}" for i,j in FREQ]+["bottom","frame"]


def coordinates(img):
    ink = (1-img[:,0])/2
    x = torch.arange(64,device=img.device,dtype=img.dtype)[None,None,:]
    y = x.transpose(-1,-2)
    p = ink/ink.sum((1,2),keepdim=True).clamp_min(1e-6)
    avg = lambda a:(p*a).sum((1,2),keepdim=True)
    dx, dy = x-avg(x), y-avg(y)
    shear = avg(dx*dy)/avg(dy.square()).clamp_min(1.)
    dx = dx-shear*dy
    nx = dx/avg(dx.square()).clamp_min(1.).sqrt()
    ny = dy/avg(dy.square()).clamp_min(1.).sqrt()
    return ink,p,nx,ny,shear.reshape(-1),x,y


def features(img):
    ink,p,nx,ny,shear,x,y = coordinates(img)
    area = ink.sum((1,2))
    # Mass divided by boundary variation approximates stroke thickness.
    tv = sum(ink.diff(dim=i).abs().sum((1,2)) for i in (1,2))
    values = [2*area/tv.clamp_min(1e-6), -shear, area/4096]
    for i,j in FREQ:
        basis = ((nx+2.5)*(i*torch.pi/5)).cos()*((ny+2.5)*(j*torch.pi/5)).cos()
        values.append((p*basis).sum((1,2)))
    # Soft windows selected on the old xing examples only.
    bottom = torch.sigmoid((y-49)/2)*torch.sigmoid((x-32)/3)
    frame = torch.exp(-.5*(((x-35)/5)**2+((y-12)/6)**2))
    values.extend([(p*m).sum((1,2)) for m in (bottom,frame)])
    return torch.stack(values,1)


def conditions():
    refs, meta = make_panels()
    names, std, _, _ = inputs(SOURCE,None,"test",4001,0)
    with np.load(TRACE/"trace.npz") as f:
        ix = [0,1,2,3,4,5,6,8]
        writers = (f["writers"][ix]-1).tolist()
        labels = [1]*len(ix)
        seeds = f["seeds"][ix].tolist()
        noise = list(torch.from_numpy(f["noise"][ix]))
        old = f["original"][ix]
    panels = [0]*8
    # Two edges per writer and per character, disjoint splits. Different noise per edge.
    for panel,ws,cs in [(0,[1,3,4,5,6,7,8,9],[0,2,4,6,8,10,12,14]),
                        (1,[10,11,12,13,14,15,16,17],[3,5,7,9,11,13,15,17])]:
        for i,w in enumerate(ws):
            for offset in (0,3):
                writers.append(w)
                labels.append(cs[(i+offset)%8])
                panels.append(panel)
                seeds.append(73100+len(noise))
                noise.append(torch.randn(4,8,8,generator=torch.Generator().manual_seed(seeds[-1])))
    assert names==meta["targets"]
    return dict(writers=np.array(writers)+1, chars=np.array(names)[labels], seeds=np.array(seeds),
                panels=np.array(panels), z=torch.stack(noise), r=refs[writers,panels],
                std=std[writers,labels], old=old)


def update(net,x,s,r,j):
    t = x.new_full((len(x),), j/16)
    c = net.forward_from_ref_tokens(r,s,x,t)
    u = net.forward_from_ref_tokens(net.null_style.expand(len(x),1,-1),s,x,t)
    return x+(u+2*(c-u))/16


def jacobian(models,z,s,r):
    net, vae, mu, sd = models
    xs = [z]
    with route(32,"both"):
        with torch.no_grad():
            for j in range(16):
                xs.append(update(net,xs[-1],s,r,j))
        end = xs[-1].detach().requires_grad_(True)
        img = vae.decode(end*sd+mu).clamp(-1,1)
        f = features(img)
        g = [torch.autograd.grad(v,end,retain_graph=True)[0] for v in f.sum(0).unbind()]
        # Reverse one Euler step at a time, so peak memory is independent of trajectory length.
        for j in reversed(range(16)):
            x = xs[j].detach().requires_grad_(True)
            y = update(net,x,s,r,j)
            g = [torch.autograd.grad(y,x,v,retain_graph=True)[0] for v in g]
    return u8(img.detach())[:,0], f.detach().numpy(), torch.stack(g,1).flatten(2).numpy()


def main(root):
    start = time.monotonic()
    data = conditions()
    models = load_models("cpu")
    for model in models[:2]:
        model.requires_grad_(False)
    root.mkdir(parents=True)
    for begin,end,name in [(0,8,"xing"),(8,24,"fit"),(24,40,"test")]:
        q = slice(begin,end)
        part = {k:v[q] for k,v in data.items() if k!="old"}
        img,f,g = jacobian(models,part["z"],part["std"],part["r"])
        if name=="xing":
            diff = np.abs(img.astype(float)-data["old"])
            print("replay",diff.mean(),diff.max())
            assert diff.mean()<.05
        assert np.isfinite(g).all()
        with (root/(name+".npz")).open("xb") as fd:
            np.savez_compressed(fd,**part,base=img,f=f,g=g,names=FEATURES)
        print(name,g.shape,round(time.monotonic()-start,1))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--out",type=Path,default=OUT)
    main(p.parse_args().out)
