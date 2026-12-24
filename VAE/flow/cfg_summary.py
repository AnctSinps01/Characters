"""Aggregate paired CPU probes. Intervals resample writer pairs, not individual pixels."""
import argparse
import json
from pathlib import Path

import numpy as np

from VAE.flow.probe_summary import unit, interval


def retrieval(features, gallery, normalize_each):
    def embed(x):
        return unit((unit(x) if normalize_each else x).mean(axis=-2))
    g = embed(gallery)
    size = features.shape[1]
    assert size % 8 == 0 and len(g)==len(features)
    idx = np.arange(len(g))
    sim = embed(features) @ g.T
    self_score = sim[idx,idx]
    others = sim.copy()
    others[idx,idx] = -np.inf
    top8 = np.stack([(embed(chunk) @ g.T).argmax(1)==idx
                     for chunk in np.split(features, size//8, axis=1)]).mean(0)
    return {"all": (sim.argmax(1)==idx).astype(float), "eight":top8,
            "margin": self_score-others.max(1), "cos": self_score}


def read_rows(path, gallery, reality):
    with np.load(path) as dat:
        img = dat["images"].astype(np.float32)/255
        ink = 1-img.mean((2,3))
        rows = {"ocr":dat["hit"].mean(1), "ink":ink.mean(1),
                "between":distance(img,img[np.arange(len(img))^1])}
        if reality is not None and ink.shape==reality.shape:
            rows["ink_error"] = np.abs(ink.mean(1)-reality.mean(1))
        for key, g in gallery.items():
            for name, value in retrieval(dat[key],g,key=="blocked").items():
                rows[key+"_"+name] = value
    return rows, img


def distance(a,b):
    return np.abs(a-b).mean((1,2,3))


def collect(folder):
    with np.load(folder/"gallery.npz") as f:
        gallery=dict(f)
    with np.load(folder/"real.npz") as f:
        real = 1-f["images"].mean((2,3))/255
    with np.load(folder/"fresh.npz") as f:
        names=f["names"].tolist()[:real.shape[1]]
    output = {"targets":names, "control":{}, "grid":{}, "test":{}, "paired":{}}
    for name in ("real","recon"):
        row,_=read_rows(folder/(name+".npz"),gallery,real)
        output["control"][name]={k:float(v.mean()) for k,v in row.items()}
    for p in sorted(folder.glob("grid_*.npz")):
        row,_=read_rows(p,gallery,None)
        output["grid"]["/".join(p.stem.split("_")[-2:])]={k:float(v.mean()) for k,v in row.items()}
    groups={}
    for p in sorted(folder.glob("test_*.npz")):
        _,seed,group,k,cfg=p.stem.split("_")
        groups.setdefault(k+"/"+cfg,{})[int(seed),int(group)] = p
    cases={}
    for name, paths in groups.items():
        if len(paths)!=4 or len({s for s,g in paths})!=2 or len({g for s,g in paths})!=2:
            continue
        runs,images={},{}
        for key,path in paths.items():
            runs[key], images[key] = read_rows(path,gallery,real)
        means={k:np.mean([row[k] for row in runs.values()],0) for k in runs[min(runs)]}
        seeds=sorted({s for s,g in paths})
        means["within"]=np.mean([distance(images[s,0],images[s,1]) for s in seeds],0)
        means["noise"]=np.mean([distance(images[seeds[0],g],images[seeds[1],g]) for g in (0,1)],0)
        means["separation"]=means["between"]-means["within"]
        cases[name]=means
        output["test"][name]={"mean":{k:float(v.mean()) for k,v in means.items()},
            "by_run":{str(k):{m:float(v.mean()) for m,v in r.items()} for k,r in runs.items()},
            "ratio":float(means["within"].mean()/means["between"].mean())}
    for base in cases:
        for name in cases:
            if base>=name:
                continue
            output["paired"][name+" minus "+base]={k:interval(v-cases[base][k]) for k,v in cases[name].items()}
    return output


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("folder",type=Path)
    print(json.dumps(collect(p.parse_args().folder),allow_nan=False))
