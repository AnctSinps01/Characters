"""Frozen f8 reference-count sweep. Never changes the training model or its defaults."""
import argparse
from contextlib import contextmanager
import json
import math
from pathlib import Path
import time
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F

from VAE.flow.probe_cfg import BASE, inputs, judges, load_models, sample
from VAE.flow.probe_cross import DEFAULT as CROSS, SOURCE

OUT = Path("runs/flow/evaluations/f8/mass-grid-1217")
SEEDS = (4001, 4002)
CASES = ((16,0.), (16,1.), (16,.5), (32,0.), (32,1.), (32,.5), (8,0.))


def case_name(n, alpha):
    return f"n{n}_a{alpha:g}"


def result_file(root, n, alpha, seed, panel, part):
    return root/f"{case_name(n,alpha)}_{seed}_{panel}_{part}.npz"


@contextmanager
def reference_bias(n, alpha):
    """Only for fully valid f8 inputs. Null CFG and non-reference keys stay unchanged."""
    if n not in (8,16,32):
        raise ValueError("unsupported reference count")
    shift = -alpha*math.log(n/8)
    if shift == 0:
        yield
        return
    native = F.scaled_dot_product_attention

    def adjusted(q,k,v,attn_mask=None,**kwargs):
        if k.size(-2) == 64+n:
            if attn_mask is None or attn_mask.dtype != torch.bool:
                raise ValueError("expected the model's boolean validity mask")
            bias = torch.zeros_like(attn_mask,dtype=q.dtype)
            bias[..., :n] = shift
            attn_mask = bias.masked_fill(~attn_mask,-torch.inf)
        elif k.size(-2) != 65:
            raise ValueError("unexpected token length")
        return native(q,k,v,attn_mask=attn_mask,**kwargs)
    with patch.object(F,"scaled_dot_product_attention",adjusted):
        yield


def make_panels():
    old = json.loads((BASE/"panel.json").read_text(encoding="utf-8"))
    assert old["split"] == ["train"]*24+["val"]*24
    pool = {}
    with np.load(BASE/"inputs.npz") as saved:
        for key in ("correct","alternate"):
            tokens=saved[key][24:]
            for i,row in enumerate(old["sets"][key]):
                for j,label in enumerate(row):
                    pool[label]=tokens[:,i,j]
    extra = np.random.default_rng(172032).choice(sorted(pool),96,replace=False)
    tokens = np.stack([pool[k] for k in extra],axis=1)
    with np.load(SOURCE/"fresh.npz") as saved:
        original = saved["refs"]
        targets, base = saved["names"][:24].tolist(),saved["names"][24:].tolist()
    # Panels 0 and 1 begin with the original two sets of 16. Panels 2 and 3
    # use completely different reference sets. Every count uses every reference.
    order = [*range(16),*range(32,48),*range(16,32),*range(48,128)]
    labels = base + [old["pool"][k] for k in extra]
    labels = [labels[i] for i in order]
    assert len(set(labels)) == 128 and not set(labels).intersection(targets+old["targets"])
    all_refs = np.concatenate([original,tokens],1)[:,order].reshape(24,4,32,-1)
    np.testing.assert_array_equal(all_refs[:,:2,:16],original.reshape(24,2,16,-1))
    meta = dict(targets=targets, refs=[labels[i:i+32] for i in range(0,128,32)],
                writers=old["writers"][24:], seeds=SEEDS, cfg=2, steps=16)
    return torch.from_numpy(all_refs), meta


def score(imgs, std, models, judge, batch):
    net,vae,mu,sd=models
    ocr,blocked,labels=judge
    pred,ids,internal=[],[],[]
    u8=((imgs+1)*127.5).round().byte()
    for x,s,y in zip(imgs.split(batch),std.split(batch),u8.split(batch)):
        pred.append(ocr(x).argmax(1))
        z=y.float()/127.5-1
        ids.append(blocked.encode(z)[0][:,2].flatten(1))
        internal.append(net.encode_refs((vae.encode(z)[0]-mu)/sd,s))
    return dict(hit=(torch.cat(pred).view(24,24)==labels).cpu().numpy(),
                images=u8.reshape(24,24,64,64).cpu().numpy(),
                blocked=torch.cat(ids).reshape(24,24,-1).cpu().numpy(),
                ref=torch.cat(internal).reshape(24,24,-1).cpu().numpy())


@torch.inference_mode()
def run(args):
    if args.device=="cuda":
        torch.cuda.set_per_process_memory_fraction(.23)
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=False
    torch.manual_seed(1217)
    refs,meta=make_panels()
    args.out.mkdir(parents=True, exist_ok=args.resume)
    cfg=args.out/"panel.json"
    meta["torch"]=str(torch.__version__)
    meta["device"]=args.device
    if cfg.exists():
        assert json.loads(cfg.read_text(encoding="utf-8"))==json.loads(json.dumps(meta))
    else:
        with cfg.open("x",encoding="utf-8") as f:
            json.dump(meta,f,ensure_ascii=False,indent=2)
    models=load_models(args.device)
    net,vae,mu,sd=models
    judge=judges(args.device,meta["targets"])
    assert judge[2].min().item()>=0
    cache={}
    for seed in SEEDS:
        names,std,_,noise=inputs(SOURCE,None,"test",seed,0)
        assert names==meta["targets"]
        cache[seed]=(std.flatten(0,1).to(args.device),noise.flatten(0,1).to(args.device))
    refs=refs.to(args.device)
    print("ready",refs.shape,flush=True)
    for n,alpha in CASES:
        start=time.monotonic()
        count=0
        for seed,(std,noise) in cache.items():
            for panel in range(4):
                for part in range(32//n):
                    path=result_file(args.out,n,alpha,seed,panel,part)
                    if args.resume and path.exists():
                        with np.load(path) as saved:
                            assert saved["images"].shape==(24,24,64,64)
                        continue
                    r=refs[:,panel,part*n:(part+1)*n].repeat_interleave(24,0)
                    rows=[]
                    with reference_bias(n,alpha):
                        for x,s,h in zip(noise.split(args.batch),std.split(args.batch),r.split(args.batch)):
                            z=sample(net,x,s,h,[2.]*16)
                            rows.append(vae.decode(z*sd+mu).clamp(-1,1))
                    result=score(torch.cat(rows),std,models,judge,args.batch)
                    if panel<2 and part==0 and n==16 and seed==4001 and alpha in (0.,1.):
                        path0=(SOURCE/f"test_4001_{panel}_16_2.npz" if alpha==0.
                               else CROSS/f"mass_{panel}.npz")
                        with np.load(path0) as old:
                            diff=np.abs(result["images"][:,:8].astype(float)-old["images"][:,:8])
                        print("replay",panel,alpha,"pixel MAE",diff.mean(),"max",diff.max(),flush=True)
                        assert diff.mean()<.01
                    with path.open("xb") as f:
                        np.savez_compressed(f,**result)
                    count+=1
                    if count==1:
                        print("first",path.name,round(time.monotonic()-start,2),flush=True)
        print("done",case_name(n,alpha),count,"batches",round(time.monotonic()-start,2),
              "peak GB",round(torch.cuda.max_memory_reserved()/1e9,2) if args.device=="cuda" else 0,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--device",choices=["cpu","cuda"],default="cpu")
    p.add_argument("--batch",type=int,default=144)
    p.add_argument("--out",type=Path,default=OUT)
    p.add_argument("--resume",action="store_true")
    run(p.parse_args())
