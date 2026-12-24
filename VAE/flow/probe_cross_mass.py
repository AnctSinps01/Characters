"""Small mechanistic check on B. Inference-only, changes confined to this process."""
from contextlib import contextmanager
import json
import math
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F

from VAE.flow.cfg_summary import retrieval, distance
from VAE.flow.probe_cfg import inputs, load_models, judges, score
from VAE.flow.probe_cross import DEFAULT, SOURCE, result_path, solve, conditional
from VAE.flow.probe_summary import interval


@contextmanager
def adjust_reference_mass():
    native = F.scaled_dot_product_attention
    def adjusted(q,k,v,attn_mask=None,**kwargs):
        if k.shape[-2] == 80:
            if attn_mask is None or attn_mask.dtype != torch.bool:
                raise RuntimeError("Expected the f8 validity mask")
            bias = torch.zeros_like(attn_mask,dtype=q.dtype)
            bias[..., :16] = -math.log(2)
            attn_mask = bias.masked_fill(~attn_mask, -torch.inf)
        return native(q,k,v,attn_mask=attn_mask,**kwargs)
    with patch.object(F,"scaled_dot_product_attention",adjusted):
        yield


@torch.inference_mode()
def main():
    models = load_models("cpu")
    net, vae, mu, sd = models
    gallery = np.load(SOURCE/"gallery.npz")["blocked"]
    results = []
    for group in (0,1):
        names, std, refs, noise = inputs(SOURCE,None,"test",4001,group)
        if group==0:
            judge = judges("cpu",names[:8])
        rows=[]
        for s,r,x in zip(*(v[:,:8].flatten(0,1).split(48) for v in (std,refs,noise))):
            t = x.new_full((len(x),),.375)
            check = conditional(net,x,s,t,r,"A0")
            with adjust_reference_mass():
                dup = conditional(net,x,s,t,r[:,:8].repeat(1,2,1),"B")
                torch.testing.assert_close(check,dup,atol=2e-5,rtol=2e-5)
                code = solve(net,x,s,r,"B")
            rows.append(vae.decode(code*sd+mu).clamp(-1,1))
        imgs = torch.cat(rows).view(24,8,1,64,64)
        new = score(imgs,std[:,:8],judge,models,48)
        with (DEFAULT/f"mass_{group}.npz").open("xb") as f:
            np.savez_compressed(f,**new)
        run = {"adjusted":new}
        for key in ("A0","B","E"):
            with np.load(result_path(DEFAULT,key,4001,group)) as f:
                run[key] = {k:f[k][:,:8] for k in ("images","hit","blocked")}
        out = {}
        for key, data in run.items():
            im = data["images"].astype(float)/255
            e = run["E"]["images"].astype(float)/255
            out[key] = dict(ocr=data["hit"].mean(1),
                            top1=retrieval(data["blocked"],gallery,True)["all"],
                            to_E=distance(im,e),between=distance(im,im[np.arange(len(im))^1]))
        results.append(out)
        print("group",group,flush=True)
    metrics = {k:{m:np.mean([r[k][m] for r in results],0) for m in results[0][k]} for k in results[0]}
    summary = {k:{m:float(v.mean()) for m,v in row.items()} for k,row in metrics.items()}
    summary["adjusted_minus_B"] = {m:interval(metrics["adjusted"][m]-metrics["B"][m])
                                   for m in metrics["B"]}
    with (DEFAULT/"mass.json").open("x") as f:
        json.dump(summary,f,indent=2)
    print(json.dumps(summary))


if __name__=="__main__":
    main()
