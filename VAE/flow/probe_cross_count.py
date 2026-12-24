"""Local velocity decomposition of B minus E with a duplicated-token control.

Follow the original B trajectory. At three fixed states evaluate the two
half-sets separately, sharing x, time and noise across all interventions.
"""
import json

import numpy as np
import torch

from VAE.flow.probe_cfg import inputs, load_models
from VAE.flow.probe_cross import DEFAULT, SOURCE, conditional
from VAE.flow.probe_e2e import predict


def decompose(net, x, s, t, r, full):
    halves = r.chunk(2,1)
    ensemble = conditional(net,x,s,t,r,"E")
    same_global = sum(predict(net,x,s,t,h,r) for h in halves)/2
    duplicate = sum(predict(net,x,s,t,torch.cat((h,h),1),r) for h in halves)/2
    # Exact telescoping identity. Compute products before any aggregation.
    delta = full-ensemble
    parts = [same_global-ensemble,duplicate-same_global,full-duplicate]
    return torch.stack([(v*v).flatten(1).mean(1) for v in [delta,*parts]]
                       +[(v*delta).flatten(1).mean(1) for v in parts],1)


@torch.inference_mode()
def main():
    net = load_models("cpu")[0]
    logs = {0:[],6:[],12:[]}
    for group in (0,1):
        _,std,refs,noise = inputs(SOURCE,None,"test",4001,group)
        for s,r,x in zip(*(v[:,:8].flatten(0,1).split(48) for v in (std,refs,noise))):
            for j in range(13):
                t = x.new_full((len(x),),j/16)
                full = conditional(net,x,s,t,r,"B")
                if j in logs:
                    logs[j].append(decompose(net,x,s,t,r,full).numpy())
                if j<12:
                    u = predict(net,x,s,t,net.null_style.expand(len(x),1,-1))
                    x = x+(u+2*(full-u))/16
        print("tested reference set",group,flush=True)
    result = {}
    for j,blocks in logs.items():
        stats = np.concatenate(blocks).astype(float).reshape(2,24,8,7)
        row = stats.mean((0,1,2))
        assert np.isclose(row[0],row[4:].sum(),rtol=1e-5,atol=1e-9)
        shares = row[4:]/row[0]
        by_pair = stats.reshape(2,12,2,8,7).mean((0,2,3))
        rng = np.random.default_rng(481)
        draws = by_pair[rng.integers(0,12,size=(10000,12))].mean(1)
        ci = np.quantile(draws[:,4:]/draws[:,:1],[.025,.975],axis=0)
        result[j] = dict(t=j/16,mse=row[0],terms={name:dict(projection=shares[i],
                        ci=ci[:,i].tolist(),mse=row[1+i])
                        for i,name in enumerate(("global","duplicate","mix"))})
    with (DEFAULT/"decomposition.json").open("x") as f:
        json.dump(result,f,indent=2)
    print(json.dumps(result))


if __name__=="__main__":
    main()
