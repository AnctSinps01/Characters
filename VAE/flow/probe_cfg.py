"""Paired f8 guidance schedules. CPU only, frozen EMA, one new file per case."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from VAE.flow.probe_e2e import DATA, GlyphStore, load_models
from VAE.flow.probe_generate import judges
from VAE.flow.probe_ref_count import expand_refs

BASE = Path("runs/flow/evaluations/f8/probe-matched-1217")
GRID = ("1", "1.5", "2", "2.5", "3", "peak", "reverse")


def schedule(name, steps=16):
    if name in ("peak", "reverse"):
        t = np.arange(steps)/steps
        g = np.exp(-0.5*((t-.4)/.20)**2)
        weights = 1+g/g.mean()
        return (weights[::-1] if name == "reverse" else weights).tolist()
    return [float(name)]*steps


def sample(model, x, std, refs, weights):
    # Dropped references consist of just the learned null token. Removing the
    # masked slots is equivalent to forward_from_ref_tokens(..., drop_mask=True).
    null = model.null_style.expand(len(x), 1, -1)
    for j, scale in enumerate(weights):
        t = x.new_full((len(x),), j/len(weights))
        v = model.forward_from_ref_tokens(refs, std, x, t)
        if scale != 1.:
            u = model.forward_from_ref_tokens(null, std, x, t)
            v = u + scale*(v-u)
        x = x+v/len(weights)
    return x


def score(images, std, judges_, models, batch):
    net, vae, mu, sd = models
    ocr, blocked, labels = judges_
    writers, chars = images.shape[:2]
    hits, ids, internal = [], [], []
    for x, s in zip(images.flatten(0,1).split(batch), std.flatten(0,1).split(batch)):
        hits.append(ocr(x).argmax(1))
        y = (x.clamp(-1,1)*127.5+127.5).round()/127.5-1
        ids.append(blocked.encode(y)[0][:,2].flatten(1))
        internal.append(net.encode_refs((vae.encode(y)[0]-mu)/sd, s))
    return dict(hit=(torch.cat(hits).view(writers,chars)==labels).numpy(),
                blocked=torch.cat(ids).view(writers,chars,-1).numpy(),
                ref=torch.cat(internal).view(writers,chars,-1).numpy(),
                images=((images.squeeze(2).clamp(-1,1)+1)*127.5).round().byte().numpy())


def fresh_panel(folder, old, models, count, batch):
    # Keep the old writer order and the disjoint gallery. Neither the new
    # queries nor new references have been used during the screen.
    net, vae, mu, sd = models
    rng = np.random.default_rng(121701)
    store = GlyphStore(DATA)
    try:
        assert store.fingerprint == old["fingerprint"]
        by_id = {w["id"]: w for w in store.writers if w["split"]=="val"}
        writers = [by_id[k] for k in old["writers"][24:]]
        shared = set.intersection(*(set(w["labels"]) for w in writers))
        exclude = set(old["targets"]+old["pool"])
        choices = sorted(c for c in shared if store.characters[c] not in exclude)
        pick = rng.choice(choices, count+32, replace=False)
        names = [store.characters[c] for c in pick]
        prints = store.standards[pick].copy()
        pics = []
        for w in writers:
            pos = {c:i for i,c in enumerate(w["labels"])}
            pics.append(store.writer_images(w)[[pos[c] for c in pick]].copy())
    finally:
        store.close()
    def encode(arr):
        return torch.cat([(vae.encode(b.float()/127.5-1)[0]-mu)/sd for b in
                          torch.from_numpy(arr).reshape(-1,1,64,64).split(batch)])
    std = encode(prints)
    real = torch.from_numpy(np.stack(pics)[:,:count]).float().unsqueeze(2)/127.5-1
    hw = encode(np.stack(pics)).view(len(writers),len(names),4,8,8)
    refs = net.encode_refs(hw[:,count:], std[count:].expand_as(hw[:,count:]))
    with (folder/"fresh.npz").open("xb") as handle:
        np.savez(handle, std=std[:count].numpy(), target=hw[:,:count].numpy(),
                 real=real.numpy(), refs=refs.numpy(), names=names)
    print("fresh panel", "".join(names[:count]), flush=True)


def inputs(folder, panel, stage, seed, group):
    if stage == "grid":
        with np.load(BASE/"inputs.npz") as s:
            refs = expand_refs(panel,s)[24:,:8,group,:16]
            std = torch.from_numpy(s["std"][24:,:8])
            noise = torch.from_numpy(s["noise"][24:,:8])
        return panel["targets"][:8], std, refs, noise
    with np.load(folder/"fresh.npz") as s:
        std = torch.from_numpy(s["std"]).unsqueeze(0).expand(24,-1,-1,-1,-1)
        names = s["names"][:std.size(1)].tolist()
        refs = torch.from_numpy(s["refs"][:,16*group:16*(group+1)])
        refs = refs[:,None].expand(-1,len(names),-1,-1)
    noise = torch.randn(12,len(names),4,8,8,generator=torch.Generator().manual_seed(seed))
    return names, std, refs, noise.repeat_interleave(2,0)


def save_result(folder, name, scores, **extra):
    with (folder/(name+".npz")).open("xb") as handle:
        np.savez_compressed(handle, **scores, **extra)
    print(name, "ocr", scores["hit"].mean(), flush=True)


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--stage", choices=["prepare","grid","test"], required=True)
    p.add_argument("--cases", nargs="+", help="e.g. 8:2 16:peak")
    p.add_argument("--seeds", nargs="+", type=int, default=[4001,4002])
    p.add_argument("--groups", nargs="+", type=int, choices=[0,1], default=[0,1])
    p.add_argument("--batch", type=int, default=48)
    p.add_argument("--targets", type=int, default=24)
    args = p.parse_args()
    folder = args.out
    folder.mkdir(parents=True, exist_ok=True)
    old = json.loads((BASE/"panel.json").read_text(encoding="utf-8"))
    assert old["split"] == ["train"]*24+["val"]*24
    models = load_models("cpu")
    net, vae, mu, sd = models
    bs = args.batch
    if args.stage == "prepare":
        fresh_panel(folder, old, models, args.targets, bs)
        with np.load(BASE/"inputs.npz") as s:
            z = torch.from_numpy(s["target"][24:,8:])
            std = torch.from_numpy(s["std"][24:,8:])
            real = torch.from_numpy(s["real"][24:,8:]).float().unsqueeze(2)/127.5-1
        def decode(z):
            return torch.cat([vae.decode(x*sd+mu).clamp(-1,1) for x in
                              z.flatten(0,1).split(bs)]).reshape(*z.shape[:2],1,64,64)
        judge = judges("cpu",old["targets"][8:])
        rec = score(decode(z),std,judge,models,bs)
        gallery = score(real,std,judge,models,bs)
        with (folder/"gallery.npz").open("xb") as f:
            np.savez(f, blocked=rec["blocked"],ref=gallery["ref"])
        with np.load(folder/"fresh.npz") as s:
            z = torch.from_numpy(s["target"])
            std = torch.from_numpy(s["std"]).expand_as(z)
            real = torch.from_numpy(s["real"])
            judge = judges("cpu",s["names"][:z.size(1)].tolist())
            assert judge[2].min()>=0
        for name, imgs in [("real",real),("recon",decode(z))]:
            save_result(folder,name,score(imgs,std,judge,models,bs))
        return

    if args.stage=="grid":
        args.seeds, args.groups = [0], [0]
    judge = None
    for seed in args.seeds:
        for group in args.groups:
            names, std, refs, noise = inputs(folder,old,args.stage,seed,group)
            if judge is None:
                judge = judges("cpu",names)
                assert judge[2].min()>=0
            for case in args.cases:
                started = time.monotonic()
                k,name = case.split(":")
                assert int(k) in (8,16)
                key = f"{args.stage}_{seed}_{group}_{k}_{name}"
                if (folder/(key+".npz")).exists():
                    raise FileExistsError(key)
                weights = schedule(name)
                rows = []
                for x, s, r in zip(noise.flatten(0,1).split(bs),std.flatten(0,1).split(bs),
                                   refs[:,:,:int(k)].flatten(0,1).split(bs)):
                    z = sample(net,x,s,r,weights)
                    rows.append(vae.decode(z*sd+mu).clamp(-1,1))
                imgs = torch.cat(rows).reshape(*std.shape[:2],1,64,64)
                result = score(imgs,std,judge,models,bs)
                save_result(folder,key,result,weights=weights)
                print("seconds",round(time.monotonic()-started,1),flush=True)


if __name__ == "__main__":
    main()
