"""Compare two writer readouts against a disjoint real gallery on matched target sets."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from VAE.flow.probe_e2e import load_models
from VAE.model import GlyphVAE, VAEConfig
from VAE.flow.probe_summary import interval, unit


def summarize(arrays):
    result = {}
    for split, group in [("train", 0), ("val", 1)]:
        result[split] = {}
        for model, feat in [("ref", slice(None, -64)), ("blocked", slice(-64, None))]:
            def mean_tokens(name):
                x = np.split(arrays[name], 2)[group][..., feat]
                return unit(x.mean(1) if model == "ref" else unit(x).mean(1))
            gallery = mean_tokens("gallery")
            ids = np.arange(len(gallery))
            report = {}
            for key in arrays:
                if key == "gallery":
                    continue
                sims = mean_tokens(key) @ gallery.T
                margin = sims[ids, ids] - sims[ids, ids ^ 1]
                report[key] = dict(top1=float((sims.argmax(1) == ids).mean()),
                                   partner_top1=float((sims.argmax(1) == (ids^1)).mean()),
                                   margin=interval(margin))
            result[split][model] = report
    return result


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path, help="gen-<steps>x<count> output folder")
    parser.add_argument("--reconstruct-gallery", action="store_true",
                        help="Re-score saved queries with a VAE-reconstructed gallery")
    args = parser.parse_args()
    folder = args.folder
    net, vae, mu, sd = load_models("cpu")
    ck = torch.load("runs/VAE/blocked/last.pt", map_location="cpu", weights_only=True)
    blocked = GlyphVAE(VAEConfig(**ck["model_config"])).eval()
    blocked.load_state_dict(ck["model"])
    del ck
    with np.load(folder.parent/"inputs.npz") as p:
        std = torch.from_numpy(p["std"])
        target = torch.from_numpy(p["target"])
        real = torch.from_numpy(p["real"]).float().unsqueeze(2)/127.5-1
    with np.load(folder/"real.npz") as f:
        count = f["images"].shape[1]
    if count >= std.size(1):
        raise ValueError("reserve at least one disjoint gallery character")
    def aligned(images, labels):
        chunks = []
        for x, s in zip(images.flatten(0,1).split(64), labels.flatten(0,1).split(64)):
            z = (vae.encode(x)[0]-mu)/sd
            tok = net.encode_refs(z, s)
            ids = blocked.encode(x)[0][:,2].flatten(1)
            chunks.append(torch.cat((tok,ids),1))
        return torch.cat(chunks).view(len(images), images.size(1), -1).numpy()
    def reconstruct(codes):
        decoded = [vae.decode(z*sd+mu).clamp(-1,1) for z in codes.flatten(0,1).split(64)]
        return torch.cat(decoded).reshape(*codes.shape[:2],1,64,64)

    if args.reconstruct_gallery:
        with np.load(folder.parent/(folder.name+"-retrieval.npz")) as saved:
            result = dict(saved)
        result["gallery"] = aligned(reconstruct(target[:,count:]), std[:,count:])
        with (folder.parent/(folder.name+"-calibrated.json")).open("x") as handle:
            json.dump(summarize(result), handle, indent=2)
        return
    result = {"gallery": aligned(real[:, count:], std[:, count:])}
    rec = reconstruct(target[:,:count])
    result["recon"] = aligned(rec, std[:,:count])
    for f in sorted(folder.glob("*.npz")):
        with np.load(f) as values:
            imgs = torch.from_numpy(values["images"]).float().unsqueeze(2)/127.5-1
        result[f.stem] = aligned(imgs, std[:,:count])
        print("encoded", f.stem, flush=True)
    with (folder.parent/(folder.name+"-retrieval.npz")).open("xb") as handle:
        np.savez(handle, **result)
    with (folder.parent/(folder.name+"-retrieval.json")).open("x") as handle:
        json.dump(summarize(result), handle, indent=2)


if __name__ == "__main__":
    main()
