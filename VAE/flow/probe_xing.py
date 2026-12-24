"""Cross identical draws with all writers and two disjoint reference panels."""
from collections import Counter
import json

import numpy as np
import torch

from VAE.flow.probe_e2e import DATA, GlyphStore
from VAE.flow.probe_paths import (GRID, OUT, SOURCE, SEEDS, generate, inputs,
                                  judges, load_models, make_panels, output_file)


@torch.inference_mode()
def main():
    torch.cuda.set_per_process_memory_fraction(.23)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    refs, meta = make_panels()
    j = meta["targets"].index("\u60fa")
    assert j == 1
    store = GlyphStore(DATA)
    try:
        label = store.characters.index(meta["targets"][j])
        train = [w for w in store.writers if w["split"] == "train"]
        count = Counter(c for w in train for c in w["labels"])
        info = dict(counts={c:count[store.characters.index(c)] for c in meta["targets"]},
                    writers=sum(label in w["labels"] for w in train),
                    expected=1e6*48*16*sum(1/len(w["labels"]) for w in train
                                            if label in w["labels"])/len(train))
        print(info)
        data = dict(standard=store.standards[label].copy())
    finally:
        store.close()
    models = load_models("cuda")
    judge = judges("cuda", meta["targets"])
    for key in ("real", "recon"):
        with np.load(SOURCE/(key+".npz")) as old:
            data[key] = old["images"][:, j]
            data[key+"_hit"] = old["hit"][:, j]
    for seed in SEEDS:
        _, std, _, noise = inputs(SOURCE, None, "test", seed, 0)
        for n, mode in ((8, "raw"), (32, "raw"), (32, "both")):
            file = output_file(OUT, n, mode, seed, 0, 0)
            with np.load(file) as old:
                data[f"{n}_{mode}_{seed}"] = old["images"][:, j]
    s = std[:, j].cuda()
    seeds = list(range(5101, 5133))
    shared = torch.stack([torch.randn(4, 8, 8, generator=torch.Generator().manual_seed(k))
                          for k in seeds]).cuda()
    data["seeds"] = seeds
    # Exact noise for the first two writers in the old sample, crossed with everyone.
    _, _, _, original = inputs(SOURCE, None, "test", 4001, 0)
    x = torch.cat([original[:1, j].cuda(), shared])[:, None].expand(-1, 24, -1, -1, -1)
    for n, mode, cfg in ((32, "both", 2), (8, "raw", 2), (32, "raw", 2), (32, "both", 1)):
        for panel in range(2):
            key = f"n{n}_{mode}_g{cfg}_p{panel}"
            r = refs[:, panel, :n].cuda().repeat(len(x), 1, 1)
            imgs, _ = generate(models, x.flatten(0, 1), s.repeat(len(x), 1, 1, 1), r, mode, cfg=cfg)
            pred = torch.cat([judge[0](a).argmax(-1) for a in imgs.split(144)])
            arr = ((imgs+1)*127.5).round().byte().view(len(x), 24, 64, 64).cpu().numpy()
            if panel == 0 and cfg == 2:
                err = np.abs(data[f"{n}_{mode}_4001"][:2].astype(float)-arr[0, :2])
                print("replay", key, err.mean(), err.max())
                assert err.mean() < .01
            data[key] = arr[1:]
            data[key+"_hit"] = (pred.view(len(x), 24)[1:] == judge[2][j]).cpu().numpy()
            data[key+"_shared4001"] = arr[0]
            print(key, data[key+"_hit"].mean())
    with (OUT/"xing.npz").open("xb") as f:
        np.savez_compressed(f, **data)
    with (OUT/"training.json").open("x") as f:
        json.dump(info, f)
    print("complete", torch.cuda.max_memory_reserved()/1e9)


if __name__ == "__main__":
    main()
