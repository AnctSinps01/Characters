"""Summarize an equal-coverage reference-count sweep. Run from the project root."""
import argparse
import json
from pathlib import Path

import numpy as np

from VAE.flow.cfg_summary import distance, read_rows, retrieval
from VAE.flow.probe_cross import DEFAULT as CROSS, SOURCE
from VAE.flow.probe_mass_grid import CASES, SEEDS, OUT, case_name, result_file
from VAE.flow.probe_summary import interval


def metrics(data, gallery, fp, real):
    row, img = read_rows(data, gallery, real)
    with np.load(data) as f:
        row["fp_all"] = retrieval(f["blocked"],fp,True)["all"]
    return row, img


def average(rows):
    return {k:np.mean([r[k] for r in rows],0) for k in rows[0]}


def per_panel(root,n,alpha,gallery,fp,real):
    # Match the same position within *disjoint* parent sets 0/1 and 2/3.
    # Evaluate 8-char subsets independently, then average their metrics.
    out = []
    previous = []
    by_part = []
    for part in range(32//n):
        rows, imgs = {},{}
        for panel in range(4):
            for seed in SEEDS:
                file = result_file(root,n,alpha,seed,panel,part)
                rows[panel,seed],imgs[panel,seed]=metrics(file,gallery,fp,real)
        group = []
        for panel in range(4):
            row = average([rows[panel,seed] for seed in SEEDS])
            row["within"] = np.mean([distance(imgs[panel,seed],imgs[panel^1,seed])
                                      for seed in SEEDS],0)
            row["noise"] = distance(imgs[panel,SEEDS[0]],imgs[panel,SEEDS[1]])
            row["separation"] = row["between"]-row["within"]
            group.append(row)
            if part==0 and panel<2:
                previous.append(row)
        out.append(group)
        by_part.append([float(r["blocked_all"].mean()) for r in group])
    return [average(list(v)) for v in zip(*out)], average(previous), by_part


def display(row):
    result = {k:float(v.mean()) for k,v in row.items()}
    result["ratio"] = result["within"]/result["between"]
    return result


def paired(a,b):
    keys=("ocr","blocked_all","blocked_eight","fp_all","ref_all","blocked_margin",
          "within","between","noise","separation","ink_error")
    return {k:interval(a[k]-b[k]) for k in keys}


def summarize(root,partial=False):
    with np.load(SOURCE/"gallery.npz") as f:
        gallery = dict(f)
    with np.load(SOURCE/"gallery_fp32.npz") as f:
        fp = f["blocked"]
    with np.load(SOURCE/"real.npz") as f:
        real = 1-f["images"].mean((2,3))/255
    report = dict(cases={},diff={},panel_contrasts={},four_panel_top1={},original_diff={})
    means,panels,original={},{},{}
    for n,alpha in CASES:
        if partial and not result_file(root,n,alpha,SEEDS[-1],3,32//n-1).exists():
            continue
        key=case_name(n,alpha)
        sets,old,by_part=per_panel(root,n,alpha,gallery,fp,real)
        panels[key]=sets
        means[key]=average(sets)
        original[key]=old
        report["four_panel_top1"][key]=by_part
        report["cases"][key]=dict(mean=display(means[key]),original=display(old),
                                  per_panel=[display(r) for r in sets],
                                  by_pair=[display(average(sets[:2])),display(average(sets[2:]))])
    # Re-score the previous two groups of eight as a costlier 16-reference control.
    ensemble = []
    for seed in SEEDS:
        r = [metrics(CROSS/f"E_{seed}_{g}.npz",gallery,fp,real) for g in (0,1)]
        a=average([v[0] for v in r])
        a["within"]=distance(r[0][1],r[1][1])
        a["separation"]=a["between"]-a["within"]
        ensemble.append(a)
    report["ensemble_original"]=display(average(ensemble))
    # Leave the 384-image pilot subset out of the 16-reference test on panel
    # 0/1 by isolating seed 4002, which was not used in the original pilot.
    for key in ("n16_a0","n16_a0.5","n16_a1"):
        if key in means:
            alpha=float(key.split("_a")[1])
            seed_rows = [metrics(result_file(root,16,alpha,4002,g,0),gallery,fp,real) for g in (0,1)]
            report["cases"][key]["original_second_seed"] = display(average([v[0] for v in seed_rows]) | {"within":distance(seed_rows[0][1], seed_rows[1][1])})
    for n in (16,32):
        for hi,lo in ((.5,0.),(1.,0.),(1.,.5)):
            first,second=case_name(n,hi),case_name(n,lo)
            if first not in means or second not in means:
                continue
            label=f"{first}-{second}"
            report["diff"][label]=paired(means[first],means[second])
            report["original_diff"][label]=paired(original[first],original[second])
            report["panel_contrasts"][label]=[float((a["blocked_all"]-b["blocked_all"]).mean())
                                               for a,b in zip(panels[first],panels[second])]
    if "n8_a0" in means:
        for key,value in means.items():
            if key!="n8_a0":
                report["diff"][key+"-n8_a0"]=paired(value,means["n8_a0"])
    for alpha in (0.,.5,1.):
        a,b=case_name(32,alpha),case_name(16,alpha)
        if a in means and b in means:
            report["diff"][a+"-"+b]=paired(means[a],means[b])
    return report


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--out",type=Path,default=OUT)
    p.add_argument("--partial",action="store_true")
    args=p.parse_args()
    print(json.dumps(summarize(args.out,args.partial),allow_nan=False))
