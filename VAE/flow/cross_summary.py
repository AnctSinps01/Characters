"""Paired analysis for probe_cross. No model calls or writes."""
import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np

from VAE.flow.cfg_summary import distance, read_rows, retrieval
from VAE.flow.probe_cross import DEFAULT, SOURCE, result_path
from VAE.flow.probe_summary import interval

RUNS = tuple(product((4001,4002),(0,1)))
PAIRS = {"A":("A0","A1"), "B":("B",), "C":("C0","C1"), "D":("D0","D1"), "E":("E",)}
KEYS = ("blocked_all","blocked_eight","blocked_margin","ref_all","ocr",
        "within","between","noise","separation","ink_error")


def factorial(m):
    a,b,c,d = (m[k] for k in "ABCD")
    return {"attention": ((d-a)+(b-c))/2,
            "global": ((c-a)+(b-d))/2,
            "interaction": (b-c)-(d-a)}


def effects(rows):
    # All inputs contain per-writer means. Difference before bootstrapping.
    out = {}
    for key in KEYS:
        m = {k:v[key] for k,v in rows.items()}
        for a,b in (("B","A"),("C","A"),("D","A"),("B","C"),("B","D"),
                    ("E","A"),("E","B"),("E","C"),("E","D"),("C","D")):
            if a in m and b in m:
                out.setdefault(a+"-"+b,{})[key] = interval(m[a]-m[b])
        if set("ABCD") <= m.keys():
            for k,x in factorial(m).items():
                out.setdefault(k,{})[key] = interval(x)
    return out


def package(rows):
    result = {}
    for k,row in rows.items():
        result[k] = {n:float(v.mean()) for n,v in row.items()}
        result[k]["ratio"] = float(row["within"].mean()/row["between"].mean())
    return {"mean":result, "contrasts":effects(rows)}


def summarize(root=DEFAULT, primary_only=False):
    with np.load(SOURCE/"gallery.npz") as f:
        gallery = dict(f)
    with np.load(SOURCE/"real.npz") as f:
        truth = 1-f["images"].mean((2,3))/255
    fp = SOURCE/"gallery_fp32.npz"
    fp_gallery = np.load(fp)["blocked"] if fp.exists() else None
    rows, imgs, detail = {}, {}, {}
    for opts in PAIRS.values():
        for case in opts:
            if primary_only and case.endswith("1"):
                continue
            res = {}
            frames = {}
            for seed,group in RUNS:
                p = result_path(root,case,seed,group)
                if not p.exists() and primary_only:
                    break
                row, img = read_rows(p,gallery,truth)
                with np.load(p) as data:
                    assert img.shape==(24,24,64,64)
                    assert np.array_equal(data["weights"],np.full(16,2.0))
                    if fp_gallery is not None:
                        row["fp_all"] = retrieval(data["blocked"],fp_gallery,True)["all"]
                frames[seed,group] = img
                res[seed,group] = row
            if len(frames)!=4:
                continue
            detail[case] = {f"{s}/{g}":{k:float(v.mean()) for k,v in row.items()}
                            for (s,g),row in res.items()}
            summary = {k:np.mean([r[k] for r in res.values()],0) for k in row}
            summary["within"] = np.mean([distance(frames[s,0],frames[s,1]) for s in (4001,4002)],0)
            summary["between"] = summary["between"].astype(float)
            summary["noise"] = np.mean([distance(frames[4001,g],frames[4002,g]) for g in (0,1)],0)
            summary["separation"] = summary["between"]-summary["within"]
            rows[case],imgs[case] = summary,frames
    def dist(a,b):
        return np.mean([distance(imgs[a][i],imgs[b][i]) for i in RUNS],0)
    primary = {k:rows[opts[0]] for k,opts in PAIRS.items() if opts[0] in rows}
    result = {"primary":package(primary), "by_run":detail}
    if not primary_only:
        balanced = {k:{m:np.mean([rows[arm][m] for arm in opts],0)
                       for m in rows[opts[0]]} for k,opts in PAIRS.items()}
        back = {k:rows[opts[-1]] for k,opts in PAIRS.items()}
        result["balanced"] = package(balanced)
        result["back"] = package(back)
        result["switch_halves"] = {k:interval(dist(k+"0",k+"1")) for k in "ACD"}
        result["case_distance"] = {a+"-"+b:interval(dist(a,b)) for a,b in
             (("A0","C0"),("A0","D0"),("A0","B"),("B","C0"),("B","D0"),("B","E"),
              ("C0","E"),("D0","E"),("A0","E"))}
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out",type=Path,default=DEFAULT)
    parser.add_argument("--primary-only",action="store_true")
    args = parser.parse_args()
    print(json.dumps(summarize(args.out,args.primary_only),allow_nan=False))
