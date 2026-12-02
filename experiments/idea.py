"""Mask-aware CDPS (the proposal's contribution 1) and the proposal's baselines on the assessment grid.

One backbone, one dataset, 4-shot, seeds 1-3, a square covering 20% of the 224x224 input (test positions
seed 0, labelled-photo positions seed 1, as in the pilot). For each way of handling the hidden region,
CDPS runs with clean labelled photos (a) and with labelled photos redacted the same way (b):
  gray      unmodified CDPS on gray-filled images (CLIP mean colour)
  black     unmodified CDPS on black-filled images
  ours      mask-aware CDPS: drop tokens > 50% covered before attention; hidden pixels of kept edge cells
            get the mean of the visible pixels (passes the swap test)
  drop0     strict any-overlap token dropping
  constok   constant-token replacement: same input as ours, but the > 50% covered tokens are replaced by
            zero tokens (keeping their positions) instead of deleted
  lama      LaMa inpainting followed by CDPS
  post      post-encoding patch removal: gray-filled images, covered patches removed from CDPS's patch set
            after encoding (computed from the gray features)
Also Tip-Adapter, GDA and zero-shot CLIP on the same features, and an exploratory RA-lambda for ours (a):
lambda chosen by leave-one-out on redacted copies of the labelled photos. Features are rounded to fp16 as
in the pilot. Results are saved per (method, seed), so a rerun resumes. Run from the CDPS repo dir.
"""
import argparse
import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))  # src/: occlusion.py, cdps_inproc.py
import cdps_inproc as ci  # noqa: E402
from occlusion import occ_box  # noqa: E402

METHODS = {
    "gray": {"fill": "gray"},
    "black": {"fill": "black"},
    "ours": {"fill": "meanv", "drop_thresh": 0.5},
    "drop0": {"drop_thresh": 0.0},
    "constok": {"fill": "constok"},
    "lama": {"fill": "lama"},
}

ap = argparse.ArgumentParser()
ap.add_argument("--model_cfg", required=True)
ap.add_argument("--dataset", required=True)
ap.add_argument("--methods", default="gray,black,ours,drop0,constok,lama")
ap.add_argument("--shot", type=int, default=4)
ap.add_argument("--seeds", default="1,2,3")
ap.add_argument("--area", type=float, default=0.20)
ap.add_argument("--out", required=True)
args = ap.parse_args()

res = json.load(open(args.out)) if os.path.exists(args.out) else {}
res.update({"model_cfg": args.model_cfg, "dataset": args.dataset, "shot": args.shot, "area": args.area})
res.setdefault("seeds", {})
res.setdefault("timing", {})
seeds = [int(s) for s in args.seeds.split(",")]
todo = [m for m in args.methods.split(",") if not all(f"{m}_a" in res["seeds"].get(str(s), {}) for s in seeds)]
if not todo:
    print("all done", flush=True)
    sys.exit(0)

t0 = time.time()
p = ci.Pipeline(args.model_cfg, args.dataset)
test_ds = p.dataset_split("test")
tb = torch.tensor([occ_box(i, 224, args.area, 0) for i in test_ds.indexes])
clean_shots = {}


def save():
    with open(args.out, "w") as f:
        json.dump(res, f, indent=1)


for m in todo:
    t1 = time.time()
    test = p.extract(test_ds, f"test_{m}", tb, half=True, **METHODS[m])
    t_test = time.time() - t1
    tm = ci.masked(test)
    post = ci.post_encoding_removal(test, tb, p.n_patch) if m == "gray" else None
    for seed in seeds:
        r = res["seeds"].setdefault(str(seed), {})
        if f"{m}_a" in r:
            continue
        sd = p.dataset_split("train", args.shot, seed)
        sb = torch.tensor([occ_box(i, 224, args.area, 1) for i in sd.indexes])
        if seed not in clean_shots:
            clean_shots[seed] = p.extract(sd, "shots_clean", half=True)
        cs = clean_shots[seed]
        rs = p.extract(sd, f"shots_{m}", sb, half=True, **METHODS[m])
        r[f"{m}_a"] = ci.cdps(cs, test, test_masked=tm)
        r[f"{m}_b"] = ci.cdps(rs, test, test_masked=tm)
        for name, sh in (("a", cs), ("b", rs)):
            r[f"tip_{m}_{name}"] = ci.tip_adapter(p.text, sh, test)
            r[f"gda_{m}_{name}"] = ci.gda(p.text, sh, test)
        if m == "ours":
            r["ours_a_ralam"] = ci.cdps(cs, test, lam_queries=rs, test_masked=tm)
        if m == "gray":
            pm = ci.masked(post)
            r["post_a"] = ci.cdps(cs, post, test_masked=pm)
            r["post_b"] = ci.cdps(ci.post_encoding_removal(rs, sb, p.n_patch, min_keep=ci.TOPK), post, test_masked=pm)
        save()
        print(f"{m} seed {seed}: a {r[f'{m}_a']['cdps']} b {r[f'{m}_b']['cdps']}", flush=True)
    res["timing"][m] = {"test_extract_s": round(t_test, 1), "n_test": len(test_ds),
                        "ms_per_test_image": round(t_test / len(test_ds) * 1000, 2)}
    save()
    del test, tm, post
print("done", round(time.time() - t0, 1), "s", flush=True)
