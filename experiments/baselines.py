"""Baselines for the preliminary assessment: zero-shot CLIP, Tip-Adapter, GDA (both training-free) and CDPS, for one
backbone and one dataset, over shots and seeds. Test features are extracted once; each (shot, seed)
extracts its few-shot features and runs all three methods. Results are saved after every (shot, seed),
so a rerun resumes. Run from the CDPS repo dir:
  python ../experiments/baselines.py --model_cfg vitb16_openclip_laion2b --dataset eurosat --out results/x.json
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))  # src/: occlusion.py, cdps_inproc.py
import cdps_inproc as ci  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model_cfg", required=True)
ap.add_argument("--dataset", required=True)
ap.add_argument("--shots", default="1,2,4,8,16")
ap.add_argument("--seeds", default="1,2,3")
ap.add_argument("--out", required=True)
args = ap.parse_args()

res = json.load(open(args.out)) if os.path.exists(args.out) else {}
res.update({"model_cfg": args.model_cfg, "dataset": args.dataset, "topk": ci.TOPK})
res.setdefault("runs", {})
todo = [(int(k), int(s)) for k in args.shots.split(",") for s in args.seeds.split(",")
        if f"{k}_{s}" not in res["runs"]]
if not todo and "zero_shot" in res:
    print("all done", flush=True)
    sys.exit(0)

t0 = time.time()
p = ci.Pipeline(args.model_cfg, args.dataset)
test = p.extract(p.dataset_split("test"), "test")
res["zero_shot"] = round(float((test["text_logits"].argmax(-1) == test["labels"]).float().mean()) * 100, 2)
res["n_test"] = len(test["labels"])
test_masked = ci.masked(test)
print("test features", round(time.time() - t0, 1), "s; zero-shot", res["zero_shot"], flush=True)
for shot, seed in todo:
    t1 = time.time()
    shots = p.extract(p.dataset_split("train", shot, seed), f"train_{shot}_{seed}")
    r = ci.cdps(shots, test, test_masked=test_masked)
    r["tip_adapter"] = ci.tip_adapter(p.text, shots, test)
    r["gda"] = ci.gda(p.text, shots, test)
    r["seconds"] = round(time.time() - t1, 1)
    res["runs"][f"{shot}_{seed}"] = r
    with open(args.out, "w") as f:
        json.dump(res, f, indent=1)
    print(f"{shot}-shot seed {seed}:", json.dumps(r), flush=True)
print("done", round(time.time() - t0, 1), "s", flush=True)
