"""Swap-test audit of hidden-content dependence, closing two gaps.

Part A (224x224 model input): post-encoding patch removal. All patch tokens go through CLIP's transformer
and the covered patches (> 50%) are removed from CDPS's patch set only afterwards:
  post_orig   the original image is encoded (hidden pixels enter the transformer)
  post_gray   the gray-filled image is encoded (hidden pixels replaced by a constant first)
  ours        mask-aware CDPS (tokens dropped before attention), as reference
Part B (original resolution): the hidden region is replaced in the original photo, before resize + centre
crop, as a real redaction would be. Resizing mixes neighbouring pixels, so hidden pixels can reach visible
224 pixels near the box.
  ours_box    mask-aware CDPS with the 224 box as the mask
  ours_grown  the mask grown by every 224 pixel the resize lets a hidden pixel reach (found per image by
              preprocessing the photo with black, white and 3 random fills of the hidden region), + 1 px margin
Both parts: test subset + all 4-shot seed-1 labelled photos, labelled photos redacted the same way (test
boxes seed 0, labelled-photo boxes seed 1), replacements noise / constant / another class's image, the full
CDPS pipeline (fp16 storage, batches of 32), deterministic algorithms. Pass = bit-identical model inputs
(kept-cell pixels + drop mask) and bit-identical final class scores for all replacements, and the original
run twice gives identical scores.
Run from the CDPS repo dir: python ../experiments/swap_audit.py --dataset D --out OUT.json
"""
import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import argparse  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

torch.use_deterministic_algorithms(True)
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))  # src/: occlusion.py, cdps_inproc.py
import cdps_inproc as ci  # noqa: E402
from occlusion import apply_fill, box_mask, cell_overlap, fill_meanv_mask, mask_cell_coverage, occ_box  # noqa: E402
from PIL import Image  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model_cfg", default="vitb16_openclip_laion2b")
ap.add_argument("--dataset", required=True)
ap.add_argument("--n_test", type=int, default=100)
ap.add_argument("--parts", default="A,B")
ap.add_argument("--area", type=float, default=0.20)
ap.add_argument("--out", required=True)
args = ap.parse_args()

p = ci.Pipeline(args.model_cfg, args.dataset)
P = p.n_patch
test_ds, shot_ds = p.dataset_split("test"), p.dataset_split("train", 4, 1)
T_IDX = torch.linspace(0, len(test_ds) - 1, args.n_test).long().tolist()
S_IDX = list(range(len(shot_ds)))
Y_T = torch.as_tensor(test_ds.labels)[T_IDX]
Y_S = torch.as_tensor(shot_ds.labels)
B_T = torch.tensor([occ_box(test_ds.indexes[i], 224, args.area, 0) for i in T_IDX])
B_S = torch.tensor([occ_box(shot_ds.indexes[i], 224, args.area, 1) for i in S_IDX])
VARIANTS = ["noise", "const", "other"]
SEEDS = {"orig": 0, "repeat": 0, "noise": 11, "const": 12, "other": 13}
res = json.load(open(args.out)) if os.path.exists(args.out) else {}
res.update({"dataset": args.dataset, "model_cfg": args.model_cfg, "n_test": len(T_IDX), "n_fewshot": len(S_IDX),
            "deterministic_algorithms": torch.are_deterministic_algorithms_enabled()})


def feats(x, drop, name, post_cover=None, min_keep=0):
    """Repo extraction on in-memory inputs (batches of 32, drop mask per batch); optional post-encoding
    removal of covered cells from the CDPS mask."""
    class Feed:
        def __len__(self):
            return math.ceil(len(x) / 32)

        def __iter__(self):
            for s in range(0, len(x), 32):
                d = None if drop is None else drop[s : s + 32]
                p.vit._drop = d.cuda() if d is not None and d.any() else None
                yield x[s : s + 32], torch.zeros(len(x[s : s + 32])), None
            p.vit._drop = None

    f, attn, glob = ci.E["extract_features_masks"](p.model, Feed(), "cuda", name)
    mask = ci.E["get_mask"](attn, P, 2, 0.4, ci.TOPK, name)
    if post_cover is not None:
        cov = post_cover.view(-1, P, P)
        for i in range(len(mask)):
            m = mask[i] * (~cov[i]).to(mask.dtype)
            if m.sum() >= max(1, min_keep):
                mask[i] = m
    logits = ci.E["get_logits"](glob, p.prompts, "cuda", name).cpu()
    return {"feats": f.cpu().half().float(), "glob": glob.cpu().half().float(), "mask": mask, "text_logits": logits}


def cdps_logits(shots, test):
    y = Y_S
    n_cls = int(y.max()) + 1
    cls_idx = [np.flatnonzero(y.numpy() == c) for c in range(n_cls)]
    tr = ci.masked(shots)
    sup = ci.C["construct_cdps_feats"](tr, shots["glob"].float(), n_cls, 0.1, 5, y, ci.TOPK, class_indices=cls_idx)
    tr_pl = ci.C["compute_patch_logits"](tr, sup, n_cls, device="cuda", is_train=True, bsz=32, labels=y,
                                         fewshot=4, topk=ci.TOPK, class_indices=cls_idx)
    lam = float(ci.C["grid_search"](tr_pl, shots["text_logits"], y))
    te_pl = ci.C["compute_patch_logits"](ci.masked(test), sup, n_cls, device="cuda", topk=ci.TOPK, bsz=32)
    return lam * test["text_logits"] + (1 - lam) * te_pl, lam


def digest(x_in, drop):
    """Hash of what the model sees: pixels of kept cells (dropped cells zeroed) + the drop mask."""
    if drop is not None:
        cells = drop.view(-1, 1, P, P).repeat_interleave(224 // P, 2).repeat_interleave(224 // P, 3)
        x_in = torch.where(cells, torch.zeros(()), x_in)
    h = hashlib.sha256(x_in.contiguous().numpy().tobytes())
    if drop is not None:
        h.update(drop.numpy().tobytes())
    return h.hexdigest()


def compare(runs):
    o = runs["orig"]
    out = {"repeat_identical": torch.equal(runs["repeat"]["logits"], o["logits"])}
    for v in VARIANTS:
        r = runs[v]
        out[v] = {"inputs_identical": r["in_t"] == o["in_t"] and r["in_s"] == o["in_s"],
                  "logits_identical": torch.equal(r["logits"], o["logits"]),
                  "max_abs_logit_diff": float((r["logits"] - o["logits"]).abs().max()),
                  "predictions_changed": int((r["logits"].argmax(-1) != o["logits"].argmax(-1)).sum()),
                  "lambda": r["lam"]}
    out["lambda"] = o["lam"]
    out["accuracy"] = round(float((o["logits"].argmax(-1) == Y_T).float().mean()) * 100, 1)
    out["pass"] = out["repeat_identical"] and all(out[v]["inputs_identical"] and out[v]["logits_identical"] for v in VARIANTS)
    return out


def save():
    with open(args.out, "w") as f:
        json.dump(res, f, indent=1)


# ---------------------------------------------------------------- part A (224 input)
def perturb224(x, y, boxes, kind, seed):
    if kind in ("orig", "repeat"):
        return x.clone()
    g = torch.Generator().manual_seed(seed)
    sq = box_mask(boxes, 224)
    if kind == "noise":
        src = (torch.rand(x.shape, generator=g) - p.mean.view(1, 3, 1, 1)) / p.std.view(1, 3, 1, 1)
    elif kind == "const":
        src = ((1.0 - p.mean) / p.std).view(1, 3, 1, 1).expand_as(x)
    else:
        src = torch.empty_like(x)
        for j in range(len(x)):
            c = torch.nonzero(y != y[j]).flatten()
            src[j] = x[c[torch.randint(len(c), (1,), generator=g)]]
    return torch.where(sq, src, x)


def load224(ds, idx):
    return torch.stack([ds.get_img(i) for i in idx])


if "A" in args.parts:
    X_t, X_s = load224(test_ds, T_IDX), load224(shot_ds, S_IDX)
    cov_t, cov_s = cell_overlap(B_T, 224, P) > 0.5, cell_overlap(B_S, 224, P) > 0.5
    res.setdefault("partA", {})
    for method in ("post_orig", "post_gray", "ours"):
        if method in res["partA"]:
            continue
        t0 = time.time()
        runs = {}
        for v in ["orig", "repeat"] + VARIANTS:
            xt, xs = perturb224(X_t, Y_T, B_T, v, SEEDS[v] + 100), perturb224(X_s, Y_S, B_S, v, SEEDS[v])
            if method == "post_orig":
                it, is_, dt, ds_, pt, ps = xt, xs, None, None, cov_t, cov_s
            elif method == "post_gray":
                it = torch.stack([apply_fill(a, b.tolist(), "gray", p.mean, p.std) for a, b in zip(xt, B_T)])
                is_ = torch.stack([apply_fill(a, b.tolist(), "gray", p.mean, p.std) for a, b in zip(xs, B_S)])
                dt = ds_ = None
                pt, ps = cov_t, cov_s
            else:
                it = torch.stack([apply_fill(a, b.tolist(), "meanv", p.mean, p.std) for a, b in zip(xt, B_T)])
                is_ = torch.stack([apply_fill(a, b.tolist(), "meanv", p.mean, p.std) for a, b in zip(xs, B_S)])
                dt, ds_, pt, ps = cov_t, cov_s, None, None
            shots = feats(is_, ds_, "train", ps, min_keep=ci.TOPK)
            test = feats(it, dt, "test", pt)
            logits, lam = cdps_logits(shots, test)
            runs[v] = {"logits": logits, "lam": lam, "in_t": digest(it, dt), "in_s": digest(is_, ds_)}
        res["partA"][method] = compare(runs)
        res["partA"][method]["seconds"] = round(time.time() - t0, 1)
        save()
        print("A", method, "PASS" if res["partA"][method]["pass"] else "FAIL", json.dumps(res["partA"][method]), flush=True)


# ---------------------------------------------------------------- part B (original resolution)
def resized_size(w, h, size=224):
    return (size, int(size * h / w)) if w <= h else (int(size * w / h), size)


def hidden_original(img, box):
    """Rows/cols of original pixels whose centres land inside the 224 box after resize + centre crop."""
    w, h = img.size
    ow, oh = resized_size(w, h)
    top, left = int(round((oh - 224) / 2.0)), int(round((ow - 224) / 2.0))
    y0, x0, s = box
    rc = (np.arange(h) + 0.5) * oh / h - top
    cc = (np.arange(w) + 0.5) * ow / w - left
    return (rc >= y0) & (rc < y0 + s), (cc >= x0) & (cc < x0 + s)


def perturb_orig(img, rows, cols, kind, gen, other=None):
    a = np.asarray(img).copy()
    region = np.ix_(rows, cols)
    if kind == "noise":
        a[region] = (torch.rand(int(rows.sum()), int(cols.sum()), 3, generator=gen) * 255).byte().numpy()
    elif kind == "const":
        a[region] = 255
    elif kind == "black":
        a[region] = 0
    elif kind == "other":
        a[region] = np.asarray(other.resize(img.size))[region]
    return Image.fromarray(a)


if "B" in args.parts:
    res.setdefault("partB", {})
    todo = [m for m in ("ours_box", "ours_grown") if m not in res["partB"]]
    if todo:
        t0 = time.time()
        sets = []  # per side: images, labels, boxes, hidden rows/cols, grown masks
        for ds, idx, boxes, y in ((test_ds, T_IDX, B_T, Y_T), (shot_ds, S_IDX, B_S, Y_S)):
            imgs = [Image.open(ds.img_files[i]).convert("RGB") for i in idx]
            hid = [hidden_original(im, b.tolist()) for im, b in zip(imgs, boxes)]
            base = torch.stack([p.pre(im) for im in imgs])
            box224 = box_mask(boxes, 224)[:, 0]
            grown = box224.clone()
            g = torch.Generator().manual_seed(5)
            # every 224 pixel a hidden original pixel can reach under resize + crop: union of the pixels that
            # change under solid black, solid white and 3 random fills of the hidden region, plus 1 pixel margin
            for kind in ("black", "const", "noise", "noise", "noise"):
                pert = torch.stack([p.pre(perturb_orig(im, r, c, kind, g)) for im, (r, c) in zip(imgs, hid)])
                grown |= (pert != base).any(1)
            grown = torch.nn.functional.max_pool2d(grown.float()[:, None], 3, stride=1, padding=1)[:, 0].bool()
            sets.append({"imgs": imgs, "hid": hid, "y": y, "box": box224, "grown": grown,
                         "paths": [ds.img_files[i] for i in idx]})
        st, ss = sets
        res["partB_grown_area_pct"] = {"test": round(float(st["grown"].float().mean()) * 100, 2),
                                       "fewshot": round(float(ss["grown"].float().mean()) * 100, 2),
                                       "box": round(args.area * 100, 1)}
        res["partB_extra_px_beyond_box"] = round(float((st["grown"] & ~st["box"]).sum(dim=(1, 2)).float().mean()), 1)
        perturbed = {}
        for v in ["orig", "repeat"] + VARIANTS:
            g = torch.Generator().manual_seed(SEEDS[v])
            side = []
            for s in (st, ss):
                xs = []
                for j, (im, (r, c)) in enumerate(zip(s["imgs"], s["hid"])):
                    other = None
                    if v == "other":
                        cand = torch.nonzero(s["y"] != s["y"][j]).flatten()
                        other = Image.open(s["paths"][int(cand[torch.randint(len(cand), (1,), generator=g)])]).convert("RGB")
                    xs.append(p.pre(perturb_orig(im, r, c, v, g, other)))
                side.append(torch.stack(xs))
            perturbed[v] = side
        for method in todo:
            key = "box" if method == "ours_box" else "grown"
            runs = {}
            for v in ["orig", "repeat"] + VARIANTS:
                xt, xs = perturbed[v]
                inputs = []
                for x, s in ((xt, st), (xs, ss)):
                    hidden = s[key]
                    x_in = torch.stack([fill_meanv_mask(a, h) for a, h in zip(x, hidden)])
                    drop = mask_cell_coverage(hidden, P) > 0.5
                    inputs.append((x_in, drop))
                (it, dt), (is_, ds_) = inputs
                shots = feats(is_, ds_, "train")
                test = feats(it, dt, "test")
                logits, lam = cdps_logits(shots, test)
                runs[v] = {"logits": logits, "lam": lam, "in_t": digest(it, dt), "in_s": digest(is_, ds_)}
            res["partB"][method] = compare(runs)
            res["partB"][method]["seconds"] = round(time.time() - t0, 1)
            save()
            print("B", method, "PASS" if res["partB"][method]["pass"] else "FAIL", json.dumps(res["partB"][method]), flush=True)
print("audit done", flush=True)
