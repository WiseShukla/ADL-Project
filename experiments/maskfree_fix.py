"""Why painting fails, and the mask-free fix; plus two side checks (paper's backbone, 20% square, 4-shot unless stated).

Stages (run from the CDPS repo dir; results merge into --out):
  einsum    the two runs that differed from the paper (Cars 4-shot seed 3, DTD 16-shot seed 3) with the
            repo's original multiply-sum scoring vs the einsum rewrite (fp32, as the baselines)
  sinks     "redaction sinks": per layer, how large the hidden-region tokens are relative to visible ones
            and how much of the CLS attention they draw, for clean / gray / black / constant-token / LaMa
            inputs (500 evenly spaced test images); plus whether images that gray filling turns from
            correct to wrong (zero-shot) had stronger sinks
  maskfree  fixes that need no mask, applied to every image (test and labelled photos), on clean and on
            gray-filled test images (clean labelled photos), seeds 1-3:
              flatdrop    drop patch tokens whose 16x16 cell is perfectly flat (all pixels equal)
              sinkL{2,6}  run the first L blocks on all tokens, then remove patch tokens whose norm is
                          > 3x the image's median patch-token norm for the remaining blocks
  spread    spread-out patch selection in CDPS's mining: per labelled photo, the 20 best-scoring patches
            subject to no two being within 1 cell of each other (filled by score if fewer qualify);
            clean, ours-a and ours-b, seeds 1-3
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))  # src/: occlusion.py, cdps_inproc.py
import cdps_inproc as ci  # noqa: E402
import CDPS_clip.transformer  # noqa: E402
from occlusion import apply_fill, cell_overlap, forward_drop, lama_fill, occ_box  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("stage", choices=["einsum", "sinks", "maskfree", "maskfree2", "spread"])
ap.add_argument("--dataset", default="stanford_cars")
ap.add_argument("--model_cfg", default="vitb16_openclip_laion2b")
ap.add_argument("--seeds", default="1,2,3")
ap.add_argument("--n_sub", type=int, default=500)
ap.add_argument("--methods", default="none,flatdrop,sinkL2,sinkL6")
ap.add_argument("--area", type=float, default=0.20)
ap.add_argument("--out", required=True)
args = ap.parse_args()
res = json.load(open(args.out)) if os.path.exists(args.out) else {}
# results key: the dataset for the paper's backbone (as before), "<dataset>@openai" for OpenAI CLIP
DKEY = args.dataset if "laion2b" in args.model_cfg else f"{args.dataset}@openai"
SEEDS = [int(s) for s in args.seeds.split(",")]


def save():
    with open(args.out, "w") as f:
        json.dump(res, f, indent=1)


# ---------------------------------------------------------------- mask-free sink removal (mid-network)
def forward_sinkdrop(vit, images, L0, tau, extra=None):
    """Blocks [0, L0) on all tokens; then patch tokens with norm > tau x the image's median patch norm are
    removed for blocks [L0, end). Only the last layer's tokens/CLS attention are recorded (as CDPS uses);
    removed positions get feature 0 and attention -1."""
    tr = vit.transformer
    x = vit._embeds(images)
    n_blk = len(tr.resblocks)
    for i in range(L0):
        x = tr.resblocks[i](x, last_layer=False)
    norms = x[:, 1:].norm(dim=-1)
    drop = norms > tau * norms.median(dim=1, keepdim=True).values
    if extra is not None:  # e.g. perfectly flat cells, removed at the same point
        drop = drop | extra.to(drop.device)
    vit._sink_removed = drop.detach()
    n, length, dim = x.shape
    keep = torch.cat([torch.ones(n, 1, dtype=torch.bool, device=x.device), ~drop], 1)
    out = x.new_zeros(n, length, dim)
    attn = x.new_full((n, length - 1), -1.0)
    counts = keep.sum(1)
    for k in counts.unique().tolist():
        rows = (counts == k).nonzero(as_tuple=True)[0]
        pos = keep[rows].nonzero(as_tuple=True)[1].view(len(rows), k)
        y = x[rows[:, None], pos]
        for i in range(L0, n_blk):
            y = tr.resblocks[i](y, last_layer=(i == n_blk - 1))
        out[rows[:, None], pos] = y
        attn[rows[:, None], pos[:, 1:] - 1] = tr.resblocks[-1].record_weight[:, 0, 1:]
    tr.feats_each_layer.clear()
    tr.attn_each_layer.clear()
    tr.feats_each_layer.append(out)
    tr.attn_each_layer.append(attn)
    pooled, _ = vit._pool(out)
    return pooled @ vit.proj if vit.proj is not None else pooled


_prev_forward = CDPS_clip.transformer.VisionTransformer.forward


def _forward(self, x):
    sink = getattr(self, "_sink", None)
    if sink is not None:
        return forward_sinkdrop(self, x, *sink)
    return _prev_forward(self, x)


CDPS_clip.transformer.VisionTransformer.forward = _forward


def flat_cells(x, n_patch):
    """(B, n_patch^2) bool: cells that are one solid colour (every pixel identical within each channel), i.e.
    a painted, perfectly flat cell of any colour. (v1 compared across channels too, so it only caught colours
    whose normalised channels are equal, such as CLIP's mean gray, and missed black.)"""
    ps = 224 // n_patch
    c = x.view(x.shape[0], 3, n_patch, ps, n_patch, ps)
    return (c.amax(dim=(3, 5)) == c.amin(dim=(3, 5))).all(dim=1).reshape(x.shape[0], -1)


def extract(p, ds, name, transform=None, idx=None, record_all=False, half=False):
    """Like Pipeline.extract, but `transform(x, s) -> (x, drop, sink)` is applied to every batch
    (s = index of the first image in the batch), and an optional image subset. half=True keeps the features
    as fp16 (half the RAM; consumers convert with .float(), so the numbers are identical)."""
    sub = ds if idx is None else torch.utils.data.Subset(ds, idx)
    loader = torch.utils.data.DataLoader(sub, batch_size=32, num_workers=4)  # 8 helped exhaust RAM
    n = len(sub)
    p.vit.transformer.record_all_layers = record_all
    removed = []

    class Feed:
        def __len__(self):
            return math.ceil(n / 32)

        def __iter__(self):
            s = 0
            for x, _, _ in loader:
                drop = sink = None
                if transform is not None:
                    x, drop, sink = transform(x, s)
                p.vit._drop = drop.cuda() if drop is not None and drop.any() else None
                p.vit._sink = sink
                yield x, torch.zeros(len(x)), None
                if sink is not None:
                    removed.append(p.vit._sink_removed.cpu())
                elif drop is not None:  # input-level drop (flatdrop): the dropped cells
                    removed.append(drop.cpu())
                s += len(x)
            p.vit._drop = None
            p.vit._sink = None

    feats, attn, glob = ci.E["extract_features_masks"](p.model, Feed(), "cuda", name)
    mask = ci.E["get_mask"](attn, p.n_patch, 2, 0.4, ci.TOPK, name)
    logits = ci.E["get_logits"](glob, p.prompts, "cuda", name).cpu()
    labels = torch.as_tensor(ds.labels) if idx is None else torch.as_tensor(ds.labels)[idx]
    feats, glob = feats.cpu().half(), glob.cpu().half()
    if not half:
        feats, glob = feats.float(), glob.float()
    out = {"feats": feats, "glob": glob, "mask": mask,
           "text_logits": logits, "labels": labels}
    if removed:
        out["removed"] = torch.cat(removed)
    p.vit.transformer.record_all_layers = False
    return out


def fill_batch(p, x, b, fill):
    if fill == "lama":
        return lama_fill(p.lama(), x.cuda(), b.cuda(), p.mean.view(1, 3, 1, 1).cuda(), p.std.view(1, 3, 1, 1).cuda()).cpu()
    f = "meanv" if fill == "constok" else fill
    nt = torch.get_num_threads()
    torch.set_num_threads(1)
    y = torch.stack([apply_fill(img, bb.tolist(), f, p.mean, p.std) for img, bb in zip(x, b)])
    torch.set_num_threads(nt)
    if fill == "constok":
        cells = (cell_overlap(b, 224, p.n_patch) > 0.5).view(-1, 1, p.n_patch, p.n_patch)
        ps = 224 // p.n_patch
        y = torch.where(cells.repeat_interleave(ps, 2).repeat_interleave(ps, 3), torch.zeros(()), y)
    return y


# ---------------------------------------------------------------- stages
def stage_einsum():
    C0 = ci.repo_functions("cdps_classification.py")  # the repo's original scoring

    def run(Cm, shots, test, bsz):
        y = shots["labels"]
        n_cls = int(y.max()) + 1
        cls_idx = [np.flatnonzero(y.numpy() == c) for c in range(n_cls)]
        tr = ci.masked(shots)
        sup = Cm["construct_cdps_feats"](tr, shots["glob"].float(), n_cls, 0.1, 5, y, ci.TOPK, class_indices=cls_idx)
        tr_pl = Cm["compute_patch_logits"](tr, sup, n_cls, device="cuda", is_train=True, bsz=bsz, labels=y,
                                           fewshot=int(len(y) / n_cls), topk=ci.TOPK, class_indices=cls_idx)
        lam = float(Cm["grid_search"](tr_pl, shots["text_logits"], y))
        te_pl = Cm["compute_patch_logits"](ci.masked(test), sup, n_cls, device="cuda", topk=ci.TOPK, bsz=bsz)
        acc = float(((lam * test["text_logits"] + (1 - lam) * te_pl).argmax(-1) == test["labels"]).float().mean()) * 100
        return {"cdps": round(acc, 2), "lambda": round(lam, 2)}

    res.setdefault("einsum", {})
    for ds, shot, seed in (("stanford_cars", 4, 3), ("dtd", 16, 3)):
        key = f"{ds}_{shot}_{seed}"
        if key in res["einsum"]:
            continue
        p = ci.Pipeline(args.model_cfg, ds)
        test = p.extract(p.dataset_split("test"), "test")
        shots = p.extract(p.dataset_split("train", shot, seed), "shots")
        # the original multiply-sum needs a small batch to fit in memory; batch size doesn't change its sums
        res["einsum"][key] = {"einsum": run(ci.C, shots, test, 32), "original": run(C0, shots, test, 8)}
        save()
        print("einsum", key, json.dumps(res["einsum"][key]), flush=True)
        del p, test, shots
        torch.cuda.empty_cache()


def stage_sinks():
    p = ci.Pipeline(args.model_cfg, args.dataset)
    ds = p.dataset_split("test")
    idx = torch.linspace(0, len(ds) - 1, args.n_sub).long().tolist()
    boxes = torch.tensor([occ_box(ds.indexes[i], 224, args.area, 0) for i in idx])
    hidden = cell_overlap(boxes, 224, p.n_patch) > 0.5  # (n, 196)
    out = res.setdefault("sinks", {}).setdefault(DKEY, {})
    zs = {}
    for fill in ("clean", "gray", "black", "constok", "lama"):
        loader = torch.utils.data.DataLoader(torch.utils.data.Subset(ds, idx), batch_size=32, num_workers=8)
        p.vit.transformer.record_all_layers = True
        sums = None
        correct = []
        maxpos = []
        share = []
        s = 0
        with torch.inference_mode():
            for x, y, _ in loader:
                b = boxes[s : s + len(x)]
                if fill != "clean":
                    x = fill_batch(p, x, b, fill)
                g = p.vit(x.cuda())
                tr = p.vit.transformer
                h = hidden[s : s + len(x)].cuda()
                stats = []
                for l in range(len(tr.feats_each_layer)):
                    tok = tr.feats_each_layer[l][:, 1:]  # residual stream after block l
                    nrm = tok.norm(dim=-1)
                    att = tr.attn_each_layer[l]  # CLS -> patches, heads averaged
                    stats.append(torch.stack([
                        (nrm * h).sum(1) / h.sum(1).clamp(min=1),  # mean norm, hidden tokens
                        (nrm * ~h).sum(1) / (~h).sum(1),  # mean norm, visible tokens
                        (att * h).sum(1) / att.sum(1),  # CLS attention share on hidden tokens
                        h.float().mean(1),  # their share of the patches
                    ], 1))
                    if l == len(tr.feats_each_layer) - 1:
                        maxpos.append(h.gather(1, nrm.argmax(1, keepdim=True)).squeeze(1).cpu())
                        share.append(((att * h).sum(1) / att.sum(1)).cpu())
                st = torch.stack(stats, 1).sum(0).cpu()  # (layers, 4) summed over images
                sums = st if sums is None else sums + st
                gn = g / g.norm(dim=-1, keepdim=True)
                correct.append(((gn @ p.text.T).argmax(-1).cpu() == y))
                tr.feats_each_layer.clear()
                tr.attn_each_layer.clear()
                s += len(x)
        m = (sums / len(idx)).tolist()
        out[fill] = {
            "norm_hidden": [round(r[0], 2) for r in m], "norm_visible": [round(r[1], 2) for r in m],
            "attn_share_hidden": [round(r[2], 4) for r in m], "area_share_hidden": round(m[0][3], 4),
            "max_norm_token_in_box_pct": round(float(torch.cat(maxpos).float().mean()) * 100, 1),
            "zero_shot_acc": round(float(torch.cat(correct).float().mean()) * 100, 2),
        }
        zs[fill] = (torch.cat(correct), torch.cat(share))
        save()
        print("sinks", args.dataset, fill, json.dumps({k: out[fill][k] for k in ("max_norm_token_in_box_pct", "zero_shot_acc")}),
              "attn share L12", out[fill]["attn_share_hidden"][-1], flush=True)
    # images correct when clean: do the ones gray filling makes wrong have stronger sinks?
    ok_clean = zs["clean"][0]
    flip = ok_clean & ~zs["gray"][0]
    keep = ok_clean & zs["gray"][0]
    sh = zs["gray"][1]
    out["gray_flip_analysis"] = {
        "correct_clean": int(ok_clean.sum()), "made_wrong_by_gray": int(flip.sum()),
        "attn_share_L12_made_wrong": round(float(sh[flip].mean()), 4) if flip.any() else None,
        "attn_share_L12_stayed_right": round(float(sh[keep].mean()), 4) if keep.any() else None}
    save()
    print("sinks flip analysis", json.dumps(out["gray_flip_analysis"]), flush=True)
    p.vit.transformer.record_all_layers = False


def stage_maskfree():
    p = ci.Pipeline(args.model_cfg, args.dataset)
    test_ds = p.dataset_split("test")
    tb = torch.tensor([occ_box(i, 224, args.area, 0) for i in test_ds.indexes])
    out = res.setdefault("maskfree", {}).setdefault(args.dataset, {})

    def transform(method, fill_boxes=None):
        def t(x, s):
            if fill_boxes is not None:
                x = fill_batch(p, x, fill_boxes[s : s + len(x)], "gray")
            if method == "flatdrop":
                return x, flat_cells(x, p.n_patch), None
            if method.startswith("sink"):
                return x, None, (int(method[5:]), 3.0)
            return x, None, None
        return t

    for method in args.methods.split(","):
        if method in out and all(str(s) in out[method].get("seeds", {}) for s in SEEDS):
            continue
        r = out.setdefault(method, {"seeds": {}})
        tests = {cond: extract(p, test_ds, f"test_{cond}", transform(method, tb if cond == "gray" else None))
                 for cond in ("clean", "gray")}
        for cond, t in tests.items():
            if "removed" in t:  # how many tokens the rule removed, and how many of them were hidden
                rem = t["removed"]
                hid = cell_overlap(tb, 224, p.n_patch) > 0.5
                r[f"{cond}_removed_per_image"] = round(float(rem.sum(1).float().mean()), 1)
                if cond == "gray":
                    r["gray_removed_hidden_pct"] = round(float((rem & hid).sum() / rem.sum().clamp(min=1)) * 100, 1)
        tm = {c: ci.masked(t) for c, t in tests.items()}
        for seed in SEEDS:
            shots = extract(p, p.dataset_split("train", 4, seed), "shots", transform(method))
            r["seeds"][str(seed)] = {c: ci.cdps(shots, tests[c], test_masked=tm[c]) for c in tests}
            save()
            print("maskfree", args.dataset, method, seed, {c: v["cdps"] for c, v in r["seeds"][str(seed)].items()}, flush=True)
        del tests, tm


def stage_maskfree2():
    """Mask-free fixes on one backbone and dataset: test images clean, gray-filled or black-filled (20%,
    seed 0 positions); labelled photos clean (a) or filled the same way (b, seed 1 positions). The method is
    applied to every image without the mask. Methods: flatdrop (perfectly flat cells dropped at the input),
    sinkL2 (patch tokens > 3x the median norm removed after layer 2), combo (flat cells or > 3x tokens,
    removed after layer 2)."""
    tag = "laion2b" if "laion2b" in args.model_cfg else "openai"
    p = ci.Pipeline(args.model_cfg, args.dataset)
    test_ds = p.dataset_split("test")
    tb = torch.tensor([occ_box(i, 224, args.area, 0) for i in test_ds.indexes])
    hid = cell_overlap(tb, 224, p.n_patch) > 0.5
    out = res.setdefault("maskfree2", {}).setdefault(tag, {}).setdefault(args.dataset, {})

    def transform(method, fill=None, boxes=None):
        def t(x, s):
            if fill is not None:
                x = fill_batch(p, x, boxes[s : s + len(x)], fill)
            if method == "flatdrop":
                return x, flat_cells(x, p.n_patch), None
            if method == "sinkL2":
                return x, None, (2, 3.0)
            if method == "combo":
                return x, None, (2, 3.0, flat_cells(x, p.n_patch))
            return x, None, None
        return t

    conds = ("clean", "gray", "black")
    keys = {"clean": ("clean",), "gray": ("gray_a", "gray_b"), "black": ("black_a", "black_b")}
    for method in args.methods.split(","):
        r = out.setdefault(method, {"seeds": {}})
        shot_cache = {}

        def shots(seed, c):  # labelled photos (small), extracted once per seed and fill
            if (seed, c) not in shot_cache:
                sd = p.dataset_split("train", 4, seed)
                sb = torch.tensor([occ_box(i, 224, args.area, 1) for i in sd.indexes])
                shot_cache[seed, c] = extract(p, sd, f"shots_{c}", transform(method, None if c == "clean" else c, sb), half=True)
            return shot_cache[seed, c]

        # one test condition in RAM at a time (all three at once took ~15-19 GB on Cars and, with other jobs
        # on the machine, ran it out of memory); results are saved per seed and condition, so a rerun resumes
        for c in conds:
            need = [s for s in SEEDS if any(k not in r["seeds"].get(str(s), {}) for k in keys[c])]
            if not need:
                continue
            t = extract(p, test_ds, f"test_{c}", transform(method, None if c == "clean" else c, tb), half=True)
            if "removed" in t:
                rem = t["removed"]
                r[f"{c}_removed_per_image"] = round(float(rem.sum(1).float().mean()), 1)
                if c != "clean":
                    r[f"{c}_removed_hidden_pct"] = round(float((rem & hid).sum() / rem.sum().clamp(min=1)) * 100, 1)
                    r[f"{c}_hidden_found_pct"] = round(float((rem & hid).sum() / hid.sum()) * 100, 1)
            tm = ci.masked(t)
            for seed in need:
                rr = r["seeds"].setdefault(str(seed), {})
                if c == "clean":
                    rr["clean"] = ci.cdps(shots(seed, "clean"), t, test_masked=tm)
                else:
                    rr[f"{c}_a"] = ci.cdps(shots(seed, "clean"), t, test_masked=tm)
                    rr[f"{c}_b"] = ci.cdps(shots(seed, c), t, test_masked=tm)
                save()
                print("maskfree2", tag, args.dataset, method, seed, c, {k: rr[k]["cdps"] for k in keys[c]}, flush=True)
            del t, tm
        del shot_cache


def stage_spread():
    import cdps_inproc as base

    Cs = ci.repo_functions("cdps_classification.py", replace=[
        ("sim = (concat_feats * disc_feats).sum(dim=-1)",
         "sim = torch.einsum('nd,ckd->nck', concat_feats[:, 0, 0], disc_feats[0])"),
        ("pick_indexes = cur_score.argsort()[-topk:]",
         "pick_indexes = _spread_pick(cur_score, _CELLS[cls_inds[i]], topk)")])

    def spread_pick(score, cells, k, min_dist=2):
        order = score.argsort(descending=True).tolist()
        rc = [(int(c) // 14, int(c) % 14) for c in cells]
        chosen = []
        for j in order:
            if all(max(abs(rc[j][0] - rc[q][0]), abs(rc[j][1] - rc[q][1])) >= min_dist for q in chosen):
                chosen.append(j)
            if len(chosen) == k:
                break
        for j in order:  # not enough spread-out patches: fill by score
            if len(chosen) == k:
                break
            if j not in chosen:
                chosen.append(j)
        return torch.tensor(chosen[:k])

    Cs["_spread_pick"] = spread_pick

    def cdps_spread(shots, test, test_masked):
        Cs["_CELLS"] = [torch.where(m.reshape(-1) == 1)[0] for m in shots["mask"]]
        saved = base.C
        base.C = Cs  # ci.cdps uses the module-level C
        try:
            return base.cdps(shots, test, test_masked=test_masked)
        finally:
            base.C = saved

    p = ci.Pipeline(args.model_cfg, args.dataset)
    test_ds = p.dataset_split("test")
    tb = torch.tensor([occ_box(i, 224, args.area, 0) for i in test_ds.indexes])
    out = res.setdefault("spread", {}).setdefault(DKEY, {"seeds": {}})
    tests = {"clean": p.extract(test_ds, "test_clean", half=True),
             "ours": p.extract(test_ds, "test_ours", tb, fill="meanv", drop_thresh=0.5, half=True)}
    tm = {k: ci.masked(v) for k, v in tests.items()}
    for seed in SEEDS:
        if str(seed) in out["seeds"]:
            continue
        sd = p.dataset_split("train", 4, seed)
        sb = torch.tensor([occ_box(i, 224, args.area, 1) for i in sd.indexes])
        cs = p.extract(sd, "shots_clean", half=True)
        rs = p.extract(sd, "shots_ours", sb, fill="meanv", drop_thresh=0.5, half=True)
        r = {}
        for name, sh, t in (("clean", cs, "clean"), ("ours_a", cs, "ours"), ("ours_b", rs, "ours")):
            r[name] = {"standard": ci.cdps(sh, tests[t], test_masked=tm[t]), "spread": cdps_spread(sh, tests[t], tm[t])}
        out["seeds"][str(seed)] = r
        save()
        print("spread", args.dataset, seed, {k: (v["standard"]["cdps"], v["spread"]["cdps"]) for k, v in r.items()}, flush=True)


t0 = time.time()
{"einsum": stage_einsum, "sinks": stage_sinks, "maskfree": stage_maskfree, "maskfree2": stage_maskfree2,
 "spread": stage_spread}[args.stage]()
print("done", round(time.time() - t0, 1), "s", flush=True)
