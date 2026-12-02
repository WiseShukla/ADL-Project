"""DINOv2 ViT-B/14 without and with trained registers (Darcet et al., ICLR 2024) on redacted images.

DINOv2 has no text encoder, so CDPS's text branch does not exist. Two training-free 4-shot classifiers instead:
  cdps_patch  CDPS's patch branch (discriminative patch mining + patch matching, lambda = 0), on DINOv2's last-layer
              patch tokens with the mask from its CLS attention, using the repo's own functions
  proto       nearest class mean of the CLS feature (cosine)
Same images (224 crop), 20% squares (seed 0 test, seed 1 labelled photos), seeds 1-3 and settings a/b as
main_eval.py; inputs normalised with ImageNet statistics, so "gray" is DINOv2's mean colour. Methods: clean, gray,
black, lama, ours (patch tokens > 50% hidden dropped before the first block, visible mean in the rest), mf_gray
(flat cells or patch tokens > 3x the median norm removed after block 2). Stage mech: per-layer token norms and the
last layer's CLS attention on the hidden region. Run from the CDPS repo dir.
"""
import argparse
import json
import os
import sys
from types import SimpleNamespace

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument("stage", choices=["grid", "mech"])
ap.add_argument("--model", default="dinov2_vitb14")
ap.add_argument("--dataset", default="dtd")
ap.add_argument("--methods", default="clean,gray,black,ours,mf_gray,lama")
ap.add_argument("--seeds", default="1,2,3")
ap.add_argument("--out", required=True)
args = ap.parse_args()
SEEDS = [int(s) for s in args.seeds.split(",")]
OUT = args.out
sys.argv = ["main_eval.py", "grid", "--out", OUT + ".unused"]  # main_eval parses its own args on import
sys.path.insert(0, HERE)
import main_eval as M  # noqa: E402
from DatasetWarp import WarpDataset  # noqa: E402

ci = M.ci
MEAN, STD = torch.tensor([0.485, 0.456, 0.406]), torch.tensor([0.229, 0.224, 0.225])
model = torch.hub.load("facebookresearch/dinov2", args.model, trust_repo=True).cuda().eval()
R = model.num_register_tokens
P_GRID = 224 // model.patch_size  # 16
_lama = {}
p = SimpleNamespace(mean=MEAN, std=STD, n_patch=P_GRID,
                    lama=lambda: _lama.setdefault("m", torch.jit.load(os.path.expanduser("~/cdps-work/models/lama/big-lama.pt"), map_location="cuda").eval()))
res = json.load(open(OUT)) if os.path.exists(OUT) else {}
res.update({"model": args.model, "dataset": args.dataset, "registers": R})


def save():
    json.dump(res, open(OUT + ".tmp", "w"), indent=1)
    os.replace(OUT + ".tmp", OUT)


def split(kind, seed=None):
    ds = WarpDataset("meta_data", args.dataset, None, split=kind, fewshot=4 if kind == "train" else 0, seed=seed or 1)
    key = f"{args.dataset}_test" if kind == "test" else f"{args.dataset}_fewshot4_seed{seed}"
    d = torch.load(os.path.join(M.CACHE, f"{key}.pt"))  # resized uint8 images cached by main_eval.py (checked there)
    assert d["files"] == list(ds.img_files), key
    return ds, d["u8"]


def normalise(u8):
    return u8.float().div(255).sub_(MEAN.view(1, 3, 1, 1)).div_(STD.view(1, 3, 1, 1))


def cls_attention(blk, y):
    """Mean over heads of the CLS token's attention to the patch tokens in block blk (input y)."""
    b, n, d = y.shape
    a = blk.attn
    qkv = a.qkv(blk.norm1(y)).reshape(b, n, 3, a.num_heads, d // a.num_heads).permute(2, 0, 3, 1, 4)
    w = ((qkv[0] * a.scale) @ qkv[1].transpose(-2, -1)).softmax(-1).mean(1)
    return w[:, 0, 1 + R:]


@torch.no_grad()
def forward(x, drop=None, mf=False, record=False):
    """DINOv2 with patch tokens removed: `drop` (B, P) before the first block, or (mf) flat cells / > 3x median-norm
    tokens after block 2. Returns CLS, patch tokens (0 where removed), CLS attention (-1 where removed), removed mask,
    and per-layer patch-token norms if record (no removal)."""
    t = model.prepare_tokens_with_masks(x)
    b, n, d = t.shape
    P = n - 1 - R
    keep = torch.ones(b, P, dtype=torch.bool, device=t.device)
    if drop is not None:
        keep &= ~drop.to(t.device)
    L0 = 2 if mf else 0
    norms = []
    for i in range(L0):
        t = model.blocks[i](t)
        norms.append(t[:, 1 + R:].norm(dim=-1))
    removed = None
    if mf:
        pn = t[:, 1 + R:].norm(dim=-1)
        removed = (pn > 3.0 * pn.median(dim=1, keepdim=True).values) | M.NOV["flat_cells"](x, P_GRID).to(t.device)
        keep &= ~removed
    cls = t.new_zeros(b, d)
    tok = t.new_zeros(b, P, d)
    attn = t.new_full((b, P), -1.0)
    counts = keep.sum(1)
    for k in counts.unique().tolist():
        rows = (counts == k).nonzero(as_tuple=True)[0]
        pos = keep[rows].nonzero(as_tuple=True)[1].view(len(rows), k)
        y = torch.cat([t[rows, : 1 + R], t[rows[:, None], 1 + R + pos]], 1)
        for i in range(L0, len(model.blocks)):
            if i == len(model.blocks) - 1:
                a = cls_attention(model.blocks[i], y)
            y = model.blocks[i](y)
            if record:
                norms.append(y[:, 1 + R:].norm(dim=-1))
        y = model.norm(y)
        cls[rows] = y[:, 0]
        tok[rows[:, None], pos] = y[:, 1 + R:]
        attn[rows[:, None], pos] = a
    return cls, tok, attn, removed, norms


def features(u8, idx, method, seed, labels):
    how, mode = M.SPEC[method]
    C, T, A, REM = [], [], [], []
    for s in range(0, len(u8), 32):
        x = normalise(u8[s : s + 32])
        h = M.masks("square", 0.20, idx[s : s + 32], seed) if how is not None else None
        if how is not None:
            x = M.fill(p, how, x, h)
        drop = M.mask_cell_coverage(h, P_GRID) > 0.5 if mode == "drop" else None
        c, tk, a, rem, _ = forward(x.cuda(), drop, mf=(mode == "sink"))
        C.append(torch.nn.functional.normalize(c, dim=-1).cpu())
        T.append(torch.nn.functional.normalize(tk, dim=-1).half().cpu())
        A.append(a.cpu())
        if rem is not None:
            REM.append(rem.cpu())
    attn = torch.cat(A)
    out = {"glob": torch.cat(C), "feats": torch.cat(T), "mask": M.cdps_mask(attn, P_GRID, f"dino_{method}"),
           "labels": torch.as_tensor(labels)}
    if REM:
        out["removed"] = torch.cat(REM)
    return out


def classify(shots, test):
    y = shots["labels"]
    n_cls = int(y.max()) + 1
    cls_idx = [np.flatnonzero(y.numpy() == c) for c in range(n_cls)]
    tr = ci.masked(shots)
    sup = ci.C["construct_cdps_feats"](tr, shots["glob"].float(), n_cls, 0.1, 5, y, ci.TOPK, class_indices=cls_idx)
    pl = ci.C["compute_patch_logits"](ci.masked(test), sup, n_cls, device="cuda", topk=ci.TOPK, bsz=32)
    protos = torch.nn.functional.normalize(torch.stack([shots["glob"][y == c].mean(0) for c in range(n_cls)]), dim=-1)
    pr = test["glob"] @ protos.T
    acc = lambda lg: round(float((lg.argmax(-1).cpu() == test["labels"]).float().mean()) * 100, 2)
    return {"cdps_patch": acc(pl), "proto": acc(pr)}


def stage_grid():
    test_ds, U = split("test")
    out = res.setdefault("grid", {})
    shot = {s: split("train", s) for s in SEEDS}
    clean = {}
    for method in args.methods.split(","):
        r = out.setdefault(method, {"seeds": {}})
        need = [s for s in SEEDS if str(s) not in r["seeds"]]
        if not need:
            continue
        test = features(U, test_ds.indexes, method, 0, test_ds.labels)
        if "removed" in test:
            r["removed_per_image"] = round(float(test["removed"].sum(1).float().mean()), 2)
        for seed in need:
            ds, su = shot[seed]
            ck = "clean_mf" if method.startswith("mf_") else "clean"
            if (seed, ck) not in clean:
                clean[seed, ck] = features(su, ds.indexes, ck, 1, ds.labels)
            a = classify(clean[seed, ck], test)
            b = classify(features(su, ds.indexes, method, 1, ds.labels), test) if method != "clean" else a
            r["seeds"][str(seed)] = {"a": a, "b": b}
            save()
            print(f"dino {args.model} {args.dataset} {method} seed {seed}: a {a} b {b}", flush=True)
        del test


def stage_mech(n_img=500):
    test_ds, U = split("test")
    idx = torch.linspace(0, len(U) - 1, n_img).long()
    U, ti = U[idx], test_ds.indexes[idx.numpy()]
    out = res.setdefault("mech", {})
    for name, how in (("clean", None), ("gray", "gray"), ("black", "black"), ("lama", "lama")):
        nh, nv, att, mx = [], [], [], []
        for s in range(0, n_img, 32):
            x = normalise(U[s : s + 32])
            h = M.masks("square", 0.20, ti[s : s + 32], 0)
            if how is not None:
                x = M.fill(p, how, x, h)
            cells = (M.mask_cell_coverage(h, P_GRID) > 0.5).cuda()
            _, _, a, _, norms = forward(x.cuda(), record=True)
            nm = torch.stack(norms, 1)
            hm = cells[:, None, :].float()
            nh.append(((nm * hm).sum(-1) / hm.sum(-1).clamp(min=1)).cpu())
            nv.append(((nm * (1 - hm)).sum(-1) / (1 - hm).sum(-1).clamp(min=1)).cpu())
            att.append(((a / a.sum(-1, keepdim=True)) * cells.float()).sum(-1).cpu())
            mx.append(nm[:, -1].max(-1).values.cpu())
        nh, nv = torch.cat(nh).mean(0), torch.cat(nv).mean(0)
        out[name] = {"ratio": (nh / nv).tolist(), "attn_share_hidden_last": round(float(torch.cat(att).mean()), 4),
                     "max_patch_norm_last": round(float(torch.cat(mx).mean()), 2)}
        save()
        print(f"mech {args.model} {name}: ratio L2 {out[name]['ratio'][1]:.2f} last {out[name]['ratio'][-1]:.2f}  "
              f"attention on hidden {out[name]['attn_share_hidden_last'] * 100:.1f}%  max patch norm {out[name]['max_patch_norm_last']:.1f}", flush=True)
    out["area_share_hidden"] = round(float((M.mask_cell_coverage(M.masks("square", 0.2, ti, 0), P_GRID) > 0.5).float().mean()), 4)
    save()


if __name__ == "__main__":
    {"grid": stage_grid, "mech": stage_mech}[args.stage]()
    print("done", flush=True)
