"""The proposal's main evaluation, one backbone and dataset per call. 4-shot, seeds 1-3; a = labelled photos
clean, b = labelled photos redacted the same way (test positions seed 0, labelled-photo positions seed 1).

  grid     --conds square_5,square_10,square_15,square_20,blob_20: share of the 224 input hidden by one square,
           or by cloud-like blobs (a smooth random field; its top share of pixels). Methods:
             gray, black       unmodified CDPS on the filled image (CLIP mean colour / RGB 0)
             blur              Gaussian blur (sigma 12 px) of the image, written into the hidden pixels
             pix               pixelation: 16 px block means over the region's bounding box, written into the
                               hidden pixels (for a square, the same as pix16 in occlusion.py)
             lama              LaMa inpainting, then CDPS
             ours              mask-aware CDPS: tokens of cells > 50% hidden dropped before attention, hidden
                               pixels of kept cells set to the visible mean (passes the swap test)
             mf_gray, mf_black the mask-free fix on gray / black images (no mask used): cells of one solid
                               colour or tokens > 3x the image's median norm removed after layer 2 (maskfree_fix.py
                               "combo"), applied to every image, the clean labelled photos of (a) included
  origres  20% square redacted in the original photo, before resize + centre crop (as swap_audit.py part B):
             gray_orig, black_orig  unmodified CDPS
             ours_box               ours with the 224 box as the mask (the resize spreads hidden pixels past it)
             ours_grown             ours with the mask grown by every 224 pixel the resize lets a hidden pixel
                                    reach (black, white and 3 random fills + 1 px margin; passed the swap test)
  cost     time per image and labelled-photo preparation on this GPU.

Images are decoded and resized once (CLIP's resize + centre crop, kept as uint8 in ~/cdps-work/cache_u8) and
normalised exactly as the preprocessing does: model inputs are bit-identical to the repo's data loader (checked
on every load). Features are kept as fp16 as in idea.py. Results are saved per (condition, method, seed), so a
rerun resumes. Run from the CDPS repo dir.
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms
from torchvision.transforms.functional import pil_to_tensor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))  # src/: occlusion.py, cdps_inproc.py
import cdps_inproc as ci  # noqa: E402
import CDPS_clip.transformer  # noqa: E402
from occlusion import box_mask, fill_meanv_mask, lama_fill, mask_cell_coverage, occ_box, pixelate  # noqa: E402
import ttr as TTR  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("stage", choices=["grid", "origres", "cost", "placement", "mech"])
ap.add_argument("--model_cfg", default="vitb16_openclip_laion2b")
ap.add_argument("--dataset", default="stanford_cars")
ap.add_argument("--conds", default="square_20,square_10,square_5,square_15,blob_20")
ap.add_argument("--methods", default="gray,black,ours,mf_gray,mf_black,blur,pix,lama")
ap.add_argument("--seeds", default="1,2,3")
ap.add_argument("--out", required=True)
args = ap.parse_args()
SEEDS = [int(s) for s in args.seeds.split(",")]
CACHE = os.path.expanduser("~/cdps-work/cache_u8")
res = json.load(open(args.out)) if os.path.exists(args.out) else {}
res.update({"model_cfg": args.model_cfg, "dataset": args.dataset, "shot": 4})

# the mask-free forward pass (maskfree_fix.py), installed on top of cdps_inproc's token drop
NOV = ci.repo_functions(os.path.join(HERE, "maskfree_fix.py"))
_prev_forward = CDPS_clip.transformer.VisionTransformer.forward


def _forward(self, x):
    if getattr(self, "_ttr", None):  # test-time register (src/ttr.py)
        return TTR.forward_ttr(self, x, self._ttr)
    sink = getattr(self, "_sink", None)
    return NOV["forward_sinkdrop"](self, x, *sink) if sink is not None else _prev_forward(self, x)


CDPS_clip.transformer.VisionTransformer.forward = _forward

# method -> (fill, how tokens are removed)
SPEC = {"clean": (None, None), "clean_mf": (None, "sink"),
        "gray": ("gray", None), "black": ("black", None), "blur": ("blur", None), "pix": ("pix", None),
        "lama": ("lama", None), "ours": ("meanv", "drop"), "mf_gray": ("gray", "sink"), "mf_black": ("black", "sink"),
        # test-time registers (Jiang et al. 2025) on the painted image, with no mask; applied to every image
        "ttr_clean": (None, "ttr"), "ttr_gray": ("gray", "ttr"), "ttr_black": ("black", "ttr")}


def save():
    tmp = args.out + ".tmp"
    with open(tmp, "w") as f:
        json.dump(res, f, indent=1)
    os.replace(tmp, args.out)


# ---------------------------------------------------------------- images
def pre_u8(p):
    """CLIP's preprocessing without ToTensor + Normalize, ending in a uint8 tensor."""
    t = p.pre.transforms
    assert [type(x).__name__ for x in t[-2:]] == ["MaybeToTensor", "Normalize"], t
    return transforms.Compose(list(t[:-2]) + [pil_to_tensor])


def normalise(p, u8):
    """Exactly what ToTensor + Normalize do: u8 / 255, then (x - mean) / std."""
    return u8.float().div(255).sub_(p.mean.view(1, 3, 1, 1)).div_(p.std.view(1, 3, 1, 1))


class _Decode(torch.utils.data.Dataset):
    def __init__(self, files, tf):
        self.files, self.tf = files, tf

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        return self.tf(Image.open(self.files[i]).convert("RGB"))


def decoded(p, ds, key):
    """(N, 3, 224, 224) uint8 of a split, cached on the NVMe; checked bit for bit against the repo loader."""
    os.makedirs(CACHE, exist_ok=True)
    f = os.path.join(CACHE, f"{key}.pt")
    if os.path.exists(f):
        d = torch.load(f)
        assert d["files"] == list(ds.img_files), key
        u8 = d["u8"]
    else:
        loader = torch.utils.data.DataLoader(_Decode(list(ds.img_files), pre_u8(p)), batch_size=64, num_workers=4)
        u8 = torch.cat(list(loader))
        torch.save({"files": list(ds.img_files), "u8": u8}, f)
    for i in (0, len(u8) // 2, len(u8) - 1):
        assert torch.equal(normalise(p, u8[i : i + 1])[0], ds.get_img(i)), f"{key}: image {i} differs from the loader"
    return u8


# ---------------------------------------------------------------- redaction masks and fills
def blob(i, area, seed):
    """Cloud-like blobs: a 6x6 Gaussian random field upsampled (bicubic) to 224; its top `area` pixels."""
    z = torch.from_numpy(np.random.default_rng([seed, int(i), 7]).standard_normal((1, 1, 6, 6)))
    f = F.interpolate(z, size=(224, 224), mode="bicubic", align_corners=False)[0, 0]
    k = int(round(area * 224 * 224))
    return f >= f.flatten().topk(k).values[-1]


def masks(kind, area, idx, seed):
    """(B, 224, 224) bool hidden pixels for dataset positions idx."""
    if kind == "square":
        return box_mask(torch.tensor([occ_box(i, 224, area, seed) for i in idx]), 224)[:, 0]
    return torch.stack([blob(i, area, seed) for i in idx])


def gauss_blur(x, sigma=12.0):
    """Separable Gaussian blur of (B, 3, H, W), kernel 2*ceil(3 sigma)+1, reflect padding (on the GPU)."""
    k = 2 * math.ceil(3 * sigma) + 1
    t = torch.arange(k, dtype=torch.float64) - k // 2
    g = torch.exp(-(t**2) / (2 * sigma**2))
    g = (g / g.sum()).float().cuda()
    y = F.pad(x.cuda(), (k // 2,) * 4, mode="reflect")
    y = F.conv2d(y, g.view(1, 1, 1, k).repeat(3, 1, 1, 1), groups=3)
    y = F.conv2d(y, g.view(1, 1, k, 1).repeat(3, 1, 1, 1), groups=3)
    return y.cpu()


def fill(p, how, x, h):
    """x (B, 3, 224, 224) normalised, h (B, 224, 224) bool hidden. Only hidden pixels change."""
    hm = h[:, None]
    if how == "gray":
        return torch.where(hm, torch.zeros(()), x)
    if how == "black":
        return torch.where(hm, (-p.mean / p.std).view(1, 3, 1, 1), x)
    if how == "blur":
        return torch.where(hm, gauss_blur(x), x)
    if how == "lama":
        return lama_fill(p.lama(), x.cuda(), None, p.mean.view(1, 3, 1, 1).cuda(), p.std.view(1, 3, 1, 1).cuda(),
                         mask=hm.cuda()).cpu()
    nt = torch.get_num_threads()
    torch.set_num_threads(1)  # as the single-threaded fills of cdps_inproc / idea.py
    try:
        if how == "meanv":
            return torch.stack([fill_meanv_mask(a, m) for a, m in zip(x, h)])
        if how == "pix":
            out = x.clone()
            for j in range(len(x)):
                r, c = h[j].any(1).nonzero().flatten(), h[j].any(0).nonzero().flatten()
                y0, y1, x0, x1 = int(r[0]), int(r[-1]) + 1, int(c[0]), int(c[-1]) + 1
                blk = pixelate(x[j, :, y0:y1, x0:x1], 16)
                out[j, :, y0:y1, x0:x1] = torch.where(h[j, y0:y1, x0:x1], blk, x[j, :, y0:y1, x0:x1])
            return out
    finally:
        torch.set_num_threads(nt)
    raise ValueError(how)


# ---------------------------------------------------------------- feature extraction
def fast_get_mask(attn, P, tgt_area=2, top_percent=0.4, topk=ci.TOPK):
    """The repo's get_mask (extract_features_masks.py) step for step, with the per-cell work on Python lists
    instead of tensor indexing: same GPU top-k per image, same scan order, same search (including its quirk
    that every selected cell starts a search, so cells already reached add one-cell regions), same
    torch.argmax tie-breaking. Checked against the repo's function on every call (first 64 images)."""
    k = max(1, int(P * P * top_percent))
    out = torch.zeros(len(attn), P, P)
    nb = ((-1, 0), (1, 0), (0, -1), (0, 1))
    for n_img, w in enumerate(attn):
        idx = torch.topk(w.reshape(-1), k=k, sorted=False).indices.tolist()
        lab = [[0] * P for _ in range(P)]
        for i in idx:
            lab[i // P][i % P] = 1
        vis = [[0] * P for _ in range(P)]
        areas, seqs = [], []
        for i in range(P):
            for j in range(P):
                if lab[i][j] == 1:
                    q = [(i, j)]
                    vis[i][j] = 1
                    seq = [(i, j)]
                    h = 0
                    while h < len(q):
                        x, y = q[h]
                        h += 1
                        for dx, dy in nb:
                            nx, ny = x + dx, y + dy
                            if 0 <= nx < P and 0 <= ny < P and lab[nx][ny] == 1 and vis[nx][ny] == 0:
                                vis[nx][ny] = 1
                                q.append((nx, ny))
                                seq.append((nx, ny))
                    areas.append(len(seq))
                    seqs.append(seq)
        rec = torch.tensor(areas)
        m = [[0.0] * P for _ in range(P)]
        num_area, msum = 0, 0
        while num_area < tgt_area or msum < topk:
            num_area += 1
            mid = int(torch.argmax(rec))
            for x, y in seqs[mid]:
                if m[x][y] == 0:
                    msum += 1
                m[x][y] = 1.0
            rec[mid] = -1
        out[n_img] = torch.tensor(m)
    return out


def cdps_mask(attn, P, name):
    mask = fast_get_mask(attn, P)
    ref = ci.E["get_mask"](attn[:64], P, 2, 0.4, ci.TOPK, name)
    assert torch.equal(mask[:64], ref), f"{name}: fast mask differs from the repo's"
    return mask


def extract(p, n, batch, name, labels, ttr=None):
    """Repo extraction over in-memory batches. batch(s, e) -> (x, drop, sink) for images [s, e). ttr: a register-neuron
    dict to run every image with a test-time register."""
    removed = []
    p.vit._ttr = ttr

    class Feed:
        def __len__(self):
            return math.ceil(n / 32)

        def __iter__(self):
            for s in range(0, n, 32):
                x, drop, sink = batch(s, min(s + 32, n))
                p.vit._drop = drop.cuda() if drop is not None and drop.any() else None
                p.vit._sink = sink
                yield x, torch.zeros(len(x)), None
                if sink is not None:
                    removed.append(p.vit._sink_removed.cpu())
            p.vit._drop = None
            p.vit._sink = None

    feats, attn, glob = ci.E["extract_features_masks"](p.model, Feed(), "cuda", name)
    p.vit._ttr = None
    mask = cdps_mask(attn, p.n_patch, name)
    logits = ci.E["get_logits"](glob, p.prompts, "cuda", name).cpu()
    out = {"feats": feats.cpu().half(), "glob": glob.cpu().half(), "mask": mask, "text_logits": logits,
           "labels": torch.as_tensor(labels)}
    if removed:
        out["removed"] = torch.cat(removed)
    return out


def grid_batches(p, u8, idx, method, kind, area, seed):
    how, mode = SPEC[method]

    def batch(s, e):
        x = normalise(p, u8[s:e])
        h = masks(kind, area, idx[s:e], seed) if how is not None else None
        if how is not None:
            x = fill(p, how, x, h)
        drop = mask_cell_coverage(h, p.n_patch) > 0.5 if mode == "drop" else None
        sink = (2, 3.0, NOV["flat_cells"](x, p.n_patch)) if mode == "sink" else None
        return x, drop, sink
    return batch


def acc_only(r):
    return {k: v["cdps"] for k, v in r.items()}


# ---------------------------------------------------------------- stage: grid
def stage_grid():
    p = ci.Pipeline(args.model_cfg, args.dataset)
    test_ds = p.dataset_split("test")
    U = decoded(p, test_ds, f"{args.dataset}_test")
    ti, n = test_ds.indexes, len(test_ds)
    shot_sets = {s: p.dataset_split("train", 4, s) for s in SEEDS}
    SU = {s: decoded(p, d, f"{args.dataset}_fewshot4_seed{s}") for s, d in shot_sets.items()}
    clean = {}

    def ttr_of(method):
        return TTR.NEURONS[args.model_cfg] if SPEC[method][1] == "ttr" else None

    def clean_shots(seed, method):
        if (seed, method) not in clean:
            d = shot_sets[seed]
            clean[seed, method] = extract(p, len(d), grid_batches(p, SU[seed], d.indexes, method, None, None, None),
                                          f"shots_{method}", d.labels, ttr=ttr_of(method))
        return clean[seed, method]

    out = res.setdefault("grid", {})
    for cond in args.conds.split(","):
        kind, pct = cond.split("_")
        area = int(pct) / 100
        hid = None
        for method in args.methods.split(","):
            r = out.setdefault(cond, {}).setdefault(method, {"seeds": {}})
            need = [s for s in SEEDS if str(s) not in r["seeds"]]
            if not need:
                continue
            t0 = time.time()
            test = extract(p, n, grid_batches(p, U, ti, method, kind, area, 0), f"test_{cond}_{method}", test_ds.labels,
                           ttr=ttr_of(method))
            r["test_extract_s"] = round(time.time() - t0, 1)
            if "removed" in test:
                if hid is None:
                    hid = torch.cat([mask_cell_coverage(masks(kind, area, ti[s : s + 256], 0), p.n_patch) > 0.5
                                     for s in range(0, n, 256)])
                rem = test["removed"]
                r["removed_per_image"] = round(float(rem.sum(1).float().mean()), 2)
                r["removed_hidden_pct"] = round(float((rem & hid).sum() / rem.sum().clamp(min=1)) * 100, 1)
                r["hidden_found_pct"] = round(float((rem & hid).sum() / hid.sum()) * 100, 1)
            tm = ci.masked(test)
            for seed in need:
                d = shot_sets[seed]
                ck = "clean_mf" if method.startswith("mf_") else "ttr_clean" if method.startswith("ttr_") else "clean"
                a = ci.cdps(clean_shots(seed, ck), test, test_masked=tm)
                rs = extract(p, len(d), grid_batches(p, SU[seed], d.indexes, method, kind, area, 1), f"shots_{method}", d.labels,
                             ttr=ttr_of(method))
                b = ci.cdps(rs, test, test_masked=tm)
                r["seeds"][str(seed)] = {"a": a, "b": b}
                save()
                print(f"grid {cond} {method} seed {seed}: a {a['cdps']} b {b['cdps']}", flush=True)
                del rs
            del test, tm


# ---------------------------------------------------------------- stage: original resolution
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


class _OrigRes(torch.utils.data.Dataset):
    """Per photo: the 224 uint8 input after gray / black redaction of the original photo, the 224 box and the
    grown mask (every 224 pixel that changes when the hidden region is filled black, white or with 3 random
    fills, + 1 px margin), as swap_audit.py part B."""

    def __init__(self, files, boxes, tf, gray_rgb):
        self.files, self.boxes, self.tf, self.gray = files, boxes, tf, gray_rgb

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        img = Image.open(self.files[i]).convert("RGB")
        box = self.boxes[i]
        rows, cols = hidden_original(img, box)
        a = np.asarray(img)
        region = np.ix_(rows, cols)
        g = torch.Generator().manual_seed(5_000_000 + i)

        def redacted(kind):
            b = a.copy()
            if kind == "noise":
                b[region] = (torch.rand(int(rows.sum()), int(cols.sum()), 3, generator=g) * 255).byte().numpy()
            else:
                b[region] = {"black": 0, "white": 255, "gray": self.gray}[kind]
            return self.tf(Image.fromarray(b))

        base = self.tf(img)
        grown = box_mask(torch.tensor([box]), 224)[0, 0]
        for kind in ("black", "white", "noise", "noise", "noise"):
            grown |= (redacted(kind) != base).any(0)
        grown = F.max_pool2d(grown.float()[None, None], 3, stride=1, padding=1)[0, 0].bool()
        return redacted("gray"), redacted("black"), grown


def origres_data(p, ds, seed):
    """Built per run (about 7 resizes per photo on 4 workers); not cached, to spare the disk."""
    boxes = [occ_box(i, 224, 0.20, seed) for i in ds.indexes]
    gray_rgb = np.round(np.array(p.mean.tolist()) * 255).astype(np.uint8)  # CLIP mean colour in pixels
    loader = torch.utils.data.DataLoader(_OrigRes(list(ds.img_files), boxes, pre_u8(p), gray_rgb), batch_size=32, num_workers=4)
    gr, bl, gm = zip(*loader)
    return {"gray": torch.cat(gr), "black": torch.cat(bl), "grown": torch.cat(gm), "box": box_mask(torch.tensor(boxes), 224)[:, 0]}


def origres_batches(p, d, method):
    def batch(s, e):
        src = d["black"] if method == "black_orig" else d["gray"]
        x = normalise(p, src[s:e])
        if method in ("gray_orig", "black_orig"):
            return x, None, None
        h = (d["box"] if method == "ours_box" else d["grown"])[s:e]
        return fill(p, "meanv", x, h), mask_cell_coverage(h, p.n_patch) > 0.5, None
    return batch


def stage_origres():
    p = ci.Pipeline(args.model_cfg, args.dataset)
    test_ds = p.dataset_split("test")
    T = origres_data(p, test_ds, 0)
    shot_sets = {s: p.dataset_split("train", 4, s) for s in SEEDS}
    SD = {s: origres_data(p, d, 1) for s, d in shot_sets.items()}
    out = res.setdefault("origres", {})
    out["grown_area_pct"] = round(float(T["grown"].float().mean()) * 100, 2)
    out["box_area_pct"] = round(float(T["box"].float().mean()) * 100, 2)
    out["grown_cells_dropped_per_image"] = round(float((mask_cell_coverage(T["grown"], p.n_patch) > 0.5).sum(1).float().mean()), 2)
    out["box_cells_dropped_per_image"] = round(float((mask_cell_coverage(T["box"], p.n_patch) > 0.5).sum(1).float().mean()), 2)
    clean = {}
    for method in ("gray_orig", "black_orig", "ours_box", "ours_grown"):
        r = out.setdefault(method, {"seeds": {}})
        need = [s for s in SEEDS if str(s) not in r["seeds"]]
        if not need:
            continue
        test = extract(p, len(test_ds), origres_batches(p, T, method), f"test_{method}", test_ds.labels)
        tm = ci.masked(test)
        for seed in need:
            d = shot_sets[seed]
            if seed not in clean:
                su = decoded(p, d, f"{args.dataset}_fewshot4_seed{seed}")
                clean[seed] = extract(p, len(d), lambda s, e, su=su: (normalise(p, su[s:e]), None, None), "shots_clean", d.labels)
            a = ci.cdps(clean[seed], test, test_masked=tm)
            b = ci.cdps(extract(p, len(d), origres_batches(p, SD[seed], method), f"shots_{method}", d.labels), test, test_masked=tm)
            r["seeds"][str(seed)] = {"a": a, "b": b}
            save()
            print(f"origres {method} seed {seed}: a {a['cdps']} b {b['cdps']}", flush=True)
        del test, tm


# ---------------------------------------------------------------- stage: matched redaction positions
GRID_POS = [0, 31, 62, 93, 124]  # 5 x 5 grid of 100 px boxes (20% of 224), as exploration/gonogo6.py


def cdps_logits(shots, test_logits, test_masked):
    """The repo's CDPS (as cdps_inproc.cdps) returning the final logits and lambda for a subset of test images."""
    y = shots["labels"]
    n_cls = int(y.max()) + 1
    cls_idx = [np.flatnonzero(y.numpy() == c) for c in range(n_cls)]
    tr = ci.masked(shots)
    sup = ci.C["construct_cdps_feats"](tr, shots["glob"].float(), n_cls, 0.1, 5, y, ci.TOPK, class_indices=cls_idx)
    tr_pl = ci.C["compute_patch_logits"](tr, sup, n_cls, device="cuda", is_train=True, bsz=32, labels=y,
                                         fewshot=int(len(y) / n_cls), topk=ci.TOPK, class_indices=cls_idx)
    lam = float(ci.C["grid_search"](tr_pl, shots["text_logits"], y))
    te_pl = ci.C["compute_patch_logits"](test_masked, sup, n_cls, device="cuda", topk=ci.TOPK, bsz=32)
    return lam * test_logits + (1 - lam) * te_pl, round(lam, 2)


def stage_placement():
    """(c) labelled photos redacted at the test image's position: each test image's 20% box is snapped to the
    nearest point of a 5 x 5 grid; the test images of each grid point get their own CDPS, whose labelled photos
    are redacted at that point (the same method on both sides). (a) clean and (b) random-position labelled
    photos are the grid stage's square_20 results."""
    p = ci.Pipeline(args.model_cfg, args.dataset)
    test_ds = p.dataset_split("test")
    U = decoded(p, test_ds, f"{args.dataset}_test")
    ti, n = test_ds.indexes, len(test_ds)
    boxes = [occ_box(i, 224, 0.20, 0) for i in ti]
    side = boxes[0][2]
    assert side == 100
    group = torch.tensor([int(np.argmin([abs(b[0] - g) for g in GRID_POS])) * 5 + int(np.argmin([abs(b[1] - g) for g in GRID_POS]))
                          for b in boxes])
    out = res.setdefault("placement", {})
    for method in args.methods.split(","):
        r = out.setdefault(method, {"seeds": {}})
        need = [s for s in SEEDS if str(s) not in r["seeds"]]
        if not need:
            continue
        test = extract(p, n, grid_batches(p, U, ti, method, "square", 0.20, 0), f"test_{method}", test_ds.labels)
        tm = ci.masked(test)
        for seed in need:
            d = p.dataset_split("train", 4, seed)
            su = decoded(p, d, f"{args.dataset}_fewshot4_seed{seed}")
            pred = torch.full((n,), -1, dtype=torch.long)
            lams = {}
            for g in range(25):
                members = torch.nonzero(group == g).flatten()
                if len(members) == 0:
                    continue
                gb = (GRID_POS[g // 5], GRID_POS[g % 5], side)
                gmask = box_mask(torch.tensor([gb]), 224)[0, 0]
                how, mode = SPEC[method]

                def batch(s, e, su=su, gmask=gmask, how=how, mode=mode):
                    x = normalise(p, su[s:e])
                    h = gmask.expand(e - s, 224, 224)
                    x = fill(p, how, x, h.contiguous())
                    drop = mask_cell_coverage(h.contiguous(), p.n_patch) > 0.5 if mode == "drop" else None
                    return x, drop, None
                shots = extract(p, len(d), batch, f"shots_{method}_g{g}", d.labels)
                logits, lam = cdps_logits(shots, test["text_logits"][members], [tm[i] for i in members.tolist()])
                pred[members] = logits.argmax(-1)
                lams[g] = {"lambda": lam, "n": len(members)}
                del shots
            assert (pred >= 0).all()
            acc = round(float((pred == test["labels"]).float().mean()) * 100, 2)
            lv = [v["lambda"] for v in lams.values()]
            r["seeds"][str(seed)] = {"c": {"cdps": acc, "lambda_min": min(lv), "lambda_median": float(np.median(lv)),
                                           "lambda_max": max(lv), "groups": lams}}
            save()
            print(f"placement {method} seed {seed}: matched {acc}", flush=True)
        del test, tm


# ---------------------------------------------------------------- stage: mechanism (token norms, attention) incl. TTR
@torch.no_grad()
def stage_mech(n_img=500):
    """On n_img evenly spaced test images with a 20% square (seed 0 positions): for clean, gray, black, LaMa, and gray /
    black with a test-time register, the mean norm of hidden-region and visible patch tokens after every layer, and the
    share of the last layer's CLS attention on the hidden region (cells > 50% under the square; for clean, the same
    cells with nothing painted). Also the max patch-token norm in the last layer (the outlier size)."""
    p = ci.Pipeline(args.model_cfg, args.dataset)
    test_ds = p.dataset_split("test")
    idx = torch.linspace(0, len(test_ds) - 1, n_img).long()
    U = decoded(p, test_ds, f"{args.dataset}_test")[idx]
    ti = test_ds.indexes[idx.numpy()]
    nd = TTR.NEURONS.get(args.model_cfg)
    out = res.setdefault("mech", {})
    conds = [("clean", None, False), ("gray", "gray", False), ("black", "black", False), ("lama", "lama", False)]
    if nd:
        conds += [("ttr_clean", None, True), ("ttr_gray", "gray", True), ("ttr_black", "black", True)]
    for name, how, use_ttr in conds:
        nh, nv, att, mx = [], [], [], []
        for s in range(0, n_img, 32):
            x = normalise(p, U[s : s + 32])
            h = masks("square", 0.20, ti[s : s + 32], 0)
            if how is not None:
                x = fill(p, how, x, h)
            cells = (mask_cell_coverage(h, p.n_patch) > 0.5).cuda()
            _, layers, a = TTR.run_blocks(p.vit, x.cuda(), nd if use_ttr else None, record_all=True)
            norms = torch.stack([l_[:, 1:].norm(dim=-1) for l_ in layers], 1)  # B x L x P
            hm = cells[:, None, :].float()
            nh.append(((norms * hm).sum(-1) / hm.sum(-1).clamp(min=1)).cpu())
            nv.append(((norms * (1 - hm)).sum(-1) / (1 - hm).sum(-1).clamp(min=1)).cpu())
            a = a / a.sum(-1, keepdim=True)
            att.append((a * cells.float()).sum(-1).cpu())
            mx.append(norms[:, -1].max(-1).values.cpu())
        nh, nv = torch.cat(nh).mean(0), torch.cat(nv).mean(0)
        out[name] = {"norm_hidden": nh.tolist(), "norm_visible": nv.tolist(), "ratio": (nh / nv).tolist(),
                     "attn_share_hidden_last": round(float(torch.cat(att).mean()), 4),
                     "max_patch_norm_last": round(float(torch.cat(mx).mean()), 2)}
        save()
        print("mech", name, "ratio L2 %.2f  last-layer attention on hidden %.1f%%  max patch norm %.1f" % (
            out[name]["ratio"][1], out[name]["attn_share_hidden_last"] * 100, out[name]["max_patch_norm_last"]), flush=True)
    out["area_share_hidden"] = round(float((mask_cell_coverage(masks("square", 0.2, ti, 0), p.n_patch) > 0.5).float().mean()), 4)
    save()


# ---------------------------------------------------------------- stage: cost
def stage_cost(n_test=1024, reps=3):
    """Per pipeline: the fill, the model forward + CDPS's feature/attention read-out, and CDPS's attention mask
    (the repo's CPU code), each in ms per image (median of `reps` passes over n_test test images, batches of 32,
    inputs already in memory); peak GPU memory; then the labelled-photo preparation (extraction + CDPS's
    discriminative patch mining + the leave-one-out lambda search) for 4-shot seed 1."""
    p = ci.Pipeline(args.model_cfg, args.dataset)
    test_ds = p.dataset_split("test")
    U = decoded(p, test_ds, f"{args.dataset}_test")[:n_test]
    ti = test_ds.indexes[:n_test]
    out = res.setdefault("cost", {})
    out["gpu"] = torch.cuda.get_device_name()
    out["n_test"] = n_test

    def sync():
        torch.cuda.synchronize()
        return time.perf_counter()

    for method in ("clean", "gray", "black", "blur", "pix", "lama", "ours", "mf_gray"):
        how, mode = SPEC[method]
        runs = []
        for rep in range(reps + 1):  # the first pass warms up
            t_fill = t_model = 0.0
            torch.cuda.reset_peak_memory_stats()
            batches = []
            for s in range(0, n_test, 32):
                x = normalise(p, U[s : s + 32])
                h = masks("square", 0.20, ti[s : s + 32], 0)
                t = sync()
                if how is not None:
                    x = fill(p, how, x, h)
                drop = mask_cell_coverage(h, p.n_patch) > 0.5 if mode == "drop" else None
                sink = (2, 3.0, NOV["flat_cells"](x, p.n_patch)) if mode == "sink" else None
                t_fill += sync() - t
                batches.append((x, drop, sink))

            class Feed:
                def __len__(self):
                    return len(batches)

                def __iter__(self):
                    for x, drop, sink in batches:
                        p.vit._drop = drop.cuda() if drop is not None and drop.any() else None
                        p.vit._sink = sink
                        yield x, torch.zeros(len(x)), None
                    p.vit._drop = p.vit._sink = None

            t = sync()
            feats, attn, glob = ci.E["extract_features_masks"](p.model, Feed(), "cuda", "cost")
            t_model = sync() - t
            t = time.perf_counter()
            ci.E["get_mask"](attn, p.n_patch, 2, 0.4, ci.TOPK, "cost")
            t_mask = time.perf_counter() - t
            t = time.perf_counter()
            fast_get_mask(attn, p.n_patch)
            t_fast = time.perf_counter() - t
            if rep:
                runs.append((t_fill, t_model, t_mask, t_fast, torch.cuda.max_memory_allocated() / 2**20))
            del feats, attn, glob, batches
        med = np.median(np.array(runs), axis=0)
        out[method] = {"fill_ms": round(med[0] / n_test * 1000, 3), "model_ms": round(med[1] / n_test * 1000, 3),
                       "cdps_mask_ms": round(med[2] / n_test * 1000, 3), "cdps_mask_fast_ms": round(med[3] / n_test * 1000, 3),
                       "peak_gpu_mib": round(float(med[4]))}
        save()
        print("cost", method, out[method], flush=True)

    # labelled-photo preparation, 4-shot seed 1
    d = p.dataset_split("train", 4, 1)
    su = decoded(p, d, f"{args.dataset}_fewshot4_seed1")
    y = torch.as_tensor(d.labels)
    n_cls = int(y.max()) + 1
    cls_idx = [np.flatnonzero(y.numpy() == c) for c in range(n_cls)]
    prep = {}
    for method in ("clean", "gray", "lama", "ours"):
        ts = []
        for rep in range(reps):
            t = sync()
            sh = extract(p, len(d), grid_batches(p, su, d.indexes, method, "square", 0.20, 1), "cost_shots", d.labels)
            t_ext = sync() - t
            tr = ci.masked(sh)
            sup = ci.C["construct_cdps_feats"](tr, sh["glob"].float(), n_cls, 0.1, 5, y, ci.TOPK, class_indices=cls_idx)
            t_mine = sync() - t - t_ext
            pl = ci.C["compute_patch_logits"](tr, sup, n_cls, device="cuda", is_train=True, bsz=32, labels=y, fewshot=4,
                                              topk=ci.TOPK, class_indices=cls_idx)
            ci.C["grid_search"](pl, sh["text_logits"], y)
            t_lam = sync() - t - t_ext - t_mine
            ts.append((t_ext, t_mine, t_lam))
        med = np.median(np.array(ts), axis=0)
        prep[method] = {"n_photos": len(d), "extract_s": round(med[0], 2), "mining_s": round(med[1], 2),
                        "lambda_search_s": round(med[2], 2), "total_s": round(float(med.sum()), 2)}
        print("prep", method, prep[method], flush=True)
    out["labelled_photo_prep"] = prep
    save()


if __name__ == "__main__":
    t0 = time.time()
    {"grid": stage_grid, "origres": stage_origres, "cost": stage_cost, "placement": stage_placement, "mech": stage_mech}[args.stage]()
    print("done", round(time.time() - t0, 1), "s", flush=True)
