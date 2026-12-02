"""One photo through the whole pipeline, step by step.

The same photo is classified five ways: clean; with a gray box; with a black box; with our fix (cells more than
50% hidden are dropped before the transformer); and with the mask-free fix (painted cells found without the mask
after layer 2). The script prints what happens at every step and saves one picture per step.

It calls exactly the functions the experiments use (src/occlusion.py, src/cdps_inproc.py, experiments/maskfree_fix.py
and the authors' CDPS code), so what it shows on one photo is what produced the report's numbers. The box is the
one the benchmark uses for this photo (test positions, seed 0); the labelled photos are clean (setting a).

Run from the authors' CDPS folder (datasets and weights prepared), for example:
  cd CDPS
  python /path/to/ADL-Project/demo/pipeline_demo.py --dataset stanford_cars --index 8 --out demo_out
  python /path/to/ADL-Project/demo/pipeline_demo.py --dataset stanford_cars --find 300
         (lists photos where clean is right, gray is wrong and ours is right)
About 30 s on an RTX 3090.
"""
import argparse
import contextlib
import io
import json
import os
import sys
import time

import numpy as np
import torch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
import cdps_inproc as ci  # noqa: E402  (loads the authors' functions and installs our token drop)
import CDPS_clip.transformer  # noqa: E402
from occlusion import apply_fill, cell_overlap, occ_box  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model_cfg", default="vitb16_openclip_laion2b")
ap.add_argument("--dataset", default="stanford_cars")
ap.add_argument("--index", type=int, default=8, help="test photo number")
ap.add_argument("--area", type=float, default=0.2, help="share of the photo hidden by the box")
ap.add_argument("--shot_seed", type=int, default=1, help="which 4 labelled photos per class")
ap.add_argument("--out", default="demo_out")
ap.add_argument("--find", type=int, default=0, help="instead: scan this many photos from --index for good examples")
args = ap.parse_args()

# The mask-free fix (experiments/maskfree_fix.py), installed on top of our token drop as experiments/main_eval.py does.
NOV = ci.repo_functions(os.path.join(HERE, "..", "experiments", "maskfree_fix.py"))
_prev_forward = CDPS_clip.transformer.VisionTransformer.forward


def _forward(self, x):
    sink = getattr(self, "_sink", None)
    return NOV["forward_sinkdrop"](self, x, *sink) if sink is not None else _prev_forward(self, x)


CDPS_clip.transformer.VisionTransformer.forward = _forward


@contextlib.contextmanager
def quiet():
    """Hide the authors' progress bars and prints."""
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        yield


def step(n, title, *lines):
    print(f"\n=== Step {n}: {title}")
    for line in lines:
        print("   " + line)


# ------------------------------------------------------------------ step 1: model and class names
t_start = time.time()
with quiet():
    p = ci.Pipeline(args.model_cfg, args.dataset)
P = p.n_patch
PS = 224 // P
names_json = json.load(open(os.path.join("meta_data", args.dataset, f"{args.dataset}_names.json")))
names = [names_json[str(i)]["name"] for i in range(len(names_json))]
N_CLS = len(names)
if args.find == 0:
    step(1, "Load CLIP and the class names",
         f"backbone {args.model_cfg}: the photo is cut into a {P} x {P} grid of {PS} x {PS}-pixel patches = {P * P} tokens",
         f"{args.dataset}: {N_CLS} classes; each class name becomes a text feature (CLIP's text encoder)")

# ------------------------------------------------------------------ step 2: labelled photos -> representative patches, lambda
with quiet():
    shots_ds = p.dataset_split("train", 4, args.shot_seed)
    shots = p.extract(shots_ds, "labelled photos", half=True)
    y = shots["labels"]
    cls_idx = [np.flatnonzero(y.numpy() == c) for c in range(N_CLS)]
    shots_masked = ci.masked(shots)  # each photo keeps only its CDPS candidate patches
    support = ci.C["construct_cdps_feats"](shots_masked, shots["glob"].float(), N_CLS, 0.1, 5, y, ci.TOPK,
                                           class_indices=cls_idx)
    loo = ci.C["compute_patch_logits"](shots_masked, support, N_CLS, device="cuda", is_train=True, bsz=32, labels=y,
                                       fewshot=4, topk=ci.TOPK, class_indices=cls_idx)
    lam = float(ci.C["grid_search"](loo, shots["text_logits"], y))
if args.find == 0:
    step(2, "Labelled photos (4 per class, clean) -> representative patches and lambda",
         f"{len(y)} labelled photos. For each one CDPS keeps its candidate patches (high last-layer attention),",
         f"then scores them: similar to the same class's other photos, unlike the 5 most confusable classes.",
         f"The best {ci.TOPK} per photo are the representative patches: {support.shape[1]} per class.",
         f"lambda = {lam:.1f} (leave-one-out on the labelled photos): final = {lam:.1f} x text score + "
         f"{1 - lam:.1f} x patch score")

# ------------------------------------------------------------------ the five ways to classify one photo
test_ds = p.dataset_split("test")


def photo(i):
    x = test_ds.get_img(i)  # normalised exactly as the authors' loader does
    label = int(test_ds.labels[test_ds.indexes[i]])
    box = occ_box(test_ds.indexes[i], 224, args.area, 0)  # the benchmark's box for this photo
    cov = cell_overlap(torch.tensor([box]), 224, P)[0]  # share of each cell under the box
    return x, label, box, cov


def conditions(x, box, cov):
    gray = apply_fill(x, box, "gray", p.mean, p.std)
    hidden = cov > 0.5
    return {
        "clean": (x, None, None),
        "gray box": (gray, None, None),
        "black box": (apply_fill(x, box, "black", p.mean, p.std), None, None),
        # ours: hidden pixels of kept cells get the visible mean; cells > 50% hidden are dropped
        "ours (drop)": (apply_fill(x, box, "meanv", p.mean, p.std), hidden, None),
        # mask-free: gray photo, no mask; after layer 2 remove flat cells and tokens > 3x the median size
        "mask-free fix": (gray, None, (2, 3.0, NOV["flat_cells"](gray[None], P))),
    }


def classify(x, drop, sink, measure=True):
    vit, tr = p.vit, p.vit.transformer
    r = {}
    if measure and sink is None:
        # extra pass, only to measure token sizes after layer 2 (CDPS itself does not need this)
        tr.record_all_layers = True
        vit._drop = drop[None].cuda() if drop is not None else None
        with torch.inference_mode():
            vit(x[None].cuda())
        r["norm2"] = tr.feats_each_layer[1][0, 1:].norm(dim=-1).float().cpu()  # dropped cells are 0
        tr.feats_each_layer.clear()
        tr.attn_each_layer.clear()
        tr.record_all_layers = False
    # the authors' extraction, exactly as in the benchmark
    vit._drop = drop[None].cuda() if drop is not None else None
    vit._sink = sink
    with quiet():
        feats, attn, glob = ci.E["extract_features_masks"](p.model, [(x[None], torch.zeros(1), None)], "cuda", "photo")
        r["removed"] = vit._sink_removed[0].cpu() if sink is not None else drop
        vit._drop = vit._sink = None
        r["mask"] = ci.E["get_mask"](attn, P, 2, 0.4, ci.TOPK, "photo")[0]  # CDPS candidate patches
        r["text"] = ci.E["get_logits"](glob, p.prompts, "cuda", "photo").cpu()[0]
        test = {"feats": feats.cpu().half(), "mask": r["mask"][None]}
        r["patch"] = ci.C["compute_patch_logits"](ci.masked(test), support, N_CLS, device="cuda", topk=ci.TOPK, bsz=32)[0]
    r["attn"] = attn[0].float().cpu()  # last-layer CLS attention; -1 at removed cells
    r["final"] = lam * r["text"] + (1 - lam) * r["patch"]
    return r


# ------------------------------------------------------------------ --find: list photos worth showing
if args.find:
    print(f"photos {args.index}..{args.index + args.find - 1}: clean right, gray wrong, ours right")
    hits = []
    for i in range(args.index, min(args.index + args.find, len(test_ds))):
        x, label, box, cov = photo(i)
        cond = conditions(x, box, cov)
        pred = {k: int(classify(*cond[k], measure=False)["final"].argmax()) for k in ("clean", "gray box", "ours (drop)")}
        if pred["clean"] == label and pred["gray box"] != label and pred["ours (drop)"] == label:
            mf = int(classify(*cond["mask-free fix"], measure=False)["final"].argmax())
            hits.append(i)
            print(f"  --index {i}: {names[label]}  (gray says {names[pred['gray box']]}; mask-free fix "
                  f"{'right' if mf == label else 'wrong'})", flush=True)
    print(f"{len(hits)} of {min(args.find, len(test_ds) - args.index)} photos; {time.time() - t_start:.0f} s")
    sys.exit(0)

# ------------------------------------------------------------------ step 3: the test photo and its box
x, label, box, cov = photo(args.index)
hidden = cov > 0.5
partly = (cov > 0) & ~hidden
step(3, f"Test photo {args.index}: a '{names[label]}'",
     f"box: top-left (row {box[0]}, col {box[1]}), {box[2]} x {box[2]} px = {box[2] ** 2 / 224 ** 2:.0%} of the photo",
     f"cells touched by the box: {int((cov > 0).sum())} of {P * P}; more than 50% hidden: {int(hidden.sum())} "
     f"(ours drops these); partly hidden, kept: {int(partly.sum())} (their hidden pixels get the visible mean)")

cond = conditions(x, box, cov)
res = {k: classify(*v) for k, v in cond.items()}

# ------------------------------------------------------------------ step 4: what the fills do inside CLIP
def norm_ratio(r):
    n = r.get("norm2")
    if n is None:
        return None
    vis = n[~hidden].mean()
    return float(n[hidden].mean() / vis) if (n[hidden] > 0).all() else None


def attn_share(r):
    a = r["attn"].clamp(min=0)
    return float(a[hidden].sum() / a.sum())


lines = []
for k, r in res.items():
    nr = norm_ratio(r)
    rm = r["removed"]
    extra = ""
    if k == "ours (drop)":
        extra = f"; {int(rm.sum())} tokens dropped before layer 1"
    if k == "mask-free fix":
        extra = (f"; removed {int(rm.sum())} tokens after layer 2, {int((rm & hidden).sum())} of them in the box "
                 f"(box has {int(hidden.sum())})")
    lines.append(f"{k:14s} token size in the box after layer 2: "
                 f"{'  -  ' if nr is None else f'{nr:4.1f}x'} the visible tokens{extra}")
step(4, "What each fill does inside CLIP (after layer 2)", *lines,
     "Gray is 0 after CLIP's normalisation, so its patches carry only their position; on ViT-B/16 they grow huge.")

lines = [f"{k:14s} {attn_share(r):5.1%} of the last layer's CLS attention lands on the box "
         f"(the box is {float(hidden.float().mean()):.0%} of the cells)" for k, r in res.items()]
step(5, "Where the model looks (last-layer CLS attention)", *lines)

lines = [f"{k:14s} {int((r['mask'].flatten().bool() & hidden).sum()):2d} of its {int(r['mask'].sum())} candidate "
         f"patches are in the box" for k, r in res.items()]
step(6, "CDPS picks candidate patches (top 40% attention, largest connected regions)", *lines,
     "Each candidate is compared with every class's representative patches -> patch score per class.")

lines = []
for k, r in res.items():
    pred = int(r["final"].argmax())
    rank = int((r["final"] > r["final"][label]).sum()) + 1
    lines.append(f"{k:14s} text says {names[int(r['text'].argmax())][:28]:28s} patches say "
                 f"{names[int(r['patch'].argmax())][:28]:28s} -> final: {names[pred][:28]:28s} "
                 f"{'RIGHT' if pred == label else 'wrong'} (true class ranked {rank})")
step(7, f"Scores: final = {lam:.1f} x text + {1 - lam:.1f} x patch, highest class wins", *lines,
     "(scores are softmax over all classes, so they sit near 1/N; only their order matters)")

# ------------------------------------------------------------------ pictures
os.makedirs(args.out, exist_ok=True)
MEAN, STD = p.mean.view(3, 1, 1), p.std.view(3, 1, 1)


def rgb(t):
    return (t * STD + MEAN).clamp(0, 1).permute(1, 2, 0).numpy()


def outline(ax):
    ax.add_patch(Rectangle((box[1] - 0.5, box[0] - 0.5), box[2], box[2], fill=False, ec="red", lw=1.5))


def cells(ax, which, **kw):
    for c in torch.nonzero(which.flatten()).flatten().tolist():
        ax.add_patch(Rectangle((c % P * PS - 0.5, c // P * PS - 0.5), PS, PS, **kw))


def grid(v):
    return v.view(P, P).numpy().repeat(PS, 0).repeat(PS, 1)


def panel_input(ax, k):
    ax.imshow(rgb(cond[k][0]))
    rm = res[k]["removed"]
    if rm is not None:
        cells(ax, rm, fill=False, ec="white", hatch="////", lw=0.3)
    ax.set_title(k)


def panel_norm(ax, k, vmax):
    mf = k == "mask-free fix"
    n = res["gray box" if mf else k]["norm2"]  # the mask-free fix sees the gray photo's layer-2 tokens
    g = grid(n).astype(float)
    g[g == 0] = np.nan  # dropped tokens do not exist
    ax.set_facecolor("#ddd")
    ax.imshow(g, cmap="magma", vmin=0, vmax=vmax)
    if mf:
        cells(ax, res[k]["removed"], fill=False, ec="cyan", hatch="////", lw=0.3)
        ax.set_title(f"mask-free: removes {int(res[k]['removed'].sum())} tokens")
    else:
        nr = norm_ratio(res[k])
        ax.set_title(f"{k}: box tokens {'dropped' if nr is None else f'{nr:.1f}x'}")
    outline(ax)


def panel_attn(ax, k):
    a = res[k]["attn"].clone()
    a[a < 0] = float("nan")
    ax.imshow(rgb(cond[k][0]))
    # a few background tokens take very high attention; cap the colour at the 95th percentile so the rest is visible
    ax.imshow(grid(a), cmap="jet", alpha=0.55, vmin=0, vmax=float(np.nanquantile(a.numpy(), 0.95)))
    outline(ax)
    ax.set_title(f"{k}: {attn_share(res[k]):.0%} on box")


def panel_cdps(ax, k):
    ax.imshow(rgb(cond[k][0]) * 0.45)
    m = res[k]["mask"].flatten().bool()
    cells(ax, m, fill=True, fc=(1, 1, 0, 0.45), ec="yellow", lw=0.6)
    outline(ax)
    ax.set_title(f"{k}: {int((m & hidden).sum())}/{int(m.sum())} in box")


def panel_pred(ax, k):
    r = res[k]
    pred = int(r["final"].argmax())
    top = r["final"].topk(3).indices.tolist()
    txt = "\n".join(f"{j + 1}. {names[c][:30]}" for j, c in enumerate(top))
    ax.text(0.02, 0.95, f"{'RIGHT' if pred == label else 'WRONG'}\n\n{txt}", va="top", ha="left", fontsize=9,
            color="green" if pred == label else "red", transform=ax.transAxes, family="monospace")
    ax.set_title(f"{k}: prediction")


def no_ticks(axes):
    for a in np.atleast_1d(axes).flatten():
        a.set_xticks([])
        a.set_yticks([])


K = list(res)
vmax = max(float(r["norm2"].max()) for r in res.values() if r.get("norm2") is not None)
panels = [("1_photo_box_and_fills", "Inputs (hatched = tokens removed)", panel_input),
          ("2_token_size_layer2", "Token size after layer 2 (same colour scale)", lambda a, k: panel_norm(a, k, vmax)),
          ("3_attention_last_layer", "Last-layer CLS attention", panel_attn),
          ("4_cdps_candidate_patches", "CDPS candidate patches (yellow)", panel_cdps),
          ("5_prediction", f"Final = {lam:.1f} x text + {1 - lam:.1f} x patch: top 3", panel_pred)]
for fname, title, fn in panels:
    fig, axes = plt.subplots(1, len(K), figsize=(3.2 * len(K), 3.6))
    for a, k in zip(axes, K):
        fn(a, k)
    no_ticks(axes)
    fig.suptitle(f"{title} - photo {args.index}, true class: {names[label]}")
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, f"{fname}.png"), dpi=120)
    plt.close(fig)

fig, axes = plt.subplots(len(K), len(panels), figsize=(3.1 * len(panels), 3.1 * len(K)))
for row, k in enumerate(K):
    for col, (_, _, fn) in enumerate(panels):
        fn(axes[row, col], k)
no_ticks(axes)
fig.suptitle(f"Photo {args.index}, true class: {names[label]} ({args.model_cfg}, {args.area:.0%} box)")
fig.tight_layout()
fig.savefig(os.path.join(args.out, "0_overview.png"), dpi=110)
plt.close(fig)

# the true class's representative patches on its 4 labelled photos (found back by exact feature match)
fig, axes = plt.subplots(1, len(cls_idx[label]), figsize=(3.2 * len(cls_idx[label]), 3.6))
for j, (a, idx) in enumerate(zip(np.atleast_1d(axes), cls_idx[label])):
    rep = support[label, j * ci.TOPK : (j + 1) * ci.TOPK].float()
    sim = shots["feats"][idx].float() @ rep.T  # (P*P, TOPK)
    assert bool((sim.max(0).values > 0.999).all()), "representative patch not found back"
    pos = torch.zeros(P * P, dtype=torch.bool)
    pos[sim.argmax(0)] = True
    a.imshow(rgb(shots_ds.get_img(int(idx))) * 0.45)
    cells(a, pos, fill=True, fc=(0, 1, 1, 0.45), ec="cyan", lw=0.6)
    a.set_title(f"labelled photo {j + 1}")
no_ticks(axes)
fig.suptitle(f"Representative patches of '{names[label]}' ({ci.TOPK} per labelled photo)")
fig.tight_layout()
fig.savefig(os.path.join(args.out, "6_representative_patches.png"), dpi=120)
plt.close(fig)

print(f"\nPictures in {os.path.abspath(args.out)}: 0_overview.png (everything), 1-5 one step each, "
      f"6 the true class's representative patches.  {time.time() - t_start:.0f} s")
