"""Real-world redaction test on the Unsafe2Safe release (Dinh & Jin, CVPR 2026; huggingface.co/datasets/minhdinh2/Unsafe2Safe,
mscoco_freeprompt/val2014: 10,000 COCO val2014 photos anonymised by an instruction-driven diffusion editor, 512x512).

Task: 4-shot CDPS on the main non-person object of each photo. Photos must contain at least one person; the label is
the non-person COCO category with the largest annotated area, kept when it covers >= 5% of the photo and at least twice
the next one; classes with >= 20 photos. Seeds 1-3 pick 4 labelled photos per class; the rest are test photos.

Every photo is first squashed to 512x512, as the Unsafe2Safe images are, so all conditions share one geometry:
  orig      the original photo
  u2s       the Unsafe2Safe anonymised photo (the whole image is regenerated; no mask exists)
  gray, black, blur, lama, ours, mf_gray
            the original with every COCO person (polygon or crowd region) hidden, as in main_eval.py; ours drops the
            patches > 50% covered by people and gives the rest of their hidden pixels the visible mean
a = labelled photos original, test photos changed; b = both changed. Stages: prep (labels + person masks, CPU),
eval (GPU). Run from the CDPS repo dir.
"""
import argparse
import json
import math
import os
import sys
from types import SimpleNamespace

import numpy as np
import torch
from PIL import Image, ImageDraw

HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument("stage", choices=["prep", "eval"])
ap.add_argument("--root", default=os.path.expanduser("~/cdps-work/u2s"))
ap.add_argument("--model_cfg", default="vitb16_openclip_laion2b")
ap.add_argument("--methods", default="orig,u2s,gray,black,blur,lama,ours,mf_gray")
ap.add_argument("--seeds", default="1,2,3")
ap.add_argument("--out", default=None)
args = ap.parse_args()
SEEDS = [int(s) for s in args.seeds.split(",")]
META = os.path.join(args.root, "meta.json")
MASKS = os.path.join(args.root, "person_masks_224.pt")


# ---------------------------------------------------------------- prep: labels and person masks (CPU)
def rle_decode(counts, h, w):
    """COCO uncompressed RLE (crowd regions): alternating runs of 0s and 1s, column-major."""
    flat = np.zeros(h * w, dtype=np.uint8)
    pos, val = 0, 0
    for c in counts:
        if val:
            flat[pos : pos + c] = 1
        pos += c
        val ^= 1
    return flat.reshape((w, h)).T


def person_mask(anns, w, h):
    m = Image.new("L", (w, h), 0)
    d = ImageDraw.Draw(m)
    extra = np.zeros((h, w), dtype=np.uint8)
    for a in anns:
        seg = a["segmentation"]
        if isinstance(seg, list):
            for poly in seg:
                if len(poly) >= 6:
                    d.polygon([(poly[i], poly[i + 1]) for i in range(0, len(poly), 2)], fill=255)
        elif isinstance(seg.get("counts"), list):
            extra |= rle_decode(seg["counts"], *seg["size"])
        else:
            raise ValueError("compressed RLE not expected in instances_val2014 person crowds")
    return np.maximum(np.asarray(m) > 0, extra > 0)


def stage_prep():
    inst = json.load(open(os.path.join(args.root, "annotations", "instances_val2014.json")))
    cats = {c["id"]: c["name"] for c in inst["categories"]}
    released = {n.strip() for n in open(os.path.join(args.root, "edited_names.txt"))}
    imgs = {i["id"]: i for i in inst["images"] if i["file_name"] in released}
    anns = {}
    for a in inst["annotations"]:
        if a["image_id"] in imgs:
            anns.setdefault(a["image_id"], []).append(a)
    rows = []
    for iid, im in imgs.items():
        al = anns.get(iid, [])
        people = [a for a in al if a["category_id"] == 1]
        if not people:
            continue
        area = {}
        for a in al:
            if a["category_id"] != 1:
                area[a["category_id"]] = area.get(a["category_id"], 0.0) + a["area"]
        if not area:
            continue
        top = sorted(area.items(), key=lambda kv: -kv[1])
        total = im["width"] * im["height"]
        if top[0][1] < 0.05 * total or (len(top) > 1 and top[0][1] < 2 * top[1][1]):
            continue
        rows.append({"file": im["file_name"], "id": iid, "cat": cats[top[0][0]], "w": im["width"], "h": im["height"]})
    counts = {}
    for r in rows:
        counts[r["cat"]] = counts.get(r["cat"], 0) + 1
    classes = sorted(c for c, n in counts.items() if n >= 20)
    rows = sorted([r for r in rows if r["cat"] in classes], key=lambda r: r["file"])
    for r in rows:
        r["label"] = classes.index(r["cat"])
    masks = []
    for r in rows:
        m = person_mask([a for a in anns[r["id"]] if a["category_id"] == 1], r["w"], r["h"])
        # the photo is squashed to 512 and then resized to 224 (a square stays square): squash the mask straight to
        # 224; a pixel counts as hidden if any person pixel lands in it
        m224 = np.asarray(Image.fromarray(m.astype(np.uint8) * 255).resize((224, 224), Image.BILINEAR)) > 0
        r["person_pct"] = round(float(m224.mean()) * 100, 2)
        masks.append(torch.from_numpy(m224))
    torch.save(torch.stack(masks), MASKS)
    json.dump({"classes": classes, "rows": rows}, open(META, "w"))
    print(f"{len(rows)} photos, {len(classes)} classes; person share of the image: median "
          f"{np.median([r['person_pct'] for r in rows]):.1f}%", flush=True)
    print({c: counts[c] for c in classes}, flush=True)
    print("done", flush=True)


# ---------------------------------------------------------------- eval (GPU)
def stage_eval():
    sys.argv = ["main_eval.py", "grid", "--out", args.out + ".unused"]  # main_eval parses its args on import
    sys.path.insert(0, HERE)
    import main_eval as M
    ci = M.ci
    import utils
    from utils import get_models, get_prompts

    meta = json.load(open(META))
    classes, rows = meta["classes"], meta["rows"]
    hid = torch.load(MASKS)
    y_all = torch.tensor([r["label"] for r in rows])

    # CDPS pipeline with our class names (prompt "a photo of a {}.", as the repo uses for Caltech101); keys "0".."N-1"
    # as in the repo's *_names.json (its get_text_features rebuilds them in numeric order)
    utils.TEMPLATES_DIC["coco_u2s"] = ["a photo of a {}."]
    p = SimpleNamespace()
    p.model, p.pre, tok = get_models(SimpleNamespace(model_cfg=args.model_cfg, device="cuda"))
    p.model.eval()
    p.vit = p.model.visual
    p.vit.transformer.record_all_layers = False
    p.n_patch = 14
    norm = next(t for t in p.pre.transforms if type(t).__name__ == "Normalize")
    p.mean, p.std = torch.tensor(norm.mean), torch.tensor(norm.std)
    metrics = {str(i): {"name": c, "alternates": {c: 1}} for i, c in enumerate(classes)}
    p.prompts = get_prompts(SimpleNamespace(dataset="coco_u2s", prompt_name="alternates", metrics=metrics), tok, p.model)
    _lama = {}
    p.lama = lambda: _lama.setdefault("m", torch.jit.load(os.path.expanduser("~/cdps-work/models/lama/big-lama.pt"), map_location="cuda").eval())

    # decoded inputs (uint8, 224): original squashed to 512, and the Unsafe2Safe image
    tf = M.pre_u8(p)

    def decode(folder, squash):
        def load(f):
            im = Image.open(os.path.join(args.root, folder, f)).convert("RGB")
            return tf(im.resize((512, 512), Image.BICUBIC) if squash else im)
        cache = os.path.join(M.CACHE, f"u2s_{folder}.pt")
        if os.path.exists(cache):
            d = torch.load(cache)
            assert d["files"] == [r["file"] for r in rows]
            return d["u8"]

        class D(torch.utils.data.Dataset):
            def __len__(self):
                return len(rows)

            def __getitem__(self, i):
                return load(rows[i]["file"])
        u8 = torch.cat(list(torch.utils.data.DataLoader(D(), batch_size=64, num_workers=4)))
        torch.save({"files": [r["file"] for r in rows], "u8": u8}, cache)
        return u8

    U = {"orig": decode("original", True), "u2s": decode("edited", False)}

    def batches(idx, method):
        how, mode = (None, None) if method in ("orig", "u2s") else M.SPEC[method]
        src = U["u2s"] if method == "u2s" else U["orig"]

        def batch(s, e):
            j = idx[s:e]
            x = M.normalise(p, src[j])
            h = hid[j]
            if how is not None:
                x = M.fill(p, how, x, h)
            drop = M.mask_cell_coverage(h, p.n_patch) > 0.5 if mode == "drop" else None
            sink = (2, 3.0, M.NOV["flat_cells"](x, p.n_patch)) if mode == "sink" else None
            return x, drop, sink
        return batch

    res = json.load(open(args.out)) if os.path.exists(args.out) else {}
    res.update({"model_cfg": args.model_cfg, "classes": classes, "n_photos": len(rows),
                "person_pct_median": float(np.median([r["person_pct"] for r in rows]))})
    out = res.setdefault("methods", {})

    def save():
        tmp = args.out + ".tmp"
        json.dump(res, open(tmp, "w"), indent=1)
        os.replace(tmp, args.out)

    splits = {}
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        shot = np.concatenate([rng.choice(np.flatnonzero(y_all.numpy() == c), 4, replace=False) for c in range(len(classes))])
        test = np.setdiff1d(np.arange(len(rows)), shot)
        splits[seed] = (torch.as_tensor(shot), torch.as_tensor(test))
    clean_shots = {}
    for method in args.methods.split(","):
        r = out.setdefault(method, {"seeds": {}})
        for seed in SEEDS:
            if str(seed) in r["seeds"]:
                continue
            si, ti = splits[seed]
            test = M.extract(p, len(ti), batches(ti, method), f"test_{method}", y_all[ti].numpy())
            tm = ci.masked(test)
            key = "mf" if method.startswith("mf_") else "plain"
            if (seed, key) not in clean_shots:
                clean_shots[seed, key] = M.extract(p, len(si), batches(si, "clean_mf" if key == "mf" else "orig"),
                                                   "shots_orig", y_all[si].numpy())
            a = ci.cdps(clean_shots[seed, key], test, test_masked=tm)
            b = ci.cdps(M.extract(p, len(si), batches(si, method), f"shots_{method}", y_all[si].numpy()), test, test_masked=tm)
            r["seeds"][str(seed)] = {"a": a, "b": b, "n_test": len(ti)}
            save()
            print(f"u2s {method} seed {seed}: a {a['cdps']} b {b['cdps']} (text only {a['text_only']})", flush=True)
            del test, tm
    print("done", flush=True)


if __name__ == "__main__":
    {"prep": stage_prep, "eval": stage_eval}[args.stage]()
