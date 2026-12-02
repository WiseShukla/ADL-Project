"""In-process CDPS pipeline shared by baselines.py and idea.py.

Uses the repo's own functions (extract_features_masks, get_mask, get_logits, construct_cdps_feats,
compute_patch_logits with the einsum fix, grid_search), loaded from the unmodified files, with batches
of 32 in order, exactly as extract_features_masks.py + cdps_classification.py do (verified bit for bit
against the run_cdps.py harness in gonogo6). Must be imported with the CDPS repo dir as the cwd.
"""
import ast
import json
import math
import os
import sys
from types import SimpleNamespace

import numpy as np
import torch

sys.path.insert(0, os.getcwd())
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import CDPS_clip.transformer  # noqa: E402
from DatasetWarp import WarpDataset  # noqa: E402
from occlusion import apply_fill, cell_overlap, install_token_drop, lama_fill  # noqa: E402
import utils  # noqa: E402
from utils import get_models, get_prompts  # noqa: E402

# patches CDPS keeps per image (repo default 20, made for the 14x14 grid of ViT-B/16). On ViT-B/32 (7x7 = 49 patches)
# the repo's get_mask never reaches 20 and loops forever, so runs there set CDPS_TOPK=5 (the same ~10% of the image).
TOPK = int(os.environ.get("CDPS_TOPK", 20))
FIXED_META = os.path.expanduser("~/cdps-work/meta_fixed")
# OpenAI's CLIP weights were trained with QuickGELU; the repo maps them to the plain GELU config, which
# CDPS_clip only warns about. Use the matching config (in memory; the repo file is unchanged).
utils.OPENCLIP_MODEL_DIC["openai"]["vitb16"] = ("openai", "ViT-B-16-quickgelu")


def repo_functions(path, replace=(), extra=None):
    """Definitions (imports + functions) of a repo script, without running its main body."""
    src = open(path).read()
    for old, new in replace:
        assert old in src, old
        src = src.replace(old, new)
    tree = ast.parse(src)
    tree.body = [n for n in tree.body if isinstance(n, (ast.Import, ast.ImportFrom, ast.FunctionDef))]
    g = dict(extra or {})
    exec(compile(tree, path, "exec"), g)
    return g


E = repo_functions("extract_features_masks.py", extra={"args": SimpleNamespace(topk=TOPK)})
C = repo_functions("cdps_classification.py", replace=[(
    "sim = (concat_feats * disc_feats).sum(dim=-1)",
    "sim = torch.einsum('nd,ckd->nck', concat_feats[:, 0, 0], disc_feats[0])")])
install_token_drop(CDPS_clip.transformer.VisionTransformer)


class Pipeline:
    def __init__(self, model_cfg, dataset):
        self.model_cfg, self.dataset = model_cfg, dataset
        margs = SimpleNamespace(model_cfg=model_cfg, device="cuda")
        self.model, self.pre, tok = get_models(margs)
        self.model.eval()
        self.vit = self.model.visual
        self.vit.transformer.record_all_layers = False  # as extract_features_masks.py
        self.n_patch = 224 // self.vit.conv1.kernel_size[0]  # 14 for ViT-B/16, 16 for ViT-L/14
        norm = next(t for t in self.pre.transforms if type(t).__name__ == "Normalize")
        self.mean, self.std = torch.tensor(norm.mean), torch.tensor(norm.std)
        metrics = json.load(open(os.path.join("meta_data", dataset, f"{dataset}_names.json")))
        self.prompts = get_prompts(SimpleNamespace(dataset=dataset, prompt_name="alternates", metrics=metrics), tok, self.model)
        t = torch.stack([self.prompts[k]["mean"] for k in self.prompts]).float()
        self.text = (t / t.norm(dim=-1, keepdim=True)).cuda()

    def dataset_split(self, split, shot=-1, seed=1):
        # The repo's fgvc-aircraft/fewshot2_seed1.txt has 3 fields per line (path label 1) and another path
        # prefix, which DatasetWarp cannot parse. A corrected copy (same images, order and labels; the third
        # field is always 1) lives in ~/cdps-work/meta_fixed and is used for that split only.
        root = "meta_data"
        fixed = os.path.join(FIXED_META, self.dataset, f"fewshot{shot}_seed{seed}.txt")
        if split == "train" and os.path.exists(fixed):
            root = FIXED_META
        return WarpDataset(root, self.dataset, self.pre, split=split, fewshot=shot, seed=seed)

    def extract(self, ds, name, boxes=None, fill=None, drop_thresh=None, half=False):
        """Features of a split, in order, batches of 32. Optional redaction on the boxes: `fill` (CPU fills
        one thread as in the dataloader workers; 'lama' on the GPU; 'constok' = hidden pixels of edge cells
        get the visible mean and cells > 50% covered become zero tokens, i.e. the token is replaced
        instead of deleted) and token drop of cells covered > drop_thresh. half=True rounds features to
        fp16 as run_cdps.py --save_half/--half did (the pilot numbers)."""
        # 4 workers: each is a forked copy of this process; 8 helped exhaust RAM on the shared machine
        loader = torch.utils.data.DataLoader(ds, batch_size=32, num_workers=4)
        pipe = self

        class Feed:
            def __len__(self):
                return math.ceil(len(ds) / 32)

            def __iter__(self):
                s = 0
                for x, _, _ in loader:
                    b = None if boxes is None else boxes[s : s + len(x)]
                    if b is not None and fill == "lama":
                        x = lama_fill(pipe.lama(), x.cuda(), b.cuda(), pipe.mean.view(1, 3, 1, 1).cuda(),
                                      pipe.std.view(1, 3, 1, 1).cuda()).cpu()
                    elif b is not None and fill is not None:
                        nt = torch.get_num_threads()
                        torch.set_num_threads(1)
                        f = "meanv" if fill == "constok" else fill
                        x = torch.stack([apply_fill(img, bb.tolist(), f, pipe.mean, pipe.std) for img, bb in zip(x, b)])
                        torch.set_num_threads(nt)
                        if fill == "constok":  # CLIP's patch layer has no bias: a zero cell is a zero token
                            cells = (cell_overlap(b, 224, pipe.n_patch) > 0.5).view(-1, 1, pipe.n_patch, pipe.n_patch)
                            ps = 224 // pipe.n_patch
                            pix = cells.repeat_interleave(ps, 2).repeat_interleave(ps, 3)
                            x = torch.where(pix, torch.zeros(()), x)
                    drop = None
                    if b is not None and drop_thresh is not None:
                        drop = cell_overlap(b, 224, pipe.n_patch) > drop_thresh
                    pipe.vit._drop = drop.cuda() if drop is not None and drop.any() else None
                    yield x, torch.zeros(len(x)), None
                    s += len(x)
                pipe.vit._drop = None

        feats, attn, glob = E["extract_features_masks"](self.model, Feed(), "cuda", name)
        mask = E["get_mask"](attn, self.n_patch, 2, 0.4, TOPK, name)
        logits = E["get_logits"](glob, self.prompts, "cuda", name).cpu()
        feats, glob = feats.cpu(), glob.cpu()
        if half:  # kept as fp16 in RAM (half the memory); every consumer converts with .float()
            feats, glob = feats.half(), glob.half()
        return {"feats": feats, "glob": glob, "mask": mask, "text_logits": logits,
                "labels": torch.as_tensor(ds.labels)}

    def lama(self):
        if not hasattr(self, "_lama"):
            self._lama = torch.jit.load(os.path.expanduser("~/cdps-work/models/lama/big-lama.pt"), map_location="cuda").eval()
        return self._lama


def post_encoding_removal(feats, boxes, n_patch, min_keep=0):
    """Copy of extracted features whose CDPS mask no longer includes cells > 50% covered (the patches are
    removed after encoding). If fewer than min_keep patches would remain, the image keeps its mask."""
    cov = (cell_overlap(boxes, 224, n_patch) > 0.5).view(-1, n_patch, n_patch)
    new = feats["mask"].clone()
    for i in range(len(new)):
        m = new[i] * (~cov[i]).to(new.dtype)
        if m.sum() >= max(1, min_keep):
            new[i] = m
    out = dict(feats)
    out["mask"] = new
    return out


def masked(f):
    return C["mask_filter"](f["feats"].float(), f["mask"])


def cdps(shots, test, lam_queries=None, test_masked=None):
    """CDPS with the repo's code. lam_queries: optional other few-shot features (e.g. redacted copies of
    the same labelled photos, same order) whose leave-one-out scores choose lambda instead."""
    y = shots["labels"]
    n_cls = int(y.max()) + 1
    cls_idx = [np.flatnonzero(y.numpy() == c) for c in range(n_cls)]
    tr = masked(shots)
    support = C["construct_cdps_feats"](tr, shots["glob"].float(), n_cls, 0.1, 5, y, TOPK, class_indices=cls_idx)
    lq = shots if lam_queries is None else lam_queries
    lq_masked = tr if lam_queries is None else masked(lam_queries)
    tr_pl = C["compute_patch_logits"](lq_masked, support, n_cls, device="cuda", is_train=True, bsz=32,
                                      labels=y, fewshot=int(len(y) / n_cls), topk=TOPK, class_indices=cls_idx)
    lam = float(C["grid_search"](tr_pl, lq["text_logits"], y))
    te_m = masked(test) if test_masked is None else test_masked
    te_pl = C["compute_patch_logits"](te_m, support, n_cls, device="cuda", topk=TOPK, bsz=32)
    final = lam * test["text_logits"] + (1 - lam) * te_pl
    acc = lambda logits: round(float((logits.argmax(-1) == test["labels"]).float().mean()) * 100, 2)
    return {"cdps": acc(final), "lambda": round(lam, 2), "patch_only": acc(te_pl), "text_only": acc(test["text_logits"])}


def gda(text, shots, test):
    """Training-free GDA (Wang et al., ICLR 2024): class means + shared covariance of CLIP global features,
    as in the official code (cov_inv = D * pinv((N-1) cov + tr(cov) I)), ensembled with zero-shot logits.
    The official code picks the weight alpha on a validation set; there is none here, so alpha is picked by
    leave-one-out on the labelled photos (class mean recomputed without the held-out image). Needs >= 2
    images per class; returns None for 1-shot. No augmentation."""
    X = shots["glob"].float().cuda()
    y = shots["labels"].cuda()
    k = int(y.max()) + 1
    n, d = X.shape
    counts = torch.bincount(y, minlength=k).float()
    if counts.min() < 2:
        return None
    mus = torch.zeros(k, d, device="cuda").index_add_(0, y, X) / counts[:, None]
    cen = X - mus[y]
    cov = cen.T @ cen / (n - 1)
    cov_inv = d * torch.linalg.pinv((n - 1) * cov + torch.trace(cov) * torch.eye(d, device="cuda"))
    logp = math.log(1.0 / k)

    def g_logits(F, m):
        W = m @ cov_inv
        return F @ W.T + logp - 0.5 * (W * m).sum(1)

    G = g_logits(X, mus)
    m_loo = (counts[y][:, None] * mus[y] - X) / (counts[y][:, None] - 1)
    w_loo = m_loo @ cov_inv
    G[torch.arange(n), y] = (X * w_loo).sum(1) + logp - 0.5 * (w_loo * m_loo).sum(1)
    zs = 100 * X @ text.T
    best, alpha = -1, None
    for a in [10.0**e for e in range(-4, 5)]:
        acc = ((zs + a * G).argmax(-1) == y).float().mean().item()
        if acc > best:
            best, alpha = acc, a
    Ft = test["glob"].float().cuda()
    logits = 100 * Ft @ text.T + alpha * g_logits(Ft, mus)
    return round(float((logits.argmax(-1).cpu() == test["labels"]).float().mean()) * 100, 2)


def tip_adapter(text, shots, test, alpha=1.0, beta=5.5):
    """Training-free Tip-Adapter (Zhang et al., ECCV 2022) on the same CLIP global features:
    100 * f W^T + alpha * exp(-beta (1 - f K^T)) L, with the paper's default alpha, beta."""
    g_t = test["glob"].float().cuda()
    g_s = shots["glob"].float().cuda()
    y = shots["labels"]
    onehot = torch.nn.functional.one_hot(y, int(y.max()) + 1).float().cuda()
    logits = 100 * g_t @ text.T + alpha * torch.exp(-beta * (1 - g_t @ g_s.T)) @ onehot
    return round(float((logits.argmax(-1).cpu() == test["labels"]).float().mean()) * 100, 2)
