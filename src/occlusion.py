"""Occlusion helpers for run_cdps.py: square positions, covered cells, redaction fills and ViT
token dropping."""
import math

import numpy as np
import torch
from torchvision.transforms.functional import gaussian_blur

# Fills applied per image on the CPU (in the dataloader). "lama" runs on the GPU instead.
# meanv and blurvS use only the visible pixels (outside the square), so they leak nothing.
CPU_FILLS = ("gray", "black", "mean", "blur4", "blur12", "pix8", "pix16", "meanv", "blurv4")
FILLS = CPU_FILLS + ("lama",)


def apply_fill(img, box, fill, mean, std):
    """Copy of the normalised image (3, H, W) with the square filled; nothing outside it changes.

    All fills are per-channel affine-equivariant, so they are computed directly on the
    normalised values (equal to filling in pixel space and normalising):
      gray    CLIP mean colour (0 after normalisation)
      black   RGB 0
      mean    the image's own mean colour over the whole 224x224 input
      blurS   Gaussian blur of the square's own pixels, sigma S px, kernel 2*ceil(3S)+1, reflect padding
      pixK    the square's pixels replaced by K x K block means, blocks aligned to its top-left corner
      meanv   mean colour of the visible pixels only (everything outside the square)
      blurvS  normalised convolution G*(I*V) / G*(V) over the whole image, V = visible mask, sigma S,
              written only to the hidden pixels; where G*(V) is 0 (deeper than the kernel reaches)
              the visible mean is used. Depends on visible pixels only.
    """
    y0, x0, s = (int(v) for v in box)
    out = img.clone()
    roi = img[:, y0 : y0 + s, x0 : x0 + s]
    if fill in ("meanv",) or fill.startswith("blurv"):
        hidden = torch.zeros(img.shape[-2:], dtype=torch.bool)
        hidden[y0 : y0 + s, x0 : x0 + s] = True
        vis_mean = img[:, ~hidden].mean(dim=1)
        if fill == "meanv":
            out[:, y0 : y0 + s, x0 : x0 + s] = vis_mean.view(3, 1, 1)
            return out
        sigma = float(fill[5:])
        k = 2 * math.ceil(3 * sigma) + 1
        v = (~hidden).to(img.dtype)[None]
        num = gaussian_blur(torch.where(hidden, 0.0, img), [k, k], [sigma, sigma])
        den = gaussian_blur(v, [k, k], [sigma, sigma])
        val = torch.where(den > 0, num / den.clamp_min(torch.finfo(img.dtype).tiny), vis_mean.view(3, 1, 1))
        out[:, hidden] = val[:, hidden]
        return out
    if fill == "gray":
        out[:, y0 : y0 + s, x0 : x0 + s] = 0.0
    elif fill == "black":
        out[:, y0 : y0 + s, x0 : x0 + s] = (-mean / std).view(3, 1, 1)
    elif fill == "mean":
        out[:, y0 : y0 + s, x0 : x0 + s] = img.mean(dim=(1, 2), keepdim=True)
    elif fill.startswith("blur"):
        sigma = float(fill[4:])
        k = 2 * math.ceil(3 * sigma) + 1
        out[:, y0 : y0 + s, x0 : x0 + s] = gaussian_blur(roi, [k, k], [sigma, sigma])
    elif fill.startswith("pix"):
        out[:, y0 : y0 + s, x0 : x0 + s] = pixelate(roi, int(fill[3:]))
    else:
        raise ValueError(fill)
    return out


def pixelate(roi, k):
    """Replace each k x k block (partial blocks at the far edges included) by its mean."""
    c, h, w = roi.shape
    hp, wp = -(-h // k) * k, -(-w // k) * k
    padded = roi.new_full((c, hp, wp), float("nan"))
    padded[:, :h, :w] = roi
    blocks = padded.view(c, hp // k, k, wp // k, k).nanmean(dim=(2, 4))
    return blocks.repeat_interleave(k, 1).repeat_interleave(k, 2)[:, :h, :w]


def box_mask(boxes, size):
    """(N, 1, size, size) bool mask of each square. boxes: (N, 3) [y0, x0, side]."""
    r = torch.arange(size, device=boxes.device)
    y0, x0, s = boxes[:, 0, None], boxes[:, 1, None], boxes[:, 2, None]
    my = (r >= y0) & (r < y0 + s)
    mx = (r >= x0) & (r < x0 + s)
    return (my[:, :, None] & mx[:, None, :])[:, None]


def fill_meanv_mask(img, hidden):
    """Copy of img (3, H, W) whose hidden pixels (H, W bool, any shape) get the mean of the visible pixels."""
    out = img.clone()
    out[:, hidden] = img[:, ~hidden].mean(dim=1)[:, None]
    return out


def mask_cell_coverage(hidden, n_patch):
    """Fraction of each patch cell that is hidden. hidden: (N, H, W) bool -> (N, n_patch * n_patch)."""
    n, h, w = hidden.shape
    ps = h // n_patch
    return hidden.float().view(n, n_patch, ps, n_patch, ps).mean((2, 4)).reshape(n, -1)


def kept_pixels(box, size, thresh, patch=16):
    """(size, size) bool: pixels in cells a token drop keeps (cells covered at most `thresh`;
    thresh 0 keeps only cells the square doesn't touch). thresh None keeps everything."""
    if thresh is None:
        return torch.ones(size, size, dtype=torch.bool)
    grid = size // patch
    ov = cell_overlap(torch.tensor([list(box)]), size, grid)[0].view(grid, grid)
    return (ov <= thresh).repeat_interleave(patch, 0).repeat_interleave(patch, 1)


def hidden_visible(orig, seen, noisy, seen_noisy, square, kept):
    """Hidden pixels whose original value reaches the model: inside the square, in a kept cell, and
    passed through unchanged. 'Unchanged' must hold both for the real image and for a copy whose
    hidden pixels were replaced by noise, so a fill that merely happens to reproduce a value (e.g.
    a blur over a flat region) does not count. orig/seen/noisy/seen_noisy: (3, H, W)."""
    same = (seen == orig).all(0) & (seen_noisy == noisy).all(0)
    return same & square & kept


def outside_unchanged(before, after, mask):
    """True if every value outside `mask` (broadcast over channels) is bit-for-bit equal."""
    return torch.equal(before.masked_select(~mask), after.masked_select(~mask))


@torch.no_grad()
def lama_fill(model, images, boxes, mean, std, mask=None):
    """Inpaint the squares of normalised images (B, 3, H, W) with LaMa, one image at a time, so
    each fill depends only on its own image. The hidden pixels are zeroed before the call; only
    values inside each square are replaced. LaMa is not run-to-run reproducible by default, so the
    TorchScript optimiser is off and cuDNN is deterministic during the call (flags restored).
    mask: optional (B, 1, H, W) bool hidden-pixel mask of any shape, used instead of the boxes."""
    if mask is None:
        mask = box_mask(boxes, images.shape[-1])
    pix = images * std + mean
    flags = torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark
    torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False
    try:
        with torch.jit.optimized_execution(False):
            out = torch.cat(
                [model(pix[i : i + 1] * (~mask[i : i + 1]), mask[i : i + 1].float()) for i in range(len(images))]
            ).clamp(0, 1)
    finally:
        torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = flags
    return torch.where(mask, (out - mean) / std, images)


def occ_box(idx, size, area, seed):
    """(y0, x0, side) of the square covering `area` of a size x size input for image `idx`."""
    side = int(round(size * math.sqrt(area)))
    u = np.random.default_rng([seed, int(idx)]).random(2)
    return int(u[0] * (size - side + 1)), int(u[1] * (size - side + 1)), side


def cell_overlap(boxes, size, grid):
    """Fraction of each patch cell under the square. boxes: (N, 3) -> (N, grid * grid)."""
    ps = size // grid
    starts = torch.arange(grid) * ps
    y0, x0, side = boxes[:, :1], boxes[:, 1:2], boxes[:, 2:3]
    oy = (torch.minimum(y0 + side, starts + ps) - torch.maximum(y0, starts)).clamp(min=0)
    ox = (torch.minimum(x0 + side, starts + ps) - torch.maximum(x0, starts)).clamp(min=0)
    return ((oy[:, :, None] * ox[:, None, :]).float() / ps**2).reshape(len(boxes), -1)


def forward_drop(vit, images, drop):
    """VisionTransformer forward that removes the patch tokens in `drop` (B, grid*grid bool).

    Tokens are removed after the positional embedding is added (ln_pre is per token, so
    applying it before or after the removal is the same). CLS is always kept. Images with
    the same number of kept tokens run as one batch. The per-layer features and CLS
    attention rows recorded by the transformer are scattered back to full length:
    features are 0 and attention is -1 (never selected) at dropped positions.
    """
    assert vit.attn_pool is None and not vit.final_ln_after_pool and vit.pool_type == "tok"
    assert not vit.output_tokens
    x = vit._embeds(images)
    n, length, dim = x.shape
    keep = torch.cat([torch.ones(n, 1, dtype=torch.bool, device=x.device), ~drop], dim=1)
    tr = vit.transformer
    tr.feats_each_layer.clear()
    tr.attn_each_layer.clear()
    out = x.new_zeros(n, length, dim)
    feats = attns = None
    counts = keep.sum(1)
    for k in counts.unique().tolist():
        rows = (counts == k).nonzero(as_tuple=True)[0]
        pos = keep[rows].nonzero(as_tuple=True)[1].view(len(rows), k)  # ascending, CLS first
        y = tr(x[rows[:, None], pos])
        if feats is None:
            feats = [x.new_zeros(n, length, dim) for _ in tr.feats_each_layer]
            attns = [x.new_full((n, length - 1), -1.0) for _ in tr.attn_each_layer]
        out[rows[:, None], pos] = y
        for full, f in zip(feats, tr.feats_each_layer):
            full[rows[:, None], pos] = f
        for full, a in zip(attns, tr.attn_each_layer):
            full[rows[:, None], pos[:, 1:] - 1] = a
        tr.feats_each_layer.clear()
        tr.attn_each_layer.clear()
    tr.feats_each_layer.extend(feats)
    tr.attn_each_layer.extend(attns)
    pooled, _ = vit._pool(out)
    return pooled @ vit.proj if vit.proj is not None else pooled


def install_token_drop(vit_cls):
    """Route VisionTransformer.forward through forward_drop whenever `vit._drop` is set."""
    orig = vit_cls.forward

    def forward(self, x):
        drop = getattr(self, "_drop", None)
        return orig(self, x) if drop is None else forward_drop(self, x, drop)

    vit_cls.forward = forward
