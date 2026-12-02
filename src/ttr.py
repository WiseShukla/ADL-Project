"""Test-time registers (Jiang et al., "Vision Transformers Don't Need Trained Registers", 2025) for the CDPS CLIP code.

Follows the authors' released model code (huggingface.co/amildravid4292/clip-vitb16-test-time-registers, transformer.py):
  - one extra token, a zero vector appended after the positional embedding and before ln_pre (so it enters the
    transformer as ln_pre(0));
  - in each layer listed in the neuron dict, on the MLP's hidden activation after GELU, for every register neuron:
    patch tokens are set to 0, the CLS token keeps its value, and the extra token gets the neuron's maximum over all
    tokens (computed before the change);
  - the extra token is removed again at the output.
Register neurons are the authors' published lists (config.json "neuron_dict" of their two OpenCLIP LAION-2B models,
the same weights CDPS uses). A run_blocks() helper also records every layer, for the mechanism measurements.
"""
import torch

NEURONS = {
    # amildravid4292/clip-vitb16-test-time-registers (OpenCLIP ViT-B-16, laion2b_s34b_b88k)
    "vitb16_openclip_laion2b": {5: [599, 1869, 1419, 846], 4: [1468, 2028, 2053, 2027], 3: [1074, 763]},
    # amildravid4292/clip-vitl14-test-time-registers (OpenCLIP ViT-L-14, laion2b_s32b_b82k)
    "vitl14_openclip_laion2b": {
        10: [2924, 2520, 2936, 675, 517, 1610, 88, 1950, 3098, 4082, 1237, 857, 3020, 1321, 1128, 3561, 4091, 69, 3378,
             2304, 977, 1762, 3598, 371, 1097],
        9: [1253, 3658, 1827, 2600, 4000, 711, 2726, 615, 2654, 831, 1, 1387, 2178, 1967, 2413, 901, 481, 1514, 292, 692,
            3094, 3470, 932, 2129],
        8: [3189, 1491, 2159, 1196, 1913, 1340, 2515, 2163, 955, 1496, 1891, 1410, 3725, 632, 188, 726, 1592, 1017, 1267,
            995, 3465, 3510, 1494, 3467, 1896, 2779, 2309, 3389, 3682, 1968, 2904],
        7: [2226, 2565], 6: [1450, 1551, 1024], 5: [151, 1282], 4: [2207], 3: [2298, 2841]},
}


def _hook(neurons):
    idx = torch.tensor(neurons)

    def fn(module, inputs, out):
        i = idx.to(out.device)
        orig = out[:, :, i]
        new = torch.zeros_like(orig)
        new[:, -1, :] = orig.max(dim=1).values  # the register gets each neuron's max over all tokens
        new[:, 0, :] = orig[:, 0, :]            # CLS keeps its value
        out[:, :, i] = new                     # patch tokens: 0
        return out
    return fn


def run_blocks(vit, images, neuron_dict=None, record_all=False):
    """Forward through CDPS's VisionTransformer by hand. With neuron_dict: one test-time register (as above).
    Returns (tokens of the last layer without the register, [per-layer tokens without the register] if record_all,
    CLS attention to the patches in the last layer)."""
    tr = vit.transformer
    x = vit._embeds(images)  # conv1, CLS, positional embedding, ln_pre
    hooks = []
    if neuron_dict:
        reg = vit.ln_pre(torch.zeros(x.shape[0], 1, x.shape[-1], dtype=x.dtype, device=x.device))
        x = torch.cat([x, reg], dim=1)
        for layer, neurons in neuron_dict.items():
            hooks.append(tr.resblocks[layer].mlp.gelu.register_forward_hook(_hook(neurons)))
    n_blk = len(tr.resblocks)
    layers = []
    try:
        for i in range(n_blk):
            x = tr.resblocks[i](x, last_layer=(i == n_blk - 1))
            if record_all:
                layers.append(x[:, :-1] if neuron_dict else x)
    finally:
        for h in hooks:
            h.remove()
    n_tok = x.shape[1] - (1 if neuron_dict else 0)
    attn = tr.resblocks[-1].record_weight[:, 0, 1:n_tok]
    return x[:, :n_tok], layers, attn


def forward_ttr(vit, images, neuron_dict):
    """VisionTransformer forward with a test-time register, recording what CDPS reads (last-layer tokens and the
    CLS attention row), as forward_drop / forward_sinkdrop do."""
    out, _, attn = run_blocks(vit, images, neuron_dict)
    tr = vit.transformer
    tr.feats_each_layer.clear()
    tr.attn_each_layer.clear()
    tr.feats_each_layer.append(out)
    tr.attn_each_layer.append(attn)
    pooled, _ = vit._pool(out)
    return pooled @ vit.proj if vit.proj is not None else pooled
