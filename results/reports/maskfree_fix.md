# Why painting fails, and the mask-free fix (experiments/maskfree_fix.py)

Paper's backbone (OpenCLIP ViT-B/16, LAION-2B), 20% square, 4-shot unless stated; accuracy in %.

## 1. The two runs that differed from the paper

The baselines use an einsum rewrite of CDPS's patch scoring (needed for 16-shot to fit in 24 GB). It's mathematically identical, but rounds differently.

| Run | Paper | Original scoring | Einsum rewrite |
|---|---|---|---|
| Stanford Cars, 4-shot, seed 3 | 89.89 | 89.13 (λ=0.9) | 89.13 (λ=0.9) |
| DTD, 16-shot, seed 3 | 77.42 | 77.36 (λ=0.5) | 77.36 (λ=0.5) |

## 2. Do painted regions become attention sinks?

On 500 test images, for tokens in the hidden region (cells more than 50% under the square) and for visible tokens: the mean norm of the residual-stream token after layers 2, 6, 10 and 12, and the share of the CLS token's attention that goes to the hidden region. For *clean* images, the same region is measured with nothing painted (the control). A sink shows as hidden tokens much larger than visible ones and drawing far more attention than their area share.

### Stanford Cars

| Input | Norm ratio hidden/visible: L2 / L6 / L10 / L12 | CLS attention on hidden region: L2 / L6 / L12 (area share) | Largest token is in the box | Zero-shot accuracy |
|---|---|---|---|---|
| Clean (control) | 1.00 / 0.98 / 0.88 / 0.92 | 21.7% / 19.9% / 18.0% (19.6%) | 10.6% | 87.80 |
| Gray fill | 7.25 / 7.24 / 1.86 / 1.34 | 22.2% / 14.5% / 31.3% (19.6%) | 0.6% | 41.20 |
| Black fill | 0.92 / 1.08 / 1.51 / 1.21 | 14.3% / 10.1% / 32.1% (19.6%) | 72.0% | 71.20 |
| Constant-token replacement | 9.44 / 9.49 / 2.31 / 1.53 | 21.2% / 12.3% / 34.2% (19.6%) | 0.0% | 32.60 |
| LaMa inpainting | 0.99 / 0.95 / 0.85 / 0.90 | 20.5% / 19.8% / 16.5% (19.6%) | 11.6% | 74.20 |

Of the 439 images zero-shot gets right when clean, gray filling makes 237 wrong. Their hidden region draws 31.8% of the final-layer CLS attention, vs 30.6% for those that stay right.

### EuroSAT

| Input | Norm ratio hidden/visible: L2 / L6 / L10 / L12 | CLS attention on hidden region: L2 / L6 / L12 (area share) | Largest token is in the box | Zero-shot accuracy |
|---|---|---|---|---|
| Clean (control) | 0.99 / 0.98 / 1.03 / 1.01 | 20.2% / 17.0% / 19.4% (19.7%) | 22.2% | 56.60 |
| Gray fill | 7.50 / 7.35 / 1.79 / 1.36 | 29.9% / 23.2% / 41.9% (19.7%) | 0.0% | 30.60 |
| Black fill | 0.94 / 1.11 / 1.15 / 1.06 | 21.9% / 13.8% / 27.4% (19.7%) | 10.6% | 45.00 |
| Constant-token replacement | 9.78 / 9.67 / 2.28 / 1.57 | 28.3% / 20.2% / 43.4% (19.7%) | 0.0% | 24.40 |
| LaMa inpainting | 0.99 / 1.00 / 1.09 / 1.05 | 18.7% / 18.1% / 21.5% (19.7%) | 23.0% | 53.00 |

Of the 283 images zero-shot gets right when clean, gray filling makes 169 wrong. Their hidden region draws 42.3% of the final-layer CLS attention, vs 41.2% for those that stay right.

### FGVC-Aircraft

| Input | Norm ratio hidden/visible: L2 / L6 / L10 / L12 | CLS attention on hidden region: L2 / L6 / L12 (area share) | Largest token is in the box | Zero-shot accuracy |
|---|---|---|---|---|
| Clean (control) | 1.01 / 0.98 / 0.95 / 0.97 | 23.5% / 20.4% / 22.7% (19.5%) | 16.0% | 33.20 |
| Gray fill | 7.34 / 7.20 / 1.80 / 1.31 | 24.9% / 15.6% / 32.7% (19.5%) | 0.2% | 9.00 |
| Black fill | 0.93 / 1.02 / 1.20 / 1.06 | 19.4% / 10.3% / 24.9% (19.5%) | 44.0% | 18.00 |
| Constant-token replacement | 9.52 / 9.42 / 2.26 / 1.50 | 23.3% / 13.7% / 34.9% (19.5%) | 0.0% | 8.40 |
| LaMa inpainting | 0.99 / 0.95 / 0.86 / 0.92 | 22.2% / 19.5% / 17.8% (19.5%) | 9.6% | 21.20 |

Of the 166 images zero-shot gets right when clean, gray filling makes 129 wrong. Their hidden region draws 32.2% of the final-layer CLS attention, vs 31.3% for those that stay right.

### DTD

| Input | Norm ratio hidden/visible: L2 / L6 / L10 / L12 | CLS attention on hidden region: L2 / L6 / L12 (area share) | Largest token is in the box | Zero-shot accuracy |
|---|---|---|---|---|
| Clean (control) | 0.99 / 0.98 / 0.97 / 0.99 | 20.1% / 16.7% / 17.3% (19.4%) | 19.2% | 63.80 |
| Gray fill | 7.40 / 7.39 / 1.91 / 1.45 | 27.4% / 22.4% / 34.8% (19.4%) | 0.0% | 51.60 |
| Black fill | 0.94 / 1.18 / 1.70 / 1.42 | 20.3% / 16.5% / 37.2% (19.4%) | 42.2% | 57.60 |
| Constant-token replacement | 9.55 / 9.60 / 2.39 / 1.68 | 26.6% / 19.1% / 36.9% (19.4%) | 0.0% | 47.60 |
| LaMa inpainting | 0.99 / 0.97 / 0.94 / 0.98 | 19.4% / 20.1% / 17.2% (19.4%) | 16.4% | 63.00 |

Of the 319 images zero-shot gets right when clean, gray filling makes 83 wrong. Their hidden region draws 35.9% of the final-layer CLS attention, vs 34.4% for those that stay right.

### Stanford Cars (OpenAI CLIP)

| Input | Norm ratio hidden/visible: L2 / L6 / L10 / L12 | CLS attention on hidden region: L2 / L6 / L12 (area share) | Largest token is in the box | Zero-shot accuracy |
|---|---|---|---|---|
| Clean (control) | 1.00 / 0.97 / 0.86 / 0.93 | 20.7% / 18.0% / 18.4% (19.6%) | 11.4% | 65.40 |
| Gray fill | 2.00 / 1.46 / 1.33 / 1.13 | 16.5% / 8.8% / 29.1% (19.6%) | 27.2% | 46.40 |
| Black fill | 0.92 / 1.33 / 1.85 / 1.39 | 13.4% / 9.1% / 40.2% (19.6%) | 91.8% | 49.20 |
| Constant-token replacement | 2.34 / 1.64 / 1.62 / 1.27 | 14.9% / 6.4% / 30.4% (19.6%) | 38.4% | 46.20 |
| LaMa inpainting | 0.98 / 0.95 / 0.91 / 0.94 | 19.7% / 17.7% / 19.0% (19.6%) | 13.6% | 54.80 |

Of the 327 images zero-shot gets right when clean, gray filling makes 112 wrong. Their hidden region draws 27.7% of the final-layer CLS attention, vs 29.1% for those that stay right.

### EuroSAT (OpenAI CLIP)

| Input | Norm ratio hidden/visible: L2 / L6 / L10 / L12 | CLS attention on hidden region: L2 / L6 / L12 (area share) | Largest token is in the box | Zero-shot accuracy |
|---|---|---|---|---|
| Clean (control) | 0.99 / 1.03 / 1.11 / 1.07 | 19.0% / 15.8% / 22.8% (19.7%) | 22.6% | 55.20 |
| Gray fill | 2.00 / 1.37 / 0.90 / 0.91 | 24.3% / 11.3% / 23.2% (19.7%) | 9.0% | 44.60 |
| Black fill | 0.90 / 1.36 / 1.37 / 1.20 | 21.6% / 12.3% / 38.5% (19.7%) | 81.0% | 42.40 |
| Constant-token replacement | 2.33 / 1.55 / 1.13 / 1.05 | 23.5% / 8.8% / 27.8% (19.7%) | 17.8% | 41.40 |
| LaMa inpainting | 0.99 / 1.15 / 1.37 / 1.22 | 17.8% / 16.8% / 31.5% (19.7%) | 43.6% | 52.80 |

Of the 276 images zero-shot gets right when clean, gray filling makes 84 wrong. Their hidden region draws 24.6% of the final-layer CLS attention, vs 25.3% for those that stay right.

### FGVC-Aircraft (OpenAI CLIP)

| Input | Norm ratio hidden/visible: L2 / L6 / L10 / L12 | CLS attention on hidden region: L2 / L6 / L12 (area share) | Largest token is in the box | Zero-shot accuracy |
|---|---|---|---|---|
| Clean (control) | 1.00 / 0.97 / 0.93 / 0.97 | 22.3% / 19.4% / 21.3% (19.5%) | 15.6% | 30.00 |
| Gray fill | 2.04 / 1.28 / 0.83 / 0.88 | 19.5% / 9.0% / 19.5% (19.5%) | 8.4% | 20.60 |
| Black fill | 0.93 / 1.23 / 1.44 / 1.20 | 17.4% / 8.9% / 35.0% (19.5%) | 83.8% | 24.80 |
| Constant-token replacement | 2.38 / 1.41 / 0.95 / 0.94 | 17.6% / 6.4% / 17.8% (19.5%) | 12.6% | 21.20 |
| LaMa inpainting | 0.99 / 1.00 / 1.00 / 1.00 | 21.1% / 18.6% / 22.0% (19.5%) | 29.2% | 23.20 |

Of the 150 images zero-shot gets right when clean, gray filling makes 65 wrong. Their hidden region draws 17.4% of the final-layer CLS attention, vs 21.4% for those that stay right.

### DTD (OpenAI CLIP)

| Input | Norm ratio hidden/visible: L2 / L6 / L10 / L12 | CLS attention on hidden region: L2 / L6 / L12 (area share) | Largest token is in the box | Zero-shot accuracy |
|---|---|---|---|---|
| Clean (control) | 0.99 / 1.00 / 1.04 / 1.03 | 18.9% / 14.8% / 19.1% (19.4%) | 17.8% | 51.40 |
| Gray fill | 2.05 / 1.59 / 1.44 / 1.22 | 21.1% / 13.4% / 33.5% (19.4%) | 27.8% | 41.40 |
| Black fill | 0.93 / 1.45 / 1.97 / 1.50 | 18.1% / 13.5% / 46.1% (19.4%) | 93.8% | 45.00 |
| Constant-token replacement | 2.39 / 1.82 / 1.84 / 1.44 | 19.7% / 10.1% / 38.7% (19.4%) | 43.0% | 47.40 |
| LaMa inpainting | 0.99 / 1.03 / 1.16 / 1.10 | 18.4% / 17.7% / 23.3% (19.4%) | 25.2% | 52.20 |

Of the 257 images zero-shot gets right when clean, gray filling makes 72 wrong. Their hidden region draws 34.8% of the final-layer CLS attention, vs 35.2% for those that stay right.

## 3. Mask-free fixes (images that arrive already redacted)

Applied to every image, test and labelled photos, without using the mask. Test images: clean, or gray-filled over 20%; labelled photos clean. CDPS accuracy, mean ± std over seeds 1–3.

- **flatdrop**: drop patch tokens whose cell is perfectly flat.
- **sinkL2 / sinkL6**: after 2 or 6 blocks, remove patch tokens whose norm is > 3× the image's median.

### Stanford Cars

| Method | Clean test | Gray-filled test | Tokens removed per image (clean / gray) | Removed tokens that were hidden |
|---|---|---|---|---|
| No fix (unmodified CDPS) | 89.04 ± 0.27 | 43.62 ± 0.28 | – | – |
| Flat-cell drop, v1 check (gray only; see 3b) | 89.04 ± 0.27 | 74.67 ± 0.23 | – | – |
| Sink removal after layer 2 (mask-free) | 89.05 ± 0.26 | 74.57 ± 0.19 | 0.0 / 28.1 | 100% |
| Sink removal after layer 6 (mask-free) | 89.14 ± 0.20 | 62.72 ± 0.22 | 1.2 / 29.4 | 96% |
| *Mask-aware CDPS (uses the mask), for reference* | | 74.10 ± 0.09 | | |

### EuroSAT

| Method | Clean test | Gray-filled test | Tokens removed per image (clean / gray) | Removed tokens that were hidden |
|---|---|---|---|---|
| No fix (unmodified CDPS) | 79.51 ± 2.20 | 41.22 ± 1.50 | – | – |
| Flat-cell drop, v1 check (gray only; see 3b) | 79.51 ± 2.20 | 69.57 ± 2.73 | – | – |
| Sink removal after layer 2 (mask-free) | 79.51 ± 2.20 | 69.72 ± 2.61 | 0.0 / 28.1 | 100% |
| Sink removal after layer 6 (mask-free) | 79.10 ± 1.68 | 64.59 ± 4.20 | 2.5 / 29.9 | 94% |
| *Mask-aware CDPS (uses the mask), for reference* | | 72.98 ± 2.06 | | |

## 3b. Mask-free fixes, extended (both backbones, 4 datasets, gray and black, labelled photos clean or redacted)

No mask is used; the rule is applied to every image. *a* = test images redacted, labelled photos clean; *b* = both redacted. CDPS, mean over seeds 1–3. *Unmodified* and *mask-aware* come from the main grid (assessment.md) for reference.

- **flatdrop**: perfectly flat cells dropped at the input.
- **sinkL2**: patch tokens > 3× the image's median norm removed after layer 2.
- **combo**: flat cells or > 3× tokens, removed after layer 2.

A cell is *flat* when every pixel is identical within each colour channel (one solid colour). The first version of this check also required the three channels to be equal, so it caught only gray and missed black; those runs are kept in the results file as *_v1 and replaced here.

### OpenCLIP ViT-B/16, LAION-2B (paper's backbone)

| Dataset | Method | Clean | Gray a | Gray b | Black a | Black b | Removed / image (clean · gray · black) | Removed that were hidden (gray · black) |
|---|---|---|---|---|---|---|---|---|
| DTD | *Unmodified CDPS* | 68.75 ± 2.04 | 58.82 ± 1.92 | 52.48 ± 0.00 | 65.98 ± 1.29 | 65.49 ± 1.72 | | |
| DTD | *Mask-aware CDPS (uses the mask)* | | 67.83 ± 1.53 | 68.81 ± 2.06 | 67.83 ± 1.53 | 68.81 ± 2.06 | | |
| DTD | **flatdrop** | 68.85 ± 2.06 | 68.18 ± 1.23 | 68.40 ± 1.68 | 67.67 ± 1.29 | 67.89 ± 2.00 | 0.5 · 28.5 · 28.6 | 99% · 99% |
| DTD | **sinkL2** | 68.75 ± 2.04 | 67.93 ± 1.62 | 68.56 ± 2.06 | 65.98 ± 1.29 | 66.33 ± 0.99 | 0.0 · 28.2 · 0.0 | 100% · 0% |
| DTD | **combo** | 68.81 ± 2.08 | 67.99 ± 1.67 | 68.60 ± 2.08 | 68.10 ± 1.70 | 68.91 ± 0.87 | 0.5 · 28.5 · 28.6 | 99% · 99% |
| Stanford Cars | *Unmodified CDPS* | 89.04 ± 0.27 | 43.62 ± 0.28 | 40.69 ± 0.28 | 71.88 ± 1.44 | 71.74 ± 0.06 | | |
| Stanford Cars | *Mask-aware CDPS (uses the mask)* | | 74.10 ± 0.09 | 73.32 ± 0.90 | 74.10 ± 0.09 | 73.32 ± 0.90 | | |
| Stanford Cars | **flatdrop** | 88.47 ± 1.00 | 74.26 ± 1.11 | 74.14 ± 0.60 | 73.68 ± 1.05 | 71.99 ± 1.23 | 4.0 · 31.6 · 31.6 | 89% · 89% |
| Stanford Cars | **sinkL2** | 89.05 ± 0.26 | 74.57 ± 0.19 | 74.15 ± 0.11 | 71.87 ± 1.46 | 71.75 ± 0.06 | 0.0 · 28.1 · 0.0 | 100% · 0% |
| Stanford Cars | **combo** | 89.05 ± 0.21 | 74.61 ± 0.34 | 72.83 ± 1.95 | 74.22 ± 0.11 | 72.71 ± 0.02 | 4.0 · 31.6 · 31.6 | 89% · 89% |
| EuroSAT | *Unmodified CDPS* | 79.51 ± 2.21 | 41.22 ± 1.50 | 21.30 ± 0.58 | 57.82 ± 4.33 | 67.11 ± 1.62 | | |
| EuroSAT | *Mask-aware CDPS (uses the mask)* | | 72.98 ± 2.06 | 69.83 ± 1.95 | 72.98 ± 2.06 | 69.83 ± 1.95 | | |
| EuroSAT | **flatdrop** | 79.51 ± 2.20 | 69.57 ± 2.73 | 69.80 ± 1.61 | 67.06 ± 2.59 | 62.68 ± 1.91 | 0.0 · 28.1 · 28.1 | 100% · 100% |
| EuroSAT | **sinkL2** | 79.51 ± 2.20 | 69.72 ± 2.61 | 68.86 ± 1.81 | 57.82 ± 4.33 | 67.11 ± 1.62 | 0.0 · 28.1 · 0.0 | 100% · 0% |
| EuroSAT | **combo** | 79.51 ± 2.20 | 69.72 ± 2.61 | 68.87 ± 1.81 | 66.52 ± 2.64 | 63.94 ± 2.58 | 0.0 · 28.1 · 28.1 | 100% · 100% |
| FGVC-Aircraft | *Unmodified CDPS* | 39.80 ± 1.20 | 16.18 ± 0.96 | 9.92 ± 0.65 | 25.33 ± 0.45 | 19.96 ± 0.67 | | |
| FGVC-Aircraft | *Mask-aware CDPS (uses the mask)* | | 25.04 ± 1.13 | 23.92 ± 0.41 | 25.04 ± 1.13 | 23.92 ± 0.41 | | |
| FGVC-Aircraft | **flatdrop** | 39.77 ± 1.20 | 26.42 ± 0.98 | 24.92 ± 0.01 | 25.83 ± 1.03 | 24.52 ± 0.69 | 0.1 · 28.2 · 28.3 | 100% · 100% |
| FGVC-Aircraft | **sinkL2** | 39.77 ± 1.18 | 26.24 ± 1.16 | 24.69 ± 0.80 | 25.33 ± 0.45 | 19.96 ± 0.67 | 0.0 · 28.1 · 0.0 | 100% · 0% |
| FGVC-Aircraft | **combo** | 39.78 ± 1.21 | 26.17 ± 1.24 | 24.70 ± 0.77 | 25.76 ± 1.42 | 24.04 ± 0.43 | 0.1 · 28.2 · 28.3 | 100% · 100% |

### OpenAI CLIP ViT-B/16

| Dataset | Method | Clean | Gray a | Gray b | Black a | Black b | Removed / image (clean · gray · black) | Removed that were hidden (gray · black) |
|---|---|---|---|---|---|---|---|---|
| Stanford Cars | *Unmodified CDPS* | 71.20 ± 0.63 | 52.84 ± 0.69 | 47.27 ± 0.79 | 53.63 ± 0.62 | 48.65 ± 0.30 | | |
| Stanford Cars | *Mask-aware CDPS (uses the mask)* | | 57.06 ± 0.48 | 54.67 ± 0.64 | 57.06 ± 0.48 | 54.67 ± 0.64 | | |
| Stanford Cars | **flatdrop** | 70.96 ± 0.51 | 56.43 ± 0.58 | 53.31 ± 0.57 | 56.72 ± 0.85 | 52.88 ± 0.99 | 4.0 · 31.6 · 31.6 | 89% · 89% |
| Stanford Cars | **sinkL2** | 71.19 ± 0.69 | 52.83 ± 0.70 | 47.26 ± 0.78 | 53.63 ± 0.62 | 48.65 ± 0.30 | 0.0 · 0.0 · 0.0 | 100% · 0% |
| Stanford Cars | **combo** | 71.10 ± 0.79 | 56.68 ± 0.47 | 53.25 ± 0.36 | 56.73 ± 0.59 | 53.23 ± 0.63 | 4.0 · 31.6 · 31.6 | 89% · 89% |
| EuroSAT | *Unmodified CDPS* | 74.29 ± 1.55 | 56.79 ± 1.79 | 60.94 ± 2.74 | 58.53 ± 2.20 | 61.48 ± 4.25 | | |
| EuroSAT | *Mask-aware CDPS (uses the mask)* | | 66.97 ± 1.54 | 69.41 ± 2.85 | 66.97 ± 1.54 | 69.41 ± 2.85 | | |
| EuroSAT | **flatdrop** | 74.24 ± 1.55 | 66.00 ± 1.45 | 66.56 ± 2.75 | 63.53 ± 1.67 | 64.03 ± 3.37 | 0.0 · 28.1 · 28.1 | 100% · 100% |
| EuroSAT | **sinkL2** | 74.24 ± 1.55 | 56.78 ± 1.78 | 60.94 ± 2.73 | 58.53 ± 2.20 | 61.48 ± 4.25 | 0.0 · 0.0 · 0.0 | 100% · 0% |
| EuroSAT | **combo** | 74.24 ± 1.55 | 66.83 ± 1.59 | 67.29 ± 2.44 | 64.20 ± 1.27 | 63.99 ± 2.80 | 0.0 · 28.1 · 28.1 | 100% · 100% |
| FGVC-Aircraft | *Unmodified CDPS* | 35.45 ± 0.61 | 25.52 ± 0.71 | 22.45 ± 0.29 | 26.66 ± 0.80 | 23.24 ± 0.30 | | |
| FGVC-Aircraft | *Mask-aware CDPS (uses the mask)* | | 27.65 ± 0.86 | 25.51 ± 0.32 | 27.65 ± 0.86 | 25.51 ± 0.32 | | |
| FGVC-Aircraft | **flatdrop** | 35.60 ± 0.37 | 27.11 ± 0.26 | 24.23 ± 0.79 | 27.08 ± 0.44 | 23.84 ± 0.42 | 0.1 · 28.2 · 28.3 | 100% · 100% |
| FGVC-Aircraft | **sinkL2** | 35.43 ± 0.62 | 25.53 ± 0.71 | 22.43 ± 0.31 | 26.66 ± 0.80 | 23.24 ± 0.30 | 0.0 · 0.0 · 0.0 | 100% · 0% |
| FGVC-Aircraft | **combo** | 35.62 ± 0.37 | 27.21 ± 0.66 | 24.27 ± 0.25 | 27.21 ± 0.38 | 23.63 ± 0.64 | 0.1 · 28.2 · 28.3 | 100% · 100% |
| DTD | *Unmodified CDPS* | 61.48 ± 0.87 | 54.30 ± 0.83 | 56.80 ± 0.69 | 55.87 ± 1.42 | 57.78 ± 0.92 | | |
| DTD | *Mask-aware CDPS (uses the mask)* | | 59.55 ± 0.68 | 60.05 ± 1.65 | 59.55 ± 0.68 | 60.05 ± 1.65 | | |
| DTD | **flatdrop** | 61.52 ± 0.94 | 58.94 ± 0.41 | 58.96 ± 2.35 | 59.32 ± 0.61 | 59.32 ± 0.60 | 0.5 · 28.5 · 28.6 | 99% · 99% |
| DTD | **sinkL2** | 61.48 ± 0.87 | 54.30 ± 0.83 | 56.78 ± 0.63 | 55.87 ± 1.42 | 57.78 ± 0.92 | 0.0 · 0.1 · 0.0 | 100% · 0% |
| DTD | **combo** | 61.52 ± 0.92 | 59.40 ± 0.63 | 60.11 ± 0.97 | 59.34 ± 0.44 | 59.04 ± 0.75 | 0.5 · 28.5 · 28.6 | 99% · 99% |

## 4. Spread-out patch selection in CDPS's mining

CDPS keeps each labelled photo's 20 best-scoring patches. The spread-out version keeps the best ones with no two in neighbouring cells, so one hidden region can't remove all of a class's evidence. Mask-aware CDPS (ours) at 20%; mean ± std over seeds 1–3.

| Dataset | Setting | Standard selection | Spread-out selection | Δ |
|---|---|---|---|---|
| Stanford Cars | Clean images | 89.04 ± 0.27 | 89.52 ± 0.23 | +0.48 |
| Stanford Cars | Test redacted (ours a) | 74.10 ± 0.09 | 75.07 ± 0.65 | +0.97 |
| Stanford Cars | Test + labelled photos redacted (ours b) | 73.32 ± 0.90 | 75.41 ± 0.44 | +2.09 |
| EuroSAT | Clean images | 79.51 ± 2.20 | 79.77 ± 2.00 | +0.26 |
| EuroSAT | Test redacted (ours a) | 72.98 ± 2.06 | 72.97 ± 1.51 | -0.01 |
| EuroSAT | Test + labelled photos redacted (ours b) | 69.83 ± 1.95 | 71.65 ± 1.44 | +1.82 |
| FGVC-Aircraft | Clean images | 39.77 ± 1.18 | 41.14 ± 0.75 | +1.37 |
| FGVC-Aircraft | Test redacted (ours a) | 25.04 ± 1.13 | 26.59 ± 0.58 | +1.55 |
| FGVC-Aircraft | Test + labelled photos redacted (ours b) | 23.92 ± 0.41 | 24.03 ± 0.35 | +0.11 |
| DTD | Clean images | 68.75 ± 2.04 | 69.82 ± 1.92 | +1.07 |
| DTD | Test redacted (ours a) | 67.83 ± 1.53 | 68.76 ± 1.57 | +0.93 |
| DTD | Test + labelled photos redacted (ours b) | 68.81 ± 2.06 | 68.77 ± 1.92 | -0.04 |
| Stanford Cars (OpenAI CLIP) | Clean images | 71.19 ± 0.69 | 72.61 ± 0.76 | +1.41 |
| Stanford Cars (OpenAI CLIP) | Test redacted (ours a) | 57.06 ± 0.48 | 58.74 ± 0.52 | +1.68 |
| Stanford Cars (OpenAI CLIP) | Test + labelled photos redacted (ours b) | 54.67 ± 0.64 | 54.84 ± 0.75 | +0.17 |
| EuroSAT (OpenAI CLIP) | Clean images | 74.24 ± 1.55 | 74.71 ± 1.07 | +0.47 |
| EuroSAT (OpenAI CLIP) | Test redacted (ours a) | 66.97 ± 1.54 | 67.26 ± 0.10 | +0.29 |
| EuroSAT (OpenAI CLIP) | Test + labelled photos redacted (ours b) | 69.41 ± 2.85 | 70.65 ± 2.89 | +1.24 |
| FGVC-Aircraft (OpenAI CLIP) | Clean images | 35.43 ± 0.62 | 34.66 ± 1.75 | -0.77 |
| FGVC-Aircraft (OpenAI CLIP) | Test redacted (ours a) | 27.65 ± 0.86 | 27.11 ± 1.46 | -0.54 |
| FGVC-Aircraft (OpenAI CLIP) | Test + labelled photos redacted (ours b) | 25.51 ± 0.32 | 25.39 ± 0.97 | -0.12 |
| DTD (OpenAI CLIP) | Clean images | 61.48 ± 0.87 | 61.37 ± 1.63 | -0.12 |
| DTD (OpenAI CLIP) | Test redacted (ours a) | 59.55 ± 0.68 | 60.36 ± 1.41 | +0.81 |
| DTD (OpenAI CLIP) | Test + labelled photos redacted (ours b) | 60.05 ± 1.65 | 59.06 ± 2.22 | -0.99 |
