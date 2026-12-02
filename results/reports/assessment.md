# Preliminary assessment: baselines and our idea

Training-free few-shot classification with CLIP. Every number is from our own runs, using the CDPS repo's code (einsum fix; otherwise unchanged) and the repo's few-shot splits. Accuracy in %, mean ± std over seeds 1–3.

- **Zero-shot CLIP**: class prompts only, the same prompts CDPS uses.
- **Tip-Adapter** (Zhang et al., ECCV 2022): training-free cache model on the same CLIP features, with the paper's default α = 1, β = 5.5 (no validation-set search).
- **GDA** (Wang et al., ICLR 2024): class means + shared covariance (official formula), no augmentation; its weight α is picked by few-shot leave-one-out since there is no validation split (needs ≥ 2 shots).
- **CDPS** (Ye et al., ECCV 2026): the repo's method, with λ by few-shot leave-one-out.

## 1. Baselines

### OpenCLIP ViT-B/16, LAION-2B (paper's backbone)

**Stanford Cars** (8041 test images; zero-shot CLIP 88.48)

| Shots | Tip-Adapter | GDA | CDPS (ours, reproduced) | CDPS (paper) | Seeds matching the paper |
|---|---|---|---|---|---|
| 1 | 88.71 ± 0.04 | – | 88.48 ± 0.00 | 88.48 ± 0.00 | 3 of 3 |
| 2 | 88.84 ± 0.08 | 83.38 ± 0.65 | 88.81 ± 0.03 | 88.81 ± 0.03 | 3 of 3 |
| 4 | 88.97 ± 0.07 | 87.50 ± 2.01 | 89.04 ± 0.27 | 89.29 ± 0.50 | 2 of 3 |
| 8 | 89.43 ± 0.07 | 90.59 ± 0.17 | 90.10 ± 0.22 | 90.10 ± 0.22 | 3 of 3 |
| 16 | 90.06 ± 0.04 | 92.36 ± 0.12 | 91.00 ± 0.11 | 91.00 ± 0.11 | 3 of 3 |

**EuroSAT** (8100 test images; zero-shot CLIP 54.12)

| Shots | Tip-Adapter | GDA | CDPS (ours, reproduced) | CDPS (paper) | Seeds matching the paper |
|---|---|---|---|---|---|
| 1 | 57.23 ± 1.63 | – | 54.12 ± 0.00 | 54.12 ± 0.00 | 3 of 3 |
| 2 | 61.75 ± 0.87 | 77.59 ± 2.60 | 72.52 ± 3.39 | 72.52 ± 3.39 | 3 of 3 |
| 4 | 68.45 ± 1.80 | 82.20 ± 2.36 | 79.51 ± 2.21 | 79.51 ± 2.21 | 3 of 3 |
| 8 | 74.52 ± 1.24 | 88.27 ± 1.49 | 82.97 ± 0.68 | 82.97 ± 0.68 | 3 of 3 |
| 16 | 80.34 ± 0.49 | 90.76 ± 0.23 | 86.63 ± 0.54 | 86.63 ± 0.54 | 3 of 3 |

**FGVC-Aircraft** (3333 test images; zero-shot CLIP 30.66)

| Shots | Tip-Adapter | GDA | CDPS (ours, reproduced) | CDPS (paper) | Seeds matching the paper |
|---|---|---|---|---|---|
| 1 | 31.13 ± 0.03 | – | 30.66 ± 0.00 | 30.66 ± 0.00 | 3 of 3 |
| 2 | 31.65 ± 0.17 | 33.97 ± 0.97 | 33.72 ± 0.36 | 35.23 ± 1.85 | 0 of 3 |
| 4 | 32.90 ± 0.36 | 42.23 ± 0.32 | 39.80 ± 1.20 | 39.80 ± 1.20 | 3 of 3 |
| 8 | 34.31 ± 0.27 | 48.61 ± 0.16 | 46.47 ± 0.77 | 46.47 ± 0.77 | 3 of 3 |
| 16 | 37.41 ± 0.28 | 54.81 ± 0.66 | 52.68 ± 0.77 | 52.68 ± 0.77 | 3 of 3 |

**DTD** (1692 test images; zero-shot CLIP 62.59)

| Shots | Tip-Adapter | GDA | CDPS (ours, reproduced) | CDPS (paper) | Seeds matching the paper |
|---|---|---|---|---|---|
| 1 | 63.04 ± 0.17 | – | 62.59 ± 0.00 | 62.59 ± 0.00 | 3 of 3 |
| 2 | 63.40 ± 0.15 | 60.93 ± 1.89 | 67.89 ± 1.24 | 67.89 ± 1.24 | 3 of 3 |
| 4 | 64.46 ± 0.15 | 67.22 ± 1.21 | 68.75 ± 2.04 | 68.75 ± 2.04 | 3 of 3 |
| 8 | 66.39 ± 0.24 | 73.21 ± 0.58 | 73.72 ± 0.48 | 73.72 ± 0.48 | 3 of 3 |
| 16 | 68.54 ± 0.03 | 77.40 ± 0.48 | 76.87 ± 0.58 | 76.89 ± 0.59 | 2 of 3 |

### OpenAI CLIP ViT-B/16

**Stanford Cars** (8041 test images; zero-shot CLIP 64.25)

| Shots | Tip-Adapter | GDA | CDPS (ours, reproduced) |
|---|---|---|---|
| 1 | 65.41 ± 0.15 | – | 64.25 ± 0.00 |
| 2 | 66.22 ± 0.06 | 62.85 ± 0.34 | 67.57 ± 0.60 |
| 4 | 67.45 ± 0.24 | 69.84 ± 0.64 | 71.20 ± 0.63 |
| 8 | 69.30 ± 0.16 | 77.82 ± 0.53 | 76.80 ± 0.32 |
| 16 | 72.09 ± 0.45 | 81.97 ± 0.52 | 81.52 ± 0.21 |

**EuroSAT** (8100 test images; zero-shot CLIP 56.51)

| Shots | Tip-Adapter | GDA | CDPS (ours, reproduced) |
|---|---|---|---|
| 1 | 59.21 ± 0.93 | – | 56.51 ± 0.00 |
| 2 | 61.01 ± 0.59 | 72.77 ± 0.27 | 72.94 ± 3.64 |
| 4 | 66.50 ± 2.42 | 76.24 ± 0.72 | 74.29 ± 1.55 |
| 8 | 74.00 ± 1.58 | 84.23 ± 0.56 | 80.03 ± 0.59 |
| 16 | 76.44 ± 2.54 | 88.26 ± 0.42 | 82.98 ± 0.52 |

**FGVC-Aircraft** (3333 test images; zero-shot CLIP 29.76)

| Shots | Tip-Adapter | GDA | CDPS (ours, reproduced) |
|---|---|---|---|
| 1 | 30.03 ± 0.31 | – | 29.76 ± 0.00 |
| 2 | 30.85 ± 0.32 | 29.07 ± 1.35 | 31.29 ± 0.28 |
| 4 | 31.59 ± 0.34 | 35.33 ± 0.82 | 35.45 ± 0.61 |
| 8 | 33.00 ± 0.50 | 42.02 ± 0.90 | 40.71 ± 0.45 |
| 16 | 34.70 ± 0.45 | 48.48 ± 0.87 | 47.62 ± 0.06 |

**DTD** (1692 test images; zero-shot CLIP 50.18)

| Shots | Tip-Adapter | GDA | CDPS (ours, reproduced) |
|---|---|---|---|
| 1 | 51.16 ± 0.15 | – | 50.18 ± 0.00 |
| 2 | 51.40 ± 0.29 | 52.23 ± 1.57 | 54.10 ± 5.54 |
| 4 | 53.51 ± 0.18 | 58.12 ± 1.24 | 61.48 ± 0.87 |
| 8 | 56.21 ± 0.39 | 66.47 ± 0.40 | 65.58 ± 0.58 |
| 16 | 59.65 ± 0.29 | 72.34 ± 1.22 | 69.50 ± 0.53 |

**Reproduction check (paper's backbone):** 55 of 60 (dataset, shots, seed) runs match the paper's per-seed CDPS accuracy exactly; largest difference 4.15 points.

## 2. Mask-aware CDPS and the proposal's baselines (20% redaction, 4-shot)

A square hides 20% of each 224×224 image (test positions seed 0; labelled-photo positions seed 1, as in the pilot). *a* = only test images redacted; *b* = labelled photos redacted the same way too. CDPS accuracy, mean ± std over seeds 1–3. *Recovery* = (method − gray) / (clean − gray), averaged over datasets.

### OpenCLIP ViT-B/16, LAION-2B (paper's backbone): test images redacted

| Method | Stanford Cars | EuroSAT | FGVC-Aircraft | DTD | Recovery vs gray |
|---|---|---|---|---|---|
| Clean images (reference) | 89.04 ± 0.27 | 79.51 ± 2.21 | 39.80 ± 1.20 | 68.75 ± 2.04 | – |
| Unmodified CDPS, gray fill | 43.62 ± 0.28 | 41.22 ± 1.50 | 16.18 ± 0.96 | 58.82 ± 1.92 | – |
| Unmodified CDPS, black fill | 71.88 ± 1.44 | 57.82 ± 4.33 | 25.33 ± 0.45 | 65.98 ± 1.29 | 54% |
| LaMa inpainting + CDPS | 76.46 ± 0.17 | 77.23 ± 1.98 | 28.77 ± 0.68 | 68.91 ± 1.84 | 80% |
| Post-encoding patch removal (gray) | 43.68 ± 0.23 | 42.76 ± 1.57 | 16.11 ± 0.91 | 59.14 ± 1.37 | 2% |
| Constant-token replacement | 32.13 ± 0.42 | 34.07 ± 1.86 | 13.20 ± 1.10 | 54.79 ± 1.61 | -24% |
| Strict any-overlap token drop | 70.37 ± 0.15 | 75.30 ± 2.19 | 22.54 ± 1.41 | 68.03 ± 1.76 | 67% |
| **Mask-aware CDPS (ours)** | 74.10 ± 0.09 | 72.98 ± 2.06 | 25.04 ± 1.13 | 67.83 ± 1.53 | 70% |
| Ours + RA-λ (exploratory) | 74.04 ± 0.03 | 71.53 ± 1.65 | 25.88 ± 0.81 | 68.32 ± 1.11 | 71% |

### OpenCLIP ViT-B/16, LAION-2B (paper's backbone): test images and labelled photos redacted

| Method | Stanford Cars | EuroSAT | FGVC-Aircraft | DTD | Recovery vs gray |
|---|---|---|---|---|---|
| Clean images (reference) | 89.04 ± 0.27 | 79.51 ± 2.21 | 39.80 ± 1.20 | 68.75 ± 2.04 | – |
| Unmodified CDPS, gray fill | 40.69 ± 0.28 | 21.30 ± 0.58 | 9.92 ± 0.65 | 52.48 ± 0.00 | – |
| Unmodified CDPS, black fill | 71.74 ± 0.06 | 67.11 ± 1.62 | 19.96 ± 0.67 | 65.49 ± 1.72 | 64% |
| LaMa inpainting + CDPS | 75.23 ± 0.62 | 75.04 ± 2.63 | 27.57 ± 0.91 | 69.72 ± 1.91 | 82% |
| Post-encoding patch removal (gray) | 43.84 ± 0.48 | 41.78 ± 1.45 | 16.73 ± 0.33 | 52.58 ± 0.28 | 16% |
| Constant-token replacement | 29.64 ± 0.07 | 18.04 ± 0.19 | 6.98 ± 0.43 | 48.11 ± 1.67 | -16% |
| Strict any-overlap token drop | 69.33 ± 0.42 | 73.56 ± 1.82 | 21.49 ± 0.67 | 69.53 ± 1.05 | 73% |
| **Mask-aware CDPS (ours)** | 73.32 ± 0.90 | 69.83 ± 1.95 | 23.92 ± 0.41 | 68.81 ± 2.06 | 75% |

### OpenCLIP ViT-B/16, LAION-2B (paper's backbone): other recognisers, gray fill vs our token drop

| Recogniser | Setting | Stanford Cars | EuroSAT | FGVC-Aircraft | DTD |
|---|---|---|---|---|---|
| Zero-shot CLIP | gray a | 40.89 ± 0.00 | 28.93 ± 0.00 | 10.65 ± 0.00 | 52.48 ± 0.00 |
| Zero-shot CLIP | our drop a | 72.53 ± 0.00 | 46.56 ± 0.00 | 20.88 ± 0.00 | 61.94 ± 0.00 |
| Tip-Adapter | gray a | 41.32 ± 0.11 | 32.18 ± 0.27 | 11.08 ± 0.09 | 53.80 ± 0.07 |
| Tip-Adapter | our drop a | 73.26 ± 0.08 | 57.92 ± 1.02 | 22.41 ± 0.24 | 63.46 ± 0.35 |
| Tip-Adapter | gray b | 42.06 ± 0.01 | 39.02 ± 0.61 | 11.43 ± 0.31 | 55.52 ± 0.36 |
| Tip-Adapter | our drop b | 73.20 ± 0.09 | 58.85 ± 0.82 | 21.99 ± 0.11 | 63.69 ± 0.29 |
| GDA | gray a | 39.41 ± 3.42 | 32.45 ± 4.32 | 13.02 ± 0.36 | 53.23 ± 0.43 |
| GDA | our drop a | 74.15 ± 2.40 | 71.53 ± 3.90 | 29.41 ± 0.89 | 65.66 ± 1.33 |
| GDA | gray b | 38.37 ± 0.36 | 62.11 ± 1.92 | 16.50 ± 0.13 | 58.77 ± 0.93 |
| GDA | our drop b | 68.07 ± 0.90 | 75.08 ± 1.69 | 25.61 ± 0.97 | 64.52 ± 0.98 |
| CDPS | gray a | 43.62 ± 0.28 | 41.22 ± 1.50 | 16.18 ± 0.96 | 58.82 ± 1.92 |
| CDPS | our drop a | 74.10 ± 0.09 | 72.98 ± 2.06 | 25.04 ± 1.13 | 67.83 ± 1.53 |
| CDPS | gray b | 40.69 ± 0.28 | 21.30 ± 0.58 | 9.92 ± 0.65 | 52.48 ± 0.00 |
| CDPS | our drop b | 73.32 ± 0.90 | 69.83 ± 1.95 | 23.92 ± 0.41 | 68.81 ± 2.06 |

λ per seed, standard → RA-λ: Stanford Cars 0.9, 0.8, 0.9 → 0.8, 0.8, 0.9; EuroSAT 0.2, 0.6, 0.4 → 0.0, 0.7, 0.0; FGVC-Aircraft 0.6, 0.4, 0.1 → 0.4, 0.8, 0.5; DTD 0.9, 0.7, 0.9 → 0.9, 0.8, 0.6.

### OpenAI CLIP ViT-B/16: test images redacted

| Method | Stanford Cars | EuroSAT | FGVC-Aircraft | DTD | Recovery vs gray |
|---|---|---|---|---|---|
| Clean images (reference) | 71.20 ± 0.63 | 74.29 ± 1.55 | 35.45 ± 0.61 | 61.48 ± 0.87 | – |
| Unmodified CDPS, gray fill | 52.84 ± 0.69 | 56.79 ± 1.79 | 25.52 ± 0.71 | 54.30 ± 0.83 | – |
| Unmodified CDPS, black fill | 53.63 ± 0.62 | 58.53 ± 2.20 | 26.66 ± 0.80 | 55.87 ± 1.42 | 12% |
| LaMa inpainting + CDPS | 60.25 ± 0.67 | 71.62 ± 1.51 | 28.74 ± 0.46 | 60.95 ± 0.70 | 63% |
| Post-encoding patch removal (gray) | 55.09 ± 0.51 | 58.14 ± 1.41 | 26.62 ± 0.50 | 56.80 ± 0.59 | 16% |
| Constant-token replacement | 52.64 ± 0.37 | 53.06 ± 1.75 | 24.95 ± 0.67 | 56.09 ± 0.24 | -1% |
| Strict any-overlap token drop | 54.38 ± 0.39 | 68.01 ± 1.31 | 25.40 ± 0.53 | 60.42 ± 1.09 | 39% |
| **Mask-aware CDPS (ours)** | 57.06 ± 0.48 | 66.97 ± 1.54 | 27.65 ± 0.86 | 59.55 ± 0.68 | 44% |
| Ours + RA-λ (exploratory) | 57.06 ± 0.48 | 67.84 ± 2.27 | 27.55 ± 0.91 | 60.18 ± 1.50 | 47% |

### OpenAI CLIP ViT-B/16: test images and labelled photos redacted

| Method | Stanford Cars | EuroSAT | FGVC-Aircraft | DTD | Recovery vs gray |
|---|---|---|---|---|---|
| Clean images (reference) | 71.20 ± 0.63 | 74.29 ± 1.55 | 35.45 ± 0.61 | 61.48 ± 0.87 | – |
| Unmodified CDPS, gray fill | 47.27 ± 0.79 | 60.94 ± 2.74 | 22.45 ± 0.29 | 56.80 ± 0.69 | – |
| Unmodified CDPS, black fill | 48.65 ± 0.30 | 61.48 ± 4.25 | 23.24 ± 0.30 | 57.78 ± 0.92 | 9% |
| LaMa inpainting + CDPS | 58.65 ± 0.66 | 71.12 ± 3.14 | 26.93 ± 1.10 | 60.44 ± 1.79 | 59% |
| Post-encoding patch removal (gray) | 51.84 ± 0.92 | 62.64 ± 3.09 | 24.42 ± 0.41 | 57.03 ± 0.42 | 13% |
| Constant-token replacement | 48.09 ± 0.58 | 58.89 ± 2.05 | 22.31 ± 0.77 | 57.45 ± 0.65 | 0% |
| Strict any-overlap token drop | 51.73 ± 0.31 | 65.79 ± 3.97 | 21.79 ± 1.53 | 59.32 ± 2.81 | 26% |
| **Mask-aware CDPS (ours)** | 54.67 ± 0.64 | 69.41 ± 2.85 | 25.51 ± 0.32 | 60.05 ± 1.65 | 47% |

### OpenAI CLIP ViT-B/16: other recognisers, gray fill vs our token drop

| Recogniser | Setting | Stanford Cars | EuroSAT | FGVC-Aircraft | DTD |
|---|---|---|---|---|---|
| Zero-shot CLIP | gray a | 46.23 ± 0.00 | 44.25 ± 0.00 | 21.30 ± 0.00 | 41.31 ± 0.00 |
| Zero-shot CLIP | our drop a | 49.43 ± 0.00 | 49.93 ± 0.00 | 23.19 ± 0.00 | 49.41 ± 0.00 |
| Tip-Adapter | gray a | 47.64 ± 0.10 | 44.90 ± 2.81 | 22.26 ± 0.09 | 44.86 ± 0.25 |
| Tip-Adapter | our drop a | 51.68 ± 0.11 | 57.01 ± 2.36 | 24.53 ± 0.35 | 52.54 ± 0.18 |
| Tip-Adapter | gray b | 47.98 ± 0.19 | 49.37 ± 1.60 | 22.70 ± 0.37 | 47.14 ± 0.19 |
| Tip-Adapter | our drop b | 51.61 ± 0.11 | 59.00 ± 3.14 | 24.19 ± 0.36 | 52.60 ± 0.25 |
| GDA | gray a | 43.83 ± 1.19 | 40.02 ± 5.42 | 23.54 ± 1.35 | 47.78 ± 0.44 |
| GDA | our drop a | 52.52 ± 0.38 | 66.42 ± 2.63 | 27.07 ± 0.82 | 56.23 ± 0.97 |
| GDA | gray b | 44.94 ± 0.09 | 65.76 ± 0.08 | 23.47 ± 0.41 | 55.46 ± 1.13 |
| GDA | our drop b | 48.51 ± 0.24 | 71.50 ± 0.07 | 24.89 ± 0.44 | 56.68 ± 1.12 |
| CDPS | gray a | 52.84 ± 0.69 | 56.79 ± 1.79 | 25.52 ± 0.71 | 54.30 ± 0.83 |
| CDPS | our drop a | 57.06 ± 0.48 | 66.97 ± 1.54 | 27.65 ± 0.86 | 59.55 ± 0.68 |
| CDPS | gray b | 47.27 ± 0.79 | 60.94 ± 2.74 | 22.45 ± 0.29 | 56.80 ± 0.69 |
| CDPS | our drop b | 54.67 ± 0.64 | 69.41 ± 2.85 | 25.51 ± 0.32 | 60.05 ± 1.65 |

λ per seed, standard → RA-λ: Stanford Cars 0.6, 0.6, 0.6 → 0.6, 0.6, 0.6; EuroSAT 0.1, 0.6, 0.5 → 0.4, 0.1, 0.0; FGVC-Aircraft 0.6, 0.6, 0.6 → 0.4, 0.5, 0.5; DTD 0.7, 0.4, 0.6 → 0.5, 0.4, 0.6.

## 3. Cost on the RTX 3090

Test-set feature extraction time per image (decode + redaction + CLIP forward + CDPS mask), first backbone and dataset run; includes data loading, so compare methods within a row.

| Dataset | Unmodified CDPS, gray fill | Unmodified CDPS, black fill | LaMa inpainting + CDPS | Constant-token replacement | Strict any-overlap token drop | **Mask-aware CDPS (ours)** |
|---|---|---|---|---|---|---|
| Stanford Cars | 15.5 ms | 14.8 ms | 33.8 ms | 15.9 ms | 17.9 ms | 16.1 ms |
| EuroSAT | 14.2 ms | 13.6 ms | 31.6 ms | 14.4 ms | 13.7 ms | 14.1 ms |
| FGVC-Aircraft | 16.4 ms | 15.6 ms | 38.6 ms | 18.1 ms | 21.7 ms | 22.4 ms |
| DTD | 20.8 ms | 18.8 ms | 46.8 ms | 20.0 ms | 20.4 ms | 20.6 ms |

## 4. Hidden-content dependence (swap test)

Hidden pixels are replaced by noise, a constant colour, or another class's image while visible pixels and masks stay fixed. The full CDPS pipeline runs with the labelled photos redacted the same way, in deterministic mode. **Pass** = bit-identical model inputs and final class scores for all three replacements, on 100 test images + all labelled photos (paper's backbone).

| Dataset | Where the swap happens | Method | Result | Max score change | Predictions changed (of 100) |
|---|---|---|---|---|---|
| Stanford Cars | 224 input | Post-encoding removal, original image encoded | FAIL | 1.2e-03 | 41 |
| Stanford Cars | 224 input | Post-encoding removal, gray-filled image encoded | **PASS** | 0.0e+00 | 0 |
| Stanford Cars | 224 input | Mask-aware CDPS (drop before attention) | **PASS** | 0.0e+00 | 0 |
| Stanford Cars | original photo, before resize | Mask-aware CDPS, mask = 224 box | FAIL | 2.9e-04 | 12 |
| Stanford Cars | original photo, before resize | Mask-aware CDPS, mask grown by the resize's reach | **PASS** | 0.0e+00 | 0 |
| Stanford Cars | | grown mask covers 22.2% of the image vs the 20% box (+1134 px per image) | | | |
| EuroSAT | 224 input | Post-encoding removal, original image encoded | FAIL | 3.0e-02 | 52 |
| EuroSAT | 224 input | Post-encoding removal, gray-filled image encoded | **PASS** | 0.0e+00 | 0 |
| EuroSAT | 224 input | Mask-aware CDPS (drop before attention) | **PASS** | 0.0e+00 | 0 |
| EuroSAT | original photo, before resize | Mask-aware CDPS, mask = 224 box | FAIL | 2.0e-02 | 34 |
| EuroSAT | original photo, before resize | Mask-aware CDPS, mask grown by the resize's reach | **PASS** | 0.0e+00 | 0 |
| EuroSAT | | grown mask covers 25.0% of the image vs the 20% box (+2558 px per image) | | | |
| FGVC-Aircraft | 224 input | Post-encoding removal, original image encoded | FAIL | 1.5e-03 | 69 |
| FGVC-Aircraft | 224 input | Post-encoding removal, gray-filled image encoded | **PASS** | 0.0e+00 | 0 |
| FGVC-Aircraft | 224 input | Mask-aware CDPS (drop before attention) | **PASS** | 0.0e+00 | 0 |
| FGVC-Aircraft | original photo, before resize | Mask-aware CDPS, mask = 224 box | FAIL | 1.0e-03 | 30 |
| FGVC-Aircraft | original photo, before resize | Mask-aware CDPS, mask grown by the resize's reach | **PASS** | 0.0e+00 | 0 |
| FGVC-Aircraft | | grown mask covers 22.3% of the image vs the 20% box (+1203 px per image) | | | |
| DTD | 224 input | Post-encoding removal, original image encoded | FAIL | 2.5e-03 | 36 |
| DTD | 224 input | Post-encoding removal, gray-filled image encoded | **PASS** | 0.0e+00 | 0 |
| DTD | 224 input | Mask-aware CDPS (drop before attention) | **PASS** | 0.0e+00 | 0 |
| DTD | original photo, before resize | Mask-aware CDPS, mask = 224 box | FAIL | 7.3e-04 | 10 |
| DTD | original photo, before resize | Mask-aware CDPS, mask grown by the resize's reach | **PASS** | 0.0e+00 | 0 |
| DTD | | grown mask covers 22.2% of the image vs the 20% box (+1136 px per image) | | | |

## Notes

- **OpenAI ViT-B/16** runs with its QuickGELU activation. The repo maps it to the GELU config, which only triggers a warning, so we fix the mapping in memory; the repo file is unchanged.
- **Runs** were done on the shared RTX 3090 when no other user's job was on the GPU, in chunks under 20 minutes. Code: `src/cdps_inproc.py`, `experiments/baselines.py`, `experiments/idea.py`; runner `runners/run.sh`.
