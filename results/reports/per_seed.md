# Per-seed results

Seeds 1–3 choose the 4 labelled photos per class (and, in setting b, where their redaction goes). Test-photo boxes use seed 0 and are the same for every method. Mean ± sample standard deviation over the 3 seeds. Top-1 accuracy (%).

## OpenCLIP ViT-B/16, LAION-2B (the paper's backbone), 20% square, test photos redacted (a)

| Dataset · method | Seed 1 | Seed 2 | Seed 3 | Mean ± SD |
|---|---|---|---|---|
| Stanford Cars · clean | 89.32 | 88.67 | 89.13 | 89.04 ± 0.33 |
| Stanford Cars · Gray fill | 43.23 | 43.89 | 43.73 | 43.62 ± 0.34 |
| Stanford Cars · Black fill | 73.19 | 69.87 | 72.57 | 71.88 ± 1.77 |
| Stanford Cars · Blur (leaks) | 74.44 | 72.88 | 74.49 | 73.94 ± 0.92 |
| Stanford Cars · Pixelation (leaks) | 75.44 | 74.17 | 75.04 | 74.88 ± 0.65 |
| Stanford Cars · LaMa inpainting | 76.36 | 76.32 | 76.69 | 76.46 ± 0.20 |
| Stanford Cars · Ours (mask-aware drop) | 74.22 | 74.01 | 74.08 | 74.10 ± 0.11 |
| Stanford Cars · Mask-free fix (gray) | 75.10 | 74.37 | 74.37 | 74.61 ± 0.42 |
| EuroSAT · clean | 76.46 | 81.63 | 80.44 | 79.51 ± 2.71 |
| EuroSAT · Gray fill | 39.52 | 43.16 | 40.99 | 41.22 ± 1.83 |
| EuroSAT · Black fill | 52.80 | 63.36 | 57.30 | 57.82 ± 5.30 |
| EuroSAT · Blur (leaks) | 55.86 | 66.49 | 63.51 | 61.95 ± 5.48 |
| EuroSAT · Pixelation (leaks) | 62.02 | 70.51 | 68.14 | 66.89 ± 4.38 |
| EuroSAT · LaMa inpainting | 74.44 | 78.77 | 78.48 | 77.23 ± 2.42 |
| EuroSAT · Ours (mask-aware drop) | 70.14 | 74.96 | 73.84 | 72.98 ± 2.52 |
| EuroSAT · Mask-free fix (gray) | 66.60 | 72.98 | 69.59 | 69.72 ± 3.19 |
| FGVC-Aircraft · clean | 39.84 | 41.25 | 38.31 | 39.80 ± 1.47 |
| FGVC-Aircraft · Gray fill | 15.36 | 17.52 | 15.66 | 16.18 ± 1.17 |
| FGVC-Aircraft · Black fill | 25.23 | 25.92 | 24.84 | 25.33 ± 0.55 |
| FGVC-Aircraft · Blur (leaks) | 25.68 | 26.73 | 25.44 | 25.95 ± 0.69 |
| FGVC-Aircraft · Pixelation (leaks) | 26.64 | 28.17 | 26.52 | 27.11 ± 0.92 |
| FGVC-Aircraft · LaMa inpainting | 28.29 | 29.73 | 28.29 | 28.77 ± 0.83 |
| FGVC-Aircraft · Ours (mask-aware drop) | 25.20 | 26.34 | 23.58 | 25.04 ± 1.39 |
| FGVC-Aircraft · Mask-free fix (gray) | 26.61 | 27.42 | 24.48 | 26.17 ± 1.52 |
| DTD · clean | 67.55 | 71.63 | 67.08 | 68.75 ± 2.50 |
| DTD · Gray fill | 57.74 | 61.52 | 57.21 | 58.82 ± 2.35 |
| DTD · Black fill | 65.19 | 67.79 | 64.95 | 65.98 ± 1.57 |
| DTD · Blur (leaks) | 65.54 | 68.32 | 64.78 | 66.21 ± 1.86 |
| DTD · Pixelation (leaks) | 65.37 | 68.91 | 64.30 | 66.19 ± 2.41 |
| DTD · LaMa inpainting | 67.67 | 71.51 | 67.55 | 68.91 ± 2.25 |
| DTD · Ours (mask-aware drop) | 66.96 | 69.98 | 66.55 | 67.83 ± 1.87 |
| DTD · Mask-free fix (gray) | 67.02 | 70.33 | 66.61 | 67.99 ± 2.04 |

## OpenCLIP ViT-B/16, LAION-2B (the paper's backbone), 20% square, test and labelled photos redacted (b)

| Dataset · method | Seed 1 | Seed 2 | Seed 3 | Mean ± SD |
|---|---|---|---|---|
| Stanford Cars · clean | 89.32 | 88.67 | 89.13 | 89.04 ± 0.33 |
| Stanford Cars · Gray fill | 40.89 | 40.89 | 40.29 | 40.69 ± 0.35 |
| Stanford Cars · Black fill | 71.81 | 71.66 | 71.74 | 71.74 ± 0.08 |
| Stanford Cars · Blur (leaks) | 73.24 | 73.41 | 74.26 | 73.64 ± 0.55 |
| Stanford Cars · Pixelation (leaks) | 73.75 | 72.40 | 73.36 | 73.17 ± 0.69 |
| Stanford Cars · LaMa inpainting | 75.00 | 74.61 | 76.07 | 75.23 ± 0.76 |
| Stanford Cars · Ours (mask-aware drop) | 74.23 | 72.09 | 73.64 | 73.32 ± 1.11 |
| Stanford Cars · Mask-free fix (gray) | 74.28 | 70.08 | 74.13 | 72.83 ± 2.38 |
| EuroSAT · clean | 76.46 | 81.63 | 80.44 | 79.51 ± 2.71 |
| EuroSAT · Gray fill | 21.91 | 21.46 | 20.52 | 21.30 ± 0.71 |
| EuroSAT · Black fill | 64.94 | 67.53 | 68.85 | 67.11 ± 1.99 |
| EuroSAT · Blur (leaks) | 72.02 | 66.94 | 73.02 | 70.66 ± 3.26 |
| EuroSAT · Pixelation (leaks) | 67.09 | 65.83 | 70.05 | 67.66 ± 2.17 |
| EuroSAT · LaMa inpainting | 71.43 | 76.07 | 77.63 | 75.04 ± 3.22 |
| EuroSAT · Ours (mask-aware drop) | 72.38 | 67.63 | 69.49 | 69.83 ± 2.39 |
| EuroSAT · Mask-free fix (gray) | 66.62 | 68.93 | 71.06 | 68.87 ± 2.22 |
| FGVC-Aircraft · clean | 39.84 | 41.25 | 38.31 | 39.80 ± 1.47 |
| FGVC-Aircraft · Gray fill | 10.32 | 9.00 | 10.44 | 9.92 ± 0.80 |
| FGVC-Aircraft · Black fill | 20.49 | 19.02 | 20.37 | 19.96 ± 0.82 |
| FGVC-Aircraft · Blur (leaks) | 22.44 | 23.01 | 23.16 | 22.87 ± 0.38 |
| FGVC-Aircraft · Pixelation (leaks) | 21.00 | 22.77 | 23.10 | 22.29 ± 1.13 |
| FGVC-Aircraft · LaMa inpainting | 26.94 | 28.86 | 26.91 | 27.57 ± 1.12 |
| FGVC-Aircraft · Ours (mask-aware drop) | 23.40 | 24.39 | 23.97 | 23.92 ± 0.50 |
| FGVC-Aircraft · Mask-free fix (gray) | 24.54 | 25.71 | 23.85 | 24.70 ± 0.94 |
| DTD · clean | 67.55 | 71.63 | 67.08 | 68.75 ± 2.50 |
| DTD · Gray fill | 52.48 | 52.48 | 52.48 | 52.48 ± 0.00 |
| DTD · Black fill | 65.31 | 67.67 | 63.48 | 65.49 ± 2.10 |
| DTD · Blur (leaks) | 67.26 | 68.74 | 66.43 | 67.48 ± 1.17 |
| DTD · Pixelation (leaks) | 66.73 | 65.13 | 64.18 | 65.35 ± 1.29 |
| DTD · LaMa inpainting | 70.15 | 71.81 | 67.20 | 69.72 ± 2.33 |
| DTD · Ours (mask-aware drop) | 70.33 | 70.21 | 65.90 | 68.81 ± 2.52 |
| DTD · Mask-free fix (gray) | 69.92 | 70.21 | 65.66 | 68.60 ± 2.55 |

## COCO people hidden vs Unsafe2Safe, OpenCLIP ViT-B/16, LAION-2B, setting a

| Method | Seed 1 | Seed 2 | Seed 3 | Mean ± SD | Minus original, per seed |
|---|---|---|---|---|---|
| Original photos | 80.38 | 74.12 | 79.91 | 78.14 ± 3.49 | +0.00, +0.00, +0.00 |
| Unsafe2Safe | 71.66 | 67.64 | 72.13 | 70.48 ± 2.47 | -8.72, -6.48, -7.78 |
| Gray fill | 76.19 | 72.31 | 75.79 | 74.76 ± 2.13 | -4.19, -1.81, -4.12 |
| Black fill | 78.72 | 75.14 | 78.43 | 77.43 ± 1.99 | -1.66, +1.02, -1.48 |
| Blur (leaks) | 79.91 | 76.19 | 79.73 | 78.61 ± 2.10 | -0.47, +2.07, -0.18 |
| LaMa inpainting | 80.53 | 77.13 | 80.64 | 79.43 ± 2.00 | +0.15, +3.01, +0.73 |
| Ours (mask-aware drop) | 80.17 | 76.95 | 79.73 | 78.95 ± 1.75 | -0.21, +2.83, -0.18 |
| Mask-free fix (gray) | 79.95 | 79.33 | 79.52 | 79.60 ± 0.32 | -0.43, +5.21, -0.39 |

## COCO people hidden vs Unsafe2Safe, OpenAI CLIP ViT-B/16, setting a

| Method | Seed 1 | Seed 2 | Seed 3 | Mean ± SD | Minus original, per seed |
|---|---|---|---|---|---|
| Original photos | 77.34 | 76.29 | 77.42 | 77.02 ± 0.63 | +0.00, +0.00, +0.00 |
| Unsafe2Safe | 69.56 | 68.87 | 70.50 | 69.64 ± 0.82 | -7.78, -7.42, -6.92 |
| Gray fill | 75.39 | 75.21 | 76.62 | 75.74 ± 0.77 | -1.95, -1.08, -0.80 |
| Black fill | 76.00 | 75.61 | 76.47 | 76.03 ± 0.43 | -1.34, -0.68, -0.95 |
| Blur (leaks) | 76.98 | 76.58 | 77.74 | 77.10 ± 0.59 | -0.36, +0.29, +0.32 |
| LaMa inpainting | 77.63 | 78.07 | 77.92 | 77.87 ± 0.22 | +0.29, +1.78, +0.50 |
| Ours (mask-aware drop) | 78.25 | 78.18 | 78.18 | 78.20 ± 0.04 | +0.91, +1.89, +0.76 |
| Mask-free fix (gray) | 76.84 | 76.51 | 77.20 | 76.85 ± 0.35 | -0.50, +0.22, -0.22 |
