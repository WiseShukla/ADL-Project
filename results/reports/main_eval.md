# Main evaluation (proposal)

CDPS, 4-shot, mean over seeds 1–3, top-1 accuracy (%). *a* = test images redacted, labelled photos clean; *b* = labelled photos redacted too (other positions). † = leaks hidden content (fails the swap test by construction: blurred / block-averaged values are computed from the hidden pixels). Gray, black, LaMa, ours and the mask-free fix depend on visible pixels only. Built by main_table.py from main_eval.py.

**Check:** at 20% squares, 48 of 48 (method, backbone, dataset) results from this pipeline are identical (accuracy, λ, patch-only and text-only, every seed, a and b) to the earlier runs (idea.py, maskfree_fix.py).

## Redaction level sweep — OpenCLIP ViT-B/16, LAION-2B (paper's backbone), test images redacted (a)

| Dataset | Method | 5% | 10% | 15% | 20% |
|---|---|---|---|---|---|
| Cars | *Clean (no redaction)* | 89.0 | 89.0 | 89.0 | 89.0 |
| Cars | Gray fill | 85.1 | 75.2 | 60.5 | 43.6 |
| Cars | Black fill | 86.1 | 82.5 | 77.6 | 71.9 |
| Cars | Blur (σ 12 px) † | 86.8 | 83.5 | 79.2 | 73.9 |
| Cars | Pixelation (16 px) † | 86.9 | 83.8 | 79.7 | 74.9 |
| Cars | LaMa inpainting | 88.2 | 85.5 | 81.5 | 76.5 |
| Cars | **Ours: mask-aware drop** | 87.0 | 83.8 | 79.5 | 74.1 |
| Cars | Mask-free fix, gray input | 86.8 | 84.0 | 79.9 | 74.6 |
| Cars | Mask-free fix, black input | 86.5 | 83.5 | 79.2 | 74.2 |
| EuroSAT | *Clean (no redaction)* | 79.5 | 79.5 | 79.5 | 79.5 |
| EuroSAT | Gray fill | 71.3 | 62.3 | 51.4 | 41.2 |
| EuroSAT | Black fill | 71.6 | 66.4 | 61.6 | 57.8 |
| EuroSAT | Blur (σ 12 px) † | 74.9 | 70.7 | 65.6 | 62.0 |
| EuroSAT | Pixelation (16 px) † | 75.8 | 73.3 | 70.2 | 66.9 |
| EuroSAT | LaMa inpainting | 79.1 | 78.4 | 77.8 | 77.2 |
| EuroSAT | **Ours: mask-aware drop** | 76.7 | 75.6 | 74.4 | 73.0 |
| EuroSAT | Mask-free fix, gray input | 74.0 | 72.9 | 71.2 | 69.7 |
| EuroSAT | Mask-free fix, black input | 73.0 | 70.6 | 68.7 | 66.5 |
| Aircraft | *Clean (no redaction)* | 39.8 | 39.8 | 39.8 | 39.8 |
| Aircraft | Gray fill | 35.8 | 29.3 | 22.1 | 16.2 |
| Aircraft | Black fill | 37.5 | 33.9 | 29.5 | 25.3 |
| Aircraft | Blur (σ 12 px) † | 37.6 | 33.7 | 29.8 | 25.9 |
| Aircraft | Pixelation (16 px) † | 37.7 | 34.4 | 30.8 | 27.1 |
| Aircraft | LaMa inpainting | 38.5 | 35.9 | 32.6 | 28.8 |
| Aircraft | **Ours: mask-aware drop** | 37.5 | 34.2 | 30.1 | 25.0 |
| Aircraft | Mask-free fix, gray input | 37.7 | 34.2 | 30.3 | 26.2 |
| Aircraft | Mask-free fix, black input | 37.5 | 34.3 | 30.3 | 25.8 |
| DTD | *Clean (no redaction)* | 68.8 | 68.8 | 68.8 | 68.8 |
| DTD | Gray fill | 68.4 | 65.6 | 62.5 | 58.8 |
| DTD | Black fill | 68.5 | 67.5 | 66.3 | 66.0 |
| DTD | Blur (σ 12 px) † | 68.9 | 67.7 | 67.4 | 66.2 |
| DTD | Pixelation (16 px) † | 69.2 | 68.6 | 66.9 | 66.2 |
| DTD | LaMa inpainting | 68.8 | 68.7 | 68.7 | 68.9 |
| DTD | **Ours: mask-aware drop** | 68.9 | 68.5 | 69.0 | 67.8 |
| DTD | Mask-free fix, gray input | 68.9 | 68.7 | 68.4 | 68.0 |
| DTD | Mask-free fix, black input | 68.9 | 68.9 | 68.2 | 68.1 |

## Redaction level sweep — OpenCLIP ViT-B/16, LAION-2B (paper's backbone), test images and labelled photos redacted (b)

| Dataset | Method | 5% | 10% | 15% | 20% |
|---|---|---|---|---|---|
| Cars | *Clean (no redaction)* | 89.0 | 89.0 | 89.0 | 89.0 |
| Cars | Gray fill | 83.3 | 73.3 | 57.8 | 40.7 |
| Cars | Black fill | 85.3 | 82.0 | 77.1 | 71.7 |
| Cars | Blur (σ 12 px) † | 86.7 | 82.4 | 78.9 | 73.6 |
| Cars | Pixelation (16 px) † | 86.8 | 82.1 | 78.4 | 73.2 |
| Cars | LaMa inpainting | 88.1 | 84.9 | 81.4 | 75.2 |
| Cars | **Ours: mask-aware drop** | 86.9 | 82.8 | 78.8 | 73.3 |
| Cars | Mask-free fix, gray input | 85.5 | 83.7 | 79.3 | 72.8 |
| Cars | Mask-free fix, black input | 86.3 | 83.2 | 78.6 | 72.7 |
| EuroSAT | *Clean (no redaction)* | 79.5 | 79.5 | 79.5 | 79.5 |
| EuroSAT | Gray fill | 62.1 | 41.9 | 33.8 | 21.3 |
| EuroSAT | Black fill | 73.7 | 67.1 | 65.3 | 67.1 |
| EuroSAT | Blur (σ 12 px) † | 75.5 | 72.4 | 71.8 | 70.7 |
| EuroSAT | Pixelation (16 px) † | 71.6 | 69.4 | 67.8 | 67.7 |
| EuroSAT | LaMa inpainting | 76.7 | 76.6 | 76.9 | 75.0 |
| EuroSAT | **Ours: mask-aware drop** | 76.4 | 75.0 | 74.9 | 69.8 |
| EuroSAT | Mask-free fix, gray input | 74.0 | 70.8 | 71.9 | 68.9 |
| EuroSAT | Mask-free fix, black input | 70.6 | 68.2 | 63.3 | 63.9 |
| Aircraft | *Clean (no redaction)* | 39.8 | 39.8 | 39.8 | 39.8 |
| Aircraft | Gray fill | 30.5 | 19.6 | 13.5 | 9.9 |
| Aircraft | Black fill | 33.8 | 28.4 | 23.6 | 20.0 |
| Aircraft | Blur (σ 12 px) † | 36.4 | 30.6 | 26.0 | 22.9 |
| Aircraft | Pixelation (16 px) † | 36.2 | 30.5 | 26.0 | 22.3 |
| Aircraft | LaMa inpainting | 39.1 | 36.1 | 32.6 | 27.6 |
| Aircraft | **Ours: mask-aware drop** | 36.6 | 32.6 | 28.5 | 23.9 |
| Aircraft | Mask-free fix, gray input | 38.0 | 32.2 | 28.3 | 24.7 |
| Aircraft | Mask-free fix, black input | 35.6 | 31.1 | 27.2 | 24.0 |
| DTD | *Clean (no redaction)* | 68.8 | 68.8 | 68.8 | 68.8 |
| DTD | Gray fill | 66.3 | 59.2 | 56.6 | 52.5 |
| DTD | Black fill | 68.4 | 67.9 | 65.6 | 65.5 |
| DTD | Blur (σ 12 px) † | 70.2 | 68.9 | 67.3 | 67.5 |
| DTD | Pixelation (16 px) † | 70.2 | 67.8 | 65.8 | 65.3 |
| DTD | LaMa inpainting | 70.3 | 68.9 | 70.9 | 69.7 |
| DTD | **Ours: mask-aware drop** | 69.5 | 70.1 | 69.7 | 68.8 |
| DTD | Mask-free fix, gray input | 70.2 | 68.6 | 68.3 | 68.6 |
| DTD | Mask-free fix, black input | 69.4 | 68.8 | 68.3 | 68.9 |

## Redaction level sweep — OpenAI CLIP ViT-B/16, test images redacted (a)

| Dataset | Method | 5% | 10% | 15% | 20% |
|---|---|---|---|---|---|
| Cars | *Clean (no redaction)* | 71.2 | 71.2 | 71.2 | 71.2 |
| Cars | Gray fill | 67.3 | 62.9 | 57.8 | 52.8 |
| Cars | Black fill | 67.7 | 63.0 | 58.2 | 53.6 |
| Cars | Blur (σ 12 px) † | 68.0 | 64.0 | 59.4 | 55.0 |
| Cars | Pixelation (16 px) † | 68.3 | 64.5 | 60.2 | 56.0 |
| Cars | LaMa inpainting | 70.4 | 68.2 | 64.6 | 60.2 |
| Cars | **Ours: mask-aware drop** | 68.7 | 65.3 | 61.4 | 57.1 |
| Cars | Mask-free fix, gray input | 68.1 | 64.8 | 60.7 | 56.7 |
| Cars | Mask-free fix, black input | 68.1 | 64.6 | 60.8 | 56.7 |
| EuroSAT | *Clean (no redaction)* | 74.3 | 74.3 | 74.3 | 74.3 |
| EuroSAT | Gray fill | 70.3 | 66.5 | 61.9 | 56.8 |
| EuroSAT | Black fill | 69.0 | 65.8 | 62.4 | 58.5 |
| EuroSAT | Blur (σ 12 px) † | 70.3 | 65.6 | 61.9 | 57.5 |
| EuroSAT | Pixelation (16 px) † | 71.2 | 68.1 | 65.1 | 61.6 |
| EuroSAT | LaMa inpainting | 74.0 | 73.2 | 72.6 | 71.6 |
| EuroSAT | **Ours: mask-aware drop** | 72.7 | 71.4 | 69.6 | 67.0 |
| EuroSAT | Mask-free fix, gray input | 72.2 | 70.9 | 69.2 | 66.8 |
| EuroSAT | Mask-free fix, black input | 70.3 | 68.9 | 66.7 | 64.2 |
| Aircraft | *Clean (no redaction)* | 35.4 | 35.4 | 35.4 | 35.4 |
| Aircraft | Gray fill | 34.0 | 31.7 | 28.5 | 25.5 |
| Aircraft | Black fill | 34.6 | 31.7 | 29.0 | 26.7 |
| Aircraft | Blur (σ 12 px) † | 34.1 | 31.9 | 29.1 | 26.8 |
| Aircraft | Pixelation (16 px) † | 34.3 | 32.1 | 29.0 | 26.3 |
| Aircraft | LaMa inpainting | 34.6 | 33.5 | 31.3 | 28.7 |
| Aircraft | **Ours: mask-aware drop** | 34.4 | 32.8 | 29.9 | 27.7 |
| Aircraft | Mask-free fix, gray input | 34.7 | 32.6 | 30.3 | 27.2 |
| Aircraft | Mask-free fix, black input | 34.7 | 32.6 | 29.9 | 27.2 |
| DTD | *Clean (no redaction)* | 61.5 | 61.5 | 61.5 | 61.5 |
| DTD | Gray fill | 59.6 | 57.8 | 56.3 | 54.3 |
| DTD | Black fill | 59.3 | 57.9 | 57.2 | 55.9 |
| DTD | Blur (σ 12 px) † | 59.5 | 59.3 | 57.5 | 56.2 |
| DTD | Pixelation (16 px) † | 59.6 | 59.0 | 58.0 | 56.4 |
| DTD | LaMa inpainting | 61.3 | 61.0 | 61.1 | 61.0 |
| DTD | **Ours: mask-aware drop** | 60.8 | 60.6 | 60.2 | 59.6 |
| DTD | Mask-free fix, gray input | 60.6 | 60.3 | 59.7 | 59.4 |
| DTD | Mask-free fix, black input | 59.9 | 60.2 | 59.8 | 59.3 |

## Redaction level sweep — OpenAI CLIP ViT-B/16, test images and labelled photos redacted (b)

| Dataset | Method | 5% | 10% | 15% | 20% |
|---|---|---|---|---|---|
| Cars | *Clean (no redaction)* | 71.2 | 71.2 | 71.2 | 71.2 |
| Cars | Gray fill | 64.8 | 58.9 | 52.4 | 47.3 |
| Cars | Black fill | 65.4 | 58.8 | 52.8 | 48.7 |
| Cars | Blur (σ 12 px) † | 66.4 | 61.2 | 55.6 | 50.1 |
| Cars | Pixelation (16 px) † | 65.4 | 60.4 | 54.8 | 50.1 |
| Cars | LaMa inpainting | 70.2 | 67.2 | 62.7 | 58.7 |
| Cars | **Ours: mask-aware drop** | 67.4 | 63.3 | 59.0 | 54.7 |
| Cars | Mask-free fix, gray input | 66.8 | 62.2 | 57.3 | 53.2 |
| Cars | Mask-free fix, black input | 66.4 | 62.2 | 57.4 | 53.2 |
| EuroSAT | *Clean (no redaction)* | 74.3 | 74.3 | 74.3 | 74.3 |
| EuroSAT | Gray fill | 71.9 | 67.2 | 64.7 | 60.9 |
| EuroSAT | Black fill | 71.6 | 68.5 | 66.6 | 61.5 |
| EuroSAT | Blur (σ 12 px) † | 70.0 | 69.4 | 63.7 | 62.6 |
| EuroSAT | Pixelation (16 px) † | 70.7 | 67.9 | 66.5 | 63.5 |
| EuroSAT | LaMa inpainting | 73.6 | 75.7 | 73.5 | 71.1 |
| EuroSAT | **Ours: mask-aware drop** | 73.9 | 72.2 | 71.8 | 69.4 |
| EuroSAT | Mask-free fix, gray input | 71.4 | 70.7 | 68.9 | 67.3 |
| EuroSAT | Mask-free fix, black input | 69.0 | 71.0 | 68.3 | 64.0 |
| Aircraft | *Clean (no redaction)* | 35.4 | 35.4 | 35.4 | 35.4 |
| Aircraft | Gray fill | 30.3 | 27.6 | 24.2 | 22.4 |
| Aircraft | Black fill | 30.3 | 26.7 | 25.0 | 23.2 |
| Aircraft | Blur (σ 12 px) † | 33.2 | 28.8 | 25.7 | 22.7 |
| Aircraft | Pixelation (16 px) † | 32.2 | 29.3 | 25.1 | 22.6 |
| Aircraft | LaMa inpainting | 34.5 | 32.8 | 30.6 | 26.9 |
| Aircraft | **Ours: mask-aware drop** | 34.0 | 31.1 | 27.2 | 25.5 |
| Aircraft | Mask-free fix, gray input | 32.0 | 28.4 | 26.4 | 24.3 |
| Aircraft | Mask-free fix, black input | 31.8 | 28.8 | 26.8 | 23.6 |
| DTD | *Clean (no redaction)* | 61.5 | 61.5 | 61.5 | 61.5 |
| DTD | Gray fill | 59.2 | 58.8 | 55.7 | 56.8 |
| DTD | Black fill | 60.5 | 59.9 | 57.5 | 57.8 |
| DTD | Blur (σ 12 px) † | 61.3 | 59.5 | 58.6 | 57.6 |
| DTD | Pixelation (16 px) † | 60.3 | 60.4 | 56.6 | 57.3 |
| DTD | LaMa inpainting | 60.9 | 61.6 | 61.4 | 60.4 |
| DTD | **Ours: mask-aware drop** | 60.1 | 60.7 | 59.0 | 60.0 |
| DTD | Mask-free fix, gray input | 60.9 | 59.1 | 58.4 | 60.1 |
| DTD | Mask-free fix, black input | 60.1 | 59.5 | 59.5 | 59.0 |

## Recovery of the gray-fill loss, averaged over the 4 datasets

Recovery = (method − gray) / (clean − gray): 0% = no better than gray, 100% = back to clean.

| Backbone | Setting | Method | 5% | 10% | 15% | 20% |
|---|---|---|---|---|---|---|
| OpenCLIP ViT-B/16 | a | Black fill | – | 45% | 50% | 54% |
| OpenCLIP ViT-B/16 | a | Blur (σ 12 px) † | – | 55% | 60% | 59% |
| OpenCLIP ViT-B/16 | a | Pixelation (16 px) † | – | 68% | 64% | 64% |
| OpenCLIP ViT-B/16 | a | LaMa inpainting | – | 82% | 82% | 80% |
| OpenCLIP ViT-B/16 | a | **Ours: mask-aware drop** | – | 70% | 74% | 70% |
| OpenCLIP ViT-B/16 | a | Mask-free fix, gray input | – | 67% | 70% | 69% |
| OpenCLIP ViT-B/16 | a | Mask-free fix, black input | – | 65% | 66% | 67% |
| OpenCLIP ViT-B/16 | b | Black fill | 56% | 64% | 61% | 64% |
| OpenCLIP ViT-B/16 | b | Blur (σ 12 px) † | 90% | 74% | 72% | 72% |
| OpenCLIP ViT-B/16 | b | Pixelation (16 px) † | 84% | 68% | 66% | 67% |
| OpenCLIP ViT-B/16 | b | LaMa inpainting | 106% | 87% | 90% | 82% |
| OpenCLIP ViT-B/16 | b | **Ours: mask-aware drop** | 85% | 82% | 80% | 75% |
| OpenCLIP ViT-B/16 | b | Mask-free fix, gray input | 86% | 76% | 76% | 74% |
| OpenCLIP ViT-B/16 | b | Mask-free fix, black input | 71% | 73% | 70% | 72% |
| OpenAI CLIP ViT-B/16 | a | Black fill | 0% | -1% | 7% | 12% |
| OpenAI CLIP ViT-B/16 | a | Blur (σ 12 px) † | 3% | 12% | 11% | 14% |
| OpenAI CLIP ViT-B/16 | a | Pixelation (16 px) † | 16% | 20% | 21% | 21% |
| OpenAI CLIP ViT-B/16 | a | LaMa inpainting | 75% | 72% | 68% | 63% |
| OpenAI CLIP ViT-B/16 | a | **Ours: mask-aware drop** | 46% | 49% | 46% | 44% |
| OpenAI CLIP ViT-B/16 | a | Mask-free fix, gray input | 42% | 43% | 43% | 42% |
| OpenAI CLIP ViT-B/16 | a | Mask-free fix, black input | 21% | 35% | 37% | 38% |
| OpenAI CLIP ViT-B/16 | b | Black fill | 13% | 12% | 15% | 9% |
| OpenAI CLIP ViT-B/16 | b | Blur (σ 12 px) † | 22% | 23% | 18% | 11% |
| OpenAI CLIP ViT-B/16 | b | Pixelation (16 px) † | 10% | 26% | 14% | 11% |
| OpenAI CLIP ViT-B/16 | b | LaMa inpainting | 78% | 90% | 76% | 59% |
| OpenAI CLIP ViT-B/16 | b | **Ours: mask-aware drop** | 59% | 55% | 48% | 47% |
| OpenAI CLIP ViT-B/16 | b | Mask-free fix, gray input | 28% | 24% | 34% | 39% |
| OpenAI CLIP ViT-B/16 | b | Mask-free fix, black input | -9% | 31% | 38% | 26% |

## Irregular shapes: one square vs cloud-like blobs, 20% hidden

| Backbone | Dataset | Method | Square a | Blobs a | Square b | Blobs b |
|---|---|---|---|---|---|---|
| OpenCLIP ViT-B/16 | Cars | Gray fill | 43.6 | 65.7 | 40.7 | 63.3 |
| OpenCLIP ViT-B/16 | Cars | Black fill | 71.9 | 76.1 | 71.7 | 75.1 |
| OpenCLIP ViT-B/16 | Cars | Blur (σ 12 px) † | 73.9 | 78.4 | 73.6 | 77.3 |
| OpenCLIP ViT-B/16 | Cars | Pixelation (16 px) † | 74.9 | 79.2 | 73.2 | 78.0 |
| OpenCLIP ViT-B/16 | Cars | LaMa inpainting | 76.5 | 84.9 | 75.2 | 84.3 |
| OpenCLIP ViT-B/16 | Cars | **Ours: mask-aware drop** | 74.1 | 79.9 | 73.3 | 79.7 |
| OpenCLIP ViT-B/16 | Cars | Mask-free fix, gray input | 74.6 | 78.4 | 72.8 | 77.8 |
| OpenCLIP ViT-B/16 | Cars | Mask-free fix, black input | 74.2 | 77.4 | 72.7 | 77.0 |
| OpenCLIP ViT-B/16 | EuroSAT | Gray fill | 41.2 | 46.1 | 21.3 | 42.6 |
| OpenCLIP ViT-B/16 | EuroSAT | Black fill | 57.8 | 56.9 | 67.1 | 50.4 |
| OpenCLIP ViT-B/16 | EuroSAT | Blur (σ 12 px) † | 62.0 | 62.5 | 70.7 | 69.2 |
| OpenCLIP ViT-B/16 | EuroSAT | Pixelation (16 px) † | 66.9 | 66.0 | 67.7 | 69.3 |
| OpenCLIP ViT-B/16 | EuroSAT | LaMa inpainting | 77.2 | 77.1 | 75.0 | 76.3 |
| OpenCLIP ViT-B/16 | EuroSAT | **Ours: mask-aware drop** | 73.0 | 73.2 | 69.8 | 75.9 |
| OpenCLIP ViT-B/16 | EuroSAT | Mask-free fix, gray input | 69.7 | 65.7 | 68.9 | 68.5 |
| OpenCLIP ViT-B/16 | EuroSAT | Mask-free fix, black input | 66.5 | 60.9 | 63.9 | 59.7 |
| OpenCLIP ViT-B/16 | Aircraft | Gray fill | 16.2 | 28.1 | 9.9 | 19.8 |
| OpenCLIP ViT-B/16 | Aircraft | Black fill | 25.3 | 31.1 | 20.0 | 30.6 |
| OpenCLIP ViT-B/16 | Aircraft | Blur (σ 12 px) † | 25.9 | 33.3 | 22.9 | 31.0 |
| OpenCLIP ViT-B/16 | Aircraft | Pixelation (16 px) † | 27.1 | 33.6 | 22.3 | 32.5 |
| OpenCLIP ViT-B/16 | Aircraft | LaMa inpainting | 28.8 | 35.6 | 27.6 | 35.8 |
| OpenCLIP ViT-B/16 | Aircraft | **Ours: mask-aware drop** | 25.0 | 33.5 | 23.9 | 30.9 |
| OpenCLIP ViT-B/16 | Aircraft | Mask-free fix, gray input | 26.2 | 33.1 | 24.7 | 31.1 |
| OpenCLIP ViT-B/16 | Aircraft | Mask-free fix, black input | 25.8 | 31.8 | 24.0 | 29.2 |
| OpenCLIP ViT-B/16 | DTD | Gray fill | 58.8 | 55.3 | 52.5 | 53.2 |
| OpenCLIP ViT-B/16 | DTD | Black fill | 66.0 | 54.9 | 65.5 | 58.9 |
| OpenCLIP ViT-B/16 | DTD | Blur (σ 12 px) † | 66.2 | 63.3 | 67.5 | 66.0 |
| OpenCLIP ViT-B/16 | DTD | Pixelation (16 px) † | 66.2 | 64.9 | 65.3 | 66.6 |
| OpenCLIP ViT-B/16 | DTD | LaMa inpainting | 68.9 | 68.3 | 69.7 | 69.8 |
| OpenCLIP ViT-B/16 | DTD | **Ours: mask-aware drop** | 67.8 | 67.0 | 68.8 | 66.3 |
| OpenCLIP ViT-B/16 | DTD | Mask-free fix, gray input | 68.0 | 62.2 | 68.6 | 65.7 |
| OpenCLIP ViT-B/16 | DTD | Mask-free fix, black input | 68.1 | 56.4 | 68.9 | 61.3 |
| OpenAI CLIP ViT-B/16 | Cars | Gray fill | 52.8 | 58.6 | 47.3 | 56.4 |
| OpenAI CLIP ViT-B/16 | Cars | Black fill | 53.6 | 59.8 | 48.7 | 57.9 |
| OpenAI CLIP ViT-B/16 | Cars | Blur (σ 12 px) † | 55.0 | 60.5 | 50.1 | 57.0 |
| OpenAI CLIP ViT-B/16 | Cars | Pixelation (16 px) † | 56.0 | 60.9 | 50.1 | 59.3 |
| OpenAI CLIP ViT-B/16 | Cars | LaMa inpainting | 60.2 | 67.3 | 58.7 | 66.5 |
| OpenAI CLIP ViT-B/16 | Cars | **Ours: mask-aware drop** | 57.1 | 61.3 | 54.7 | 59.3 |
| OpenAI CLIP ViT-B/16 | Cars | Mask-free fix, gray input | 56.7 | 59.1 | 53.2 | 56.7 |
| OpenAI CLIP ViT-B/16 | Cars | Mask-free fix, black input | 56.7 | 59.8 | 53.2 | 57.7 |
| OpenAI CLIP ViT-B/16 | EuroSAT | Gray fill | 56.8 | 61.6 | 60.9 | 59.2 |
| OpenAI CLIP ViT-B/16 | EuroSAT | Black fill | 58.5 | 56.1 | 61.5 | 59.9 |
| OpenAI CLIP ViT-B/16 | EuroSAT | Blur (σ 12 px) † | 57.5 | 59.9 | 62.6 | 64.8 |
| OpenAI CLIP ViT-B/16 | EuroSAT | Pixelation (16 px) † | 61.6 | 61.1 | 63.5 | 65.5 |
| OpenAI CLIP ViT-B/16 | EuroSAT | LaMa inpainting | 71.6 | 71.5 | 71.1 | 71.6 |
| OpenAI CLIP ViT-B/16 | EuroSAT | **Ours: mask-aware drop** | 67.0 | 69.5 | 69.4 | 71.7 |
| OpenAI CLIP ViT-B/16 | EuroSAT | Mask-free fix, gray input | 66.8 | 67.1 | 67.3 | 69.8 |
| OpenAI CLIP ViT-B/16 | EuroSAT | Mask-free fix, black input | 64.2 | 59.0 | 64.0 | 61.3 |
| OpenAI CLIP ViT-B/16 | Aircraft | Gray fill | 25.5 | 30.5 | 22.4 | 28.4 |
| OpenAI CLIP ViT-B/16 | Aircraft | Black fill | 26.7 | 30.2 | 23.2 | 27.4 |
| OpenAI CLIP ViT-B/16 | Aircraft | Blur (σ 12 px) † | 26.8 | 30.5 | 22.7 | 29.0 |
| OpenAI CLIP ViT-B/16 | Aircraft | Pixelation (16 px) † | 26.3 | 31.0 | 22.6 | 30.6 |
| OpenAI CLIP ViT-B/16 | Aircraft | LaMa inpainting | 28.7 | 33.2 | 26.9 | 31.2 |
| OpenAI CLIP ViT-B/16 | Aircraft | **Ours: mask-aware drop** | 27.7 | 31.2 | 25.5 | 29.2 |
| OpenAI CLIP ViT-B/16 | Aircraft | Mask-free fix, gray input | 27.2 | 30.9 | 24.3 | 28.3 |
| OpenAI CLIP ViT-B/16 | Aircraft | Mask-free fix, black input | 27.2 | 30.5 | 23.6 | 27.1 |
| OpenAI CLIP ViT-B/16 | DTD | Gray fill | 54.3 | 55.5 | 56.8 | 54.0 |
| OpenAI CLIP ViT-B/16 | DTD | Black fill | 55.9 | 53.1 | 57.8 | 51.8 |
| OpenAI CLIP ViT-B/16 | DTD | Blur (σ 12 px) † | 56.2 | 56.7 | 57.6 | 55.9 |
| OpenAI CLIP ViT-B/16 | DTD | Pixelation (16 px) † | 56.4 | 57.2 | 57.3 | 57.3 |
| OpenAI CLIP ViT-B/16 | DTD | LaMa inpainting | 61.0 | 60.8 | 60.4 | 60.7 |
| OpenAI CLIP ViT-B/16 | DTD | **Ours: mask-aware drop** | 59.6 | 58.8 | 60.0 | 59.3 |
| OpenAI CLIP ViT-B/16 | DTD | Mask-free fix, gray input | 59.4 | 55.6 | 60.1 | 55.7 |
| OpenAI CLIP ViT-B/16 | DTD | Mask-free fix, black input | 59.3 | 54.6 | 59.0 | 54.4 |

Mask-free fix, tokens removed (test images): removed per image · removed that were hidden (cells > 50% hidden) · hidden cells found.

| Backbone | Dataset | Input | Square 20% | Blobs 20% |
|---|---|---|---|---|
| OpenCLIP ViT-B/16 | Cars | gray | 31.6 · 89% · 74% | 20.3 · 87% · 46% |
| OpenCLIP ViT-B/16 | Cars | black | 31.6 · 89% · 74% | 20.1 · 86% · 46% |
| OpenCLIP ViT-B/16 | EuroSAT | gray | 28.1 · 100% · 74% | 17.9 · 100% · 47% |
| OpenCLIP ViT-B/16 | EuroSAT | black | 28.1 · 100% · 74% | 17.3 · 100% · 46% |
| OpenCLIP ViT-B/16 | Aircraft | gray | 28.2 · 100% · 74% | 17.8 · 100% · 47% |
| OpenCLIP ViT-B/16 | Aircraft | black | 28.3 · 100% · 74% | 17.3 · 100% · 45% |
| OpenCLIP ViT-B/16 | DTD | gray | 28.5 · 99% · 74% | 17.9 · 98% · 46% |
| OpenCLIP ViT-B/16 | DTD | black | 28.6 · 99% · 74% | 17.6 · 98% · 46% |
| OpenAI CLIP ViT-B/16 | Cars | gray | 31.6 · 89% · 74% | 20.0 · 87% · 46% |
| OpenAI CLIP ViT-B/16 | Cars | black | 31.6 · 89% · 74% | 20.1 · 86% · 46% |
| OpenAI CLIP ViT-B/16 | EuroSAT | gray | 28.1 · 100% · 74% | 17.3 · 100% · 46% |
| OpenAI CLIP ViT-B/16 | EuroSAT | black | 28.1 · 100% · 74% | 17.3 · 100% · 46% |
| OpenAI CLIP ViT-B/16 | Aircraft | gray | 28.2 · 100% · 74% | 17.3 · 100% · 45% |
| OpenAI CLIP ViT-B/16 | Aircraft | black | 28.3 · 100% · 74% | 17.3 · 100% · 45% |
| OpenAI CLIP ViT-B/16 | DTD | gray | 28.5 · 99% · 74% | 17.6 · 98% · 46% |
| OpenAI CLIP ViT-B/16 | DTD | black | 28.6 · 99% · 74% | 17.6 · 98% · 46% |

## Redaction of the original photo (before resize), 20% square

The resize spreads hidden pixels into nearby visible 224 pixels. *Ours, box mask* treats them as visible (leaks); *ours, grown mask* also hides every pixel the resize lets a hidden pixel reach (passes the swap test).

| Backbone | Dataset | Gray a | Black a | Ours box a | **Ours grown a** | Gray b | Black b | Ours box b | **Ours grown b** | Grown mask area | Cells dropped (box → grown) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| OpenCLIP ViT-B/16 | Cars | 43.1 | 71.9 | 74.1 | 72.2 | 40.5 | 71.9 | 74.1 | 71.7 | 22.2% | 38.1 → 42.7 |
| OpenCLIP ViT-B/16 | EuroSAT | 43.4 | 54.3 | 73.2 | 71.8 | 21.9 | 65.5 | 71.1 | 71.9 | 24.9% | 38.1 → 48.2 |
| OpenCLIP ViT-B/16 | Aircraft | 16.0 | 25.5 | 25.1 | 23.8 | 9.7 | 20.5 | 23.7 | 22.7 | 22.3% | 38.1 → 43.0 |
| OpenCLIP ViT-B/16 | DTD | 58.0 | 65.7 | 67.9 | 68.3 | 51.8 | 66.5 | 69.4 | 69.6 | 22.2% | 38.0 → 42.7 |
| OpenAI CLIP ViT-B/16 | Cars | 52.7 | 53.2 | 57.0 | 55.0 | 47.3 | 47.7 | 54.6 | 52.7 | 22.2% | 38.1 → 42.7 |
| OpenAI CLIP ViT-B/16 | EuroSAT | 56.3 | 55.6 | 67.8 | 65.1 | 60.9 | 61.3 | 66.1 | 68.8 | 24.9% | 38.1 → 48.2 |
| OpenAI CLIP ViT-B/16 | Aircraft | 25.6 | 26.3 | 27.6 | 26.5 | 22.6 | 23.0 | 25.4 | 23.2 | 22.3% | 38.1 → 43.0 |
| OpenAI CLIP ViT-B/16 | DTD | 54.3 | 55.7 | 59.8 | 59.9 | 56.2 | 57.2 | 59.7 | 58.4 | 22.2% | 38.0 → 42.7 |

## Matching the labelled photos' redaction to the test photo's position

20% squares. (a) labelled photos clean; (b) redacted at random positions; (c) redacted at the test photo's position, snapped to a 5×5 grid (one CDPS per grid point, as exploration/gonogo6.py). Mean of seeds 1–3.

| Backbone | Dataset | Method | a) clean | b) random | c) matched |
|---|---|---|---|---|---|
| OpenCLIP ViT-B/16 | Cars | **Ours** | 74.1 | 73.3 | 74.4 |
| OpenCLIP ViT-B/16 | Cars | Gray fill | 43.6 | 40.7 | 25.2 |
| OpenCLIP ViT-B/16 | Cars | Black fill | 71.9 | 71.7 | 71.2 |
| OpenCLIP ViT-B/16 | EuroSAT | **Ours** | 73.0 | 69.8 | 73.8 |
| OpenCLIP ViT-B/16 | EuroSAT | Gray fill | 41.2 | 21.3 | 23.8 |
| OpenCLIP ViT-B/16 | EuroSAT | Black fill | 57.8 | 67.1 | 68.8 |
| OpenCLIP ViT-B/16 | Aircraft | **Ours** | 25.0 | 23.9 | 25.1 |
| OpenCLIP ViT-B/16 | Aircraft | Gray fill | 16.2 | 9.9 | 6.3 |
| OpenCLIP ViT-B/16 | Aircraft | Black fill | 25.3 | 20.0 | 21.3 |
| OpenCLIP ViT-B/16 | DTD | **Ours** | 67.8 | 68.8 | 69.2 |
| OpenCLIP ViT-B/16 | DTD | Gray fill | 58.8 | 52.5 | 39.1 |
| OpenCLIP ViT-B/16 | DTD | Black fill | 66.0 | 65.5 | 65.6 |
| OpenAI CLIP ViT-B/16 | Cars | **Ours** | 57.1 | 54.7 | 55.6 |
| OpenAI CLIP ViT-B/16 | Cars | Gray fill | 52.8 | 47.3 | 48.5 |
| OpenAI CLIP ViT-B/16 | Cars | Black fill | 53.6 | 48.7 | 48.9 |
| OpenAI CLIP ViT-B/16 | EuroSAT | **Ours** | 67.0 | 69.4 | 70.4 |
| OpenAI CLIP ViT-B/16 | EuroSAT | Gray fill | 56.8 | 60.9 | 64.9 |
| OpenAI CLIP ViT-B/16 | EuroSAT | Black fill | 58.5 | 61.5 | 65.4 |
| OpenAI CLIP ViT-B/16 | Aircraft | **Ours** | 27.7 | 25.5 | 26.4 |
| OpenAI CLIP ViT-B/16 | Aircraft | Gray fill | 25.5 | 22.4 | 22.4 |
| OpenAI CLIP ViT-B/16 | Aircraft | Black fill | 26.7 | 23.2 | 23.1 |
| OpenAI CLIP ViT-B/16 | DTD | **Ours** | 59.6 | 60.0 | 59.3 |
| OpenAI CLIP ViT-B/16 | DTD | Gray fill | 54.3 | 56.8 | 56.7 |
| OpenAI CLIP ViT-B/16 | DTD | Black fill | 55.9 | 57.8 | 57.5 |

## Real-world redaction: hiding the people in COCO photos vs Unsafe2Safe

2907 COCO val2014 photos that contain people and were released by Unsafe2Safe; 36 classes (the main non-person object); people cover a median 13.5% of each photo. 4-shot CDPS, mean of seeds 1–3. a = labelled photos original; b = labelled photos changed the same way. Text-only = CLIP's prompt guess alone (a).

| Backbone | Test photos | a | b | Text-only |
|---|---|---|---|---|
| OpenCLIP ViT-B/16 | Original photos | 78.1 | 78.1 | 78.1 |
| OpenCLIP ViT-B/16 | Unsafe2Safe (whole photo regenerated) | 70.5 | 72.0 | 71.5 |
| OpenCLIP ViT-B/16 | People hidden: gray | 74.8 | 72.6 | 75.4 |
| OpenCLIP ViT-B/16 | People hidden: black | 77.4 | 78.4 | 78.5 |
| OpenCLIP ViT-B/16 | People hidden: blur † | 78.6 | 79.9 | 79.7 |
| OpenCLIP ViT-B/16 | People hidden: LaMa | 79.4 | 80.8 | 80.1 |
| OpenCLIP ViT-B/16 | **People hidden: ours (drop)** | 79.0 | 79.4 | 79.6 |
| OpenCLIP ViT-B/16 | People hidden: mask-free fix on gray | 79.6 | 79.0 | 79.8 |
| OpenAI CLIP ViT-B/16 | Original photos | 77.0 | 77.0 | 75.4 |
| OpenAI CLIP ViT-B/16 | Unsafe2Safe (whole photo regenerated) | 69.6 | 69.4 | 68.6 |
| OpenAI CLIP ViT-B/16 | People hidden: gray | 75.7 | 76.3 | 74.5 |
| OpenAI CLIP ViT-B/16 | People hidden: black | 76.0 | 76.2 | 74.8 |
| OpenAI CLIP ViT-B/16 | People hidden: blur † | 77.1 | 76.4 | 75.7 |
| OpenAI CLIP ViT-B/16 | People hidden: LaMa | 77.9 | 77.8 | 76.5 |
| OpenAI CLIP ViT-B/16 | **People hidden: ours (drop)** | 78.2 | 78.5 | 77.2 |
| OpenAI CLIP ViT-B/16 | People hidden: mask-free fix on gray | 76.9 | 77.2 | 75.9 |

## Test-time registers (Jiang et al., 2025) on redacted images — OpenCLIP ViT-B/16 (LAION-2B)

The authors' published register neurons for this model; applied to every image (labelled photos too). 20% squares, CDPS, mean of 3 seeds, settings a / b.

| Dataset | Clean | Clean + TTR | Gray a | b | Gray + TTR a | b | Black a | b | Black + TTR a | b | Ours a | b |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Cars | 89.0 | 89.2 | 43.6 | 40.7 | 42.6 | 38.2 | 71.9 | 71.7 | 74.4 | 71.7 | 74.1 | 73.3 |
| EuroSAT | 79.5 | 80.0 | 41.2 | 21.3 | 40.2 | 20.3 | 57.8 | 67.1 | 63.7 | 69.7 | 73.0 | 69.8 |
| Aircraft | 39.8 | 41.3 | 16.2 | 9.9 | 16.0 | 8.5 | 25.3 | 20.0 | 27.7 | 21.6 | 25.0 | 23.9 |
| DTD | 68.8 | 70.1 | 58.8 | 52.5 | 58.0 | 49.2 | 66.0 | 65.5 | 67.5 | 65.5 | 67.8 | 68.8 |

Mechanism (500 test images): hidden/visible token-norm ratio after layer 2 · last-layer CLS attention on the hidden region · largest patch-token norm in the last layer.

| Dataset | Hidden area | Clean | Clean + TTR | Gray | Gray + TTR | Black | Black + TTR |
|---|---|---|---|---|---|---|---|
| Cars | 19.6% | 1.00× · 18.0% · 142 | 1.00× · 24.2% · 31 | 7.25× · 31.3% · 143 | 7.25× · 45.0% · 47 | 0.92× · 32.1% · 142 | 0.92× · 18.3% · 31 |
| EuroSAT | 19.7% | 0.99× · 19.4% · 144 | 0.99× · 19.1% · 26 | 7.51× · 41.9% · 144 | 7.50× · 71.9% · 45 | 0.94× · 27.4% · 144 | 0.94× · 26.8% · 27 |
| Aircraft | 19.5% | 1.01× · 22.7% · 142 | 1.01× · 26.6% · 31 | 7.33× · 32.7% · 144 | 7.33× · 47.5% · 46 | 0.93× · 24.9% · 142 | 0.93× · 20.1% · 30 |
| DTD | 19.4% | 0.99× · 17.3% · 145 | 0.99× · 17.2% · 25 | 7.40× · 34.8% · 145 | 7.40× · 55.3% · 46 | 0.94× · 37.2% · 144 | 0.94× · 19.9% · 25 |

## OpenCLIP ViT-L/14 (LAION-2B), 20% squares

CDPS, mean of 3 seeds. TTR = test-time registers with the authors' published neurons for this model.

| Dataset | Method | a | b |
|---|---|---|---|
| Cars | Clean | 93.1 | 93.1 |
| Cars | Gray | 85.4 | 85.0 |
| Cars | Black | 84.7 | 84.7 |
| Cars | LaMa | 85.0 | 84.7 |
| Cars | **Ours** | 84.7 | 84.6 |
| Cars | Mask-free fix (gray) | 85.5 | 85.5 |
| Cars | Gray + TTR | 85.5 | 85.1 |
| Cars | Black + TTR | 84.8 | 84.5 |
| EuroSAT | Clean | 79.4 | 79.4 |
| EuroSAT | Gray | 73.8 | 70.3 |
| EuroSAT | Black | 71.3 | 70.1 |
| EuroSAT | LaMa | 77.9 | 79.0 |
| EuroSAT | **Ours** | 76.0 | 78.7 |
| EuroSAT | Mask-free fix (gray) | 75.3 | 76.0 |
| EuroSAT | Gray + TTR | 78.9 | 78.2 |
| EuroSAT | Black + TTR | 77.0 | 70.9 |
| Aircraft | Clean | 49.6 | 49.6 |
| Aircraft | Gray | 36.1 | 33.3 |
| Aircraft | Black | 35.3 | 33.6 |
| Aircraft | LaMa | 39.1 | 37.0 |
| Aircraft | **Ours** | 36.2 | 35.4 |
| Aircraft | Mask-free fix (gray) | 36.8 | 35.7 |
| Aircraft | Gray + TTR | 37.1 | 34.2 |
| Aircraft | Black + TTR | 37.3 | 33.6 |
| DTD | Clean | 72.5 | 72.5 |
| DTD | Gray | 71.3 | 69.5 |
| DTD | Black | 68.3 | 67.9 |
| DTD | LaMa | 72.6 | 71.6 |
| DTD | **Ours** | 72.8 | 72.1 |
| DTD | Mask-free fix (gray) | 72.0 | 71.8 |
| DTD | Gray + TTR | 71.3 | 69.7 |
| DTD | Black + TTR | 67.8 | 68.1 |

ViT-L/14 mechanism: token-norm ratio hidden/visible after layer 2 and its peak; last-layer CLS attention on the hidden region; largest last-layer patch norm.

| Dataset | Input | Ratio, layer 2 | Peak ratio | Attention on hidden | Max patch norm |
|---|---|---|---|---|---|
| Cars | clean | 0.99× | 1.00× (layer 10) | 18.7% (area 19.3%) | 142 |
| Cars | gray | 4.54× | 4.76× (layer 1) | 13.1% (area 19.3%) | 143 |
| Cars | black | 0.82× | 1.06× (layer 11) | 28.9% (area 19.3%) | 141 |
| Cars | lama | 0.97× | 0.98× (layer 4) | 17.9% (area 19.3%) | 143 |
| Cars | ttr_clean | 0.99× | 1.06× (layer 14) | 19.5% (area 19.3%) | 38 |
| Cars | ttr_gray | 4.54× | 4.76× (layer 1) | 12.6% (area 19.3%) | 44 |
| Cars | ttr_black | 0.82× | 0.95× (layer 24) | 27.9% (area 19.3%) | 37 |
| EuroSAT | clean | 1.00× | 1.01× (layer 11) | 19.6% (area 19.5%) | 146 |
| EuroSAT | gray | 4.40× | 4.72× (layer 1) | 13.7% (area 19.5%) | 142 |
| EuroSAT | black | 0.80× | 1.09× (layer 19) | 33.5% (area 19.5%) | 140 |
| EuroSAT | lama | 1.02× | 1.05× (layer 11) | 20.8% (area 19.5%) | 144 |
| EuroSAT | ttr_clean | 1.00× | 1.00× (layer 24) | 18.9% (area 19.5%) | 32 |
| EuroSAT | ttr_gray | 4.40× | 4.72× (layer 1) | 14.3% (area 19.5%) | 43 |
| EuroSAT | ttr_black | 0.80× | 1.02× (layer 19) | 34.1% (area 19.5%) | 32 |
| Aircraft | clean | 1.00× | 1.00× (layer 1) | 21.1% (area 19.5%) | 141 |
| Aircraft | gray | 4.31× | 4.51× (layer 1) | 8.9% (area 19.5%) | 140 |
| Aircraft | black | 0.78× | 1.03× (layer 19) | 21.2% (area 19.5%) | 139 |
| Aircraft | lama | 0.99× | 0.99× (layer 6) | 16.3% (area 19.5%) | 142 |
| Aircraft | ttr_clean | 1.00× | 1.04× (layer 15) | 21.8% (area 19.5%) | 38 |
| Aircraft | ttr_gray | 4.31× | 4.51× (layer 1) | 8.8% (area 19.5%) | 45 |
| Aircraft | ttr_black | 0.78× | 0.98× (layer 19) | 20.5% (area 19.5%) | 37 |
| DTD | clean | 1.00× | 1.01× (layer 24) | 17.9% (area 19.5%) | 143 |
| DTD | gray | 4.50× | 4.56× (layer 1) | 16.3% (area 19.5%) | 143 |
| DTD | black | 0.81× | 1.41× (layer 11) | 34.5% (area 19.5%) | 142 |
| DTD | lama | 0.99× | 1.01× (layer 24) | 17.2% (area 19.5%) | 144 |
| DTD | ttr_clean | 1.00× | 1.01× (layer 24) | 17.6% (area 19.5%) | 31 |
| DTD | ttr_gray | 4.50× | 4.56× (layer 1) | 15.4% (area 19.5%) | 43 |
| DTD | ttr_black | 0.81× | 1.00× (layer 10) | 33.0% (area 19.5%) | 31 |

## DINOv2 ViT-B/14 without and with trained registers, 20% squares

No text encoder, so two training-free 4-shot classifiers: CDPS's patch branch alone, and the nearest class mean of the CLS feature. Mean of 3 seeds, a / b.

| Model | Dataset | Classifier | Clean a | b | Gray a | b | Black a | b | LaMa a | b | Ours a | b | Mask-free a | b |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| DINOv2 | Cars | CDPS patch branch | 38.4 | 38.4 | 30.6 | 25.5 | 30.6 | 25.3 | 32.8 | 27.8 | 29.6 | 24.4 | 30.3 | 24.8 |
| DINOv2 | Cars | Class mean (CLS) | 35.4 | 35.4 | 30.8 | 27.3 | 30.5 | 27.1 | 31.4 | 28.6 | 30.3 | 26.9 | 30.8 | 27.4 |
| DINOv2 | EuroSAT | CDPS patch branch | 67.1 | 67.1 | 64.8 | 61.8 | 64.7 | 63.6 | 65.9 | 65.2 | 65.8 | 65.4 | 66.6 | 65.4 |
| DINOv2 | EuroSAT | Class mean (CLS) | 71.3 | 71.3 | 70.0 | 69.0 | 68.3 | 67.5 | 70.2 | 69.2 | 69.3 | 67.4 | 70.0 | 68.5 |
| DINOv2 | Aircraft | CDPS patch branch | 28.2 | 28.2 | 24.2 | 20.6 | 24.2 | 20.5 | 25.2 | 21.8 | 23.4 | 20.6 | 24.2 | 20.6 |
| DINOv2 | Aircraft | Class mean (CLS) | 21.6 | 21.6 | 20.4 | 19.8 | 20.4 | 20.0 | 20.3 | 19.5 | 20.3 | 19.5 | 20.3 | 19.8 |
| DINOv2 | DTD | CDPS patch branch | 60.1 | 60.1 | 60.9 | 58.4 | 60.7 | 57.5 | 61.0 | 60.5 | 62.4 | 62.1 | 62.2 | 61.6 |
| DINOv2 | DTD | Class mean (CLS) | 63.6 | 63.6 | 63.1 | 63.2 | 62.7 | 62.5 | 64.1 | 64.0 | 63.8 | 63.7 | 63.7 | 63.6 |
| DINOv2 + trained registers | Cars | CDPS patch branch | 56.2 | 56.2 | 46.4 | 31.5 | 46.1 | 31.8 | 47.6 | 40.8 | 44.9 | 36.0 | 46.0 | 34.2 |
| DINOv2 + trained registers | Cars | Class mean (CLS) | 63.1 | 63.1 | 56.4 | 51.2 | 56.0 | 50.8 | 55.5 | 51.0 | 55.8 | 50.3 | 56.6 | 51.4 |
| DINOv2 + trained registers | EuroSAT | CDPS patch branch | 64.4 | 64.4 | 62.2 | 60.2 | 63.0 | 63.1 | 63.7 | 65.8 | 62.6 | 62.6 | 63.1 | 61.6 |
| DINOv2 + trained registers | EuroSAT | Class mean (CLS) | 68.5 | 68.5 | 66.5 | 66.0 | 66.1 | 65.7 | 68.4 | 67.1 | 65.5 | 64.6 | 66.0 | 65.3 |
| DINOv2 + trained registers | Aircraft | CDPS patch branch | 35.4 | 35.4 | 32.2 | 22.7 | 32.3 | 22.5 | 32.2 | 29.7 | 31.4 | 27.5 | 32.0 | 26.1 |
| DINOv2 + trained registers | Aircraft | Class mean (CLS) | 30.9 | 30.9 | 28.4 | 27.1 | 28.4 | 27.2 | 28.0 | 26.7 | 28.2 | 26.6 | 28.5 | 27.2 |
| DINOv2 + trained registers | DTD | CDPS patch branch | 61.3 | 61.3 | 60.7 | 53.6 | 61.0 | 54.9 | 61.6 | 61.1 | 62.5 | 61.8 | 61.7 | 61.5 |
| DINOv2 + trained registers | DTD | Class mean (CLS) | 61.9 | 61.9 | 61.3 | 61.5 | 61.1 | 61.6 | 62.7 | 62.6 | 62.2 | 62.0 | 62.0 | 62.2 |

DINOv2 mechanism: token-norm ratio hidden/visible after layer 2 · last-layer CLS attention on the hidden region.

| Model | Dataset | Hidden area | Clean | Gray | Black | LaMa |
|---|---|---|---|---|---|---|
| DINOv2 | Cars | 19.3% | 1.04× · 20.4% | 0.76× · 13.6% | 0.81× · 11.8% | 0.97× · 18.3% |
| DINOv2 | EuroSAT | 19.5% | 0.99× · 14.2% | 0.92× · 23.7% | 0.97× · 19.1% | 0.98× · 15.1% |
| DINOv2 | Aircraft | 19.5% | 1.07× · 20.7% | 0.82× · 14.0% | 0.88× · 11.3% | 1.01× · 17.5% |
| DINOv2 | DTD | 19.5% | 1.00× · 14.2% | 0.75× · 23.7% | 0.81× · 23.2% | 0.97× · 15.0% |
| DINOv2 + registers | Cars | 19.3% | 1.04× · 28.2% | 0.80× · 8.4% | 0.83× · 7.4% | 0.98× · 22.9% |
| DINOv2 + registers | EuroSAT | 19.5% | 0.99× · 15.0% | 0.96× · 13.6% | 0.99× · 9.8% | 0.99× · 15.1% |
| DINOv2 + registers | Aircraft | 19.5% | 1.06× · 31.4% | 0.85× · 9.2% | 0.89× · 8.5% | 1.01× · 26.0% |
| DINOv2 + registers | DTD | 19.5% | 1.00× · 17.2% | 0.80× · 14.1% | 0.84× · 11.9% | 0.98× · 16.9% |

## Cost on the NVIDIA GeForce RTX 3090 (Stanford Cars, 1024 test images, batches of 32, ms per image)

Median of 3 timed passes after a warm-up; inputs already decoded in memory. The GPU is shared, so other users' jobs can add noise. *CDPS mask* is the repo's attention-mask step (pure Python, on the CPU); an identical faster version (verified equal on every image) is shown for reference.

| Pipeline | Fill | CLIP forward + read-out | CDPS mask (repo) | CDPS mask (fast, identical) | Peak GPU memory |
|---|---|---|---|---|---|
| Unmodified CDPS, clean | 0.00 | 2.62 | 11.31 | 0.26 | 1451 MiB |
| Gray fill | 0.10 | 2.63 | 11.20 | 0.24 | 1451 MiB |
| Black fill | 0.13 | 2.65 | 10.91 | 0.28 | 1451 MiB |
| Blur (σ 12 px) † | 0.65 | 2.64 | 11.02 | 0.26 | 1452 MiB |
| Pixelation (16 px) † | 0.66 | 2.64 | 10.96 | 0.26 | 1452 MiB |
| LaMa inpainting | 17.61 | 2.67 | 9.80 | 0.25 | 1654 MiB |
| **Ours: mask-aware drop** | 1.65 | 2.49 | 10.06 | 0.25 | 1622 MiB |
| Mask-free fix, gray input | 0.55 | 2.88 | 9.84 | 0.27 | 1622 MiB |

Labelled-photo preparation (4-shot seed 1, 784 photos, 196 classes), seconds:

| Pipeline | Extract features | Patch mining | λ search | Total |
|---|---|---|---|---|
| Unmodified CDPS, clean photos | 3.2 | 1.8 | 0.6 | 5.6 |
| Gray-filled photos | 3.2 | 1.6 | 0.7 | 5.5 |
| LaMa-filled photos | 16.5 | 2.2 | 0.7 | 19.3 |
| Ours (mask-aware drop) | 3.9 | 2.1 | 0.7 | 6.7 |

## Baselines on three architectures (OpenCLIP, LAION-2B weights), clean photos

Mean of seeds 1–3, top-1 accuracy (%). ViT-B/32 runs CDPS with 5 kept patches instead of 20 (its 7×7 grid has 49 patches; the repo's mask step never reaches 20 there). 1/2/8-shot results are in the JSON files.

| Dataset | Backbone | Zero-shot | Tip-Adapter 4 | GDA 4 | CDPS 4 | Tip-Adapter 16 | GDA 16 | CDPS 16 |
|---|---|---|---|---|---|---|---|---|
| Cars | ViT-B/32 | 87.0 | 87.5 | 83.9 | 86.6 | 88.7 | 90.8 | 88.9 |
| Cars | ViT-B/16 (paper's) | 88.5 | 89.0 | 87.5 | 89.0 | 90.1 | 92.4 | 91.0 |
| Cars | ViT-L/14 | 92.6 | 92.7 | 91.9 | 93.1 | 93.4 | 94.2 | 93.8 |
| EuroSAT | ViT-B/32 | 53.5 | 71.0 | 79.8 | 74.2 | 81.1 | 90.3 | 82.9 |
| EuroSAT | ViT-B/16 (paper's) | 54.1 | 68.5 | 82.2 | 79.5 | 80.3 | 90.8 | 86.6 |
| EuroSAT | ViT-L/14 | 71.3 | 78.9 | 84.9 | 79.4 | 83.7 | 92.2 | 89.1 |
| Aircraft | ViT-B/32 | 27.4 | 30.1 | 36.2 | 35.4 | 34.6 | 49.2 | 45.5 |
| Aircraft | ViT-B/16 (paper's) | 30.7 | 32.9 | 42.2 | 39.8 | 37.4 | 54.8 | 52.7 |
| Aircraft | ViT-L/14 | 39.8 | 43.3 | 52.3 | 49.6 | 49.2 | 64.1 | 62.1 |
| DTD | ViT-B/32 | 62.9 | 64.5 | 62.7 | 67.5 | 67.5 | 74.4 | 72.5 |
| DTD | ViT-B/16 (paper's) | 62.6 | 64.5 | 67.2 | 68.8 | 68.5 | 77.4 | 76.9 |
| DTD | ViT-L/14 | 65.9 | 66.6 | 68.2 | 72.5 | 69.7 | 79.1 | 78.5 |
