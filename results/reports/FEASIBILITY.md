# CDPS course project: feasibility check (2026-10-12)

Repo: VICO-UoE/CDPS (ECCV 2026), model OpenCLIP ViT-B/16 LAION-2B.
Machine: RTX 3090 24 GB, driver 550.144 (CUDA 12.4), 31 GB RAM.

**Verdict: feasible.** All numbers below were measured on this machine.

## Reproduction (seed 1, clean)

| Dataset | Shots | Ours | Paper | Code | Peak GPU | Time |
|---|---|---|---|---|---|---|
| EuroSAT | 4 | 76.46 | 76.46 | original | 2.5 GB | 4 s |
| EuroSAT | 16 | 86.86 | 86.86 | original | 9.9 GB | 12 s |
| Cars | 4 | 89.32 | 89.32 | original, bs 32 | 10.6 GB | 71 s |
| Cars | 4 | 89.32 | 89.32 | einsum | 0.08 GB | 6 s |
| Cars | 4 | 89.32 | 89.32 | einsum + fp16 features | 0.08 GB | 7 s |
| Cars | 8 | 90.40 | 90.40 | original, bs 32 | 21.4 GB | 162 s |
| Cars | 8 | 90.40 | 90.40 | einsum | 0.16 GB | 8 s |
| Cars | 16 | OOM | 90.92 | original, bs 32 | wanted 41.5 GiB | |
| Cars | 16 | 90.92 | 90.92 | original, bs 8 | 2.9 GB | 428 s |
| Cars | 16 | 90.92 | 90.92 | einsum | 0.3 GB | 14 s |

Feature extraction: about 90 s and 7 GB of GPU memory per 8k-image test set.

Use the einsum line in `compute_patch_logits` (cdps_classification.py):

    sim = torch.einsum('nd,ckd->nck', concat_feats[:, 0, 0], disc_feats[0])

It gives identical accuracy, uses about 100x less memory, and runs 10-30x faster.

## Disk

- `test_feats.pt`: 3.25 GB per 8k images in fp32 (0.4 MB per image). fp16 halves it with no accuracy change.
- Train features are not negligible: Cars at 4+8+16 shots for one seed is about 2 GB. Every extract run re-saves them into its cache dir.
- The HDD has 4.5 TB free, so even the full project in fp32 (about 140 GB) fits.

## Gotchas

1. **Stale test caches.** `extract_features_masks.py` skips test extraction if `test_feats.pt` already exists, and ignores `--force_test_compute` outside ImageNet. Give every occlusion setting its own `--cache_path` and `--cache_root`, or occluded runs will silently reuse clean features.
2. **/media/hdd is exFAT.** It has no symlinks, hard links or chmod, so `git clone` and Python venvs fail there. The venv lives at `~/venvs/cdps` on the NVMe. To keep the code under git, put it on the NVMe and symlink `datasets/` and `caches/` from there into the HDD.
3. **Downloads.** The official Stanford Cars URL is dead (HTTP 500). The images came from HF `iharabukhouski/stanford_cars` via direct `resolve/` URLs; `snapshot_download` hits the 1000-request/5-min API limit. `downloads/cars.tar.gz` is a different release (`car_ims/` numbering) that doesn't match the split files, so it can be deleted.
4. **Occlusion strength.** One mean-gray square over 25% of the image (7x7 patches) drops Cars from 89.3 to 22.4 (CDPS) and from 88.5 to 20.6 (zero-shot). A corner square still drops zero-shot to 38%, and a centre square to 9%. Calibrate levels on a few hundred images first (5-20% looks like the useful range), or the levels will sit near the floor.

## Layout

- `CDPS/`: repo plus `datasets/{stanford_cars,eurosat}` and `caches/{clean,occ25}`
- `feasibility/run_cdps.py`: runs the unmodified scripts and records peak memory and time. It applies `--einsum`, `--half` and `--occ F` in memory.
- `logs/`: per-run logs and `results.txt`

Example (run from `CDPS/`):

    ~/venvs/cdps/bin/python ../feasibility/run_cdps.py extract --occ 0.10 -- --dataset stanford_cars --fewshot 4 --num_workers 8 --cache_path ./caches/occ10
    ~/venvs/cdps/bin/python ../feasibility/run_cdps.py classify --einsum -- --dataset stanford_cars --fewshot 4 --cache_root ./caches/occ10

Not yet checked: downloads for Aircraft, DTD and Caltech101. The expected paths are in `meta_data/<dataset>/test.txt`, e.g. `datasets/fgvc-aircraft/images/*.jpg` and `datasets/caltech101/101_ObjectCategories/...`.
