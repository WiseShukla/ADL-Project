# Reproducing the headline result

Headline (report, Step 2): on Stanford Cars with the paper's backbone, a 20% gray box drops CDPS from 89.0% to
43.6%; dropping the hidden patches instead keeps 74.1%.

## 1. Set up (once)

1. Get the authors' code: `git clone https://github.com/VICO-UoE/CDPS` (our copy was taken on 2026-10-12; we never
   edit it, all our changes are applied in memory by our scripts). Prepare Stanford Cars as its README describes, so
   that `CDPS/datasets` and `CDPS/meta_data` exist.
2. Python environment: PyTorch 2.8 with CUDA, plus the packages in `CDPS/requirements.txt`. We used an RTX 3090 (24 GB).
3. Our scripts keep a few files under `~/cdps-work/`:
   - `~/cdps-work/cache_u8/`: resized images (created automatically; checked bit for bit against the repo's loader);
   - `~/cdps-work/models/lama/big-lama.pt`: only for the LaMa comparison (TorchScript Big-LaMa);
   - `~/cdps-work/meta_fixed/`: only for FGVC-Aircraft (a repaired copy of one malformed split file).

## 2. Run the Cars comparison (about 10 minutes on an RTX 3090)

```bash
cd CDPS                                     # the authors' folder is the working directory
python /path/to/this-repo/experiments/main_eval.py grid \
    --model_cfg vitb16_openclip_laion2b --dataset stanford_cars \
    --conds square_20 --methods gray,ours --seeds 1,2,3 --out cars_headline.json
```

The clean number (89.0%) comes from the baseline script:

```bash
python /path/to/this-repo/experiments/baselines.py --model_cfg vitb16_openclip_laion2b \
    --dataset stanford_cars --shots 4 --out cars_clean.json
```

## 3. What you should get

Top-1 accuracy (%), 4 labelled photos per class, setting (a) = test photos redacted:

| | Seed 1 | Seed 2 | Seed 3 | Mean ± SD |
|---|---|---|---|---|
| Clean | 89.32 | 88.67 | 89.13 | 89.04 ± 0.33 |
| Gray fill | 43.23 | 43.89 | 43.73 | 43.62 ± 0.34 |
| Ours (mask-aware drop) | 74.22 | 74.01 | 74.08 | 74.10 ± 0.11 |

The runs are deterministic, so the same GPU and library versions should give these numbers exactly. Every other
headline number with its three seeds is in `results/reports/per_seed.md`.

## 4. Everything else

`README.md` lists one script per study; the full results tables are in `results/reports/`.
