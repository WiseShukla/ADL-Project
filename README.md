# Drop, Don't Paint: few-shot recognition on redacted images

Course project (Adarsh Shukla PhD25001, Raghav Verma PhD25021) built on CDPS (Ye et al., ECCV 2026).
The full write-up is `results/reports/Drop_Dont_Paint_Project_Report.docx`; the numbers behind it are in `results/reports/`.
`REPRODUCE.md` gives the exact command and per-seed numbers for the headline result; `results/reports/per_seed.md` lists every headline number by seed.

## Start here

The whole method lives in five files; everything else reuses them.

| File | Role |
|---|---|
| `src/occlusion.py` | Draws the box, all fills (gray, black, blur, pixelation, visible mean, LaMa) and our token drop (hidden patches removed before the transformer) |
| `src/cdps_inproc.py` | Runs CDPS with the authors' own functions; also Tip-Adapter and GDA |
| `experiments/main_eval.py` | The main benchmark: box sizes, blobs, every fill, ours, the mask-free fix, original-resolution test, cost |
| `CDPS/extract_features_masks.py` (authors') | `get_mask`: candidate patches from last-layer attention |
| `CDPS/cdps_classification.py` (authors') | Representative patches, patch scores, and the λ mix with the text score |

## Demo: one photo through the whole pipeline

`demo/pipeline_demo.py` classifies one test photo five ways (clean, gray box, black box, ours, mask-free fix) and
prints every step: the box and the cells it hides, token sizes after layer 2, where the model looks, which patches
CDPS picks, the text and patch scores, λ and the prediction. It saves one picture per step plus an overview, and
the true class's representative patches. It calls the same functions as the experiments.

```bash
cd CDPS                                                     # the authors' repo, datasets and weights prepared
python ../demo/pipeline_demo.py --dataset stanford_cars --index 8 --out demo_out   # ~20 s on an RTX 3090
python ../demo/pipeline_demo.py --dataset stanford_cars --find 60                   # photos where gray fails and ours works
```

## Layout

| Folder | What is in it |
|---|---|
| `demo/` | `pipeline_demo.py`: the one-photo walkthrough above. |
| `CDPS/` (not in this repo) | The authors' repository, **unmodified**: `git clone https://github.com/VICO-UoE/CDPS` (see `REPRODUCE.md`). All our changes are applied in memory by our scripts. |
| `src/` | Shared code. `occlusion.py`: redaction masks and fills, token dropping, LaMa wrapper. `cdps_inproc.py`: the CDPS pipeline run in-process with the repo's own functions (plus the one-line einsum memory fix). `ttr.py`: test-time registers (Jiang et al., NeurIPS 2025) with the authors' published neurons for OpenCLIP B/16 and L/14. |
| `experiments/` | One script per study (below). Each writes a JSON of results. |
| `results/reports/` | The project report (Word), `assessment.md` (baselines + first results), `maskfree_fix.md` (why gray fails + the mask-free fix), `main_eval.md` (full benchmark), `per_seed.md` (headline numbers by seed), `FEASIBILITY.md` (first check). |
| `results/figures/` | The report's figures. |

## The experiments

| Script | Study |
|---|---|
| `experiments/baselines.py` | Zero-shot CLIP, Tip-Adapter, GDA, CDPS on clean photos; 1/2/4/8/16 shots × 3 seeds. Backbones: ViT-B/16 (LAION-2B and OpenAI), ViT-B/32 and ViT-L/14 (LAION-2B; ViT-B/32 needs `CDPS_TOPK=5`) |
| `experiments/idea.py` | 20% redaction: gray, black, ours, any-overlap drop, blank-token, LaMa, post-encoding removal |
| `experiments/swap_audit.py` | Swap test (does anything hidden leak?), at 224 px and on the original photo |
| `experiments/maskfree_fix.py` | Why painting fails (token sizes, attention) and the mask-free fix; also two side checks (the einsum rewrite, spread-out patch selection) |
| `experiments/main_eval.py` | Full benchmark: 5/10/15/20% squares, 20% blobs, 8 fills, original-resolution redaction, matched redaction positions, cost; test-time registers and ViT-L/14 |
| `experiments/dinov2_eval.py` | DINOv2 ViT-B/14 without / with trained registers at 20% |
| `experiments/unsafe2safe.py` | Real-world test: 2,907 COCO photos with people hidden by their outlines, compared with the Unsafe2Safe anonymised photos |

## How to run

All scripts run with the authors' CDPS folder as the working directory:

```bash
cd CDPS                                   # the authors' repo, with datasets and weights prepared
python ../experiments/main_eval.py grid --model_cfg vitb16_openclip_laion2b --dataset dtd \
   --conds square_20 --methods gray,ours --seeds 1 --out try.json          # ~1 min on DTD
```

(Adjust `../experiments/` to wherever this repository is.) Models: `vitb16_openclip_laion2b` (the paper's),
`vitb16_openclip_openai` or `vitl14_openclip_laion2b`. Datasets: `stanford_cars`, `eurosat`, `fgvc-aircraft`, `dtd`.
We used PyTorch 2.8 with CUDA on an RTX 3090 (24 GB).

## Things worth knowing

- **Exactness checks.** `main_eval.py` checks that its cached images equal the repo's data loader bit for bit, and
  that its fast attention-mask step equals the repo's `get_mask` (it compares the first 64 images of every pass).
  Its 20% results are identical to `idea.py` / `maskfree_fix.py` (48 of 48).
- **Image cache.** `main_eval.py` keeps resized images as uint8 in `~/cdps-work/cache_u8` (about 3 GB). Safe to delete;
  it is rebuilt on the next run.
- **Repo fixes, applied in memory only.** The einsum rewrite of the patch scoring (16-shot fits in 24 GB, identical
  results); OpenAI weights loaded with QuickGELU; a repaired copy of the malformed Aircraft 2-shot seed-1 split in
  `~/cdps-work/meta_fixed`.
