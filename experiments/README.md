# Experiments: reproducing and improving MediCLIP

CS6890 Vision-Language Models final project. Starting from the official MediCLIP code, I ran a
controlled reproduction and tested changes to it, each switched on by a config flag. **With no flag
set, the code behaves exactly like the original.** The full tracker, with every run and variation,
is [`EXPERIMENTS.md`](EXPERIMENTS.md). Environment setup is in [`../RUNNING_LOCALLY.md`](../RUNNING_LOCALLY.md).

| Id | Change | Touches training? | Outcome |
|---|---|---|---|
| C1 | Anatomy-aware lesion placement: synthetic lesions ≥ 50% inside a lung/heart or head mask | yes | no measurable effect |
| C2 | Memory-bank scoring: fuse the text map with a nearest-neighbour map against the 16 normal support images | no (test time) | helps on every dataset and seed |
| C3 | Top-p% image score: mean of the top 1% of pixels instead of the single highest pixel | no (test time) | helps on every dataset and seed |
| C6 | Cosine learning-rate decay | yes | worse; not reported |

**Final method: C2 + C3.** Both are training-free, so they apply to any trained MediCLIP model.

## Protocol

- Official code and hyperparameters, k = 16 normal support images, the paper's test splits.
- **50 epochs** instead of 200, validation every 5 epochs.
- **3 support sets per experiment**: `--seed 100 / 101 / 102`. The seed picks the 16 images, the
  synthetic lesions and the data order. CUDA kernels are not deterministic, so same-seed reruns
  still differ by up to ~3 points.
- **Metric: mean image AUROC of the last 3 validations** (epochs 40/45/50), reported as mean ± std
  over seeds. The released code instead keeps the best test-set epoch; I report that only for reference.
- **Δ is paired by seed.**
  - C2 and C3 are scored on the *same* baseline checkpoints, so their comparison has no training noise.
  - C1 is compared with the baseline trained on the same support set.

## Results (image AUROC %, mean of last 3, mean over 3 seeds; Δ vs baseline)

| | BrainMRI | BUSI | CheXpert | BUSI pixel |
|---|---|---|---|---|
| Paper (200 epochs, epoch not stated) | 94.8 ± 0.5 | 90.8 ± 0.4 | 72.5 ± 1.7 | 89.9 |
| Baseline (reproduction) | 92.7 ± 0.2 | 82.9 ± 2.3 | 67.2 ± 2.1 | 87.5 |
| C1 anatomy-aware synthesis | 92.4 (−0.3) | – | 66.4 (−0.8) | – |
| C2 memory bank, w = 0.5 | 93.9 (+1.2) | 84.8 (+1.9) | 67.7 (+0.5) | 86.7 |
| C3 top 1% | 94.7 (+2.0) | 84.6 (+1.7) | 68.6 (+1.4) | 87.5 |
| **C2 + C3** | **95.0 ± 0.2 (+2.3)** | **86.2 ± 1.9 (+3.3)** | **68.8 ± 1.9 (+1.6)** | 86.7 |

- **Variations** (C2 w = 0.25 / 0.75 / memory only, C3 p = 0.1% / 5%, C1 + C2 + C3) are in
  [`EXPERIMENTS.md`](EXPERIMENTS.md) and `summary.csv`.
- **C6** (seed 100 only): 89.7 / 84.2 / 66.5, against the seed-100 baseline's 92.8 / 80.6 / 68.9.
- **Main findings:**
  - BUSI peaks at epoch 5 and then declines, which best-epoch selection hides.
  - Random placement already puts 83–96% of synthetic lesions inside the organ, which is why C1 has
    no effect.
  - Memory-only scoring loses 6.5 points on BrainMRI and CheXpert, so C2 complements the text map
    rather than replacing it.

![Image AUROC per validation](figures/fig2_curves.png)

## How C2 and C3 are implemented (`train.py`)

Neither changes training. Both act in `validate()`, on the outputs of the trained model.

**C2, memory bank.**
1. **Build the bank.** `build_memory_bank()` runs once per run, before training.
   - It passes the 16 support images through the **frozen** CLIP encoder, with no synthetic
     lesions and no augmentation.
   - It keeps the patch features of layers 12/18/24 *before* the adapter: 16 × 256 = 4,096 vectors
     of dimension 1,024 per layer, L2-normalised.
   - It reads the images without a DataLoader, so it draws no random numbers and training stays
     identical to a run without C2.
2. **Memory map.** `memory_anomaly_map()` compares every test patch with all 4,096 vectors of its
   layer.
   - It keeps the nearest one and scores the patch as ½ (1 − max cosine).
   - It averages the three layers and upsamples bilinearly to 224 × 224, like the text map.
   - This is one matrix product per layer: O(L · P · N · C) ≈ 3.2 G multiply-adds per image, a few
     percent of the CLIP forward pass.
3. **Fusion.** `fused = (1 − w) · text_map + w · memory_map`, with w = `memory_weight` (0.5).
   - The fused map replaces the text map for both the image score and the pixel prediction.
   - Memory features never enter the adapter or the prompts. The two branches are combined only as
     maps.

**C3, image score.** `image_score_from_map()` returns the mean of the top `topk_ratio` fraction of
the 224 × 224 = 50,176 pixel scores (1% = 502 pixels ≈ 2.5 patches) instead of their maximum. The map
itself is unchanged, so pixel AUROC is unchanged.

**Scoring one model several ways.** With `score_ablation: true`, every validation also scores the same
outputs with each entry of `SCORE_VARIANTS` and logs it as a separate line. The collector turns each
into its own row. Every C2/C3 number above comes from the baseline runs this way.

## Running

```powershell
# 1. Masks for C1 (once): BrainMRI by thresholding; CheXpert needs torchxrayvision (see RUNNING_LOCALLY.md)
python tools/make_brain_masks.py --source data/brainmri
python tools/make_cxr_masks.py --source data/chexpert

# 2. Train one experiment, once per seed
python train.py --config_path config/experiments/<experiment>/<dataset>.yaml --k_shot 16 --seed 100

# 3. Collect all finished runs into the tracker (runs.csv, curves.csv, summary.csv, EXPERIMENTS.md)
python tools/collect_results.py

# Optional: score saved epoch-40/45/50 checkpoints with a scoring variant, without training
python tools/rescore_checkpoints.py --run results/<timestamp> --variants C2C3
```

- `<experiment>` is one of `baseline`, `C1_anatomy`, `C2_memory_bank`, `C3_topk_score` or `C6_cosine_lr`.
- `<dataset>` is one of `brainmri`, `busi` or `chexpert`.
- Each config is the baseline config plus one flag.
- Runs started with `--epochs` (smoke tests) are not tracked.

## Config flags (all absent = original behaviour)

| Flag | Effect |
|---|---|
| `anatomy_mask_dir: anatomy_masks` | C1: lesions must lie ≥ 50% inside `data/<dataset>/anatomy_masks/` |
| `memory_bank: fused \| only`, `memory_weight: 0.5` | C2: fused text + memory map, or the memory map alone |
| `image_score: topk`, `topk_ratio: 0.01` | C3: image score = mean of the top 1% of pixels |
| `score_ablation: true` or a list such as `[C2C3]` | Also score the same model with all (or the listed) C2/C3 variants |
| `lr_schedule: cosine` | C6: cosine learning-rate decay |
| `save_eval_outputs: true` | Keep per-image scores, last-3 checkpoints, final maps and the support-set file names in `results/<run>/eval/` |

## Files in this folder

| File | Content |
|---|---|
| `EXPERIMENTS.md` | Tracker: method, every change and variation, and an auto-generated results table |
| `runs.csv` | One row per run or scoring variant: last-3 mean, last, best epoch, Δ, pixel AUROC |
| `curves.csv` | AUROC and training loss at every validation (used for the figure above) |
| `summary.csv` | One row per experiment: mean ± std over seeds, paired Δ, seeds better than baseline |

All four are regenerated by `tools/collect_results.py`; don't edit them by hand. `results/` and
`data/` are not committed.
