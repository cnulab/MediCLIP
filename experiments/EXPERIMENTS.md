# MediCLIP: experiment tracker

Every change we make to the original MediCLIP code, and the results of every real experiment run.

## How it works

1. Configs are grouped by experiment: one folder per experiment, one file per dataset.
   ```
   config/experiments/
     baseline/      brainmri.yaml  busi.yaml  chexpert.yaml   (original method; also scores the C2/C3 variants)
     C1_anatomy/    brainmri.yaml  chexpert.yaml              (C1 switched on)
     C2_memory_bank/ C3_topk_score/                           (C2 / C3 switched on, for a run of their own;
                                                               the tracked C2/C3 results come from baseline/)
     C6_cosine_lr/  brainmri.yaml  busi.yaml  chexpert.yaml   (C6 switched on)
   ```
   Each file has a label block at the top (`exp_name`, `exp_type`: baseline / major / variation,
   `exp_change`, `exp_description`). A new experiment = a new folder (e.g. `C4_<name>/`).

   **Numbering:** C1–C3 are the changes in the report. C4 and C5 are kept free for future major
   experiments. Experiments tested but not in the report are numbered from C6 (currently C6, cosine LR).
2. Train once per seed (100, 101, 102):
   ```powershell
   python train.py --config_path config/experiments/<experiment>/<dataset>.yaml --k_shot 16 --seed 100
   ```
3. Update the tracker (it finds finished runs by itself; you never edit the CSVs):
   ```powershell
   python tools/collect_results.py
   ```

**Test-time-only changes (C2, C3)** don't change training, so they are not separate training runs.
The baseline run scores its own trained model every way at each validation (`score_ablation: true`),
and each scoring variant appears as its own row below. The comparison is fully controlled: same
model, only the scoring differs.

**Smoke tests are not recorded.** To check that code still runs after a change, add `--epochs 5`
(one validation, ~1 min). The collector ignores those runs, and also unfinished ones.

**Protocol** (approved by the instructor): 50 epochs, validation every 5 epochs, k = 16,
**3 seeds (100, 101, 102)**, i.e. 3 support sets like the paper. Results are mean ± std over the seeds.
Δ is **paired by seed**: each run minus the baseline with the same seed (same 16 support images),
then averaged; "Better than baseline" counts the seeds where the run beats its baseline.
**Run-to-run variation is large:** the baseline differs by 0.5 / 4.5 / 4.1 points between seeds
(BrainMRI / BUSI / CheXpert), and even the same seed is not reproducible: re-running the seed-100
baseline gave BrainMRI 91.5 vs 92.8, BUSI 83.5 vs 80.6, CheXpert 71.5 vs 68.9 (GPU non-determinism;
the seed fixes the support set and synthesis, not every CUDA operation). Scoring changes (C2, C3)
are compared on the same trained models and are not affected by training noise. C6 was run with
seed 100 only. **Metric:** image AUROC, mean of the last 3 validations (epochs 40/45/50). "Best" is
for reference only (mean of each seed's best), because the original code picks the best test-set
epoch, which is optimistic.

**Files**
- [`runs.csv`](runs.csv): one row per run (per seed), with metrics.
- [`summary.csv`](summary.csv): one row per experiment, mean ± std over seeds and the paired Δ.
- [`curves.csv`](curves.csv): AUROC and training loss per validation epoch, for plots.
- [`figures/`](figures/): all figures of the project (only the image-free plots and diagrams are committed).

---

## Results

AUROC × 100, mean ± std over seeds. Δ = paired difference from the same-seed baseline of the same
dataset. C2 and C3 rows needed **no training**: they are the baseline models scored a different way
at test time.

<!-- AUTO-RESULTS:START -->

### brainmri

| Experiment | Type | Change | Description | Seeds | AUROC (mean last 3) | Δ vs baseline (paired) | Better than baseline | Last | Best (epoch) |
|---|---|---|---|---|---|---|---|---|---|
| brainmri_baseline | baseline | - | Original method (fixed 50-epoch baseline) | 100, 101, 102 | **92.7 ± 0.2** | — | — | 93.1 | 93.1 |
| brainmri_C1_anatomy | major | C1 | Anatomy-aware lesion placement, head mask (original lesion size) | 100, 101, 102 | **92.4 ± 0.3** | -0.3 ± 0.6 | 1/3 seeds | 92.6 | 92.7 |
| brainmri_C1_anatomy+C2C3 | major | C1+C2+C3 | Anatomy-aware lesion placement, head mask (original lesion size); scored with C2 fused map + C3 top-1% image score (test-time only, no training) | 100, 101, 102 | **94.9 ± 0.1** | +2.2 ± 0.3 | 3/3 seeds | 94.8 | 95.2 |
| brainmri_C2_fused | major | C2 | Memory-bank scoring fused 50/50 with the text map (test-time only, no training) | 100, 101, 102 | **93.9 ± 0.5** | +1.2 ± 0.4 | 3/3 seeds | 94.1 | 94.1 |
| brainmri_C2C3 | major | C2+C3 | C2 fused map + C3 top-1% image score (test-time only, no training) | 100, 101, 102 | **95.0 ± 0.1** | +2.3 ± 0.2 | 3/3 seeds | 95.1 | 95.1 |
| brainmri_C3_top1pct | major | C3 | Image score = mean of the top 1% pixels, original: highest pixel (test-time only, no training) | 100, 101, 102 | **94.7 ± 0.3** | +2.0 ± 0.4 | 3/3 seeds | 94.8 | 94.8 |
| brainmri_C6_cosine_lr | major | C6 | Cosine learning-rate decay (original: fixed 0.001) | 100 | **89.7** | -3.0 | 0/1 seeds | 89.6 | 90.3 (20) |
| brainmri_C2_fused_w0.25 | variation | C2 | Memory-bank map fused with weight 0.25 (text 0.75) (test-time only, no training) | 100, 101, 102 | **93.1 ± 0.3** | +0.4 ± 0.2 | 3/3 seeds | 93.4 | 93.4 |
| brainmri_C2_fused_w0.75 | variation | C2 | Memory-bank map fused with weight 0.75 (text 0.25) (test-time only, no training) | 100, 101, 102 | **93.3 ± 0.7** | +0.6 ± 0.8 | 2/3 seeds | 93.0 | 93.7 |
| brainmri_C2_memory_only | variation | C2 | Memory-bank map only, no text prompts (ablation; test-time only, no training) | 100, 101, 102 | **86.2 ± 0.9** | -6.5 ± 0.8 | 0/3 seeds | 86.2 | 86.2 |
| brainmri_C3_top0.1pct | variation | C3 | Image score = mean of the top 0.1% pixels (test-time only, no training) | 100, 101, 102 | **93.4 ± 0.5** | +0.7 ± 0.4 | 3/3 seeds | 93.7 | 93.7 |
| brainmri_C3_top5pct | variation | C3 | Image score = mean of the top 5% pixels (test-time only, no training) | 100, 101, 102 | **96.7 ± 0.2** | +4.1 ± 0.4 | 3/3 seeds | 96.8 | 97.1 |

### busi

| Experiment | Type | Change | Description | Seeds | AUROC (mean last 3) | Δ vs baseline (paired) | Better than baseline | Last | Best (epoch) | Pixel AUROC (mean last 3) |
|---|---|---|---|---|---|---|---|---|---|---|
| busi_baseline | baseline | - | Original method (fixed 50-epoch baseline) | 100, 101, 102 | **82.9 ± 2.2** | — | — | 83.2 | 89.5 | 87.5 ± 0.9 |
| busi_C2_fused | major | C2 | Memory-bank scoring fused 50/50 with the text map (test-time only, no training) | 100, 101, 102 | **84.8 ± 1.8** | +1.9 ± 0.6 | 3/3 seeds | 85.1 | 91.3 | 86.7 ± 0.2 |
| busi_C2C3 | major | C2+C3 | C2 fused map + C3 top-1% image score (test-time only, no training) | 100, 101, 102 | **86.2 ± 1.9** | +3.3 ± 0.6 | 3/3 seeds | 86.5 | 89.9 | 86.7 ± 0.2 |
| busi_C3_top1pct | major | C3 | Image score = mean of the top 1% pixels, original: highest pixel (test-time only, no training) | 100, 101, 102 | **84.6 ± 2.4** | +1.7 ± 0.2 | 3/3 seeds | 85.0 | 91.0 | 87.5 ± 0.9 |
| busi_C6_cosine_lr | major | C6 | Cosine learning-rate decay (original: fixed 0.001) | 100 | **84.2** | +3.6 | 1/1 seeds | 84.3 | 89.5 (5) | 88.7 |
| busi_C2_fused_w0.25 | variation | C2 | Memory-bank map fused with weight 0.25 (text 0.75) (test-time only, no training) | 100, 101, 102 | **83.3 ± 2.1** | +0.4 ± 0.2 | 3/3 seeds | 83.6 | 87.8 | 87.5 ± 0.4 |
| busi_C2_fused_w0.75 | variation | C2 | Memory-bank map fused with weight 0.75 (text 0.25) (test-time only, no training) | 100, 101, 102 | **87.3 ± 1.1** | +4.5 ± 1.2 | 3/3 seeds | 87.5 | 89.3 | 85.1 ± 0.2 |
| busi_C2_memory_only | variation | C2 | Memory-bank map only, no text prompts (ablation; test-time only, no training) | 100, 101, 102 | **86.6 ± 1.1** | +3.7 ± 1.6 | 3/3 seeds | 86.6 | 86.6 | 79.6 ± 0.2 |
| busi_C3_top0.1pct | variation | C3 | Image score = mean of the top 0.1% pixels (test-time only, no training) | 100, 101, 102 | **83.6 ± 2.3** | +0.7 ± 0.1 | 3/3 seeds | 84.0 | 90.2 | 87.5 ± 0.9 |
| busi_C3_top5pct | variation | C3 | Image score = mean of the top 5% pixels (test-time only, no training) | 100, 101, 102 | **84.8 ± 2.8** | +1.9 ± 0.7 | 3/3 seeds | 85.2 | 91.1 | 87.5 ± 0.9 |

### chexpert

| Experiment | Type | Change | Description | Seeds | AUROC (mean last 3) | Δ vs baseline (paired) | Better than baseline | Last | Best (epoch) |
|---|---|---|---|---|---|---|---|---|---|
| chexpert_baseline | baseline | - | Original method (fixed 50-epoch baseline) | 100, 101, 102 | **67.2 ± 2.1** | — | — | 68.0 | 68.0 |
| chexpert_C1_anatomy | major | C1 | Anatomy-aware lesion placement (original lesion size) | 100, 101, 102 | **66.4 ± 2.9** | -0.8 ± 1.0 | 1/3 seeds | 66.3 | 67.2 |
| chexpert_C1_anatomy+C2C3 | major | C1+C2+C3 | Anatomy-aware lesion placement (original lesion size); scored with C2 fused map + C3 top-1% image score (test-time only, no training) | 100, 101, 102 | **68.3 ± 2.8** | +1.1 ± 1.5 | 2/3 seeds | 68.2 | 69.0 |
| chexpert_C2_fused | major | C2 | Memory-bank scoring fused 50/50 with the text map (test-time only, no training) | 100, 101, 102 | **67.7 ± 2.1** | +0.5 ± 0.4 | 3/3 seeds | 68.3 | 68.4 |
| chexpert_C2C3 | major | C2+C3 | C2 fused map + C3 top-1% image score (test-time only, no training) | 100, 101, 102 | **68.8 ± 1.9** | +1.6 ± 0.8 | 3/3 seeds | 69.4 | 69.5 |
| chexpert_C3_top1pct | major | C3 | Image score = mean of the top 1% pixels, original: highest pixel (test-time only, no training) | 100, 101, 102 | **68.6 ± 2.2** | +1.4 ± 0.4 | 3/3 seeds | 69.4 | 69.5 |
| chexpert_C6_cosine_lr | major | C6 | Cosine learning-rate decay (original: fixed 0.001) | 100 | **66.5** | -2.4 | 0/1 seeds | 66.5 | 66.8 (20) |
| chexpert_C2_fused_w0.25 | variation | C2 | Memory-bank map fused with weight 0.25 (text 0.75) (test-time only, no training) | 100, 101, 102 | **67.4 ± 2.2** | +0.2 ± 0.2 | 2/3 seeds | 68.1 | 68.1 |
| chexpert_C2_fused_w0.75 | variation | C2 | Memory-bank map fused with weight 0.75 (text 0.25) (test-time only, no training) | 100, 101, 102 | **67.7 ± 2.0** | +0.5 ± 0.9 | 2/3 seeds | 68.3 | 68.3 |
| chexpert_C2_memory_only | variation | C2 | Memory-bank map only, no text prompts (ablation; test-time only, no training) | 100, 101, 102 | **60.5 ± 1.2** | -6.6 ± 2.9 | 0/3 seeds | 60.5 | 60.5 |
| chexpert_C3_top0.1pct | variation | C3 | Image score = mean of the top 0.1% pixels (test-time only, no training) | 100, 101, 102 | **67.7 ± 2.2** | +0.5 ± 0.2 | 3/3 seeds | 68.5 | 68.5 |
| chexpert_C3_top5pct | variation | C3 | Image score = mean of the top 5% pixels (test-time only, no training) | 100, 101, 102 | **69.6 ± 2.7** | +2.4 ± 0.7 | 3/3 seeds | 70.4 | 70.6 |
<!-- AUTO-RESULTS:END -->

**Baselines vs the paper** (paper: 200 epochs, 3 support sets, Table 1/2; ours: 50 epochs, mean ±
std over seeds 100/101/102. An earlier seed-100 baseline run, now in `results/_archived/`, gave
91.5 / 83.5 / 71.5.) The paper doesn't say which epoch it reports; the released code keeps the best
test-set epoch.

| Dataset | Paper | Ours, mean last 3 | Ours, best epoch | Per seed (100 / 101 / 102) |
|---|---|---|---|---|
| BrainMRI | 94.8 ± 0.5 | 92.7 ± 0.2 | 93.0 (ep 50) | 92.8 / 92.4 / 92.9 |
| BUSI | 90.8 ± 0.4 (pixel 89.9 ± 0.9) | 82.9 ± 2.3 (pixel 87.5 ± 0.9) | 89.5 (ep 5) | 80.6 / 83.0 / 85.1 |
| CheXpert | 72.5 ± 1.7 | 67.2 ± 2.1 | 68.0 (ep 50) | 68.9 / 64.8 / 67.9 |

On BUSI, image AUROC peaks at epoch 5 (~89.5) and then *drops* by 4–8 points by epoch 40, so longer
training hurts (seen on all three seeds). Picking the best test-set epoch would hide this.

---

## Changes

### Major changes (modify a MediCLIP method component)

| ID | Component | Change | Code / config | Experiments |
|---|---|---|---|---|
| C1 | Anomaly synthesis | **Anatomy-aware lesion placement:** fake lesions must lie ≥50% inside the organ: lungs/heart (CheXpert) or head (BrainMRI). The placement rule already existed in the synthesis code but MediCLIP disabled it (`sample_mask = None`). Not applied to BUSI: breast tissue fills the image, so there is no organ to restrict to. | `tools/make_cxr_masks.py`, `tools/make_brain_masks.py`, `datasets/dataset.py`, `medsyn/tasks.py`; config `anatomy_mask_dir` | `chexpert_C1_anatomy`, `brainmri_C1_anatomy` |
| C2 | Test-time scoring | **Memory-bank scoring:** MediCLIP uses the 16 normal images only to make fake lesions; at test time it compares an image only with text prompts. C2 stores the frozen CLIP patch features (layers 12/18/24) of the 16 normal images; a test patch scores 0.5·(1 − cosine similarity to its closest normal patch). `C2_fused` averages this map 50/50 with the text map; `C2_fused_w0.25` / `C2_fused_w0.75` vary the memory weight (re-scored from saved checkpoints); `C2_memory_only` is the ablation without text. No retraining. | `train.py`; config `memory_bank: fused` (or `only`), `memory_weight: 0.5` | `<ds>_C2_fused`, `<ds>_C2_fused_w0.25`, `<ds>_C2_fused_w0.75`, `<ds>_C2_memory_only` (baseline runs) |
| C3 | Test-time scoring | **Top-k image score:** the original image score is the single highest pixel of the anomaly map, so one noisy pixel decides and the size of the anomaly is ignored. C3 uses the mean of the top 1% of pixels (`C3_top1pct`); 0.1% and 5% are the ablation. No retraining. | `train.py`; config `image_score: topk`, `topk_ratio: 0.01` | `<ds>_C3_top1pct`, `<ds>_C3_top0.1pct`, `<ds>_C3_top5pct` (scored inside the baseline runs) |
| C6 | Training | **Cosine learning-rate decay:** the original trains with a fixed Adam learning rate of 0.001 and no schedule (the paper does not report it), so scores keep swinging after ~epoch 40. The original code hides this by keeping the best test-set epoch. C6 decays the rate from 0.001 towards 0 over the 50 epochs, so the end of training settles. | `train.py`; config `lr_schedule: cosine` | `brainmri_C6_cosine_lr`, `busi_C6_cosine_lr`, `chexpert_C6_cosine_lr` |

**C1 notes**
- **CheXpert masks:** a pretrained chest X-ray segmenter (torchxrayvision PSPNet) was run once on all 4,499
  training images. Lungs cover 38% of the image and the heart 8% on average. 7 masks failed, and
  those images fall back to random placement. The mask PNGs store values 0–3 (bit 1 = lung,
  bit 2 = heart), which is why they look black in an image viewer.
- **BrainMRI masks:** no model needed, since the background is nearly black: brightness threshold
  (Otsu), fill holes, cut thin bridges to text bars, keep the largest region, ignore a 2% border
  (some scans have a white frame), erode 3% to drop the scalp rim. All 32 training images checked
  by eye ([figure](figures/c1_brainmri_head_masks_overlay.jpg)); the head covers 57% of the image on average.
- **Placement check, CheXpert** (300 synthetic samples): the original lesions are large (~10% of the
  image), and 83–89% of them are already ≥50% inside lungs/heart. With C1 it's 100%, at the same size.
- **Placement check, BrainMRI** (150 samples per task): 89% (CutPaste), 96% (Gauss intensity) and
  93% (Source deformation) of the original lesion shapes are already ≥50% inside the head; C1 makes
  it 100%. Random corners favour the image centre, and the head fills the centre. Also, the synthesis
  only labels pixels whose intensity changed, so the part of a lesion on black background is mostly
  not labelled anyway. So C1 changes few training samples on either dataset.
- **Finding:** anatomy-aware placement shows no effect. C1 was trained with seeds 100/101/102 and
  compared with the same-seed baseline (mean last 3):

  | | Baseline (100 / 101 / 102) | C1 (100 / 101 / 102) | Δ paired | C1 better |
  |---|---|---|---|---|
  | BrainMRI | 92.8 / 92.4 / 92.9 | 92.4 / 92.7 / 92.0 | −0.3 ± 0.6 | 1 of 3 seeds |
  | CheXpert | 68.9 / 64.8 / 67.9 | 69.2 / 63.5 / 66.6 | −0.8 ± 1.0 | 1 of 3 seeds |

  An earlier pair of same-seed (100) runs, now in `results/_archived/`, agreed: baseline 91.5 / 71.5,
  C1 91.8 / 69.5.

**C2 notes** (test-time only, **no training needed**: scored inside the baseline runs, same trained model,
only the scoring differs. The memory bank is just the frozen CLIP features of the 16 normal images.)
- **Memory-weight sweep** (`C2_fused_w0.25`, `C2_fused_w0.75`; added 2026-12-08: seed 100 re-scored from
  epochs 40/45/50, seeds 101/102 scored during training; no extra training): every weight from 0.25 to 0.75
  beats the original on all three datasets on average, and 0.5 on every seed. BrainMRI is best at 0.5
  (93.9); CheXpert is flat (67.4 / 67.7 / 67.7); BUSI prefers more memory (87.3 at 0.75) but its pixel
  AUROC falls with the weight (87.5 / 86.7 / 85.1 / 79.6 at 0.25 / 0.5 / 0.75 / 1). 0.5 stays the main
  setting (fixed in advance).
- **Finding: fused memory + text helps on all three datasets and every seed**, and at 88 of the 90
  validations (10 per seed and dataset): BrainMRI +1.2, BUSI +1.9, CheXpert +0.5 (mean last 3, paired).
  BUSI pixel AUROC changes little (86.7 vs 87.5).
- **Memory only** (no text, no training) is worse on BrainMRI (−6.5) and CheXpert (−6.6): the text
  map is the stronger signal and the memory map adds to it. BUSI is the exception: memory-only image
  AUROC is 86.6, above the trained text model at epochs 40–50 on every seed, because the memory map
  doesn't depend on training and so doesn't suffer from BUSI's decline. Its pixel AUROC is much worse
  (79.6 vs 87.5).
- CheXpert gains least, as expected: normal chest X-rays vary more, so "far from every normal patch"
  is a weaker anomaly signal with only 16 normal images.

**C3 notes** (test-time only, **no training needed**: scored inside the baseline runs)
- **Finding: averaging the top pixels beats the single highest pixel on all three datasets**
  (mean last 3):

  | Top pixels averaged | BrainMRI | BUSI | CheXpert |
  |---|---|---|---|
  | 0.1% (~50 px) | +0.7 | +0.7 | +0.5 |
  | 1% (~500 px), chosen in advance | +2.0 | +1.7 | +1.4 |
  | 5% (~2,500 px) | **+4.1** | +2.0 | **+2.4** |

  (paired by seed, mean of 3 seeds; every k is better on every seed)
- Consistent over training: 1% wins at 87 of 90 validations, 5% at 89 of 90.
- Larger k helps most on BrainMRI and CheXpert, where findings (tumours, enlarged heart, fluid) are
  large; on BUSI, 1% and 5% are about equal. Caution: 5% is the best of a 3-value sweep chosen on the
  test set, so its number is slightly optimistic; 1% was fixed before the run.

**Combination notes** (C3 setting: top 1%, fixed before any results)
- **C2 + C3** (test-time only, **no training**): the baseline models scored with the fused map and the
  top-1% image score (seed 100: saved epoch-40/45/50 models re-scored with `tools/rescore_checkpoints.py`,
  which reproduces the training log exactly; seeds 101/102: scored during training).

  | | Baseline | C2 fused | C3 top 1% | **C2 + C3** | Paper (200 ep, 3 support sets) |
  |---|---|---|---|---|---|
  | BrainMRI | 92.7 ± 0.2 | +1.2 | +2.0 | **95.0 ± 0.2 (+2.3)** | 94.8 ± 0.5 |
  | BUSI | 82.9 ± 2.3 (pixel 87.5) | +1.9 | +1.7 | **86.2 ± 1.9 (+3.3)** (pixel 86.7) | 90.8 ± 0.4 (pixel 89.9) |
  | CheXpert | 67.2 ± 2.1 | +0.5 | +1.4 | **68.8 ± 1.9 (+1.6)** | 72.5 ± 1.7 |

  The combination is the best of the three on every dataset and better than the baseline on every
  seed, but the gains only partly add up: on BUSI almost fully (+1.9 and +1.7 → +3.3), on BrainMRI and
  CheXpert C2 adds little on top of C3 (+0.3, +0.2). Both changes partly fix the same weakness: the
  single-pixel score on a noisy text map. With 50 epochs and the mean of the last 3 validations,
  BrainMRI is on par with the paper's 200-epoch number; CheXpert closes the gap from 5.3 to 3.7 points;
  BUSI stays well below (its trained model declines after epoch 5).
- **C1 + C2 + C3** (BrainMRI and CheXpert; on BUSI, C1 doesn't apply): the C1 runs scored their own
  models with C2 + C3.
  - Within the C1 runs (same models): C2 + C3 adds +2.5 on BrainMRI and +1.9 on CheXpert, about the same
    as on the baseline models (+2.3, +1.6). So the scoring gains don't depend on how the model was trained.
  - Against C2 + C3 alone (separately trained, same seed): BrainMRI 94.9 vs 95.0, CheXpert 68.3 vs 68.8
    (paired −0.1 and −0.5). Adding C1 makes no difference, consistent with C1 alone.
- **Final method for the report: C2 + C3** on the original training. C1 stays a tested hypothesis.

**C6 notes** (tested, **not used in the report**: the report covers C1, C2 and C3)
- **Finding:** C6 does make the end of training steady (spread of the last 5 validations: CheXpert
  1.7 → 0.1, BUSI 1.3 → 0.6 points), but it settles *below both* baseline runs on BrainMRI (89.7 vs
  91.5 / 92.8) and CheXpert (66.5 vs 71.5 / 68.9). BUSI 84.2 is above both (83.5 / 80.6; pixel 88.7
  vs 87.6 / 86.5), because slowing down limits BUSI's decline after epoch 5.
- **Why:** with 50 epochs the original model is still learning. The CheXpert baseline climbs from
  62 to 72 and is still rising at epoch 50 (the paper trains for 200). Cosine decay halves the
  learning rate by epoch 25, so the model freezes early: CheXpert stays at ~66.5 from epoch 20 on.
  Only BUSI, which peaks at epoch 5 and then declines, gains a little from slowing down.
- **Conclusion:** no improvement; C6 stays off. Worth reporting: the fixed learning rate makes
  results swing, but simply decaying it hurts under a 50-epoch budget.

### Minor changes (reproducibility and tooling: no change to the method)

| ID | Change | Files |
|---|---|---|
| m1 | `--seed N` flag, so runs are repeatable (off by default; the original `train.py` never seeds) | `train.py` |
| m2 | `--epochs N` flag for quick code checks (smoke tests); off by default | `train.py` |
| m3 | 50-epoch experiment configs with validation every 5 epochs | `config/experiments/` |
| m4 | The lesion placement loop gives up after 200 tries instead of looping forever | `medsyn/tasks.py` |
| m5 | Tooling: PyCharm run configs, setup notes, this tracker, the collector | `.run/`, `RUNNING_LOCALLY.md`, `experiments/`, `tools/collect_results.py` |
| m6 | `save_eval_outputs: true` (experiment configs only): also saves raw evaluation data in `results/<run>/eval/` for later analysis. Not shown in this tracker. | `train.py` |
| m7 | `score_ablation: true` (baseline configs only): scores the same trained model with every C2/C3 variant at each validation; the collector turns each into a row. Runs are removed from the tracker by moving their folder into `results/_archived/`. `tools/rescore_checkpoints.py` scores a finished run's saved epoch-40/45/50 checkpoints with a variant added later (no training; reproduces the training log exactly). | `train.py`, `tools/collect_results.py` |
| — | `config/brainmri.yaml`: `epoch: 200` → `100` (your edit, for an early test run) | `config/brainmri.yaml` |

### Ideas not started yet
- A global score from CLIP's CLS token against the text prompts (skipped in C3: the prompts were trained against adapter patch features, not the CLS token).
- Adapter initialised from CLIP's own image projection.
- Synthesis: lesion type matched to organ, constrain only some lesions, clip lesions to the organ
  outline, larger lesions.

---

## Figures

Local only, not committed: they show dataset images.

| File | Content |
|---|---|
| [`figures/c1_anatomy_masks_overlay.jpg`](figures/c1_anatomy_masks_overlay.jpg) | Training X-rays with lung (blue) and heart (red) masks |
| [`figures/c1_brainmri_head_masks_overlay.jpg`](figures/c1_brainmri_head_masks_overlay.jpg) | All 32 BrainMRI training images with the head mask outline (red) |
| [`figures/c1_synthesis_anatomyfull_vs_original.jpg`](figures/c1_synthesis_anatomyfull_vs_original.jpg) | Anatomy at original size (rows 1–2) vs original (rows 3–4) |
