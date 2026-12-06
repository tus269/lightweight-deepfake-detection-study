---
title: "Addendum 8 — weight averaging (EMA, SWA) and an unlabelled FFHQ transfer set (exploratory)"
type: plan-addendum
created: 2026-12-06
status: frozen before any run
parent: input/ideas/lightweight-negative-analysis-plan.md
---

# Addendum 8: weight averaging and an unlabelled transfer set

**Why.** Two points of the advisor's review remain open.

- **M3.** The baseline is unstable across seeds and checkpoints. Addendum 4 scored the final epoch, but weight averaging
  (an exponential moving average, EMA, or stochastic weight averaging, SWA) was not tried, because it needs retraining.
  The question is whether averaging makes the baseline and the distilled student more stable, and whether the
  distillation gain survives it.
- **M5a.** Distillation used only the FF++ training frames. A teacher can pass on more of what it knows on extra,
  unlabelled images. FFHQ (real faces only, no deepfake labels needed) is now on Drive. The question is whether adding
  an unlabelled transfer set to the registered distillation recipe changes the gain.

**Status of the evidence.** Exploratory and post-hoc: both questions were raised after the results of the paper run and
of Addenda 1–6 were known. H1–H5 and their verdicts are final. This file is committed before the addendum-8 notebook is
run; later changes are logged as deviations.

## Arms and runs

| Arm | Recipe | Seeds |
|---|---|---|
| E0-W | registered baseline E0, unchanged, plus EMA and SWA weights kept during training | 123, 456, 789, 2026 |
| KD-W | registered distillation KD (T = 2, α = 1, β = 0.5, confidence gate), unchanged, plus EMA and SWA weights | 123, 456, 789, 2026 |
| KD-FFHQ | registered KD recipe plus a distillation term on unlabelled FFHQ images (below) | 123, 456, 789, 2026 |

**Weight averaging (E0-W, KD-W).** Training is exactly the registered recipe; the averages are kept beside it and never
feed back into training.
- EMA of all student weights and batch-norm buffers, updated after every optimiser step with decay
  min(0.999, (1 + t)/(10 + t)) at step t.
- SWA: the equal average of the weights at the end of epochs 11–15 (the last third of training). Its batch-norm
  statistics are recomputed once after training from 4,096 FF++ training frames (a fixed, seed-determined subset, no
  augmentation, 224 px).
- Five checkpoints per run are scored: `best` (registered rule: best FF++ validation video AUROC), `final`, `ema`
  (EMA at the end), `emabest` (EMA at the epoch with the best FF++ validation AUROC of the EMA weights), and `swa`.

**Unlabelled transfer set (KD-FFHQ).**
- Images: the 20,000 FFHQ images copied to `newResearch/FFHQ_20k` (subfolders 00000–19000 of the official
  1024 px set; manifest SHA-256 `23d31b54…73d9`, each image checked against it when read). License CC BY-NC-SA 4.0.
- Preprocessing: a central square crop, then a bilinear resize to 256 px (the size of the stored FF++ frames). The
  crop fraction matches the face scale of FF++: f = clip(0.25 / r, 0.6, 1.0), where 0.25 is the inter-ocular distance
  over the image side that the FFHQ alignment produces, and r is the median inter-ocular distance over the crop side
  of 512 real FF++ training frames, measured from their landmarks in the notebook. f is logged.
- Teacher outputs (GenD logit and feature) are computed once on these images, with the same GPU preprocessing as for
  FF++, and cached.
- Training: every optimiser step adds 32 FFHQ images to the 64 FF++ frames of the registered recipe (one forward pass
  over the 96 images). The FFHQ images receive the same JPEG and crop/flip augmentation, drawn from their own random
  streams, so the FF++ samples and augmentations are those of KD. They have no label: they enter only through the
  distillation terms, ungated, α · T² · KL + β · (1 − cos), averaged over the FFHQ images, and added to the registered
  loss. The FFHQ order is a fixed permutation per seed and epoch. The epoch length is still set by FF++.
- `best` and `final` are scored.

Everything else is the paper recipe unchanged; the notebook requires the paper run's code signature
(`68cc3de2c292`), held-out lock (`5809dd74…`) and teacher cache. Twelve runs, about 6 T4 hours of training plus about
2 hours for the FFHQ preparation and scoring. Training order: E0-W, KD-W, KD-FFHQ, each over the four seeds.
No run is repeated or excluded because of its results; a run that fails for technical reasons resumes from its last
checkpoint, including the EMA and SWA state.

## Evaluation

- Development sets (FF++ test, Celeb-DF v2, DFDC, DFDC Preview): the frozen frame lists, 32 frames per video, same
  preprocessing; new columns appended to a copy of the addendum-1 prediction files (which hold the paper's E0 and KD).
- Held-out cohorts DFD, WildDeepfake, DF40: `best`, `ema` and `swa` of E0-W and KD-W, `best` of KD-FFHQ. UADFV is not
  scored (as in Addenda 5–7).
- Video score = mean frame probability; metrics in points.

## Contrasts and reading rules (seed-paired, four seeds, 90% t-intervals, ±1.5 rule)

"Beneficial" if the lower bound exceeds +1.5; "equivalent" if the interval lies within ±1.5; "harmful" if the upper
bound is below −1.5; otherwise "inconclusive".

**Weight averaging (M3).**
1. Primary: the distillation gain under averaging, KD-W − E0-W on 3-OOD at `swa` and at `ema`.
2. Averaging against the registered checkpoint within each arm: `ema` − `best`, `emabest` − `best`, `swa` − `best`
   and `swa` − `final`, for E0-W and KD-W, on 3-OOD and per development set.
3. Stability (descriptive): the standard deviation over seeds of 3-OOD AUROC for each arm and checkpoint, and the
   change from `best` to `final` against the change from `best` to `swa`.
4. Reproducibility check (descriptive): E0-W and KD-W at `best` against the paper's E0 and KD of the same seeds.

**Transfer set (M5a).**
5. Primary: KD-FFHQ − KD-W at `best` on 3-OOD (same session and code).
6. Secondary: KD-FFHQ − KD (paper runs) and KD-FFHQ − E0 (paper) at `best`; KD-FFHQ − KD-W at `final`; per development
   set and on DFDC + DFDC Preview without Celeb-DF.

**Held-out (descriptive).** KD-W − E0-W at `best`, `ema` and `swa`; KD-FFHQ − KD-W and KD-FFHQ − E0 at `best`, on
DFD, WildDeepfake and DF40 (DF40 flagged by the file-size audit).

No multiplicity correction. Every number is labelled post-hoc in the paper; none enters a registered ranking or the
rank correlations.

## Outputs

`work/BAKD_addendum8/results_addendum8/addendum8_results.json`, `addendum8_tables.md`, `provenance.json` (with the
FFHQ crop fraction and the FF++ inter-ocular statistic), and the prediction files under `work/BAKD_addendum8/eval`
and `work/BAKD_addendum8/heldout`.
