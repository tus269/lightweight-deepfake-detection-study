---
title: "Addendum 4 — final-epoch checkpoints and threshold and calibration metrics (exploratory re-analysis)"
type: plan-addendum
created: 2026-12-05
status: frozen before any run
parent: input/ideas/lightweight-negative-analysis-plan.md
---

# Addendum 4: re-analysis of existing checkpoints, no training

**Why.** The advisor's review of the 10-page manuscript (2026-12-05) asked (M3) for the final-epoch checkpoints of the
confirmatory seeds to be scored, because the baseline's out-of-domain score moved by several points between checkpoints
of equal FF++ validation AUROC, and (M8) for metrics beyond AUROC: EER, average precision, accuracy or TPR at a threshold
fixed on FF++ validation, and calibration, since distillation and label smoothing change calibration.

**Status of the evidence.** Exploratory and post-hoc. H1–H5 and their verdicts are final and are not re-tested; the
best-validation checkpoint stays the primary checkpoint. Nothing is trained. This file is committed before the
addendum-4 notebook is run; later changes are logged as deviations.

**Notebook.** `work/BAKD_reanalysis/MobileNetV4_reanalysis.ipynb` (T4 GPU, Run all, resumable). It reads
`work/BAKD_eval` and `work/BAKD_addendum` read-only and writes only to `work/BAKD_reanalysis`. Data: the FF++, Celeb-DF v2,
DFDC and DFDC Preview archives and the FF++ manifests already on Drive; no other source.

## Checkpoints

All 48 runs of the paper run and Addendum 1 on seeds 123, 456, 789, 2026: E0, KD, BAKD (four seeds); SBI, DEG, RES320
(three confirmatory seeds plus the post-hoc seed 2026); KD-logit, KD-feat, KD-nogate, LS, EffB0, EffB0-KD (four seeds).
For each run, `best.pt` (best FF++ validation AUROC) and `final.pt` (epoch 15). A run whose `final.pt` is missing is
reported as missing, not replaced.

## Scoring

1. **Development sets.** The frame lists are taken from the frozen prediction files (`eval/68cc3de2c292/<set>.csv.gz` of
   the addendum-1 folder, which holds the paper columns and the addendum-1 columns on the same frames). `@best`
   predictions are re-used from those files; `final.pt` is scored on exactly the same frames with the same
   preprocessing (direct PIL bilinear resize to the model input, fp16 on the GPU).
2. **FF++ validation.** The official validation videos, eight evenly spaced frames per video (the selection protocol of
   the training runs), decoded at 256 px and resized on the GPU to the model input as during training. Both `best.pt`
   and `final.pt` are scored. The frame list and the checkpoint hashes are written to `reanalysis_lock.json` before any
   score is computed.
3. Video score = mean frame probability, as in the paper.

## Metrics (per checkpoint and set, video level)

- AUROC (as in the paper), average precision (fake = positive), EER.
- **Fixed threshold from FF++ validation.** τ = the threshold at which the checkpoint's FF++ validation video scores reach
  their equal error rate. At τ on each development set: balanced accuracy, true-positive rate and false-positive rate.
- TPR at 1% FPR on each development set (threshold set on that set; descriptive of the ROC tail, not deployable).
- Calibration: expected calibration error with 15 equal-width bins on the video probability, and the Brier score.

## Analysis and reading rules

1. For each metric: per-arm mean over seeds, and seed-paired differences to E0 with 90% t-intervals (the same seeds as the
   paper); 3-OOD = unweighted mean over the three development sets.
2. **Final epoch.** The registered KD − E0 contrast and every other arm − E0 contrast are recomputed on `@final` AUROC.
   Reading: the paper will say that the KD gain "holds at the final epoch" if the `@final` interval excludes zero, and that
   its size depends on the checkpoint if the `@final` mean differs from the `@best` mean by more than 1.5 points. Both
   checkpoints are reported whatever the outcome; neither replaces the registered analysis.
3. **Calibration and thresholds.** Descriptive. No margin is applied to ECE, Brier, EER or balanced accuracy; differences are
   reported with their intervals. A claim that distillation or label smoothing "changes calibration" requires the
   seed-paired ECE interval to exclude zero on at least two of the three development sets.
4. No multiplicity correction; every number is labelled post-hoc in the paper.

## Outputs

`reanalysis_results.json` and `reanalysis_tables.md` in `work/BAKD_reanalysis`, plus the new prediction files
(`<set>_final.csv.gz`, `FFpp_val.csv.gz`) and their lock.
