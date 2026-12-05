---
title: "Addendum 6 — a third backbone, MobileNetV3-Large (exploratory)"
type: plan-addendum
created: 2026-12-06
status: frozen before any run
parent: input/ideas/lightweight-negative-analysis-plan.md
---

# Addendum 6: MobileNetV3-Large without and with distillation

**Why.** The advisor's review (M6a) asked whether the results hold for a second lightweight backbone of the mobile
family. Addendum 1 added EfficientNet-B0, which gained as much as distillation without a teacher (+3.43 over the
MobileNetV4 baseline on 3-OOD) and gained only +0.33 from distillation. One extra backbone cannot separate "distillation
helps MobileNetV4 only" from "distillation helps weak baselines". This addendum adds MobileNetV3-Large, a mobile network
of the same family as the main student, trained with the baseline recipe and with the registered distillation recipe.

**Status of the evidence.** Exploratory and post-hoc: the question was raised after the results of Addenda 1–5 were known.
H1–H5 and their verdicts are final. This file is committed before the addendum-6 notebook is run; later changes are
logged as deviations.

## Arms and runs

| Arm | Change | Seeds |
|---|---|---|
| MNV3 | E0 recipe with MobileNetV3-Large (timm `mobilenetv3_large_100`, 4.20M inference parameters, ImageNet-1k weights `timm/mobilenetv3_large_100.ra_in1k` from Hugging Face, revision `96f46a1c52932f27492dff66c72378eb99b443a7`, SHA-256 `f425af34…dde85`; exception to the Drive-only rule approved by the user 2026-12-06) | 123, 456, 789, 2026 |
| MNV3-KD | registered KD recipe (T = 2, α = 1, β = 0.5, confidence gate, frozen GenD teacher on the cached FF++ frames) on the MobileNetV3-Large student | 123, 456, 789, 2026 |

- Everything else is the MobileNetV4 recipe unchanged: data, frame sampling, 224 px crops, schedule, optimiser,
  learning rate, augmentation, zero-initialised head, 1024-d projector for the feature term, checkpoint rule (best FF++
  validation video AUROC). MobileNetV3-Large uses the same ImageNet mean and standard deviation, so preprocessing is
  shared. No hyperparameter is tuned for the new backbone.
- Eight runs, about 4 T4 hours. Training order: MNV3 then MNV3-KD, seed by seed.
- Notebook: `work/BAKD_addendum6/MobileNetV4_addendum6.ipynb`, built by `build_addendum6.py` from the addendum-1 builder.
  It reads `work/BAKD_eval`, `work/BAKD_addendum` and `work/BAKD_reanalysis` read only and writes only to
  `work/BAKD_addendum6`. It reuses the paper run's teacher cache and requires the paper run's code signature
  (`68cc3de2c292`) and held-out lock (`5809dd74…`).
- No run is repeated or excluded because of its results. A run that fails for technical reasons is resumed from its
  last checkpoint.

## Evaluation

- Development sets (FF++ test, Celeb-DF v2, DFDC, DFDC Preview): the frozen frame lists, 32 frames per video, same
  preprocessing; the new columns are appended to a copy of the addendum-1 prediction files. Both `best.pt` and
  `final.pt` are scored.
- Held-out cohorts DFD, WildDeepfake, DF40: the frozen frame lists of the held-out lock; `best.pt` only. UADFV is not
  scored (as in Addendum 5).
- Cost: inference parameters, GMACs at 224 px and batch-1 latency (CPU fp32 one thread, T4 fp16) for MobileNetV4-Conv-Small,
  EfficientNet-B0 and MobileNetV3-Large, measured in the same session.
- Video score = mean frame probability; metrics in points.

## Contrasts and reading rules (seed-paired, four seeds, 90% t-intervals)

1. **Primary**: MNV3-KD − MNV3 on 3-OOD AUROC (best-validation checkpoint), read with the paper's ±1.5 rule:
   "beneficial" if the lower bound exceeds +1.5; "equivalent" if the interval lies within ±1.5; "harmful" if the upper
   bound is below −1.5; otherwise "inconclusive". Reported next to KD − E0 (MobileNetV4) and EffB0-KD − EffB0.
2. Secondary, same rule: MNV3 − E0 and MNV3-KD − E0 on 3-OOD and per development set; MNV3 − EffB0.
3. Backbone dependence (descriptive): the per-seed difference of distillation gains, (MNV3-KD − MNV3) − (KD − E0),
   with its 90% interval.
4. Final epoch: MNV3 − E0 and MNV3-KD − MNV3 on 3-OOD at the final checkpoint, using the addendum-4 final-epoch
   predictions of the other runs (`work/BAKD_reanalysis/<set>_final.csv.gz`).
5. Calibration (descriptive): expected calibration error (15 bins) and Brier score, MNV3-KD − MNV3 and MNV3 − E0 per
   development set.
6. Held-out cohorts (descriptive): MNV3-KD − MNV3, MNV3 − E0 and MNV3-KD − E0 on DFD, WildDeepfake, and DF40 (DF40
   remains flagged by the file-size audit).
7. No multiplicity correction; every number is labelled post-hoc in the paper, and the arms are not added to any
   registered ranking or to the rank correlations of the paper (eleven variants).

## Outputs

`work/BAKD_addendum6/results_addendum6/addendum6_results.json`, `addendum6_tables.md`, `provenance.json` (with the cost
measurements), and the prediction files under `work/BAKD_addendum6/eval` and `work/BAKD_addendum6/heldout`.
