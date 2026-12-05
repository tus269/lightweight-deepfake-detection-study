---
title: "Addendum 5 — logit-only distillation without the gate (exploratory)"
type: plan-addendum
created: 2026-12-05
status: frozen before any run
parent: input/ideas/lightweight-negative-analysis-plan.md
---

# Addendum 5: one new arm, KD-logit-nogate

**Why.** The advisor's review (M5b) asked whether the two changes to the distillation loss that individually scored
highest in Addendum 1 combine: dropping the confidence gate (KD-nogate, +3.90 over the baseline on 3-OOD) and dropping
the feature term (KD-logit, +3.07). Addendum 4 also gave KD-nogate the lowest calibration error. This addendum trains
the combination once per seed.

**Status of the evidence.** Exploratory and post-hoc: the question was raised after Addendum 1's results were known.
H1–H5 and their verdicts are final. This file is committed before the addendum-5 notebook is run; later changes are
logged as deviations.

## Arm and runs

- **KD-logit-nogate**: the registered KD recipe (T = 2, α = 1, frozen GenD teacher on the cached FF++ frames) with the
  uniform gate of KD-nogate and the feature term removed (β = 0) as in KD-logit. Everything else is unchanged: data,
  frame sampling, schedule, augmentation, checkpoint rule (best FF++ validation video AUROC), evaluation code.
- Seeds 123, 456, 789, 2026 (four runs, about 1.5 T4 hours of training).
- Notebook: `work/BAKD_addendum5/MobileNetV4_addendum5.ipynb`, built by `build_addendum5.py` from the addendum-1 builder.
  It reads `work/BAKD_eval` and `work/BAKD_addendum` read only and writes only to `work/BAKD_addendum5`. It reuses the
  paper run's teacher cache and requires the paper run's code signature (`68cc3de2c292`) and held-out lock (`5809dd74…`).
- No run is repeated or excluded because of its results. A run that fails for technical reasons is resumed from its
  last checkpoint.

## Evaluation

- Development sets (FF++ test, Celeb-DF v2, DFDC, DFDC Preview): the frozen frame lists, 32 frames per video, same
  preprocessing; the new columns are appended to a copy of the addendum-1 prediction files, so every comparison is on
  the same frames. Both `best.pt` and `final.pt` are scored.
- Held-out cohorts DFD, WildDeepfake, DF40: the frozen frame lists of the held-out lock; `best.pt` only.
- Video score = mean frame probability; metrics in points.

## Contrasts and reading rules (seed-paired, four seeds, 90% t-intervals)

1. **Primary**: KD-logit-nogate − KD-nogate on 3-OOD AUROC (best-validation checkpoint). Reading: "adds to the ungated
   gain" if the lower bound exceeds 0; "equivalent to the ungated variant" if the interval lies within ±1.5; "lower than
   the ungated variant" if the upper bound is below 0; otherwise "no added gain shown".
2. Secondary, read against the ±1.5 margin: KD-logit-nogate − E0, − KD, and − KD-logit on 3-OOD and per development set.
3. Final epoch: KD-logit-nogate − E0 and − KD-nogate on 3-OOD at the final checkpoint, using the addendum-4 final-epoch
   predictions of the other runs (`work/BAKD_reanalysis/<set>_final.csv.gz`).
4. Calibration (descriptive): expected calibration error (15 bins) and Brier score against E0 and KD-nogate per
   development set.
5. Held-out cohorts (descriptive): KD-logit-nogate − E0 and − KD-nogate on DFD, WildDeepfake, and DF40 (DF40 remains
   flagged by the file-size audit).
6. No multiplicity correction; every number is labelled post-hoc in the paper, and the arm is not added to any
   registered ranking.

## Outputs

`work/BAKD_addendum5/results_addendum5/addendum5_results.json`, `addendum5_tables.md`, `provenance.json`, and the
prediction files under `work/BAKD_addendum5/eval` and `work/BAKD_addendum5/heldout`.
