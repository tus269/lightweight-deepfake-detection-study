---
title: "Addendum 9 — a high-frequency (SRM) stream for the mobile student, without and with distillation (exploratory)"
type: plan-addendum
created: 2026-12-06
status: frozen before any run
parent: input/ideas/lightweight-negative-analysis-plan.md
---

# Addendum 9: a frequency method at mobile scale

**Why.** The advisor's review (M6b) asked how distillation compares with a method built for cross-dataset
generalisation at the same scale, such as LSDA or a frequency method. LSDA is too large to rebuild at mobile scale
within this project. A high-frequency stream is the cheapest of these methods to add to MobileNetV4-Conv-Small. This
addendum adds such a stream and trains it with the baseline recipe and with the registered distillation recipe. The
questions are whether it helps the mobile baseline as much as distillation does, and whether the two add up.

**Status of the evidence.** Exploratory and post-hoc: the question was raised after the results of the paper run and
of Addenda 1–8 were known. H1–H5 and their verdicts are final. This file is committed before the addendum-9 notebook is
run; later changes are logged as deviations.

## The frequency stream

MobileNetV4-Conv-Small with an SRM noise-residual stream fused at the stem, a mobile-scale reduction of the
two-stream SRM design of Luo et al. (CVPR 2021, "Generalizing face forgery detection with high-frequency features"):

- Three fixed 5×5 SRM high-pass filters (the first-order "KB"-type filter / 4, the second-order 5×5 filter / 12 and
  the 1-D second-order filter / 2), each applied to the sum over the three colour channels of the normalised input
  (stride 1, padding 2), clipped to [−3, 3]. The filters are buffers, not trained.
- The three residual maps go through a new 3×3 stride-2 convolution with 32 outputs (same shape as the stem
  convolution, no bias) whose output is added to the output of the pretrained RGB stem convolution, before the first
  batch norm. The new convolution starts at zero, so at initialisation the network computes exactly what the baseline
  computes; it is created without drawing from the seeded random stream, so the head and projector are initialised as
  in E0 and KD of the same seed.
- Extra cost: 864 trainable parameters; the extra MACs at 224 px (about 0.02 G) are measured in the notebook.
- The pretrained MobileNetV4 weights come from Drive, as for the paper runs; nothing is downloaded.

## Arms and runs

| Arm | Recipe | Seeds |
|---|---|---|
| SRM | E0 recipe (no teacher, no SBI) on the network above | 123, 456, 789, 2026 |
| SRM-KD | registered KD recipe (T = 2, α = 1, β = 0.5, confidence gate, frozen GenD teacher on the cached FF++ frames) on the network above | 123, 456, 789, 2026 |

- Everything else is the paper recipe unchanged: data, frame sampling, 224 px crops, schedule, optimiser, learning rate,
  augmentation, zero-initialised head, 1024-d projector for the feature term, checkpoint rule (best FF++ validation
  video AUROC). No hyperparameter is tuned for the new stream.
- Eight runs, about 4 T4 hours of training plus about 1 hour of scoring. Training order: SRM then SRM-KD, seed by seed.
- Notebook: `work/BAKD_addendum9/MobileNetV4_addendum9.ipynb`, built by `build_addendum9.py` from the addendum-1
  builder. It reads `work/BAKD_eval`, `work/BAKD_addendum` and `work/BAKD_reanalysis` read only and writes only to
  `work/BAKD_addendum9`. It reuses the paper run's teacher cache and requires the paper run's code signature
  (`68cc3de2c292`) and held-out lock (`5809dd74…`).
- No run is repeated or excluded because of its results. A run that fails for technical reasons resumes from its last
  checkpoint.

## Evaluation

- Development sets (FF++ test, Celeb-DF v2, DFDC, DFDC Preview): the frozen frame lists, 32 frames per video, same
  preprocessing; new columns appended to a copy of the addendum-1 prediction files (which hold the paper's E0 and KD).
  Both `best.pt` and `final.pt` are scored.
- Held-out cohorts DFD, WildDeepfake, DF40: `best.pt` only. UADFV is not scored (as in Addenda 5–8).
- Cost: inference parameters, GMACs at 224 px and batch-1 latency (CPU fp32 one thread, T4 fp16) for MobileNetV4 with
  and without the stream, measured in the same session.
- Video score = mean frame probability; metrics in points.

## Contrasts and reading rules (seed-paired, four seeds, 90% t-intervals, ±1.5 rule)

"Beneficial" if the lower bound exceeds +1.5; "equivalent" if the interval lies within ±1.5; "harmful" if the upper
bound is below −1.5; otherwise "inconclusive". All on 3-OOD AUROC at the best-validation checkpoint unless stated.

1. **Primary A**: SRM − E0 (does the frequency stream help the mobile baseline?).
2. **Primary B**: SRM-KD − SRM (does distillation still help with the stream?).
3. Secondary, same rule: KD − SRM (distillation against the frequency method, both on MobileNetV4), SRM-KD − KD,
   SRM-KD − E0, and KD − E0 for reference; on 3-OOD and per development set.
4. Additivity (descriptive): the per-seed difference of distillation gains, (SRM-KD − SRM) − (KD − E0), with its 90%
   interval.
5. Final epoch: the contrasts of 1–3 at the final checkpoint, using the addendum-4 final-epoch predictions of E0 and KD
   (`work/BAKD_reanalysis/<set>_final.csv.gz`).
6. Calibration (descriptive): expected calibration error (15 bins) and Brier score, SRM − E0 and SRM-KD − SRM per
   development set.
7. Held-out cohorts (descriptive): SRM − E0, SRM-KD − SRM, KD − SRM and SRM-KD − E0 on DFD, WildDeepfake and DF40
   (DF40 flagged by the file-size audit).
8. No multiplicity correction; every number is labelled post-hoc in the paper, and the arms are not added to any
   registered ranking or to the rank correlations of the paper.

E0 and KD are the paper runs of the same seeds (another session). Addendum 8 measures how far a same-code rerun of E0
and KD moves from the paper runs (`E0-W − E0`, `KD-W − KD` at `best`); that spread is reported beside the cross-session
contrasts of this addendum.

## Outputs

`work/BAKD_addendum9/results_addendum9/addendum9_results.json`, `addendum9_tables.md`, `provenance.json` (with the cost
measurements), and the prediction files under `work/BAKD_addendum9/eval` and `work/BAKD_addendum9/heldout`.
