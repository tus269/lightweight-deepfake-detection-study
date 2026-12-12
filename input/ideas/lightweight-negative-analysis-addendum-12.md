---
title: "Addendum 12 — deterministic reruns, a teacher assistant and consistent-view distillation (exploratory)"
type: plan-addendum
created: 2026-12-12
status: frozen before any run
parent: input/ideas/lightweight-negative-analysis-plan.md
---

# Addendum 12: answers to the IEEE Access review that need new training

**Why.** The external review of 2026-12-12 asks for four things the existing checkpoints cannot answer:

- **Q1.** Reruns with deterministic kernels, so that session drift can be separated from kernel nondeterminism.
- **Q2.** A way to narrow the teacher–student capacity gap. Here: a teacher assistant.
- **Q3.** Distillation with the teacher scoring the same augmented view as the student (consistent-view KD).
- **Q4.** True-positive rate at low false-positive rates on the independent cohorts.

All arms are trained in one session with their own baseline, because Addenda 8 and 10 showed that the baseline moves by 1–2 points between sessions.

**Status of the evidence.** Exploratory and post hoc. The questions were raised after the paper's results and Addenda 1–11 were known. H1–H5 and their verdicts are final. This file is committed before the addendum-12 notebook is run; later changes are logged as deviations.

## Deterministic session

Every run in this addendum uses deterministic kernels:

- `CUBLAS_WORKSPACE_CONFIG=:4096:8`, `cudnn.benchmark = False`, `cudnn.deterministic = True`, and `torch.use_deterministic_algorithms(True, warn_only=True)`. Warnings are recorded.
- The student's global average pooling is computed as a mean over the spatial axes. This is mathematically the same operation as `AdaptiveAvgPool2d(1)` and adds no parameter, but its CUDA backward pass is deterministic.
- **Precision stays fp16 autocast**, as in every paper run. The review asked for FP32. We keep fp16 so that the only change from the paper is the kernel choice, not the precision as well. The deviation from the review's wording is stated wherever the result is reported.
- **Full runs use a Tesla T4 only.** The notebook stops on another GPU, because bitwise determinism holds only on one GPU model.
- **Evidence of determinism:**
  1. The pre-flight cell trains each arm for three steps twice and requires bitwise-identical weights.
  2. Arm E0-DR repeats E0-D on seed 123 in full. Its `best.pt` and `final.pt` must have the same SHA-256 as those of E0-D, and its frame predictions must be identical. If they differ, the session is reported as not deterministic and contrast 1 is read as an ordinary rerun.

## Arms and runs

Seeds 123, 456, 789 and 2026; paper recipe unchanged unless stated:

- data, frame sampling and 224 px crops;
- schedule, optimiser, learning rate and augmentation;
- zero-initialised head;
- checkpoint at the best FF++ validation video AUROC.

| Arm | Recipe | Seeds |
|---|---|---|
| E0-D | E0 (no teacher) | all four |
| KD-D | registered KD (GenD, T = 2, α = 1, β = 0.5, gate τ = 0.7), cached teacher on un-augmented frames | all four |
| E0-DR | E0-D repeated (determinism check) | 123 |
| KDL-G-D | logit-only KD from GenD (β = 0), as KDL-G in Addendum 10 | all four |
| KDL-TA-D | the same loss as KDL-G-D; the teacher logit comes from a teacher assistant | all four |
| KD-CV-D | registered KD with GenD scoring the student's own augmented view online (logit and feature) | all four |

**Teacher assistant.** The EfficientNet-B0 student distilled from GenD in Addendum 1 (arm EffB0-KD, session S2), with the same seed as the MNV4-S student it teaches.

- Its `best.pt` is read from `work/BAKD_addendum/runs/EffB0-KD_s<seed>_*`, read only, and its SHA-256 is recorded.
- Its logit is computed once in fp16 on the un-augmented training and validation frames, at the evaluation view (256 → 224 px), and cached.
- The assistant was trained on the same FF++ frames, so its training-set logits are confident. That is part of what a teacher assistant does here and is reported, not corrected: logit quantiles and gate coverage for both teachers.
- Logit-only, because the assistant's features have another size and meaning. T, α and τ are not retuned.

**Consistent-view KD.** GenD (pinned Hugging Face weights, as in the paper) is loaded once.

- At every training step it scores the student's own augmented batch: crop, flip and JPEG.
- The view is converted back to [0, 1] and given CLIP normalisation at 224 px.
- Its logit and normalised feature replace the cached ones; the loss, gate and weights are unchanged.
- The pilot found that GenD labels strongly degraded frames as fake (84 to 90%). The registered augmentation is mild, and the gate keeps only confident, correct teacher targets. The per-epoch gate coverage is logged, so a teacher that stops agreeing with the labels on augmented views is visible.

**Order.** The order guarantees that a session cut short leaves complete blocks:

1. E0-D, KD-D and E0-DR on seed 123.
2. E0-D and KD-D on seeds 456, 789 and 2026.
3. KDL-G-D and KDL-TA-D, seed by seed.
4. KD-CV-D, seed by seed.

**Cost.** 21 runs, about 25–30 T4 minutes each, and about 55 minutes for each KD-CV-D run. Add the teacher-assistant caches and the scoring. In total about 14 T4 hours over two or three Colab sessions, resumed from the last epoch.

**Notebook.** `work/BAKD_addendum12/MobileNetV4_addendum12.ipynb`, built by `build_addendum12.py` from the addendum-1 builder.

- It reads `work/BAKD_eval` and `work/BAKD_addendum` read only and writes only to `work/BAKD_addendum12`.
- It reuses the paper's GenD cache and requires the paper run's code signature (`68cc3de2c292`) and held-out lock (`5809dd74…`).
- No run is repeated or excluded because of its results. A run that fails for technical reasons resumes from its last checkpoint.

## Pre-flight (the notebook stops on any failure)

1. **Hardware and paper files.**
   - Full mode: a Tesla T4.
   - The paper-run signature and lock.
   - The addendum-1 predictions contain the E0, KD and EffB0-KD columns.
   - One completed EffB0-KD checkpoint per seed.
2. **Determinism.** For every arm, three optimisation steps run twice from the same seed and must give bitwise-identical weights.
3. **Recipes and teachers.**
   - The arms differ only as specified above.
   - The teacher-assistant caches are finite and of the right length.
   - The assistant's FF++ validation frame AUROC is above 0.9.
   - The online GenD logit on un-augmented validation frames matches the cached logit: correlation above 0.99.
4. **Mechanics.** Two real optimisation steps and a save/load round trip per arm, as in Addendum 1.

## Evaluation

**Development sets.** FF++ test, Celeb-DF v2, DFDC and DFDC Preview:

- the frozen frame lists, 32 frames per video, same preprocessing;
- both `best.pt` and `final.pt`.

**Held-out cohorts.** DFD, WildDeepfake and DF40, `best.pt` only (DF40 is flagged by the file-size audit). The prediction files are copied from Addendum 1 and only new columns are appended.

**Scores and units.** Video score = mean frame probability. AUROC and TPR are in points.

## Contrasts and reading rules

Paired by seed over four seeds, with 90% t-intervals, using the ±1.5 rule:

- beneficial if the lower bound exceeds +1.5;
- equivalent if the interval lies within ±1.5;
- harmful if the upper bound is below −1.5;
- otherwise inconclusive.

All contrasts use 3-OOD AUROC at the best-validation checkpoint unless stated.

1. **Primary Q1:** KD-D − E0-D (the registered KD gain in a deterministic session).
2. **Primary Q2:** KDL-TA-D − KDL-G-D (does the teacher assistant help over the direct teacher?).
3. **Primary Q3:** KD-CV-D − KD-D (does the consistent view help over cached targets?).
4. **Secondary, same rule:**
   - KDL-G-D − E0-D;
   - KDL-TA-D − E0-D;
   - KD-CV-D − E0-D;
   - all contrasts per development set and at the final checkpoint.
5. **Determinism (descriptive):**
   - E0-DR − E0-D on seed 123: maximum absolute frame-probability difference and AUROC difference; zero is expected;
   - checkpoint SHA-256 equality;
   - the deterministic-algorithm warnings.
6. **Session drift (descriptive):** E0-D − E0 and KD-D − KD (paper S1 runs of the same seeds), beside the earlier drift values.
7. **Low false-positive rate (descriptive):**
   - TPR at 1% and 5% FPR for contrasts 1–4 on the development sets;
   - two threshold rules: per set, and pooled over the three sets;
   - both rules use oracle thresholds set on the test reals.
8. **Q4, independent cohorts (descriptive):**
   - video-level TPR at 1% and 5% FPR on DFD and WildDeepfake, with the threshold on each cohort's reals;
   - S1 arms (E0, KD, BAKD), S2 arms (Addendum 1) and the new arms;
   - S6 arms if the Addendum-7 held-out files are present (read only);
   - seed-paired contrasts KD − E0 and BAKD − E0 (S1, S6) plus contrasts 1–4;
   - real-video counts reported with every number;
   - no TPR on DF40, because of its confound.
9. **Multiplicity and labelling.**
   - No multiplicity correction.
   - Every number is labelled post hoc in the paper.
   - The arms are not added to any registered ranking.

## What this addendum does not test

- FP32 precision.
- A sweep of T, τ or the loss weights.
- Sample-wise adaptive temperature (CIST): its code is not public in a pinned form.
- Teacher assistants other than EfficientNet-B0.
- Consistent-view KD under strong degradation.

## Outputs

**Results.** In `work/BAKD_addendum12/results_addendum12/`:

- `addendum12_results.json`;
- `addendum12_tables.md`;
- `provenance.json`, holding the teacher-assistant hashes, environment, determinism evidence and warnings.

**Caches.** The teacher-assistant caches under `work/BAKD_addendum12/teacher_cache`.

**Predictions.** The prediction files under `work/BAKD_addendum12/eval` and `work/BAKD_addendum12/heldout`.
