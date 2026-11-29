---
title: "Addendum 2 — seed 42 retrained with the confirmatory code (exploratory)"
type: plan-addendum
created: 2026-11-26
status: reinstated 2026-11-29, still before any run (withdrawn earlier the same day, commit b257159; reinstated when the author chose ICIP 2027 as the target and agreed to run it)
parent: input/ideas/lightweight-negative-analysis-plan.md
---

# Addendum 2: is the high seed-42 baseline a code-version effect?

**Why.** Review round 3 (output/paper/reviews/2026-11-26-r3-adversarial-review.md) flagged a possible confound:
seed-42 E0, trained with an earlier code version, reached 78.54 on 3-OOD, above all four confirmatory E0 runs
(74.79–75.88), while seed-42 KD (78.33) matches the confirmatory KD mean (78.78). If the earlier code favoured E0,
part of KD's confirmatory gain (+3.41) could reflect a weaker baseline under the current code rather than distillation.

**Status of the evidence.** Exploratory. H1–H5 and their verdicts are final and are not re-tested. Nothing here can
change a pre-registered verdict. This file is committed before the runs start; any later change is logged as a deviation.

## Runs
| Arm | What | Seed |
|---|---|---|
| E0-cur | E0 with the confirmatory training code (TRAIN_CODE_SHA a8a43503…, unchanged core/data/student cells) | 42 |
| KD-cur | KD with the confirmatory training code | 42 |

Both runs use the frozen data, recipe, checkpoint rule and teacher cache of the paper run (CODE_SIG 68cc3de2c292),
write only to `work/BAKD_rerun42`, and read `work/BAKD_eval` read-only. In addition, the existing seed-42 E0 and KD
checkpoints (earlier code) are re-scored with the current evaluation code as `E0-old` / `KD-old`.

## Evaluation
Video-level AUROC, 32 frames, best-validation checkpoint (final epoch reported alongside), on Celeb-DFv2, DFDC, DFDCP
(3-OOD mean) and FF++ test, on the frozen frame lists, appended to copies of the paper run's prediction files.

## Pre-specified analyses and reading rules (all descriptive)
1. **Scoring check:** E0-old − E0 (legacy column) and KD-old − KD on 3-OOD. |difference| < 0.5 points → the legacy
   seed-42 columns are reproduced by the current evaluation code.
2. **Code-version effect at seed 42:** E0-cur − E0-old and KD-cur − KD-old on 3-OOD.
   - E0-cur − E0-old ≤ −1.5 → we write that the earlier code favoured seed-42 E0 (code-version effect).
   - |E0-cur − E0-old| < 1.5 → we write that seed 42 is a favourable seed for E0 under both codes (seed effect).
   - otherwise: unresolved.
3. **Seed-42 KD gain under the current code:** KD-cur − E0-cur on 3-OOD, placed next to the four confirmatory
   per-seed gains (2.25–4.14).
4. **Five-seed sensitivity:** KD − E0 over seeds {123, 456, 789, 2026} plus seed 42 retrained with the current code;
   mean and 90 % t-interval, read against ±1.5 (descriptive). This replaces the paper's five-seed sensitivity, which
   used the earlier-code seed-42 runs.

## Reporting
Reported in the paper as "exploratory, added after review", citing this file. A failed run is reported, not rerun
silently; a run is rerun only if it crashed before completion, and the rerun is logged.
