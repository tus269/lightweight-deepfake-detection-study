---
title: "Addendum 7 — four more seeds for E0, KD, BAKD and SBI (exploratory)"
type: plan-addendum
created: 2026-12-06
status: frozen before any run
parent: input/ideas/lightweight-negative-analysis-plan.md
---

# Addendum 7: eight seeds for the main arms

**Why.** The advisor's review (M2a) noted that three or four seeds give wide intervals (half-width about 1.4 points
on 3-OOD), so several readings are "inconclusive" for lack of precision rather than for lack of effect. This
addendum trains four new seeds of the baseline (E0), distillation (KD), blending-aware distillation (BAKD) and
self-blended images (SBI), so that each of these arms has eight seeds.

**Status of the evidence.** Exploratory and post-hoc: the extension was decided after the results of the paper run
and of Addenda 1–6 were known. H1–H5 and their registered verdicts, which use the four confirmatory seeds, are final
and are not re-read. This file is committed before the addendum-7 notebook is run; later changes are logged as
deviations.

## Arms and runs

| Arm | Recipe | New seeds | Existing seeds (read only) |
|---|---|---|---|
| E0 | registered baseline | 101, 202, 303, 404 | 123, 456, 789, 2026 (paper run) |
| KD | registered distillation (T = 2, α = 1, β = 0.5, confidence gate) | 101, 202, 303, 404 | 123, 456, 789, 2026 (paper run) |
| BAKD | registered blending-aware distillation (λ_sbi = 0.25) | 101, 202, 303, 404 | 123, 456, 789, 2026 (paper run) |
| SBI | registered self-blended images | 101, 202, 303, 404 | 123, 456, 789 (paper run), 2026 (Addendum 1) |

- The new seeds were fixed here, before any run, and were never used before. Seed 42 (pilot) stays excluded.
- The recipes are the paper run's, unchanged: data, frame sampling, SBI bank, schedule, optimiser, augmentation,
  checkpoint rule. The notebook requires the paper run's code signature (`68cc3de2c292`) and held-out lock
  (`5809dd74…`) and reuses the paper run's teacher cache; no new weights or data are used.
- Sixteen runs, about 8 T4 hours, plus about 1.5 hours of scoring. Training order: E0, KD, BAKD, SBI, each over the
  four new seeds, so that the most important contrast is complete first if the budget runs out.
- Notebook: `work/BAKD_addendum7/MobileNetV4_addendum7.ipynb`, built by `build_addendum7.py` from the addendum-1
  builder. It reads `work/BAKD_eval`, `work/BAKD_addendum` and `work/BAKD_reanalysis` read only and writes only to
  `work/BAKD_addendum7`.
- No run is repeated or excluded because of its results. A run that fails for technical reasons is resumed from its
  last checkpoint. If the sixteen runs cannot all be completed, the analysis uses every seed for which both arms of a
  contrast exist and says so.

## Evaluation

- Development sets (FF++ test, Celeb-DF v2, DFDC, DFDC Preview): the frozen frame lists, 32 frames per video, same
  preprocessing; the new columns are appended to a copy of the addendum-1 prediction files. Both `best.pt` and
  `final.pt` are scored.
- Held-out cohorts DFD, WildDeepfake, DF40: the frozen frame lists of the held-out lock; `best.pt` only. UADFV is not
  scored (as in Addenda 5 and 6).
- Video score = mean frame probability; metrics in points.

## Contrasts and reading rules (seed-paired, 90% t-intervals, ±1.5 rule)

Reading rule as in the paper: "beneficial" if the lower bound exceeds +1.5; "equivalent" if the interval lies
within ±1.5; "harmful" if the upper bound is below −1.5; otherwise "inconclusive".

1. **Primary**: KD − E0, BAKD − E0 and SBI − E0 on 3-OOD AUROC (best-validation checkpoint) over the eight seeds.
2. **Replication**: the same three contrasts on the four new seeds alone, compared with the four confirmatory seeds.
3. KD − BAKD on 3-OOD over the eight seeds (the direct comparison the paper reports post-hoc on four seeds).
4. Per development set, and on the mean of DFDC and DFDC Preview (3-OOD without Celeb-DF), for the contrasts of 1 and 3.
5. Final epoch: the contrasts of 1 and 3 at the final checkpoint, using the addendum-4 final-epoch predictions of the
   existing seeds (`work/BAKD_reanalysis/<set>_final.csv.gz`).
6. Seed spread: the standard deviation over seeds of each arm's 3-OOD AUROC, for four and for eight seeds.
7. Held-out cohorts (descriptive): KD − E0, BAKD − E0, SBI − E0 on DFD, WildDeepfake and DF40 (DF40 remains flagged
   by the file-size audit).
8. No multiplicity correction. Every number is labelled post-hoc in the paper. The eight-seed numbers are reported
   next to the registered four-seed ones and do not replace them; the rank correlations of the paper are not recomputed.

## Outputs

`work/BAKD_addendum7/results_addendum7/addendum7_results.json`, `addendum7_tables.md`, `provenance.json`, and the
prediction files under `work/BAKD_addendum7/eval` and `work/BAKD_addendum7/heldout`.
