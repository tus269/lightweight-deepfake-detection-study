---
title: "Addendum 10 — a second teacher: Forensics Adapter against GenD, with a same-session baseline (exploratory)"
type: plan-addendum
created: 2026-12-07
status: frozen before any run
parent: input/ideas/lightweight-negative-analysis-plan.md
---

# Addendum 10: does the distillation gain depend on the GenD teacher?

**Why.** The advisor's review (M4a) points out that GenD was selected on validation data from Celeb-DF++, DeepSpeak and
FFIW, and that the distillation gain rests mostly on Celeb-DF. Part of the gain may therefore reach the student through
the teacher's model selection rather than through anything general. This addendum swaps the teacher: Forensics Adapter
(Cui et al., CVPR 2025), a CLIP ViT-L/14 detector trained on FF++ c23, distilled into the same student with the same
loss. Addendum 8 showed that the baseline moves by about 1.8 points between sessions, so the baseline and the GenD arm
are retrained in the same session as the new arm, and every primary contrast is within this session.

**Status of the evidence.** Exploratory and post-hoc: the question was raised after the results of the paper run and of
Addenda 1–9 were known. H1–H5 and their verdicts are final. This file is committed before the addendum-10 notebook is
run; later changes are logged as deviations.

## The second teacher

- Official Forensics Adapter checkpoint, linked from the README of `github.com/OUC-VAS/ForensicsAdapter`: Drive file
  `1UlaAUTtsX87ofIibf38TtfAKIsnA7WVm` (shortcut `newResearch/ckpt_best.pth`), 962,621,690 bytes, SHA-256
  `3d87f9bfabb2a4ab3ad5fa0c2bf43bd0b41377b7546fdad0a9b61a1d4adfbddb`. The notebook refuses any other file.
- Official model code cloned in Colab at commit `a4cc94fa4255d2baa85cb26989fb884b098010e3` (approved exception to the
  Drive-only rule, 2026-12-07; the code is not copied into this repository). The CLIP part is built from the
  checkpoint itself, so nothing else is downloaded; the inspection run of 2026-12-07
  (`work/BAKD_addendum10/inspect_fa_ckpt_output.ipynb`) loaded all 1,253 tensors with no missing or unexpected key.
- Input as in the official test configuration: the stored 256 px training frames, CLIP mean and standard deviation; the
  model resizes to 224 px for CLIP internally. The per-patch boundary mask is set to ones; it only feeds the x-ray
  branch, not the class output. Teacher logit $z_t = \text{cls}_1 - \text{cls}_0$, computed once in fp16 on the
  un-augmented training and validation frames and cached on Drive, as for GenD.
- **What this teacher does and does not test.** Forensics Adapter was trained on FF++ only, so it is free of the
  Celeb-DF++, DeepSpeak and FFIW selection. Its own model selection is not documented: the default checkpoint path in
  the official test script ends in `test/avg/ckpt_best.pth`, which suggests selection on the average AUROC over its test
  sets (Celeb-DF v1 and v2, DFDC, DFDC Preview, DFD). We cannot confirm that the released file was chosen this way. If
  it was, this teacher has seen our development benchmarks and DFD through selection, more broadly than GenD has seen
  Celeb-DF. The addendum therefore tests whether the gain is specific to GenD; it does not provide a teacher with no
  contact with the evaluation data. Both points are stated wherever the result is reported.

## Arms and runs

| Arm | Recipe | Seeds |
|---|---|---|
| E0-S | E0 recipe (no teacher), retrained in this session | 123, 456, 789, 2026 |
| KDL-G | logit-only distillation (T = 2, α = 1, β = 0, confidence gate τ = 0.7), GenD teacher, paper cache | 123, 456, 789, 2026 |
| KDL-FA | the same loss, Forensics Adapter teacher, new cache | 123, 456, 789, 2026 |

- **Why logit-only.** Addenda 1 and 5 showed that the gain comes from the logit term: logit-only distillation is
  equivalent to the registered loss (−0.34, CI −1.22 to 0.54). The two teachers' features differ in meaning and size,
  so a feature term would add a second difference between the arms. With β = 0 the arms differ only in the cached
  teacher logit.
- Everything else is the paper recipe unchanged: data, frame sampling, 224 px crops, schedule, optimiser, learning rate,
  augmentation, zero-initialised head, checkpoint rule (best FF++ validation video AUROC). T, α and τ are not tuned for
  the new teacher, even though its logit scale may differ from GenD's; the logit distributions and gate coverage of both
  teachers are reported.
- Twelve runs, about 4.5 T4 hours of training, about 0.5 hour for the new teacher cache and about 1.5 hours of scoring.
  Training order: seed by seed, E0-S, KDL-G, KDL-FA, so that a session cut short leaves complete seed triplets.
- Notebook: `work/BAKD_addendum10/MobileNetV4_addendum10.ipynb`, built by `build_addendum10.py` from the addendum-9
  builder. It reads `work/BAKD_eval`, `work/BAKD_addendum` and `work/BAKD_reanalysis` read only and writes only to
  `work/BAKD_addendum10`. It reuses the paper run's GenD cache and requires the paper run's code signature
  (`68cc3de2c292`) and held-out lock (`5809dd74…`).
- No run is repeated or excluded because of its results. A run that fails for technical reasons resumes from its last
  checkpoint.

## Pre-flight (the notebook stops on any failure)

1. Checkpoint size and SHA-256 as above; code at the pinned commit.
2. Strict load: no missing and no unexpected key.
3. Teacher sanity on FF++ validation frames: AUROC of $z_t$ above 0.9 (the threshold used for GenD), finite logits.
4. The KDL-G arm reproduces the loss of the addendum-1 KD-logit arm on one fixed batch (same seed, same cache), so the
   only difference between KDL-G and KDL-FA is the teacher.

## Evaluation

- Development sets (FF++ test, Celeb-DF v2, DFDC, DFDC Preview): the frozen frame lists, 32 frames per video, same
  preprocessing; both `best.pt` and `final.pt`.
- Held-out cohorts DFD, WildDeepfake, DF40: `best.pt` only (DF40 flagged by the file-size audit). UADFV is not scored.
- Teacher (descriptive): Forensics Adapter's own video AUROC on the four development sets with the same frame lists, so
  that its row can be set beside GenD's teacher row; logit distribution and gate coverage on the training frames for
  both teachers.
- Video score = mean frame probability; metrics in points.

## Contrasts and reading rules (seed-paired, four seeds, 90% t-intervals, ±1.5 rule)

"Beneficial" if the lower bound exceeds +1.5; "equivalent" if the interval lies within ±1.5; "harmful" if the upper
bound is below −1.5; otherwise "inconclusive". All on 3-OOD AUROC at the best-validation checkpoint unless stated.

1. **Primary A**: KDL-FA − E0-S (does distillation from the second teacher help, within one session?).
2. **Primary B**: KDL-FA − KDL-G (does the teacher matter?).
3. Secondary, same rule: KDL-G − E0-S (the GenD logit gain within this session, beside +3.07 from Addendum 1 and the
   +1.01 rerun gain of Addendum 8); all three contrasts per development set.
4. **Where the gain sits** (descriptive): for each teacher, the gain on Celeb-DF v2 and on the mean of DFDC and DFDC
   Preview (2-OOD), and the Celeb-DF share of the 3-OOD gain. If the Celeb-DF concentration comes from GenD's
   selection, it should be smaller for Forensics Adapter; given the selection caveat above, a similar concentration
   does not rule the selection explanation out.
5. Session drift (descriptive): E0-S − E0 and KDL-G − KD-logit (paper and addendum-1 runs of the same seeds), beside the
   Addendum 8 values.
6. Final epoch: contrasts 1–3 at the final checkpoint.
7. Calibration (descriptive): expected calibration error (15 bins) and Brier score for contrasts 1–3.
8. Held-out cohorts (descriptive): contrasts 1–3 on DFD, WildDeepfake and DF40.
9. No multiplicity correction; every number is labelled post-hoc in the paper, and the arms are not added to any
   registered ranking or to the rank correlations of the paper.

## Outputs

`work/BAKD_addendum10/results_addendum10/addendum10_results.json`, `addendum10_tables.md`, `provenance.json` (teacher
hash, code commit, environment), the Forensics Adapter cache under `work/BAKD_addendum10/teacher_cache`, and the
prediction files under `work/BAKD_addendum10/eval` and `work/BAKD_addendum10/heldout`.
