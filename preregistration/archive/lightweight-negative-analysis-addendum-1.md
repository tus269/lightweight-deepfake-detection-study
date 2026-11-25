---
title: "Addendum 1 — exploratory control runs after peer review (lightweight-negative-analysis)"
type: plan-addendum
created: 2026-11-24
status: pre-specified (frozen before any addendum run)
plan: "[[lightweight-negative-analysis-plan]]"
methodology: quantitative
---

# Addendum 1 — exploratory control runs

**Why.** Two review rounds (output/paper/reviews/2026-11-24-*.md) found that (a) KD, the only lever that
cleared the H2 margin, is unablated and may act as soft-label regularisation; (b) there is no same-pipeline
reference model; (c) SBI, DEG and RES320 have 3 seeds against 4 for E0/KD/BAKD.

**Status of the evidence.** Everything here is **exploratory**. H1–H5 and their verdicts are final and are
not re-tested. Nothing in this addendum can change a pre-registered verdict. The addendum is frozen (and
committed) before any of its runs starts; any later change is logged as a deviation.

## Arms (all on the frozen eval-v1 recipe, data, frames, checkpoint rule and teacher cache)

| Arm | Change from the stated base | Seeds |
|---|---|---|
| KD-logit | KD with β = 0 (logit term only, gate c) | 123, 456, 789, 2026 |
| KD-feat | KD with α = 0 (feature term only, gate c) | 123, 456, 789, 2026 |
| KD-nogate | KD with gate g = 1 for every sample (α = 1, β = 0.5) | 123, 456, 789, 2026 |
| LS | E0 with label smoothing ε = 0.1 (targets 0.05 / 0.95), no teacher | 123, 456, 789, 2026 |
| EffB0 | E0 recipe with EfficientNet-b0 (timm `efficientnet_b0`, ImageNet-1k weights from Hugging Face, pinned revision + SHA-256; exception to the Drive-only rule approved by the user 2026-11-24) | 123, 456, 789, 2026 |
| EffB0-KD | KD (α = 1, β = 0.5, gate c) on the EfficientNet-b0 student | 123, 456, 789, 2026 |
| SBI, DEG, RES320 | unchanged arms, fourth seed | 2026 |

Total 27 runs (~13–14 T4 hours). Training order (so that the most informative runs finish first): LS, EffB0, EffB0-KD, KD-logit, KD-feat, SBI/DEG/RES320 seed 2026, KD-nogate.

**Revision 1 (2026-11-24, before any addendum run, no result seen):** added EffB0-KD and analyses 7–8 below, and fixed the training order, to test whether the KD gain carries over to a second lightweight backbone.

## Evaluation
Same as the paper run: video-level AUROC, 32 frames, best-validation checkpoint; Celeb-DFv2, DFDC, DFDCP
(3-OOD mean) and FF++ test. New columns are appended to copies of the frozen prediction files, so every
comparison uses identical frames. The held-out sets (DFD, WildDeepfake, DF40) are scored for the new
checkpoints with the frozen lock (lock SHA 5809dd74…), read-only; DF40 stays secondary (pipeline-confounded).

## Pre-specified analyses (all descriptive: paired by seed, mean and 90 % t-interval, read against ±1.5)
1. **KD components:** KD-logit − KD, KD-feat − KD, KD-nogate − KD, and each − E0, on 3-OOD.
2. **Soft-label control:** LS − E0 and KD − LS on 3-OOD.
   - Reading rule: if KD − LS has a 90 % interval wholly above 0 **and** LS − E0 lies within ±1.5, we write
     that KD's gain is not explained by generic label smoothing at ε = 0.1. If KD − LS crosses 0, we write
     that label smoothing explains a comparable gain. Otherwise "unresolved".
3. **Same-pipeline reference:** EffB0 − E0 on 3-OOD and on Celeb-DFv2 / DFDC; EffB0 also reported
   against the published EfficientNet-b0 numbers (descriptive only).
4. **Four-seed sensitivity:** SBI, DEG, RES320 − E0 with seeds {123, 456, 789, 2026}, reported next to the
   confirmatory 3-seed results; the confirmatory verdicts stay as they are.
5. **H4-style control:** the student-wrong/teacher-right rate (own-EER thresholds, Celeb-DFv2 + DFDC +
   DFDCP, equal weight) for every arm and seed, and the slope of the rate change against the 3-OOD AUROC
   change across arms. KD is read as teacher-specific only if its rate reduction lies clearly below what the
   non-distilled arms' AUROC gains predict.
6. **Held-out:** paired differences for every new arm on DFD and WildDeepfake (DF40 secondary).

7. **Second backbone:** EffB0-KD − EffB0 on 3-OOD, per set and on DFD/WildDeepfake, read with the same ±1.5 rule; reported next to KD − E0 on MobileNetV4.
8. **Frame-level and cost:** frame-level AUROC (per set and 3-OOD) for every arm, for comparison with DeepfakeBench-style numbers; inference parameters, GMACs and batch-1 latency (GPU fp16, CPU fp32 one thread) for MobileNetV4-Conv-Small and EfficientNet-b0.

## Reporting
All addendum results are labelled "exploratory, added after review" in the paper, with this file cited
as the pre-specification. Failed or crashed runs are reported, not rerun silently; a run is rerun only if
it crashed before completion, and the rerun is logged.
