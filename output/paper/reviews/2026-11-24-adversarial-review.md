---
title: "Adversarial review — Foundation-Model Distillation Improves Cross-Dataset Generalization of a Lightweight Deepfake Detector"
reviewer: "peer-reviewer subagent (Reviewer 2)"
role: adversarial
date: 2026-11-24
manuscript: output/paper/main.qmd (short 4-page version; context main.full-2026-11-24.qmd)
reporting_standard: "Computational reproducibility audit + ML reproducibility checklist (data, splits, hyper-parameters, seeds, statistics, compute) + pre-registration reporting"
---

# Summary

The manuscript compares five training levers (SBI, cached-teacher KD from GenD-CLIP, BAKD, DEG, RES320) for a 2.49 M-parameter MobileNetV4-Conv-Small detector trained on FF++ c23. It tests pre-registered hypotheses H1–H5 on 3–4 confirmatory seeds and claims that KD is the only lever with a confirmed out-of-domain gain (+3.41 AUROC points on the 3-OOD mean). The arithmetic checks out against the code, the log and `heldout_results.json`. The lock and provenance work is unusually careful. The headline claim is weaker than the title suggests, for four reasons. (i) The confirmatory test sets were used during development. (ii) On the only clean held-out sets (DFD, WildDF), KD cannot be told apart from E0, while RES320 and DEG can. (iii) The KD verdict does not survive adding back the exploratory seed, and the seed-42 anomaly is specific to E0. (iv) Key controls are missing: a soft-label/regularisation control for KD, SBI-official or SBI-b1, and a same-pipeline reference. Several disclosures the research log marked as "must be stated in the paper" are missing from the short version.

# Major Issues

## 1. The title and abstract claim more than the pre-registered verdicts and the held-out evidence support

- **Why it matters.** The title asserts a general result: "Foundation-Model Distillation Improves Cross-Dataset Generalization". The only confirmatory evidence comes from CDF/DFDC/DFDCP. The log (2026-11-23, scope entry) records that these sets were explored on seed 42, used to screen DEG/RES, and used to set the ±1.5 margin, and that "Generalisation claims beyond these sets rest on the held-out analysis."
- **What the held-out data show.** On the two clean sets, KD − E0 is +0.68 [−0.28, 1.65] on DFD and +2.85 [−0.60, 6.31] on WildDF. Neither excludes zero. RES320 does exclude zero on both: +2.20 [0.68, 3.72] and +5.03 [0.40, 9.65]. DEG also excludes zero on WildDF (+5.88 [1.06, 10.69]). KD stands out only on DF40, which the paper's own audit flags as pipeline-confounded (bytes AUROC 0.81).
- **The gain is mostly Celeb-DF.** On 3-OOD, KD's gain is mostly CDF (+6.8 vs +2.4 on DFDC and +1.1 on DFDCP). DF40 is also a Celeb-DF-domain set, with CDF reals and CDF-domain fakes. The evidence is therefore largely "better on the Celeb-DF domain", not "cross-dataset generalisation".
- **"Foundation-model distillation" is one teacher.** One teacher (GenD-CLIP L/14), one recipe (fixed cached targets, T = 2, α = 1, β = 0.5, τ = 0.7) and one student were tested.
- **Location.** Title; abstract lines 4 ("Only KD gives a confirmed out-of-domain gain"); contribution bullet 1 (line 19); Conclusion (line 96); Discussion line 90 ("distillation ... is the only lever that pays").
- **Suggested resolution.**
  - Narrow the title. Example: "Distilling a CLIP-based detector into a 2.5 M-parameter deepfake detector: a pre-registered multi-seed study of five generalisation levers." Alternatively, put "on Celeb-DF/DFDC benchmarks" in the claim.
  - State in the abstract and introduction that the confirmatory sets are development sets on which new seeds were drawn.
  - State that on the clean held-out sets KD is not distinguishable from E0, while RES320 is.
  - Delete or qualify "the only lever that pays", given RES320's held-out results and its unadjudicated +1.50 3-OOD gain.

## 2. "The other levers give no confirmed gain" conflates "not above +1.5" with "no gain", against the plan's own rule

- **Why it matters.**
  - SBI's 90 % CI is [0.45, 3.37] and BAKD's is [1.50, 3.50]. Both exclude zero, so the one-sided α = 0.05 evidence says both improve on E0. They are inconclusive only relative to the +1.5 margin.
  - The plan's falsification text forbids writing "không có tác dụng" (no effect) for an inconclusive lever. Phrases such as "no confirmed out-of-domain gain" (abstract, contribution 2, Conclusion) and "Self-blending, its combination with distillation ... give no confirmed gain" will be read as "no effect".
  - BAKD's lower bound is exactly 1.50 at two decimals. Its verdict hinges on rounding, so the unrounded bound must be reported.
  - RES320's +1.50 on 3-OOD was never tested in the beneficial direction. The bootstrap CI exists in `seed_stats.json` but is not reported. The Discussion line "Removing detail (DEG) or enlarging the input (RES320) does not change out-of-domain AUROC" is an absence-of-evidence claim with no equivalence test behind it.
- **Location.** Abstract; line 20; line 64; line 90; line 96.
- **Suggested resolution.**
  - Write "positive (90 % CI excludes 0) but not shown to exceed the 1.5-point margin" for SBI and BAKD.
  - Report BAKD's lower bound to three decimals.
  - Report RES320 − E0 on 3-OOD with its t-CI and bootstrap CI, labelled as not pre-registered.
  - Remove "does not change".

## 3. The seed-42 "reversal" is confounded, and the KD verdict depends on excluding seed 42

- **Why it matters.**
  - The Discussion's first lesson ("One seed was not enough"), contribution 3 and the abstract all attribute the reversal to seed variance. Yet E0 seed 42 sits about 7 sd above the confirmatory 3-OOD mean (78.54 vs 75.37 ± 0.45), and seed 42 was trained with an unverified earlier code version (log 2026-11-23, provenance and `legacy_unverified` entries). The paper admits this at line 86 but still draws the methodological moral.
  - **The anomaly is specific to E0.** In the seed-42 run (eval-v1), KD reached 3-OOD 78.3, essentially the confirmatory KD mean of 78.78. E0 reached 78.5 vs 75.37.
  - **The held-out sets show the same pattern.** They were scored for all checkpoints in one pipeline. E0 seed 42 is above every confirmatory E0 seed on WildDF (73.99 vs 67.25 ± 2.44), DF40 (63.78 vs 58.75 ± 3.11) and DFD (89.10 vs 87.99 ± 0.77). KD seed 42 sits inside the KD confirmatory range (DFD 88.48 vs 88.67; WildDF 70.50 vs 70.11).
  - **Two explanations remain, and neither is addressed.** Either a code change affected E0 differently from KD, or E0@42 is a lucky draw. The paper should say which. The "7 sd" figure rests on an sd from n = 4 (df = 3), which can badly understate the spread. A t prediction interval is the honest summary.
  - **Sensitivity (my calculation from the reported numbers).** Seed 42 gives KD − E0 ≈ −0.2. With it included, KD's paired 3-OOD Δ becomes about +2.7, with a 90 % t-CI of roughly [1.0, 4.4] (df = 4). That CI crosses +1.5, so the headline "H2 refuted for KD (beneficial)" turns inconclusive. Excluding seed 42 is pre-registered and legitimate. But a reader must be told that the headline verdict does not survive the one extra seed that exists, whatever its provenance. The log (2026-11-23, interpretation item 6) promised a 5-seed E0 sensitivity, and it is not in the paper.
  - The H3 "reversal" has the same structure. RES320 at seed 42 was −3.0 against the inflated E0@42.
- **Location.** Abstract last sentence; contribution 3 (line 21); Results line 51; Discussion line 86.
- **Suggested resolution.**
  - Add a sensitivity row: all arms with seed 42 included, flagged exploratory and legacy code.
  - Show per-seed points for seed 42 next to the confirmatory distribution of every arm. One small strip plot would do.
  - Replace "7 sd" with a prediction interval.
  - Reword contribution 3 to: "an exploratory seed trained with an earlier code version gave an unusually high baseline, so single-run comparisons are fragile". Do not present this as evidence about seed variance.

## 4. No control separates "teacher knowledge" from generic soft-label regularisation, and H4 restates the AUROC gain

- **Why it matters.**
  - The KD arm adds three things at once: a KL term on confident teacher logits, a cosine feature term through a learned projector, and a confidence gate that removes the distillation signal on teacher-wrong samples. Any of these can act as label smoothing or a representation regulariser.
  - Controls an IEEE reviewer will ask for:
    - label smoothing or a soft-target control at matched entropy;
    - self-distillation from an E0 checkpoint, or KD from a weak teacher;
    - a logit-only (β = 0) vs feature-only (α = 0) ablation;
    - an ungated (`uniform`) variant.
  - The code already supports gate modes `none`, `uniform`, `c`, `w` and `cw` (`bakd_core.kd_gate`), so these controls are cheap.
- **H4 does not isolate transfer.** H4 is offered as mechanistic evidence ("If KD transfers knowledge..."). Each model is thresholded at its own EER on test labels. A student with higher AUROC has a lower EER, so its count of "student wrong ∧ teacher right" must fall with any improvement, transferred from the teacher or not.
  - `h4h5_stats.py` already computes the right controls as secondary, non-pre-registered outputs: P(student wrong | teacher right) and the excess over independence. They are not reported.
  - H4 was also not computed for SBI or RES320. If a non-KD arm with a similar AUROC gain shows a similar drop, H4 carries no mechanistic information.
  - The paper calls H4 "descriptive by design" (line 66) yet gives it a verdict (Table 1).
- **Location.** Method line 29–33; Results line 66; Table 1 row H4; Discussion line 88.
- **Suggested resolution.**
  - Report the conditional rate and the excess-over-independence for E0, KD and BAKD.
  - Compute the H4 rate for SBI, DEG and RES320 as a negative-control comparison.
  - Add at least one soft-label control and a gate/term ablation, or state explicitly that the KD gain cannot be attributed to teacher knowledge.

## 5. The SBI conclusion rests on a re-implementation that the paper does not benchmark, and the stronger small SBI result is left out

- **Why it matters.**
  - The paper argues that "SBI largely repeats a lesson" (line 90) and limits this only by noting that SBI's released detector uses EfficientNet-B4.
  - The project's own locked targets (`work/BAKD_eval/targets_lightweight.md`, Tier 3) cite Shiohara 2022 Table 7: SBI + EfficientNet-B1 (about 7.8 M parameters) reaches video AUROC 91.16 on CDF and 84.58 on DFDCP. Its own SBI arm reaches 81.62 and 75.77. A gap of about 10 points at about 3× the parameter count is the obvious alternative explanation: the re-implementation (fixed bank of 4 variants used `epoch mod 4`, 15 epochs, 224 px, 8 frames/video, no on-the-fly blending) is weaker than official SBI.
  - The targets file lists "SBI bản chính thức để loại khả năng bản tái hiện của bạn yếu hơn" (run official SBI to rule out a weaker re-implementation) as a pending check.
  - The H5 → "redundancy" argument also leans on seed-42, legacy-code diagnostics (D1). H5 itself shows that E0 can detect SBI images. It does not show that SBI training is redundant; SBI's CDF gain of +4.2 argues against redundancy.
  - The phrase "Under protocol D1" (line 66) is inaccurate. The log (2026-11-23, disclosure entry) records that the H5 protocol deviates from D1: it uses the SBI bank variant 0 with bank_seed 7 rather than D1's separately seeded SBI, validation reals that were also used for checkpoint selection, and a GPU 256→224 resize.
- **Location.** Discussion line 90; Results line 66; Method line 29.
- **Suggested resolution.**
  - Cite the SBI-B1 numbers.
  - Either run official SBI code on the student, even one seed as a fidelity check, or call the SBI arm "our fixed-bank SBI variant" and limit conclusions to it.
  - Describe the H5 probe as a modified D1 protocol and list the differences.
  - Soften "largely repeats a lesson".

## 6. Disclosure of the study's history and of pre-registration deviations is incomplete in the short version

- **Why it matters.** Pre-registration is the paper's main credibility device (contribution 3), so its account must be complete. The following are recorded in the log or plan but absent from `main.qmd`:
  1. **Study history.** The study began as a BAKD method paper (`protocol.md`: BAKD as the proposed method, with a floor of 3-OOD ≥ 82, which was not met). It pivoted to a pre-registered negative analysis (planned title: "Vì sao SBI, chưng cất VFM và các thủ thuật huấn luyện không giúp…") and was re-framed as positive after the results came in. The re-framing is sanctioned by the plan's own rule, but it is a title and framing deviation (log 2026-11-24) and must be stated.
  2. **DEG and RES320 selection.** Both arms were screened on seed 42 by a pre-defined go/no-go rule (`protocol.md`). Both failed. H3 was then written from those seed-42 results, and both arms were carried into the confirmatory runs. The log (2026-11-23, limitation entry) says this selection "must be stated in the paper".
  3. **Margin choice.** The ±1.5 margin was fixed after seeing the seed-42 deltas (log, scope entry).
  4. **Conditional CIs.** Backbone init, zero head, SBI bank and teacher cache are fixed, so the CIs are conditional on them. The log says this must be stated. The paper mentions only that the SBI bank is fixed.
  5. **Omitted arms.** The SBI+KD and RES256 arms exist at seed 42. The plan says to report them descriptively. SBI+KD is the direct control for BAKD's gate, yet both are absent.
  6. **Recorded interpretations.** Six readings of ambiguous plan text were recorded before data (log, interpretation item 6). One of them is the H3 "inconclusive" case.
  7. **DF40 summary.** The held-out addendum pre-specifies the DF40 summary as the unweighted mean over methods. Table 3 reports the pooled AUROC (E0 58.75, KD +9.43). The method mean is 59.12 and +9.31. This is small but is a deviation from the addendum.
  8. **Local-only timestamp.** The "time-stamped plan" is a local git commit and tag (`3d53a08`, not pushed to a remote). A third party cannot verify the timestamp.
- **Location.** Method line 35; Results line 39; Limitations line 92; Table 3.
- **Suggested resolution.**
  - Add a short "Pre-registration and deviations" paragraph, or a supplement link, listing items 1–8.
  - Report the pre-specified DF40 method mean.
  - Deposit the plan, the lock receipt and the log on OSF or Zenodo, or push to a public repository with a signed tag, before submission.

## 7. The baseline is weaker than the published reference, and no same-pipeline reference exists

- **Why it matters.**
  - H1 is refuted: E0 is below EfficientNet-b0 on both sets. KD's gain lifts the student only to roughly the published EfficientNet-b0 level (84.16/74.61 vs 82.77/73.57), and that comparison is across pipelines. A reviewer will ask whether KD is compensating for an under-tuned recipe. The recipe (15 epochs, lr 2e-4, 8 frames per video) was fixed on seed 42 using the same test sets.
  - Without EfficientNet-b0 trained in this pipeline, the paper cannot separate "KD helps small detectors" from "KD helps this recipe".
  - The locked Tier-2 reference, SFMFNet (6.64 M; frame-level CDF 81.1, DFDCP 86.03), is cited in the introduction but never compared. The plan (Tasks 6 and 10) promised a frame-level table against SFMFNet and DeepfakeBench and a separate frame/video split. Neither appears. KD's DFDCP of 77.56 (video) is far below SFMFNet's 86.03 (frame).
- **Location.** Results line 51, 64; Table 2; plan Tasks 6 and 10.
- **Suggested resolution.**
  - Train EfficientNet-b0 (and ideally KD into EfficientNet-b0) under the same recipe for at least 3 seeds.
  - Add the promised frame-level table.
  - State explicitly that the student with KD still trails the published sub-10 M models on DFDCP.

## 8. Teacher numbers come from a different run, though the paper run scored the teacher

- **Why it matters.** The "gap closed" figures (39 %, 16 %, 7 %; line 88) use teacher AUROCs of 94.9/87.5/90.9 "from a diagnostic run". That run had D4 on 8-frame subsets and seed-42 legacy code. The confirmatory paper run did score `GenD_teacher` on all four test sets (log 2026-11-23, final pre-run check: "the paper run scores the teacher on the 4 test sets"), and H4 uses that column. Mixing protocols is avoidable and makes the gap fractions non-reproducible from the frozen bundle.
- **Teacher training data are not stated.** If GenD's training data overlap any test or held-out set (DFDC, DFD or Celeb-DF identities), the KD gain and the H4 "teacher right" labels are contaminated.
- **Teacher preprocessing is not stated.** The teacher was cached with a GPU bicubic resize instead of `CLIPImageProcessor` (`notebook_cells.py`, teacher cell). This is not disclosed.
- **Location.** Discussion line 88; Method line 29.
- **Suggested resolution.**
  - Recompute the gap fractions from the paper-run `GenD_teacher` column (32 frames).
  - State GenD's training data and checkpoint revision (`yermandy/GenD_CLIP_L_14@891ce01…`).
  - Disclose the preprocessing substitution and the measured agreement.

## 9. Factual error in the held-out text: the "within the margin" claim on DFD

- **Why it matters.** Line 70 says that on DFD "KD, BAKD and SBI stay within the margin". The pre-specified held-out rule reads the 90 % CI against ±1.5. The upper bounds are 1.65 (KD), 1.75 (BAKD) and 2.44 (SBI), all above +1.5. `heldout_results.json` marks `within_1p5: false` for KD. Only the point estimates lie within the margin.
- **Location.** Results line 70.
- **Suggested resolution.** Write "point estimates within ±1.5, intervals include 0 and cross +1.5 (inconclusive)".

# Minor Issues

1. **TOST p reported in a misleading way (line 64).** "TOST p = 0.991" is max(p_lower, p_upper), the p-value of the failed equivalence test. The evidence for the "beneficial" verdict is the one-sided test of H0: μ ≤ +1.5, p ≈ 0.009. Report that p, or report the CI alone. The current text invites the reading that p = 0.991 supports the claim.
2. **No multiplicity control across the three H2 levers or across H1–H5.** KD's superiority-to-margin survives Bonferroni ×3 (p ≈ 0.027), so say so explicitly.
3. **H3's FF++ component (p = 0.018) is one-sided and unadjusted.** State this in the text, not only in the code.
4. **Table 2 is hard to read against the paired deltas.** Table 2 mixes 4-seed E0 means with 3-seed arm means. SBI − E0 read from the table is 1.74, while the paired Δ is +1.91 because E0 is restricted to seeds 123/456/789. Add a footnote or a paired-Δ column.
5. **"costs 0.7 points in-domain" (line 64).** Table 2 gives 97.84 − 97.05 = 0.79. Check whether this is a paired figure and say so.
6. **The hierarchical bootstrap is not independent confirmation.** With 3–4 seeds resampled with replacement, the bootstrap understates between-seed variance (factor (n−1)/n, discrete support). Say so, or use a parametric/t-based seed level.
7. **"Paired by seed" is weaker than implied.** For SBI and BAKD the epoch index set includes SBI frames, so the shuffled data order differs from E0's even with the same seed (`notebook_cells.py`, `epoch_indices` plus `rng.shuffle`). DEG consumes the augmentation RNG differently. Pairing shares the seed integer and the projector init, not the stream. State what is actually shared.
8. **DFDC and DFDCP are not independent domains.** They come from the same producer and pipeline. 3-OOD therefore weights the DFDC family 2/3. Report a CDF-vs-DFDC-family breakdown, or justify the equal weighting.
9. **Cohort sizes need explaining.** DFDC is 4,704 videos (the public test set has 5,000) and DFDCP 654. Explain the filtering (face-detection failures?) and give the source of the face crops and landmarks (detector, margin, alignment). These are needed for comparability with DeepfakeBench numbers.
10. **H5 has no seed-level CI or margin.** It is a mean-threshold rule. Report the per-seed values (min 0.891 is given) and note that validation reals also served for checkpoint selection.
11. **"We recommend distilling at 224 px" (Conclusion) is not supported.** No KD × resolution arm was run, and RES320 is the arm with held-out gains.
12. **Latency is under-specified.** Give the CPU model, threads, batch size, framework and whether channels_last/fp32 was used (line 68). The full plan promised a performance table with parameters, GMACs and latency; restore it, even compressed.
13. **DF40 below-chance E0 (44.60 on unflagged methods).** This means E0 ranks DF40 fakes as more real than the CDF reals, a systematic inversion and not "failure". Discuss it, since the unflagged subset is the less confounded one and there KD's Δ is larger (+15.31 [6.89, 23.74]).
14. **WildDF faces are native 224×224 crops from a different pipeline (`pipeline_audit` sizes).** E0 is evaluated at native size while RES320 upsamples them to 320. The preprocessing mismatch could account for part of RES320's WildDF gain.
15. **Weight-decay exclusion is undocumented.** Bias and norm parameters are excluded from weight decay. Add this to the recipe.
16. **Compute is not reported.** The plan budgets about 12–14 T4 hours plus the teacher-cache cost. ML checklists require total compute.
17. **No code or data availability statement.** Given the paper's emphasis on reproducibility, add a release plan for the code, the locked frame lists and the per-video predictions.

# Editorial

- **Line 4 / line 19.** The abstract says "reduces the videos that the student gets wrong and the teacher gets right". Write "reduces the share of out-of-domain videos..." with units (percentage points of videos).
- **Line 35.** "H4 ... with a −2-point margin": clarify the direction (H4 predicts a reduction *no larger than* 2 pp).
- **Table 1, H2 row.** "Refuted for KD (beneficial)". State in the caption that the plan pre-specified "beneficial" as the reading of this refutation.
- **Line 51.** "so this is a comparison with a published number" reads as an afterthought. Move it into the H1 description in Method.
- **Line 86.** "pre-registration kept the reversal visible". The reversal was visible because new seeds were run, not because of pre-registration as such. Rephrase.
- **Terminology.** "Holm p = 1.0" for both arms: say "adjusted one-sided p".
- **Bibliography.**
  - `yermakov-2026b` lacks a venue and has an abbreviated author list.
  - `chen-2022-dfhpp`: the 238 K figure and the DOI are marked unverified in the log.
  - `almuhaideb-2025` has a placeholder title ("LightFakeDetect").
  - Fix all three before submission.
- **Missing citations an IEEE reviewer will expect.**
  - Hinton et al. 2015 (KD), plus FitNets (Romero et al. 2015) for the feature term.
  - Prior KD work in deepfake detection: ADD (Le & Woo, AAAI 2022); FReTAL (Kim et al., CVPRW 2021). `zhou-2023` alone is thin.
  - CLIP/foundation-model detectors beyond GenD: UnivFD (Ojha et al., CVPR 2023); Effort (Yan et al., ICML 2025).
  - DeepfakeBench-style lightweight backbones (MobileNet/EfficientNet rows) for context.

# Methodological Assessment

| Checklist item | Status | Notes |
|---|---|---|
| Data sources and splits | Partial | FF++ official split stated. Face-crop pipeline, DFDC/DFDCP filtering and cohort definitions missing (Minor 9). |
| Leakage / test-set reuse | **Not adequately disclosed** | CDF/DFDC/DFDCP were used for development, screening and margin choice (Major 1, 6). Held-out sets locked properly (LOCK_SHA 5809dd74…, before training). DF40 reals are CDF test reals seen in development (disclosed). |
| Hyper-parameters | Good | Recipe matches `notebook_cells.py` / `bakd_core.py` (T = 2, α = 1, β = 0.5, τ = 0.7, λ_SBI = 0.25, P 1280→1024, DEG parameters, pos_weight). Omissions: no weight decay on bias/norm, SBI variant schedule `epoch mod 4`, teacher preprocessing. |
| Selection of hyper-parameters | Not reported | How T, α, β, τ, λ, the epoch count and the lr were chosen is not stated. The likely answer (pilot on the same test sets) should be said. |
| Seeds | Partial | Confirmatory seeds stated. What a seed controls is mostly stated. The conditional nature of the CIs and the imperfect pairing are not (Minor 7, Major 6.4). |
| Statistics | Mostly correct, partly mis-reported | Paired t with n = 3–4: valid but low power, and the paper says so. TOST implemented correctly (`seed_stats.h2`), but the reported p is the wrong one to cite for "beneficial" (Minor 1). Holm with m = 2 on one-sided p correct. H4 one-sided bounds correctly computed; the label "one-sided 95 % bounds [a, b]" is a two-sided 90 % interval. No multiplicity across levers. The bootstrap is not independent at the seed level. |
| Pre-registration reporting | **Incomplete** | Verdicts match the plan's falsification rules (checked: H1 mean ≤ threshold → refuted; H2 CI lower > 1.5 → beneficial; H3 Holm rule; H4 "KD or BAKD"; H5 mean ≥ 0.85). Deviations and the pivot history are not in the paper (Major 6). The timestamp is not publicly verifiable. |
| Method–code consistency | Good | Loss, gate, BAKD scaling, DEG and RES320 match the code. "Under protocol D1" is inaccurate (Major 5). |
| Compute and environment | Partial | T4 and fp16 given. Total GPU hours, teacher-cache cost, torch/timm versions and CPU latency setup missing. |
| Baselines | **Insufficient** | No same-pipeline published architecture, no SBI-official, no SFMFNet/frame-level comparison, no KD control (Major 4, 5, 7). |
| Reproducibility artefacts | Strong internally, invisible externally | MANIFEST, lock receipt, provenance sidecars and write-once results exist but are not offered to readers. |

# Falsification Test

I engaged the pre-registered H1–H5 and their falsification criteria directly.

- **H1 (E0 above EfficientNet-b0; refuted if mean ≤ 82.77 CDF or ≤ 73.57 DFDC).** Means are 77.40 and 72.19, both below. **Correctly refuted.** The 8-frame check (76.61/71.80) agrees. Honest.
- **H2 (each of SBI/KD/BAKD within ±1.5 by TOST; refuted per lever if the 90 % CI lies outside; lower bound > +1.5 = beneficial; CI containing ±1.5 = inconclusive and "must not be written as no effect").** KD [2.46, 4.37]: **correctly "beneficial"** under the pre-registered seeds. SBI [0.45, 3.37] and BAKD [1.50, 3.50]: **correctly inconclusive**. However:
  - The manuscript's wording "no confirmed gain" breaches the spirit of the plan's "do not write no-effect" clause (Major 2).
  - BAKD sits on the boundary at two-decimal rounding.
  - The KD verdict is fragile to the one exploratory seed (Major 3). This does not break the pre-registered verdict, but it must be shown.
- **H3 (DEG and RES320 below E0 on 3-OOD after Holm, and RES320 above E0 on FF++; refuted if either OOD Δ is not significantly negative).** DEG +0.04 and RES320 +1.50, Holm p = 1.0. **Correctly refuted.** The paper over-reads the refutation as "does not change OOD AUROC", which is an equivalence claim never tested. The positive RES320 direction is left unexamined, although the held-out sets favour RES320.
- **H4 (KD/BAKD do not reduce the student-wrong/teacher-right rate by more than 2 pp; refuted if KD or BAKD's one-sided upper bound is below −2).** KD upper bound −2.08 < −2. **Correctly refuted per the rule**, and the overall H4 is refuted because KD alone suffices. The refutation does not license the mechanistic reading ("transfers knowledge") without the conditional or independence-adjusted rate and a non-KD comparison (Major 4). Because thresholds are set on test labels, the paper itself calls H4 descriptive; it should then not lean on it as mechanism.
- **H5 (E0 real-vs-SBI AUROC ≥ 0.85; refuted if mean < 0.85).** 0.914. **Correctly confirmed.** It was measured under a protocol that deviates from D1 (Major 5). Confirmation shows detectability, not redundancy of SBI training.

**Overall verdict on falsification honesty.** The verdict labels are applied exactly as pre-registered, and the code implements the rules faithfully. The weaknesses lie in what surrounds the verdicts:
- the narrative upgrades KD's confirmatory-set result into a general generalisation claim;
- it downgrades SBI's and BAKD's positive-but-inconclusive results into "no gain";
- it attributes the seed-42 reversal to seed variance despite an E0-specific anomaly under an unverified code version;
- it omits several deviations the log required to be stated.

**Recommendation (adversarial): Major revision.** Do not submit until Major Issues 1, 2, 3, 6 and 9 are fixed in the text, which needs no new runs. At least one of Major 4 (KD soft-label or ablation control) or Major 7 (same-pipeline EfficientNet-b0) should be run, or the claims scoped down to match.
