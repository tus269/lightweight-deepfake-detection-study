---
title: "Adversarial review: Does Foundation-Model Distillation Make Lightweight Deepfake Detectors Generalize? A Matched, Prespecified Study"
reviewer: peer-reviewer subagent
role: adversarial
date: 2026-12-02
manuscript: output/paper/journal/main.qmd (rendered main.pdf; tables/*.tex; figures/ and ../figures/)
reporting_standard: ML reproducibility checklist + pre-registration fidelity (plan input/ideas/lightweight-negative-analysis-plan.md, Addenda 1-3, knowledge/_meta/log.md)
---

# Adversarial review (IEEE TIFS-style "Reviewer 2")

## Summary

The manuscript reports a matched study of training levers for a 2.49M-parameter MobileNetV4-Conv-Small deepfake detector trained on FF++ c23. The study was pre-registered after a one-seed pilot. The headline result is that logit distillation from a frozen GenD CLIP ViT-L/14 teacher raises mean video AUROC on Celeb-DF v2/DFDC/DFDCP by +3.41 points (90% CI 2.46 to 4.37), the only gain that clears the ±1.5-point margin. A large post-hoc section then takes much of that result apart. The gain is mostly from Celeb-DF, does not replicate on EfficientNet-B0, is measured against a baseline that the final code trains 3.7 points worse on the pilot seed, and does not show on DFD, WildDeepfake or UADFV.

The registered numbers recompute exactly from the frozen files. I found no fabrication. The pre-registration is reported unusually candidly, and the registered verdicts mostly follow the plan's rules. Six things keep me from recommending acceptance:

- a factual error in the robustness analysis (the frame-level reading)
- a power argument built on an unrepresentative variance estimate
- several post-hoc analyses that are read with confirmatory force in the abstract, contributions and conclusion: the rank correlations over 11 dependent variants, the "every lever raises CDF" claim, and the DF40 mechanism
- an unexplained code-version effect that leaves the reference baseline undefined
- teacher-selection leakage that also reaches DF40 through the shared CDF real videos
- a cross-protocol comparison with DeepfakeBench that is still worded as parity

**Recommendation: major revision.**

## Major Issues

### M1. The frame-level robustness reading is wrong, and "no other lever clears the margin under any analysis" is false
- **Location:** Sec. 5.2 "Aggregation and resampling" (main.qmd l. 346); Table `tab:robust`, row "Frame level, t" (l. 337) and its bolding rule.
- **What is wrong:** The text says that at frame level the KD lower bound "(1.71) no longer clears the margin". But 1.71 > 1.5, so it does clear. I recomputed this from `frame_auroc_per_checkpoint.csv`: KD +2.855 [1.712, 3.997]. BAKD at frame level is +2.370 [1.504, 3.236], so BAKD also clears the margin, narrowly. Its registered video-level bound was 1.4999. The sentence "No other lever clears the margin under any analysis" is therefore false. The table caption says "Bold: lower bound above +1.5", but neither frame-level cell is bold.
- **Why it matters:** This is the paragraph that tells the reader how far the KD verdict can be trusted ("specific to the registered video-level 3-OOD outcome"). That conclusion rests on a misreading. The correct reading also shows a real weakness of the paper's approach. BAKD flips between "inconclusive" and "beneficial" on a 4th-decimal difference from the aggregation level. That fragility should be shown openly, not hidden by a misreading.
- **Suggested resolution:**
  - Correct the text and the bolding.
  - State that at frame level both KD and BAKD lower bounds exceed +1.5.
  - Drop "specific to the registered video-level outcome". The specificity claim still holds for "DFDC+DFDCP only", and that row can carry it.

### M2. The power and "nearly impossible to confirm" argument uses an unrepresentative SD and overstates its conclusion
- **Location:** Sec. 5.2 "Seed variability limits what the design could decide" (l. 350); Discussion "What the registration showed" (l. 544).
- **What is wrong:** The median paired SD of 1.09 (range 0.75 to 1.37) comes from the nine `kd_components` contrasts in `addendum_results.json` (see `posthoc.py` l. 97). Several of these are differences between two KD variants (KD-logit−KD, KD-feat−KD, KD-nogate−KD, KD−LS). They are not lever−E0 contrasts.
  - The registered lever−E0 paired SDs are lower: KD 0.81, BAKD 0.85, SBI 0.87, DEG 0.87, RES320 0.46.
  - Across all eleven lever−E0 contrasts the median is 0.82 (range 0.24 to 1.28).
  - At SD 0.85, a 3-seed 90% half-width is 1.43, below the margin. At RES320's SD, the half-width is 0.78.
  - So "with three seeds the half-width exceeds the margin, so equivalence could not be shown for SBI, DEG, or RES320 at all" is not true for the arms concerned. DEG's 3-seed interval was [−1.44, 1.51], and it missed equivalence by 0.008, not by design impossibility.
  - The log also shows (log l. 72, 2026-11-23) that an "inconclusive" TOST for SBI was anticipated before registration. "We should have run this calculation before registering" is therefore not an accurate account either.
- **Why it matters:** The Discussion turns this into a methodological recommendation ("eight seeds…"), and that recommendation rests on a variance estimate taken from the wrong contrasts.
- **Suggested resolution:**
  - Recompute using the registered lever−E0 SDs, or report per-arm half-widths.
  - Soften "nearly impossible" to "unlikely for effects larger than about 0.5 points".
  - Acknowledge the pre-registration log note.

### M3. "Every lever we tried improves Celeb-DF" is contradicted by the paper's own data
- **Location:** Abstract ("Celeb-DF, the benchmark on which every lever we tried improves"); Contribution 3 (l. 66); Discussion l. 538 ("CDF responds to every training change we made by 3.7 to 6.8 points"); Conclusion ("rewarded every lever on Celeb-DF").
- **What is wrong:** The 3.7 to 6.8 range covers only the five registered levers. Other changes the paper made do not show it:
  - EfficientNet-B0 + KD vs EfficientNet-B0 *lowers* CDF by 1.77 [−2.70, −0.84]. The paper reports this itself in Sec. 5.4.
  - Label smoothing barely moves CDF at frame level (+0.35: 71.58 vs 71.22, `addendum_results.json` frame_level). No per-dataset video-level CDF numbers for LS, KD-feat, KD-logit or KD-nogate exist in the local result files, so the claim cannot be checked for those arms at all.
- **Why it matters:** "CDF rewards everything" is the main argument for calling the development benchmark uninformative (Contribution 3, Discussion 6.2). As stated, the generalization is false.
- **Suggested resolution:**
  - Restrict the claim to "every registered lever".
  - Report video-level per-benchmark deltas for all Addendum-1 arms.
  - Discuss the EffB0-KD CDF decrease as a counterexample.

### M4. The rank-correlation transfer analysis is read with confirmatory force that 11 dependent variants cannot support
- **Location:** Abstract ("predicts … only moderately and … hardly at all"); Contribution 3 (ρ = 0.60/0.30/0.10); Sec. 5.5 (l. 434, with p-values); Fig. `fig:cohorts` caption; Discussion 6.2 ("a rank correlation … is a cheap summary").
- **What is wrong:**
  - **Uncertainty.** With n = 11, the uncertainty is huge. A Fisher-z 90% interval is [0.09, 0.86] for ρ = 0.60, [−0.28, 0.72] for 0.30 and [−0.46, 0.60] for 0.10. A nonparametric bootstrap over variants gives [0.01, 0.97], [−0.39, 0.74] and [−0.52, 0.78]. "Hardly at all" is a claim of absence from data that cannot distinguish ρ = 0 from ρ = 0.6.
  - **Dependence.** The variants are not exchangeable. Four are near-duplicate KD variants with almost identical dev gains (3.07 to 3.90). Two are a different backbone measured against the MNV4 baseline. All eleven share the same E0 per-seed values, so their noise is correlated.
  - **Sensitivity to one point.** The DFD "moderate" correlation rests on one point. Dropping DEG (DFD −3.79) reduces ρ to 0.47 (p = 0.17).
  - **p-values.** Reporting p = 0.05 assumes independence that the paper itself denies.
- **Suggested resolution:**
  - Remove the p-values, or replace them with a permutation or bootstrap interval that respects the dependence.
  - Report intervals for ρ.
  - Show leave-one-out sensitivity.
  - Rephrase the abstract and conclusion as "we could not detect consistent rank transfer; the analysis is underpowered".

### M5. The DF40 mechanism is under-identified, and the most obvious alternative is not discussed: shared real videos
- **Location:** Sec. 5.6 (l. 442 to 453); Contribution 3; Discussion l. 540.
- **What is wrong:**
  - **Shared reals.** Every DF40 method is scored against the same 178 CDF real videos. Any change in how a model scores CDF reals therefore shifts all 20 per-method AUROCs together. The KD CDF gain (+6.77) may come largely from scoring CDF reals lower. If so, it alone would produce "distillation raises every one of the 20 methods", and the gain would be largest where fakes overlap the reals most, i.e. where E0 is at or below chance. That is the observed ρ = −0.62 with E0 AUROC. Regression to the mean and ceiling effects predict the same sign.
  - **Too strong a reading.** The paper's reading, "recovery from a baseline that inverts its decision … mixed with the file-size confound", is one of several explanations. The phrase "generators whose real videos it saw during development" is also misleading: the baseline never trained on CDF reals.
  - **Teacher selection.** The teacher-selection leakage (M7) applies to DF40 too, because its reals are CDF reals. "Partly independent" overstates DF40's independence.
- **Suggested resolution:**
  - Decompose the DF40 gain into a real-score shift and fake-score shifts, for example by comparing mean/median student scores on the 178 reals across arms. This is computable from the frozen per-frame predictions.
  - Label DF40 "not independent (real class shared with a development benchmark)".
  - Present the mechanism as conjecture.

### M6. The code-version effect leaves the reference baseline undefined, and the paper's resolution of it is unbalanced
- **Location:** Abstract; Sec. 5.2 "The pilot seed and the code version" (l. 348); Limitations "Internal validity".
- **What is wrong:**
  - **Evidence.** The only paired evidence under the earlier code (seed 42) shows KD − E0 = 78.33 − 78.54 = −0.21. Under the final code, E0 at seed 42 drops by 3.70 points (DFDCP alone to 71.64, `rerun42_results.json`) while KD moves only +0.13. So the earlier code produced no KD gain on its one seed, and the final code produced the gain mostly by producing a weaker E0.
  - **Alternative explanation.** A change that degrades plain-BCE training, and that a soft-target term compensates for, would explain all of the following: KD's gain, the logit term "carrying" it, label smoothing recovering about a third of it, and the MNV4-specific gain (EffB0 may be robust to the change).
  - **Missing diagnosis.** The authors hold both code versions (TRAIN_CODE_SHA values are logged) but did not diff or bisect them. The sentence "the pilot's null result for distillation is therefore explained by an unusually strong pilot baseline rather than by a weak distillation effect" chooses one side of a question the paper elsewhere calls undecidable.
  - **H1.** The same issue affects H1. The baseline "fails" the EfficientNet-B0 reference only under the final code; the pilot baseline exceeded it.
- **Why it matters:** The headline effect is a difference against a baseline whose training code has an unexplained 3.7-point defect relative to an earlier version. The result is conditional on that code. Reviewers in this area will ask whether KD fixes a bug.
- **Suggested resolution:**
  - Diff the two training-code versions and list every change. At minimum report which hashed cells differ; ideally run one bisection.
  - Delete the "therefore explained by" sentence, or balance it.
  - State in the abstract that the gain is conditional on the final code.

### M7. Teacher-selection leakage via Celeb-DF++ is acknowledged but its scope is understated
- **Location:** Sec. 5.1 "The CDF gain of distillation has a second possible source" (l. 313); Limitations "Scope".
- **What is wrong:**
  - Addendum 3 records that GenD's validation used Celeb-DF++, DeepSpeak and FFIW splits. The paper names only Celeb-DF++.
  - Celeb-DF++ is built on the Celeb-DF real videos and identities. The teacher's checkpoint selection may therefore have touched the *same real videos* used in the CDF test set and as DF40's real class.
  - The paper's mitigation ("the EfficientNet-B0 result shows the CDF gain does not appear for every student") does not address leakage. A leaked signal need not transfer to every student.
  - The paper also notes that the student closes 38% of the teacher gap on CDF and only 7% on DFDCP. That pattern is exactly what leakage predicts.
- **Suggested resolution:**
  - Check, and state, whether Celeb-DF++ validation includes CDF v2 test reals or identities.
  - List all three GenD selection sets.
  - Treat the CDF and DF40 components as potentially contaminated in the abstract, not only in Sec. 5.1.
  - The "DFDC and DFDCP only" KD gain (+1.73 [0.53, 2.94], not clearing the margin) is the contamination-free development estimate. Give it equal prominence in the abstract.

### M8. The "level with the best Xception detectors" claim is overclaimed in the contributions and conclusion
- **Location:** Contribution 4 (l. 67); Sec. 5.7 (l. 457); Conclusion (l. 562).
- **What is wrong:**
  - **Margin.** The claim rests on a 0.17-point difference (74.54 vs UCF 74.37). That is a four-seed mean against a single run with a different checkpoint rule, face pipeline, frame selection, input resolution and test-set version.
  - **Baseline gap.** The MNV4 *baseline* is only 1.0 point below plain Xception (71.69 vs 72.72), and the paper calls that "below all but FWA". The same cross-protocol uncertainty that makes 1.0 meaningful makes 0.17 "level".
  - **Hidden capacity.** The student was trained with a 303M-parameter teacher that saw data beyond FF++. "Seven to eight times fewer parameters" hides this training-time capacity.
  - **Attribution.** FWA is cited to DeepfakeBench rather than to its original paper.
- **Suggested resolution:**
  - Remove the parity claim from the Contributions and Conclusion, or qualify it there exactly as in Sec. 5.7 ("indicative, cross-protocol; the distilled student used a 303M teacher trained beyond FF++").
  - Report the comparison as a range, not a ranking.

### M9. Post-hoc analyses carry confirmatory language in the abstract and conclusion
- **Location:** Abstract, Contributions 2 to 4, Conclusion; Sec. 5.3 ("plain logit distillation is the configuration we would recommend"; "The gate … is therefore unnecessary").
- **What is wrong:**
  - Sec. 3.5 correctly states that post-hoc analyses are descriptive and uncorrected. Yet the abstract states "the logit term alone carries it" and "distillation does not help a same-pipeline EfficientNet-B0" as findings.
  - Addendum 1 contains at least 9 contrasts on 3-OOD alone, Addendum 3 lists 16 UADFV contrasts, and Sec. 5 adds per-benchmark contrasts for 5 levers × 5 sets.
  - "Gate unnecessary" rests on KD-nogate − KD = +0.49 [−1.05, 2.04]. That interval is not within ±1.5, so by the paper's own descriptive rule it is not even equivalence.
  - EffB0-KD − EffB0 on UADFV is +4.46 [1.25, 7.67] (log, 2026-11-30). That contradicts "distillation does not help EfficientNet-B0" on an independent cohort, and it is not mentioned.
- **Suggested resolution:**
  - Prefix the post-hoc claims in the abstract with "post-hoc".
  - Replace "unnecessary" with "no evidence that the gate helps".
  - Report the EffB0-KD UADFV contrast.
  - Count the post-hoc contrasts and state the count.

## Minor Issues

1. **H3 verdict format (Table `tab:prereg`).** The plan defines H3 as a conjunction refuted "if one of the two Δ is not significantly negative after Holm". The registered verdict is "H3 refuted" (log 2026-11-24). Splitting it into "3-OOD part refuted; FF++ part confirmed" reads like a partial confirmation. State "H3 refuted" first, and mention the FF++ component as descriptive.
2. **H4 interval wording (l. 288).** "One-sided 95% CI −3.51 to −2.08" is a two-sided 90% interval. A one-sided 95% bound is (−∞, −2.08]. The same applies to BAKD.
3. **H4 metric (Fig. `fig:h4`).** The student-wrong/teacher-right rate at each model's own EER threshold is close to a monotone function of AUROC on the same sets. The r = −0.91 relation is therefore largely mechanical. Say that the registered H4 could not separate teacher-specific from generic improvement by construction.
4. **Hierarchical bootstrap (Sec. 3.5, Table `tab:robust`, Limitations "Design").** It resamples 3 to 4 seeds with replacement. With n = 4 there are only 35 distinct multisets, and percentile intervals are known to be anticonservative at this n. The bootstrap intervals are *narrower* than the t-intervals for SBI and DEG. "Accounts for the finite test sets" and "gives similar intervals" should not be offered as reassurance about the df = 2 to 3 t-intervals.
5. **Latency session discrepancy (Sec. 5.8, l. 503).** The text names only the MNV4-S 224 px ONNX pair (5.3 vs 4.1 ms; −22% relative to session 1). The 320 px ONNX pair differs more (10.65 vs 7.64 ms, −28%), and the log identifies that pair as the one exceeding 25%. Name both pairs and the denominator used.
6. **Latency ratio range vs Addendum 3 rule 2.** The rule asks for the range of median ratios "over runtimes and sessions", and the runtimes include T4 fp16 (1.52 to 1.53). The abstract's "2.5 to 4 times" restricts to CPU. That is defensible, but it is a reading of the rule and should be stated as such.
7. **Teacher cost (Sec. 5.8).** "Distillation adds almost nothing to training" omits the one-time ViT-L/14 forward pass over the training frames. `report.json` records teacher_cache_min = 0.0125, which is evidently a cache load. Report the actual teacher inference cost.
8. **D1 arithmetic (Sec. 4.2).** 0.897 − 0.71 = 0.19, not "roughly 0.17". The diagnostic notes give 0.741 for the no-boundary global transform, which yields 0.16. D1's pre-set rule outcome was "inconclusive" (project notes), and this is not reported.
9. **"Separate screen" of DEG (l. 249).** The −2.45 is the same number as the DEG row of Table `tab:pilot` (76.09 − 78.54). Say so. The interval "−3.9 to −1.0" on one seed needs its method stated (presumably a video bootstrap).
10. **Pilot "exceeded … on DFDC (73.59 vs 73.57)".** A 0.02-point difference on one seed is not "exceeding" in any meaningful sense.
11. **Seed scope (Sec. 3.5).** "Arms with the same seed share initialization of the head" is vacuous, because the head is zero-initialized for every seed. The log (l. 72) states that seeds vary only the training trajectory and that the ImageNet init, SBI bank and teacher cache are fixed. Say this in Sec. 3.5, not only in Limitations.
12. **Checkpoint selection on FF++ validation (Limitations).** In-domain validation AUROC is near ceiling (FF++ test 96.8 to 98.8). Best-val selection is therefore close to arbitrary among late epochs, and it interacts with arms differently. Final-epoch checkpoints were deleted (log l. 89: completed.json "written before last.pt is deleted"), so this cannot be tested. State that it cannot be tested, not only that it was not tested.
13. **UADFV reading rule.** Addendum 3 says that if either interval includes 0, the authors "draw no conclusion about KD from it". UADFV KD contrasts are nevertheless included in the rank-correlation claim in the abstract. That is consistent with the letter of the rule but not its spirit.
14. **Table `tab:controls` mixes seed sets.** SBI/DEG/RES320 use the post-hoc fourth seed, while BAKD and KD use registered seeds. Mark the post-hoc-seed rows in the body, not only in the caption.
15. **Selection of DEG/RES320 from pilot OOD results.** This is disclosed (Sec. 4.3). Mention also that the ±1.5 margin was fixed after seeing seed-42 deltas (log l. 92). Sec. 4.3 implies this but does not state it.

## Editorial

- `references.bib`, `beyer-2022`: the author name is mis-encoded ("Am�lie Royer") and will print as garbage.
- `teney-2023`: the key says 2023 but year = 2022 and the entry is an arXiv preprint. arXiv lists no venue. If a NeurIPS 2023 version exists, cite it; otherwise make the key and year consistent.
- `miller-2021`: cited as arXiv only; it appeared at ICML 2021.
- `guo-2024`: the key year (2024) differs from the entry year (2026). The metadata is otherwise correct per Crossref.
- Table `tab:robust` prints BAKD's registered lower bound as "1.50" without the asterisk used in Table `tab:primary`.
- "seven to eight times fewer backbone parameters": 20.8/2.49 = 8.4 and 17.6/2.49 = 7.1. Fine, but state which backbones.
- The appendix "Deviations and reproducibility" should give the commit hash or tag of the registration (prereg-paper-run-2026-11-23) and the addenda commits, anonymized if needed.

## Methodological Assessment

**Pre-registration fidelity.** This is strong overall. The hypotheses, seeds, margin and decision rules match the plan. Interpretations (log l. 77) and deviations (H4 protocol, H5 bank, 8-frame derivation, DF40 source, audit rule) were all logged before any confirmatory result. I recomputed the H1 to H5 verdicts from the frozen files and they reproduce. There are three fidelity issues: the H3 verdict format (Minor 1), the "one-sided CI" wording (Minor 2), and Addendum 3's latency rule reading (Minor 6). The addenda were frozen before their runs, and the paper labels them post-hoc. However, the abstract and conclusion carry post-hoc findings with the same weight as registered ones (M9).

**ML reproducibility checklist.**

| Item | Status |
|---|---|
| Data splits and frame lists | Locked and hashed. Yes |
| Hyperparameters | Appendix A. Yes |
| Seeds | Yes, but only 3 to 4, varying only the trajectory. Partial |
| Compute | Reported. Teacher inference cost missing (Minor 7) |
| Variance reporting | t-intervals with df 2 to 3 plus an anticonservative bootstrap (Minor 4). Partial |
| Code release | Promised for camera-ready. Not verifiable now |
| Training code provenance | Hashed. The cause of the code-version effect has not been diagnosed (M6) |
| Checkpoint selection sensitivity | Untestable; final checkpoints deleted (Minor 12) |
| External baselines | Cross-protocol only (M8). The same-pipeline EffB0 is a real strength |
| Multiplicity | Registered tests: fine. Post-hoc: uncorrected and partly over-read (M4, M9) |

## Falsification Test

The registered falsification criteria were applied honestly:

- **H1:** refuted (means 77.40 and 72.19, below 82.77 and 73.57).
- **H2:** refuted for KD (lower bound 2.46 > 1.5, so "beneficial"). SBI and BAKD are inconclusive (lower bounds 0.45 and 1.4999).
- **H3:** refuted (Holm p = 1.0).
- **H4:** refuted via KD (upper bound −2.08 < −2).
- **H5:** confirmed (0.914 ≥ 0.85).

The paper does not soften the refutation of its own "nothing helps" expectation, and it renamed the study accordingly. That deserves credit.

The adversarial question is whether the *refuting* result is itself robust enough to be the headline. On the registered metric it is: t-interval, bootstrap, 8 frames, five seeds and frame level all clear (M1 corrects the paper's own reading of the frame-level row). On the dimensions that matter for the title question ("does distillation make lightweight detectors generalize?") the answer the data support is "not demonstrably":

- the contamination-free development pair (DFDC+DFDCP) does not clear the margin
- independent cohorts show no reliable gain
- the gain does not transfer to EfficientNet-B0
- it is conditional on an unexplained code-version change that weakens the baseline

The title question is answered "no" by the post-hoc evidence, and "yes, under the registered metric" by the confirmatory evidence. The abstract should lead with that tension rather than with "+3.41".

## Number recomputation

All values below were recomputed independently with Python (numpy/scipy) from the frozen files. The sources are `work/BAKD_eval/paper_results/{video,frame}_auroc_per_checkpoint.csv`, `seed_stats.json`, `h4h5.json`, `heldout_results.json`, `heldout_lock.json`, `report.json`, `work/BAKD_addendum/results/addendum_results.json`, `work/BAKD_addendum3/results/{fresh_results.json, latency_tables_*.md}` and `work/BAKD_rerun42/results/rerun42_results.json`. The script is in the reviewer's scratchpad.

| # | Claim | Location | Recomputed | Match? |
|---|---|---|---|---|
| 1 | E0 3-OOD 75.37 ± 0.45; CDF 77.40 ± 2.23; DFDC 72.19 ± 0.90 | Tab. primary | 75.37 ± 0.45; 77.40 ± 2.23; 72.19 ± 0.90 | Yes |
| 2 | KD − E0 3-OOD +3.41 [2.46, 4.37]; per-seed 2.25 to 4.14 | Abstract, Tab. primary | +3.412 [2.457, 4.366]; 2.25 to 4.14 | Yes |
| 3 | BAKD +2.50 [1.4999, 3.50]; SBI +1.91 [0.45, 3.37] | Tab. primary | +2.502 [1.49989, 3.504]; +1.912 [0.452, 3.372] | Yes |
| 4 | DEG +0.04 [−1.44, 1.51]; RES320 +1.50 [0.72, 2.28]; one-sided p 0.53 / 0.98; RES320 FF++ +0.81, p = 0.018 | Sec. 4 H3 | 0.525 / 0.985; +0.814, p = 0.0181 | Yes |
| 5 | H1 8-frame 76.61 / 71.80 | Sec. 4 H1 | 76.61 / 71.80 | Yes |
| 6 | KD CDF +6.77 [4.16, 9.38]; DEG CDF +3.73 [2.23, 5.22]; CDF share 66 / 53 / 90 / 97% | Sec. 5.1 | +6.767 [4.156, 9.377]; +3.729 [2.233, 5.225]; 66.1 / 53.5 / 90.5 / 97.3% | Yes |
| 7 | DFDC+DFDCP: KD +1.73 [0.53, 2.94]; BAKD +1.75 [0.96, 2.53] | Sec. 5.1, Tab. robust | +1.734 [0.526, 2.943]; +1.745 [0.961, 2.529] | Yes |
| 8 | Teacher gap closed 38 / 17 / 7 / 22%; teacher 15.7 points above E0 | Sec. 5.1, Sec. 3.3 | 37.7 / 16.6 / 7.3 / 21.8%; 15.66 | Yes |
| 9 | Frame-level KD +2.85 [1.71, 4.00], "lower bound no longer clears the margin"; "no other lever clears under any analysis" | Sec. 5.2, Tab. robust | KD +2.855 [1.712, 3.997], *clears* +1.5; BAKD frame +2.370 [1.504, 3.236], *clears* | **No** (interpretation error; M1) |
| 10 | Median paired SD 1.09 (0.75 to 1.37); 3-seed half-width 1.84 exceeds margin | Sec. 5.2 | Reproduces only over the kd_components contrasts. Registered lever−E0 SDs 0.46 to 0.87; median over 11 lever−E0 contrasts 0.82 → 3-seed half-width ≈ 1.38 | **Partly** (basis unrepresentative; M2) |
| 11 | Seed-42 rerun: E0 74.85 (−3.70), KD +0.13, seed-42 gain +3.62, five-seed +3.45 [2.78, 4.13] | Sec. 5.2 | 74.847; −3.695; +3.617; +3.453 [2.777, 4.129] | Yes |
| 12 | KD-logit − KD −0.34 [−1.22, 0.54]; KD-feat − KD −2.49 [−4.06, −0.92]; nogate − KD +0.49 [−1.05, 2.04]; nogate mean 79.27 | Sec. 5.3 | −0.339 [−1.219, 0.541]; −2.487 [−4.058, −0.916]; +0.492 [−1.053, 2.037]; 79.27 | Yes |
| 13 | KD − LS +2.27 [0.66, 3.88]; LS − E0 +1.14 [−0.37, 2.65] | Sec. 5.3 | +2.271 [0.660, 3.883]; +1.140 [−0.368, 2.649] | Yes |
| 14 | H4 scatter r = −0.91, slope −0.66; arm-mean slope −0.60, predicted −2.44 vs observed −2.79; EffB0 −2.53 | Sec. 5.3 | r = −0.912, slope −0.661; −0.596; −2.439 / −2.793; −2.528 | Yes |
| 15 | EffB0 − E0 +3.43 [3.15, 3.71]; EffB0-KD − EffB0 +0.33 [−0.32, 0.98]; KD − EffB0 −0.02 [−1.13, 1.09]; EffB0 CDF 82.51, DFDC 75.69 | Sec. 5.4 | +3.430 [3.147, 3.713]; +0.329 [−0.320, 0.978]; −0.018 [−1.126, 1.090]; 82.51 / 75.69 | Yes |
| 16 | Spearman dev vs DFD / WildDF / UADFV = 0.60 (p = 0.05) / 0.30 (0.37) / 0.10 (0.77) | Sec. 5.5 | 0.600 (0.051) / 0.300 (0.37) / 0.100 (0.77); bootstrap 90% [0.01, 0.97] / [−0.39, 0.74] / [−0.52, 0.78]; DFD without DEG 0.47 (p = 0.17) | Values yes; interpretation unsupported (M4) |
| 17 | KD UADFV +0.39 [−3.22, 3.99]; video bootstrap [−1.93, 2.66]; teacher 8 to 19 points ahead on cohorts | Sec. 5.5 | +0.385 [−3.224, 3.994]; [−1.926, 2.656]; 8.1 (DFD), 19.1 (WildDF), 8.8 (UADFV) | Yes |
| 18 | DF40: file-size AUROC 0.81 (DFD 0.49, WildDF 0.55); 14/20 flagged; KD +9.31 [5.82, 12.80], unflagged +15.31 [6.89, 23.74] | Sec. 5.6 | 0.813 (0.488, 0.545); 14/20; +9.309 [5.819, 12.799]; +15.312 [6.887, 23.737] | Yes |
| 19 | DF40: 8 methods ≤ chance, 5 of 6 unflagged; unflagged E0 mean 44.6; KD gain 1.4 (wav2lip) to 19.0 (facevid2vid); ρ with E0 −0.62 (p = 0.003), bytes −0.85, teacher −0.09 (p = 0.70); one_shot BAKD +30.0, DEG +28.4, E0 40.5 | Sec. 5.6 | 8; 5; 44.60; 1.4 to 19.0; −0.624 (0.003), −0.853, −0.092 (0.70); 30.0 / 28.4 / 40.5 | Yes |
| 20 | Frame-level E0 71.69, KD 74.54 (seed SD 0.62); EffB0 75.80; EffB0-KD 76.18 | Tab. overall | 71.69, 74.54 (SD 0.622), 75.80, 76.18 | Yes |
| 21 | Latency MNV4 14.4/15.1, 5.3/4.1; EffB0 37.0/37.2, 16.9/16.4; ratios 2.54/2.46, 3.98/4.04, T4 1.53/1.52; >25% session difference "for the MNV4-S ONNX latency (5.3 vs 4.1)" | Sec. 5.8, Tab. cost | Values match; the 320 px ONNX pair (10.65 vs 7.64, −28%) is the one the log flags as exceeding 25%; 224 px is −22% (or +28% relative to the smaller) | **Partly** (Minor 5) |
| 22 | 21 confirmatory runs ≈ 10.4 GPU-h; KD 23.5 vs E0 23.2 min | Sec. 3.7, Sec. 5.8 | 10.38 h | Yes |
| 23 | D1: resampling 0.71, "boundary adds roughly 0.17" over 0.897 | Sec. 4.2 | 0.897 − 0.71 = 0.19 (project notes: 0.741 → 0.16) | **No** (Minor 8) |
| 24 | H5 0.914; H4 KD −2.79 [−3.51, −2.08], BAKD −2.28 [−3.10, −1.47] | Sec. 4 | 0.9142; −2.793 [−3.510, −2.076]; −2.284 [−3.102, −1.465] | Yes (but labelled "one-sided 95%"; Minor 2) |

**Citation spot-check (5 entries).**

| Entry | Check | Result |
|---|---|---|
| `yermakov-2026b` | Crossref DOI 10.1109/WACV61042.2026.00082 | Title, authors and pages match |
| `guo-2024` | Crossref DOI 10.1109/TPAMI.2026.3675018 | TPAMI 48(8), 9228 to 9244, 2026; matches. Key year inconsistent |
| `wang-2025-ldkd` | Crossref DOI 10.1109/LSP.2025.3540941 | IEEE SPL 32, 896 to 900; matches. Supports "adapt across domains" |
| `teney-2023` | arXiv 2209.00613 | Exists; arXiv lists no venue; key/year inconsistent. Content supports the sentence |
| `beyer-2022` | Content | Supports "same augmented view" (consistent teaching). Author-name encoding is broken |

`lv-2025` (arXiv 2508.20449) could not be fetched from this environment. FWA is attributed to `yan-2023` rather than to its original paper (M8).
