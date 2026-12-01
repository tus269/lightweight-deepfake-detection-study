---
title: "Round-2 adversarial review: Does Foundation-Model Distillation Make Lightweight Deepfake Detectors Generalize? A Matched Study"
reviewer: "Reviewer 2 (adversarial, external ICIP-style), round 2"
role: adversarial
round: 2
date: 2026-12-01
manuscript: output/paper/icip/main.qmd (revision after commit 5b701f9; rendered output/paper/icip/main.pdf, 4 pages of content + 2 pages of references)
reporting_standard: ML reproducibility checklist + pre-registration fidelity
---

# Summary

The revision is a substantial improvement. The paper is now framed as a matched, prespecified study. It states H1–H5 with verdicts, discloses the pilot (margin, lever choice, hyperparameters), the seed-42 code-version contrast, and the Celeb-DF concentration (+1.73 [0.53, 2.94] without CDF). It adds teacher rows, a same-pipeline EfficientNet-B0, the H4 control and the DF40 gain. I checked every number added in this revision against the result files. All of them match, with one exception: a bolding error in Table 1. The headline is now supported for what it claims: on MobileNetV4-Conv-Small, under the final code, only distillation clears the +1.5 margin on 3-OOD.

Five problems remain or are new:

1. **Table 1 bolding.** Table 1 bolds the student as best on CDF although the same-pipeline EfficientNet-B0 is higher.
2. **DF40.** DF40 is called an independent cohort although its entire real class is the 178 Celeb-DF real videos. Its gains are dismissed asymmetrically, and the largest KD gain (on the less-confounded methods, +15.31) is not reported.
3. **Registration paragraph.** The new paragraph misstates H2's scope. It also uses a post-hoc fourth seed to give Degradation an "equivalent" verdict that the registered three-seed data do not support.
4. **Code-change explanation.** The explanation of the code-version contrast is not supported by the project log. It also presents as fact ("a code change … lowered the baseline") something that one seed cannot separate from a different random stream.
5. **Abstract.** The abstract says the gain "does not carry over" to independent cohorts. The body correctly says "not reliably". The WildDeepfake interval [−0.60, 6.31] cannot rule out a gain as large as the development gain.

All five can be fixed by rewording, plus one table cell and one added sentence. The paper uses only 4 of its 5 content pages, so space is not a constraint.

**Recommendation:** borderline, weak accept conditional on minor revision (fix N1–N5). **Score:** 5.5/10 (round 1: about 4/10). **Confidence:** 4/5. Novelty for ICIP remains modest, since the paper evaluates known levers on an off-the-shelf backbone. Its value lies in the matched protocol, the pre-registration, and the honest negative transfer result, and the revision now delivers most of that value.

# Status of round-1 issues

## Collated issues A–G

| ID | Issue | Status | Evidence |
|---|---|---|---|
| A | Pre-registration not reported | **Partly** | §3.3 now states H1–H5 and verdicts, and discloses that the pilot fixed the margin, the levers and the hyperparameters. Still missing or wrong: H2's scope is misstated as "no lever" (registered: L ∈ {SBI, KD, BAKD}); the confirmed half of H3 (RES320 > E0 on FF++, +0.81, p = 0.018, `tables.md` l.154) is omitted; BAKD's H4 verdict (inconclusive, `h4h5.json`) is omitted; the addenda are not cited or labelled "exploratory, added after review" as Addenda 1–3 require; there is no anonymised registration record; the dry-run exposure of held-out frames and the H5 protocol deviation (log 2026-11-23) are still undisclosed. See N3. |
| B | Code-version confound | **Partly** | Now disclosed in §4.1 and in the Limitations, with −0.21 under the pilot code and +3.62 / +3.45 [2.78, 4.13] under the final code (`rerun42_tables.md` l.28–33, verified). The description of *what* changed is not supported by the log, and the causal reading is stated too firmly (N4). The issue is not in the abstract or contributions. |
| C | CDF concentration / teacher leakage | **Resolved** (largely) | +1.73 [0.53, 2.94] for DFDC+DFDCP reported; I recomputed it from per-seed values (1.99, 1.32, 0.61, 3.02; SD 1.03; t₀.₉₅,₃ = 2.353). The leakage caveat is in §4.1, the Limitations and the abstract. Per-set Δ with CIs is still not in Table 2, and Celeb-DF++ / Celeb-DFv2 overlap is neither quantified nor declared uncheckable. |
| D | Overclaims, title | **Largely resolved** | "Only lever whose interval clears the margin" is used in the abstract, §1 and §4.1. The +320 px statement is corrected, "SBI lowers" is removed, Table 1 now says "on par", and the title is a question. Residuals: the Conclusion's undefined "clearly improved"; the abstract's "does not carry over" (N5); the Table 1 bold (N1). |
| E | "Gated KD (ours)" vs. ablations | **Resolved** | The arm is renamed "+ KD (gated, registered)", plain logit KD is recommended (§4.2), and the gate is described as the registered configuration only. Naming is still inconsistent: "+ KD (ours)" in Table 1 and Fig. 2, "KD (gated)" in Fig. 3. |
| F | Selective reporting | **Partly** | Added: teacher rows in Tables 2–3, EfficientNet-B0 rows in Table 1, all Xception/EffNet-B4 DeepfakeBench rows including FWA, DF40 +9.31, the H4 control (2.79 vs 2.53), and the no-teacher EfficientNet-B0 gain. Still missing: the teacher in Table 1 / Fig. 2 (frame-level teacher row exists, `frame_auroc_per_checkpoint.csv`: 89.45 / 83.24 / 85.58, mean 86.09); EffB0+KD *lowers* CDF (−1.77 [−2.70, −0.84], `addendum_results.json` second_backbone); the DF40 less-confounded gain (N2). |
| G | UADFV used against its rule | **Resolved** | §4.4 says "UADFV is too small to decide", and the non-transfer claim rests on DFD and WildDeepfake. Table 3 marks UADFV as descriptive. |

## Predecessor M1–M9

| ID | Status | Note |
|---|---|---|
| M1 Pre-registration fidelity | **Partly** | See A and N3. |
| M2 Seed-42 code-version confound | **Partly** | Disclosed, not resolved by experiment (the author declined further runs: log 2026-11-29, then ran Addendum 2). The explanation is inaccurate (N4). |
| M3 CDF / teacher leakage | **Resolved (largely)** | See C. |
| M4 "Only lever", +320 px, "SBI lowers" | **Largely resolved** | "[1.4999, 3.50]" is still printed. The Bonferroni note (KD one-sided p = 0.009) was not added. |
| M5 Table 1 not like-for-like | **Partly** | "On par" and the inclusion rule ("Xception or EfficientNet-B4 backbone") are now stated, and the extra teacher data is acknowledged. Missing: frame lists, checkpoint rules and input sizes for both sides; the teacher in Table 1 / Fig. 2. New: CDF bold error (N1). |
| M6 Efficiency / EfficientNet-B0 | **Largely resolved** | Paired −0.02 [−1.13, 1.09], frame-level −1.26, WildDF −4.35, the Fig. 3 caption and "calibrated" are all fixed. Residuals: "reaches the published CDF reference" while 82.51 < 82.77 and 32 vs 8 frames; per-round latency spread not given; EffB0+KD CDF harm omitted. |
| M7 Logit term / teacher-specific transfer | **Largely resolved** | The H4 control is reported, the arm renamed and the pilot documented. The abstract's "comes from the logit term alone" is implicitly scoped to the development gain. The WildDeepfake reversal is stated in §4.4. |
| M8 Independent-cohort reporting | **Partly** | UADFV rule obeyed, DFD labelled near-domain, teacher rows and DF40 added. DF40 is mis-described and read asymmetrically (N2). SBI and SBI+KD are absent from Fig. 3b. Multiplicity is not stated next to the held-out "best lever" claims. |
| M9 Title / takeaway | **Largely resolved** | The question-form title fits the evidence, and the takeaway is appropriately scoped. The abstract's last clause overstates the negative finding (N5). |

# Major Issues

## N1. Table 1 marks the distilled student as best on CDF, but the same-pipeline EfficientNet-B0 is higher (new error)

- **Observation.** The Table 1 caption says "Best per column in bold". The "+ KD (ours)" CDF cell 76.89 is bold. The "Baseline EffNet-B0" row in the same table has CDF **77.08** (`addendum_results.json` frame_level: EffB0 CelebDFv2 77.0798 vs KD 76.8893). The other bold cells (DFDC 73.75, DFDCP 80.07, Avg 76.18, all EffNet-B0 + KD) are correct.
- **Why it matters.** This is the one remaining visual superiority claim in the headline table. It contradicts §3.4 ("The same-pipeline EfficientNet-B0 is higher with or without distillation"), and it reintroduces the overclaim that round 1 asked to remove.
- **Location.** Table 1, row "+ KD (ours)", column CDF.
- **Resolution.** Bold 77.08 instead. Better still, drop "best" bolding for differences below the seed SD and report mean ± SD for our rows. Also make the row name consistent with Table 2 ("+ KD (gated, registered)").

## N2. DF40 is neither independent of Celeb-DF nor read even-handedly

- **The real class is Celeb-DF.** The held-out lock records DF40 as "178 CelebDF real / 12,639 fake" (log 2026-11-23, lock entry). CDF, a development set, has exactly 178 real videos (`tables.md` inventory). DF40's real class is therefore the CDF real class, so DF40 is not an "independent cohort" (§3.1, §4.4). It also inherits the CDF leakage channel the paper itself raises for the teacher (model selection on Celeb-DF++).
- **The largest KD gain is omitted.** The paper reports the all-method mean (+9.31 [5.82, 12.80]) and dismisses it: "baseline below chance on the unconfounded methods, so we read DF40 gains as recovery from a confounded baseline". On those same less-confounded methods, KD gains **+15.31 [6.89, 23.74]** (`heldout_results.json` paired_vs_E0/KD/DF40_method_mean_unflagged). That is the largest KD gain anywhere in the study, and it is not reported. BAKD (+19.12) and DEG (+19.75) are larger still.
- **"Unconfounded" is too strong.** The six unflagged methods still have file-size AUROCs of 0.59–0.73. They are only below the 0.75 flag threshold.
- **The reading is asymmetric.** The CDF gain, where leakage is plausible, enters the headline with a caveat. The DF40 gain, larger and partly on less-confounded methods, is read as "not transfer". Either reading may be right, but the paper gives no argument for treating the two differently.
- **Aggregation is unstated.** The paper does not say whether +9.31 is the method mean or the pooled value (pooled is +9.43 [5.86, 13.01]).
- **Resolution.**
  - Describe DF40 as sharing its real videos with CDF, and drop it from the "independent" set.
  - Report the less-confounded subset gain next to the all-method gain, and call it "less-confounded", not "unconfounded".
  - State the aggregation.
  - Replace "not as transfer" with "uninterpretable as transfer because of the pipeline confound and the shared CDF reals".

## N3. The new registration paragraph misstates H2 and uses a post-hoc seed to issue a verdict

- **H2 scope.** §3.3 says the registration predicted "that no lever would move 3-OOD beyond the margin (H2, TOST)". The plan (l.20) registers H2 only for L ∈ {SBI, KD, BAKD}. DEG and RES320 were registered under H3 (a one-sided *harm* test), not under an equivalence test.
- **Degradation verdict from a post-hoc seed.** §4.1 states "with a fourth seed, +Degradation is equivalent to the baseline (−0.16 [−1.13, 0.80])". The registered three-seed result is +0.04 [−1.44, **1.51**] (`addendum_results.json` four_seed/DEG/seeds3_confirmatory). That interval exceeds +1.5, so even under the H2 rule it would be "inconclusive". The fourth seed comes from Addendum 1, which says "the confirmatory verdicts stay as they are". The plan's Stop Criterion (l.32) also forbids adding seeds after seeing results. Using the post-hoc seed for an equivalence statement is exactly what the registration was written to prevent. It also explains why Degradation silently drops out of contribution 1's list of inconclusive levers.
- **Other omissions.**
  - H3's second clause (RES320 > E0 on FF++ test) was *confirmed* and is not reported.
  - H4 covers KD *and* BAKD. BAKD was inconclusive (−2.28, upper 95 % bound −1.47), which goes unmentioned.
  - The post-hoc items are not cited to Addenda 1–3 or labelled "exploratory, added after review", which all three addenda require. This includes the seed-42 retrain behind +3.62 / +3.45, which is not in the §3.3 list of post-hoc items.
- **Resolution.**
  - Restate H2 as covering SBI, KD and SBI+KD.
  - Report Degradation as "registered three-seed Δ +0.04 [−1.44, 1.51], H3 not supported; exploratory four-seed Δ −0.16 [−1.13, 0.80]", and keep it in contribution 1.
  - Add the H3 FF++ clause and the BAKD H4 verdict. A one-line verdict table would fit in the unused fifth page.
  - Cite the addenda, or say "pre-specified in written addenda before the runs".

## N4. The code-change explanation is not supported, and its causal reading is stated as fact

- **Observation.** §4.1 says "Before the confirmatory runs we changed the resize path, made FP16 autocast uniform, and pinned seeds". The Limitations say "a code change between pilot and confirmatory runs lowered the baseline". The project log does not support this as an explanation:
  - **FP16 autocast.** The FP16 change "matches seed 42" (log 2026-11-23, pre-run fixes), so it cannot distinguish the pilot code from the final code for seed 42.
  - **Resize path.** The logged resize change concerns *evaluation* preprocessing (log 2026-11-23, "Eval preprocessing fixed"). Addendum 2's scoring check shows that the current evaluation code reproduces the legacy seed-42 scores (E0-old − legacy = +0.0014, `rerun42_tables.md` l.26). Evaluation is therefore not the source of the −3.70.
  - **Seed pinning.** If seed pinning changed the RNG stream, then "seed 42 under the old code" and "seed 42 under the new code" are two different random draws. A single pair cannot separate a code regression from seed variance. The old seed-42 E0 CDF (84.04) is about 3 SD above the confirmatory mean (77.40 ± 2.23).
- **What the record supports.** Under the pilot code, the seed-42 baseline was 3.70 higher and KD gained −0.21. Whether that reflects the code or the random stream cannot be determined from one seed.
- **Why it matters.** This is the main internal-validity threat to the headline. The paper should neither over-explain it (with a list of changes that cannot account for it) nor assert its direction ("lowered the baseline").
- **Resolution.**
  - Give the actual training-code diff between the pilot and TRAIN_CODE_SHA a8a43503 (augmentation, resize at train time, class weighting, data order). If it was not archived, say so.
  - Reword the Limitations to: "under the pilot code the seed-42 baseline scored 3.70 points higher and distillation gave no gain; one seed cannot separate a code effect from seed variance".
  - Add one clause to the abstract or contributions, since the headline depends on it.

## N5. The abstract overstates the negative transfer finding

- **Observation.** The abstract says the gain "does not carry over to independent cohorts". The body (§4.4) correctly says distillation "is not reliably better" there. The evidence on each cohort:
  - **WildDeepfake:** +2.85 [−0.60, 6.31]. The interval includes zero, but also gains larger than the development gain.
  - **DFD:** near-domain and near ceiling (E0 87.99).
  - **DF40:** shows large gains (see N2).
- **Rule conflict.** The plan forbids "no effect" wording for inconclusive results (l.27). This is the same reading rule, applied to the held-out sets.
- **Conclusion wording.** The Conclusion's "the only training lever that clearly improved" leaves "clearly" undefined. It should say "whose interval cleared the margin", and "level with heavier detectors and with EfficientNet-B0" needs "at video level on the development sets".
- **Resolution.** Change the abstract to "is not reliably detectable on independent cohorts". Make the Conclusion wording match §4.1 and §4.3.

# Minor Issues

1. **Table 2 bound.** "[1.4999, 3.50]" is still printed. Write [1.50, 3.50] with a footnote saying the lower bound is 10⁻⁴ below the margin.
2. **Table 2 seed counts.** Seed counts are not in the caption. The text and Fig. 3b use four seeds for Degradation and +320 px (−0.16; +1.44), while Table 2 uses three (+0.04; +1.50). State n per row.
3. **SBI and H5.** "…separates our SBI blends at 0.914 AUROC (H5 confirmed), which explains why SBI adds little." SBI's +1.91 is the second-largest registered gain and exceeds the margin as a point estimate. H5 is correlational, not an explanation. Say "is consistent with SBI adding less than distillation".
4. **Guo et al. comparison.** "Our EfficientNet-B0 reaches the published CDF reference (82.51 % at 32 frames vs. 82.77 % at 8)": 82.51 is below the reference, and the frame counts differ. Use the 8-frame variant, which the pipeline already computes, or say "is within 0.3 points of".
5. **EffB0 + KD on CDF.** Distillation *lowers* CDF on EfficientNet-B0 (−1.77 [−2.70, −0.84]). This bears directly on the CDF-leakage story in §4.1, because a leakage channel should help both students. Report it.
6. **Teacher in Table 1 / Fig. 2.** The teacher is still absent from Table 1 and Fig. 2. The frame-level teacher row exists (mean 86.09).
7. **Locking and deviations.** "Hash-locked before training" should read "before the confirmatory training" (the pilot predates the lock 2026-11-23T11:56Z). The dry-run scoring of capped real held-out frames and the H5 protocol deviation are still undisclosed.
8. **Input size.** "224 px inputs", but `report.json` cfg has train_size 256, test_size 224. State the train-time resize and crop exactly. This also matters for the "+320 px" description.
9. **Latency.**
   - Per-round EffB0/MNV4 ratio spread (Torch 1.64–3.34, ONNX 2.60–6.90) is not given.
   - The +320 px lever's own CPU cost (1.46–1.85×, same tables) is not reported, although §4.4 and §5 point readers to it for DFD.
10. **Fig. 3b coverage.** Fig. 3b omits SBI and SBI+KD. SBI+KD is the only lever whose UADFV interval excludes zero (+2.83 [1.17, 4.50]), and it has WildDF +3.80 [−0.26, 7.86]. Include all registered levers, or state the selection.
11. **Multiplicity.** "The best lever changes with the dataset" picks maxima from about 30 uncorrected held-out contrasts. Say so in §4.4, not only as "post-hoc contrasts are uncorrected": the held-out contrasts of the confirmatory arms are uncorrected too.
12. **H4 metric.** The H4 rate uses EER thresholds set on test labels (`h4h5.json` note). The registered Addendum-1 control is the slope across non-distilled arms (predicted −2.44 vs observed −2.79), not EfficientNet-B0 alone. Cite the pre-specified version.
13. **Teacher-cache explanation.** "Because the teacher is cached on un-augmented crops, its targets do not match the augmented views" is offered as the reason the student closes only a fifth of the gap. It is untested; phrase it as a hypothesis.
14. **Registration record.** Give an anonymised, timestamped registration record (OSF / anonymous Zenodo). "Version-controlled commit" cannot be checked under double-blind review.
15. **Fig. 1 face.** Fig. 1 still shows an identifiable FF++ subject. Confirm the dataset terms allow reproduction in a publication, or blur the face.

# Editorial

- §3.4 still reports results inside "Experimental design". Move it to §4.
- The spelling mix remains: "normalised" and "L2-normalised" sit next to "generalize" and "generalization". Pick one.
- Arm naming is inconsistent: "+ KD (ours)" (Table 1, Fig. 2), "+ KD (gated, registered)" (Tables 2–3), "KD (gated)" (Fig. 3).
- Bold sentences in §3.4 and §4.1–4.4 are numerous. Keep at most one per subsection.
- Content ends on page 4 of the allowed 5. Use the space for an H1–H5 verdict table and the DF40 rows (N2, N3), not for more prose.
- References now render correctly: Face X-ray [16] is fixed, and the duplicate year in [32] is removed.

# Methodological Assessment

| Item | Round 1 | Round 2 | Comment |
|---|---|---|---|
| Seeds and variance | Partial | Partial | 3–5 seeds, df = 3. SDs still absent from Tables 1–3. The video-level bootstrap (KD [2.42, 4.48]) is still not reported. |
| Statistical tests | Partial | Good | TOST / paired t; KD vs EffB0 equivalence reported; LS reading rule applied correctly ("unresolved"). |
| Multiplicity | Weak | Partial | Post-hoc contrasts declared uncorrected. The KD Bonferroni note is missing, and the held-out "best lever" maxima are not flagged at the point of use. |
| Pre-registration fidelity | Weak | Partial | H1–H5 and verdicts present. H2 scope misstated; post-hoc seed used for a verdict; addenda not cited; H3 FF++ and BAKD-H4 omitted (N3). |
| Baselines | Weak–partial | Partial | Same-pipeline EffB0 now prominent. Baseline-strength threat disclosed but mis-explained (N4). |
| Data provenance / leakage | Good / weak | Good / partial | Hash locks and file-size audit are strong. CDF leakage now caveated. The DF40–CDF real overlap is not recognised (N2). |
| Compute | Partial | Good | About 25 GPU-hours stated; latency in two sessions with hardware disclosed. Ratio spread missing. |
| Code / data availability | Missing | Deferred | Deferred to camera-ready for double-blind reasons. Acceptable if an anonymised link is given now. |
| Hyperparameter selection | Unclear | Good | Pilot scored on the development sets, now disclosed. |

**Numbers verified this round (all match):**
- H1–H5 verdicts: `tables.md`, `h4h5.json`; 0.914 = mean of 0.891 / 0.944 / 0.907 / 0.914.
- +1.73 [0.53, 2.94] (recomputed).
- −0.16 [−1.13, 0.80] (`four_seed/DEG/seeds4`).
- Teacher video rows 97.50 / 95.34 / 86.79 / 90.96 / 91.03 (`video_auroc_per_checkpoint.csv`).
- Teacher DFD / WildDF / UADFV 96.74 / 89.19 / 99.17.
- EfficientNet-B0 frame rows 77.08 / 73.57 / 76.76 / 75.80 and + KD 74.72 / 73.75 / 80.07 / 76.18 (`frame_level`). The DFDC 73.57 matching Guo et al.'s video DFDC 73.57 is a genuine coincidence (73.5707).
- DF40 +9.31 [5.82, 12.80] (method mean).
- File-size AUROC 0.81 / 0.49 (`trivial_baseline`: 0.813 / 0.488).
- E0 on unflagged DF40 methods 44.60.
- H4 2.79 vs EfficientNet-B0 2.53.
- KD − LS +2.27 [0.66, 3.88].
- Logit-only, feature-only and ungated contrasts.
- −0.21, +3.62, +3.45 [2.78, 4.13] and −3.70 (`rerun42_tables.md`).
- KD − EffB0 −0.02 [−1.13, 1.09]; 48 % GMACs; latency medians and ratios (both latency tables).
- UADFV column (`fresh_tables.md`).

**Not supported by the record:** the code-change list in §4.1 (N4).

# Falsification Test

The revision now engages the registered falsification criteria. It states that H2's null-equivalence expectation was refuted for KD, that H1 and H3 were refuted, that H4 was refuted but the effect is not teacher-specific, and that H5 was confirmed. That was the main gap in round 1, and it is closed in substance. Three departures remain:

1. **H2 extended beyond its registered scope.** It is applied to DEG and RES320, and a post-hoc fourth seed converts DEG's registered "inconclusive" result into "equivalent". This breaks the Stop Criterion's no-added-seeds rule and Addendum 1's "verdicts stay as they are".
2. **"No effect" ban broken in the abstract.** The plan forbids "no effect" wording for inconclusive results. The abstract's "does not carry over" breaks it for the held-out sets, even though the body follows it.
3. **Falsification by elimination left incomplete.** The design's own falsifier for "distillation transfers the teacher's generalisation" is a gain on held-out cohorts. On the one cohort with a large gain (DF40), the paper explains it away without noting that DF40's reals are CDF's reals. On the development side, the paper does not test the leakage explanation with the evidence it already has: EffB0 + KD *loses* on CDF.

An honest final form would include:
- a single verdict table (registered prediction, registered n, outcome), with exploratory four- and five-seed values in a separate column;
- an abstract that says "not reliably detectable" rather than "does not carry over";
- DF40 described as CDF-linked and pipeline-confounded, with both aggregates shown.
