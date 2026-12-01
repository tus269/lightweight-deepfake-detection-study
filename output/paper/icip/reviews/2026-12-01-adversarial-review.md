---
title: "Adversarial review: When Foundation-Model Distillation Helps Lightweight Deepfake Detection"
reviewer: "Reviewer 2 (adversarial, external ICIP-style)"
role: adversarial
date: 2026-12-01
manuscript: output/paper/icip/main.qmd (rendered output/paper/icip/main.pdf, 5 pages + references)
reporting_standard: "ML reproducibility checklist (seeds, variance, statistical tests, multiplicity, compute, data provenance, fair baselines) + pre-registration fidelity (input/ideas/lightweight-negative-analysis-plan.md, addenda 1-3)"
---

# Summary

The paper trains MobileNetV4-Conv-Small on FF++ c23 and compares five training levers under a prespecified seed-paired protocol. Its headline is that logit distillation from a cached GenD CLIP ViT-L/14 teacher is "the only lever that clearly improves" 3-OOD video AUROC (+3.41 [2.46, 4.37]), that the student "outperforms" heavier Xception- and EfficientNet-B4 detectors and "matches" EfficientNet-B0 at 2.5-4x lower CPU latency, and that the gain does not transfer to three independent cohorts. The reported numbers match the result files. The problem is framing. The study was pre-registered as a negative analysis, and four of the five pre-registered hypotheses and their verdicts are missing from the paper. The size and source of the headline gain are open to three alternative explanations the paper does not rule out: (i) the final training code lowered the baseline, (ii) the whole gain comes from Celeb-DF, where the teacher's model selection may have leaked information, and (iii) a plain EfficientNet-B0 gets the same gain without a teacher. Several comparative claims ("outperforms", "only lever", "leave unchanged", "calibrated", "safest default") go beyond the evidence.

# Major Issues

## M1. Pre-registration fidelity: the hypotheses, verdicts and disclosed deviations are missing, and the study is recast after the fact
- **Observation.** The plan (`input/ideas/lightweight-negative-analysis-plan.md`) is titled, in translation, "Why SBI, VFM distillation and training tricks do not help ultra-light deepfake detectors generalise". It registers H1-H5. H2 predicts that KD is *equivalent* to the baseline. The paper never states H1-H5 or their verdicts (`report.json`: H1 refuted, H2 refuted for KD, H3 refuted, H4 refuted, H5 confirmed). Sec. 3.3 says only "Hypotheses, seeds, and decision rules were frozen before the confirmatory runs". Omitted:
  - **H1 refuted.** The MNV4 baseline is below the EfficientNet-B0 reference: CDF 77.40 vs 82.77, DFDC 72.19 vs 73.57. This bears directly on whether the baseline is weak (see M2).
  - **H3 refuted, in the opposite direction.** RES320 was predicted to hurt 3-OOD and instead helps (+1.50 [0.72, 2.28]).
  - **H4 refuted, but the control shows no teacher-specific transfer.** See M7.
  - **H5 confirmed.** The baseline already separates SBI videos (AUROC 0.914). This explains why SBI adds little, and it is the paper's only mechanistic result on SBI.
- **Undisclosed deviations and limitations** that the internal log (`knowledge/_meta/log.md`, 2026-11-23 entries) says "must be stated in the paper":
  - The ±1.5-point margin was fixed *after* seeing the seed-42 deltas.
  - The confirmatory test sets are the same four sets explored with seed 42.
  - The DEG and RES arms were chosen from seed-42 OOD results (selection bias).
  - Dry runs scored capped subsets of the real held-out frames.
  - The H5 protocol deviated from the D1 protocol.
- **Addenda reporting rule not followed.** Addenda 1-3 require results to be labelled "exploratory, added after review" and to cite the addendum. The paper says only "Exploratory controls". UADFV is called "added after training", not "after review". No (anonymised) registration record or timestamp is given, so a reviewer cannot check the "frozen before" claim.
- **Why it matters.** The plan's own rule ("If lower bound > +1.5 ⇒ L is useful … must be reported as such") does allow reporting KD as beneficial. That rule does not allow dropping the other four hypotheses, and it does not allow presenting a pre-registered *equivalence* test as if the study had been built to find a winning lever. Branding the confirmatory arm "KD" as "Gated KD (ours)" adds to the impression of a method paper planned in advance.
- **Location.** Abstract; Sec. 1 contributions; Sec. 3.3; Sec. 4.1; Table 2.
- **Resolution.**
  - Add a compact table of H1-H5 verdicts, in the form "registered prediction → outcome", in Sec. 3.3 or Sec. 4.
  - Add a deviations paragraph covering margin timing, arm selection from seed 42, the reuse of exploration sets, the dry-run exposure of held-out frames and the post-review addenda.
  - Cite an anonymised, timestamped registration record (OSF or anonymous Zenodo).
  - State in Sec. 1 that the registered expectation was null equivalence for KD.

## M2. Seed-42 code-version confound: the baseline may be weakened, and the paper hides it in a parenthesis
- **Observation.** `work/BAKD_rerun42/results/rerun42_tables.md` shows the following for seed 42:
  - The earlier code gave E0 = 78.54 on 3-OOD. The final code gives 74.85, a drop of 3.70 points. By Addendum 2's own rule this is a "code-version effect".
  - KD hardly changed: 78.33 vs 78.46 (+0.13).
  - So under the earlier code, KD − E0 = −0.21.
  - All four confirmatory E0 runs (74.79-75.88) sit in the range of the regressed baseline.
  - The same E0 recipe with an EfficientNet-B0 backbone reaches 78.80.
  - H1 shows the baseline 5.4 points below the published EfficientNet-B0 on CDF.
- **What the paper says.** Sec. 4.1 has only "(the earlier pilot code had given a higher baseline)". It does not say what changed between the legacy code and TRAIN_CODE_SHA a8a43503, or that KD was insensitive to the change. The five-seed sensitivity (+3.45 [2.78, 4.13]) does not address the confound, because all five seeds use the current code.
- **Why it matters.** The most economical reading of these facts is that the final code introduced a regression that hurts BCE training of MNV4 and that distillation's soft targets make up for it. In that case the "+3.41 gain" measures the repair of a weak baseline, not added generalisation. A reviewer cannot exclude this from the manuscript.
- **Location.** Sec. 4.1, last sentence; Table 2, baseline row; abstract.
- **Resolution.**
  - Document the code diff between legacy-pre and a8a43503 (augmentation, class weighting, decoding, AMP). If the diff was not archived, say so.
  - Better: retrain E0 and KD under the earlier code on ≥ 3 of the confirmatory seeds.
  - At minimum, report the old-code seed-42 contrast (KD − E0 = −0.21) in the text, together with H1, and soften "only lever" to "on our final pipeline".

## M3. The development-benchmark gain is a Celeb-DF effect, and Celeb-DF is where the teacher may have seen related data
- **Observation.** Per-dataset paired KD − E0, recomputed from the per-seed values in `rerun42_tables.md`:

  | Set | KD − E0 [90% t-interval] |
  |---|---|
  | CDF | +6.76 [4.16, 9.37] |
  | DFDC | +2.42 [0.79, 4.05] |
  | DFDCP | +1.05 [−2.01, 4.11] |
  | DFDC + DFDCP mean | +1.73 [0.53, 2.94] |

  Under the pre-registered ±1.5 rule, the DFDC + DFDCP mean would be "inconclusive", not "beneficial". GenD's checkpoint was selected on validation splits that include Celeb-DF++. Celeb-DF++ extends Celeb-DFv2 and plausibly shares identities and source videos with the CDF test set. The teacher scores 95.34 on CDF (paper-run teacher column, log 2026-11-24). Sec. 5 concedes the exposure and even calls it "consistent with the largest gain on CDF". The abstract and contributions still present the 3-OOD gain without qualification.
- **Why it matters.** The one confirmatory "beneficial" verdict depends on the dataset where leakage through the teacher is most plausible. "Distillation is the only lever that clearly improves cross-dataset AUROC" may in practice be "distillation transfers the teacher's Celeb-DF-specific selection advantage".
- **Location.** Abstract; Sec. 1 bullet 1; Sec. 4.1 ("The gain is largest on CDF…"); Sec. 5, Limitations.
- **Resolution.**
  - Report the per-dataset paired Δ with CIs in Table 2.
  - Report the 2-OOD (DFDC + DFDCP) contrast as a sensitivity analysis.
  - Quantify the overlap between Celeb-DF++ and Celeb-DFv2 test identities and videos, or state that it cannot be checked.
  - Qualify the headline accordingly.

## M4. "Only lever that clearly improves" is defined in a non-obvious way and is partly wrong
- **Observation.** Every lever except DEG has a 90% interval that excludes zero:

  | Lever | Δ 3-OOD [90% CI] | Note |
  |---|---|---|
  | SBI | +1.91 [0.45, 3.37] | |
  | SBI + KD (BAKD) | +2.50 [1.4999, 3.50] | misses the margin by 1e-4 |
  | RES320 | +1.50 [0.72, 2.28] | four seeds: +1.44 [0.97, 1.91] |

  "Clearly improves" silently means "lower bound > +1.5". The paper does not say so in the abstract or introduction.
- **Factual error.** Sec. 4.1 states "+Degradation and +320 px leave 3-OOD unchanged". That is false for +320 px, which improves 3-OOD in every seed (per-seed Δ 1.10-2.01).
- **Untested claim.** "Adding SBI to distillation lowers the score" has no test behind it. Paired BAKD − KD = −0.91 [−2.58, 0.76], which includes zero.
- **Rule violation.** The plan forbids "no effect" wording for inconclusive levers ("không được viết là 'không có tác dụng'"). Contribution 1 ("self-blending, blending-aware distillation, degradation, and larger inputs do not") will be read as exactly that.
- **Mislabelled lever.** "+320 px" upsamples the stored 256 px crops (log 2026-11-24 correction), so it adds no image detail. The paper calls it "enlarges the input" and "larger inputs".
- **Location.** Abstract; Sec. 1 bullet 1; Sec. 4.1; Table 2; Sec. 3.2 ("+320 px enlarges the input").
- **Resolution.**
  - Define "clearly improves" as "90% CI wholly above the +1.5 margin" wherever it is used.
  - Say SBI, BAKD and +320 px give positive but margin-inconclusive gains.
  - Correct the +320 px sentence.
  - Remove or test the "SBI lowers" claim.
  - Describe +320 px as upsampled 256 px crops.
  - Report the multiplicity treatment of H2: KD's one-sided p = 0.009 for exceeding +1.5 survives Bonferroni over three levers. Saying so would strengthen the paper.

## M5. Table 1 and Fig. 2 are not like-for-like, and "outperforms heavier detectors" is not supported
- **Observation.**
  - **Seed mean against single runs.** Ours is a four-seed mean; DeepfakeBench rows are single runs.
  - **Margins far below seed noise.** The margins behind "highest average" and "best CDF and DFDC" are tiny compared with our own across-seed SD:

    | Claim | Our margin | Our across-seed SD |
    |---|---|---|
    | Highest average (vs UCF) | +0.17 | 0.62 |
    | Best CDF (vs SPSL) | +0.39 | 1.17 |
    | Best DFDC (vs UCF) | +0.61 | 0.85 |

    The comparison cannot carry the word "outperforms", and bolding our row signals a difference that is not shown.
  - **Unstated protocol details.** The paper does not say whether "the same frames" means DeepfakeBench's exact frame lists or this paper's up-to-32 evenly spaced frames. It also gives no checkpoint-selection rule for DeepfakeBench rows. DeepfakeBench's trainer reports metrics tracked during training on the test sets, while ours uses FF++ validation. Input resolution (256 vs 224) and augmentations are not given either.
  - **Rows selected without a rule.** Table 1 quotes 8 of DeepfakeBench's detectors. The selection rule is not stated, and the benchmark's own lightweight entries (e.g., MesoNet and MesoInception) are left out of a paper about lightweight detection.
  - **Uneven comparison.** The student is trained with soft targets from a model built on CLIP ViT-L/14 (web-scale image-text pretraining, ~300M parameters) whose checkpoint was selected on extra datasets. "Under the same training data" (Sec. 1 bullet 2, Sec. 3.4) is not accurate for the student-teacher system. The teacher is a hidden extra resource that none of the Xception rows used.
  - **A stronger lightweight competitor is pushed into one sentence.** Per `references.bib`, SFMFNet (6.64M) reports frame-level CDF 81.11, DFDCP 86.03 and DFDC 73.07, beating our student on all three sets with fewer parameters than any Xception row.
- **Location.** Abstract ("outperform Xception- and EfficientNet-B4-based detectors"); Sec. 1 bullet 2; Table 1; Fig. 2; Sec. 3.4; Sec. 6.
- **Resolution.**
  - Report mean ± SD for our rows and drop the "highest/best" claims, or phrase them as "on par with".
  - State the frame lists, the checkpoint rules on both sides and the input sizes.
  - Include all DeepfakeBench detectors, or state the inclusion rule.
  - Add the teacher (parameters, AUROC) to Table 1 and Fig. 2.
  - Change "same training data" to "same labelled training data; the student also uses a teacher pretrained on external data".

## M6. Efficiency and EfficientNet-B0 claims are selective
- **Observation.**
  - **A backbone swap gives the same gain without a teacher.** EfficientNet-B0 trained with the plain baseline recipe gains +3.43 [3.15, 3.71] over MNV4 E0, the same size as the KD gain, with no teacher. "Use EfficientNet-B0" is an equally effective and simpler lever that the paper does not frame as one.
  - **"Matches" holds only on the development sets.** It is never tested as an equivalence. Paired EffB0 − KD = +0.02 [−1.09, 1.13]; this should be reported because it does support equivalence on 3-OOD. On WildDeepfake, EfficientNet-B0 beats distilled MNV4 by 4.35 points (74.46 vs 70.11, Table 3).
  - **Distillation does not help the second backbone.** On 3-OOD, EffB0+KD − EffB0 = +0.33 [−0.32, 0.98]. On CDF, KD *hurts* EfficientNet-B0: −1.77 [−2.70, −0.84] (`addendum_results.json`, second_backbone). This undercuts both the general "When distillation helps" message and the CDF-exposure story, and the paper does not mention it.
  - **Calibration claim rests on one dataset.** "Confirms that our pipeline is calibrated" uses CDF only (82.51 vs 82.77). It omits DFDC (75.69 vs 73.57, +2.1) and the protocol mismatch (Guo et al. use 8 frames per video, we use 32). Agreement on one dataset does not confirm calibration. It also says nothing about whether the MNV4 baseline is weak (M2).
  - **Latency hardware is not an edge device.** Latency comes from a shared 2-vCPU Colab Xeon (`latency_tables_*.md`). Per-round EffB0/MNV4 ratios range from 1.64 to 6.90. No ARM or mobile hardware is measured, yet the motivation is edge devices and MobileNetV4 is tuned for mobile accelerators. An earlier internal measurement (log 2026-11-25) gave EffB0 62.8 ms, against 37 ms now. The cause of that difference should be explained.
  - **Fig. 3 caption error.** "Only variants with the logit term clear the margin" is false: EffNet-B0 + KD has the logit term and does not clear (+0.33).
- **Location.** Abstract; Sec. 1 bullet 2; Sec. 3.4; Sec. 4.3; Table 4; Fig. 3 caption; Sec. 5, "Practical takeaway".
- **Resolution.**
  - Report the KD-MNV4 − EffB0 paired CI.
  - State that EffB0 without a teacher reaches the same 3-OOD score and does better on WildDeepfake.
  - Report the CDF degradation for EffB0 + KD.
  - Replace "calibrated" with both reference numbers and the frame-protocol caveat.
  - Add the per-round ratio spread and, ideally, one ARM measurement.
  - Fix the Fig. 3 caption.

## M7. "Ablations trace the gain to the logit term" overreaches, and the method is not shown to transfer anything teacher-specific
- **Observation.**
  - **The ablation claim holds on the development sets only.** KD-logit − KD = −0.34 [−1.22, 0.54] and KD-feat − KD = −2.49 [−4.06, −0.92] support it there. On WildDeepfake, feature-only (+4.11 [1.46, 6.76]) and ungated (+4.79 [3.10, 6.49]) beat full KD (+2.85 [−0.60, 6.31]). The paper concedes this in Sec. 4.4, yet the abstract states "ablations trace the gain to the logit term" without qualification.
  - **Two controls point to generic regularisation.** First, the label-smoothing control is "unresolved" by its own pre-specified rule, and only one ε was tried. Second, the pre-registered mechanism test (H4) and its Addendum-1 control found that KD's reduction in "student wrong, teacher right" errors (−2.79 pp) is about what its AUROC gain predicts from non-distilled arms (−2.44). That is, there is no evidence of teacher-specific transfer. The paper omits this result, which is the most direct test of "what drives the gain".
  - **The gate is useless, yet the method is named after it.** KD-nogate − KD = +0.49 [−1.05, 2.04]. Ungated KD is numerically better on 3-OOD and on every independent cohort. "Gated KD (ours)" is therefore named after a component that does not help, and what remains is standard Hinton logit KD from a cached public teacher. That is a legitimate baseline, not a method contribution.
  - **The pilot may have used the test sets.** The KD hyperparameters (T, α, β, τ) were "fixed in a pilot". The pilot was the seed-42 run scored on the same CDF/DFDC/DFDCP sets. "Not tuned on test sets" needs evidence: which sets did the pilot use to choose these values?
- **Location.** Abstract; Sec. 1 bullet 2; Sec. 3.2; Sec. 4.2; Fig. 1; Table 3.
- **Resolution.**
  - Scope the logit-term claim to the development benchmarks in the abstract.
  - Report the H4 control.
  - Rename the arm "KD (logit + feature, gated)" or adopt the ungated logit-only variant, and drop "(ours)" unless something new is claimed.
  - Document how the pilot chose the hyperparameters.

## M8. Independent-cohort reporting is selective in both directions and breaks a pre-specified reading rule
- **Observation.**
  - **UADFV is used against its own reading rule.** UADFV was added after review (Addendum 3). Its pre-specified rule says that if either interval includes 0, "we write that it is not found on UADFV, which has low power (98 videos), and draw no conclusion about KD from it". The abstract nonetheless counts UADFV as one of "three independent cohorts" on which the gain "does not carry over". Sec. 5 also draws a conclusion from it ("none on UADFV").
  - **DF40 results are withheld.** DF40 was pre-registered as held-out (flagged as confounded at lock time, which is to the authors' credit). Its numbers are omitted entirely. There, KD shows the largest held-out gain: +9.31 [5.82, 12.80]. DEG gives +8.72 and EffB0 +6.43. A confounded set should be reported with its caveat, not left out.
  - **BAKD is the steadier lever, and the paper does not say so.** BAKD's interval excludes zero on UADFV (+2.83 [1.17, 4.50]) and sits at the margin on 3-OOD. That is arguably more consistent than KD, yet the paper says only that adding SBI "lowers the score".
  - **DFD is near-OOD.** The registration log (2026-11-23) designates DFD "near-OOD": same actors, same pipeline and same c23 release as FF++, with E0 already at 88. The paper calls it an "independent cohort" without this caveat.
  - **Teacher scores are missing.** The teacher scores DFD 96.74, WildDeepfake 89.19, UADFV 99.17 and 3-OOD 91.03, yet no teacher number appears anywhere. These are the numbers a reader needs to see that the student absorbs only ~20% of the teacher's advantage on development and almost none on the cohorts.
- **Location.** Abstract (last sentence); Sec. 1 bullet 3; Sec. 4.4; Sec. 5; Fig. 3b; Table 3.
- **Resolution.**
  - Apply the UADFV reading rule as written.
  - Add DF40 (mean over methods and over unconfounded methods) as a flagged column.
  - Label DFD near-OOD.
  - Add a teacher row to Tables 2 and 3.

## M9. The title and the "practical takeaway" do not match the evidence
- **Observation.** "When Foundation-Model Distillation Helps…" promises a characterisation of the conditions under which distillation helps. What the paper shows is narrower:
  - It helps one backbone (MNV4), on three development sets, driven by CDF (M3).
  - It does not help EfficientNet-B0 (M6).
  - Its gain is not found on the pre-registered held-out sets DFD and WildDeepfake.
  - Under the earlier code it showed no gain over the baseline at seed 42 (M2).

  Sec. 5 calls distillation "the safest default for a lightweight detector". On WildDeepfake, three other options do better (EffB0, DEG, RES320), so "safest" is not supported.
- **Location.** Title; abstract; Sec. 5, "Practical takeaway"; Sec. 6.
- **Resolution.** Use a neutral, question-form title, for example "Does foundation-model distillation help lightweight deepfake detectors? A prespecified multi-lever study". Restate the takeaway as "a free inference-time option that helped MNV4 on development benchmarks but did not reliably transfer".

# Minor Issues

1. **Table 2.** The "1.4999" bound looks like a fudge; write "[1.50, 3.50], lower bound 0.0001 below the margin" in a footnote. Report the four-seed results for SBI, DEG and RES320 next to the three-seed confirmatory ones (Addendum 1, analysis 4).
2. **Interval scope.** CIs reflect seed variance only. Initialisation, SBI bank and teacher cache are fixed, and test-set (video) sampling variance is ignored. The hierarchical bootstrap exists (`tables.md`: KD [2.42, 4.48]); report it.
3. **Checkpoint selection.** The FF++ validation AUROC saturates around 97-98, so best-epoch selection is close to random among ties (ties go to the earlier epoch). Report final-epoch results as a sensitivity analysis.
4. **Sec. 3.2.** It says "224 px inputs", but `report.json` cfg has train_size 256 / test_size 224 with crop scale 0.8-1.0. State the resize pipeline exactly.
5. **SBI + KD description.** "+SBI+KD … down-weights the gate on SBI samples" is inaccurate. The code scales the distillation terms on SBI samples by λ = 0.25. The abstract's "blending-aware distillation" and Table 2's "+SBI + KD" should use one name.
6. **Table 3 caption.** It says "exploratory controls", but the table includes confirmatory rows. Give the seed counts per column.
7. **Multiplicity.** Exploratory multiplicity is large: about 16 UADFV contrasts and about 30 held-out contrasts. "Best lever per dataset" statements pick maxima from these. Say so explicitly next to Fig. 3b, not only in the Limitations.
8. **Reproducibility details.** No compute total is given (about 23 min per run on a T4; 21 + 27 + 2 runs), no software versions, and no code or data availability statement. All are expected by the ML reproducibility checklist and easy to add.
9. **Guo et al. protocol.** The comparison with Guo et al. uses 32 frames against their 8. The 8-frame variant exists (`tables.md`); use it for that comparison.
10. **Fig. 1 consent.** Fig. 1 shows an identifiable real person from FF++. Check the dataset's terms and consider a blurred or synthetic face.
11. **Latency scope.** Latency excludes face detection and decoding, as the paper acknowledges. Per-video cost with 32 crops would make the edge argument concrete.

# Editorial

- **Ref. [16].** The entry is broken: "Li et al., 'face x ray,' 2020". The bib entry carries the note "short title only; complete … before citing". Replace it with Li et al., "Face X-ray for More General Face Forgery Detection", CVPR 2020.
- **Ref. [32].** "2019, 2019" duplicates the year.
- **Sec. 3.4.** "Overall comparison" reports results inside "Experimental design". Move it to Sec. 4.
- **Spelling.** British and American spellings are mixed ("normalised" and "L2-normalised" next to "generalization"). Pick one.
- **Bold type.** Bold in Table 1 and in the Sec. 3.4 / 4.1 / 4.3 sentences overstates differences that are not significant.
- **Fig. 2.** Plot the teacher, or annotate an off-scale arrow to it, so readers see the gap the student does not close.
- **Abstract.** "under prespecified statistical rules" applies only to the confirmatory arms. Say "prespecified for the main comparison; ablations exploratory".

# Methodological Assessment (ML reproducibility checklist)

| Item | Status | Comment |
|---|---|---|
| Seeds and variance | Partial | 3-5 seeds; t-intervals with df = 3; SDs not shown in Tables 1-3 |
| Statistical tests | Partial | TOST and paired t are appropriate; equivalence verdicts for EffB0 vs KD not reported; video-level bootstrap omitted |
| Multiplicity | Weak | H2 has no correction (KD survives Bonferroni, but this is not stated); exploratory contrasts uncorrected; "best lever" statements are post hoc maxima |
| Pre-registration fidelity | Weak | H1, H3, H4, H5 verdicts omitted; deviations undisclosed (M1); UADFV reading rule broken (M8) |
| Baselines | Weak to partial | The baseline may be weakened by code (M2); EffB0 is a strong in-pipeline baseline but is under-reported; SFMFNet is not in the table |
| Data provenance | Good | Hash-locked frame lists; DF40 confound audit is a real strength; DFD near-OOD status not disclosed |
| Leakage | Weak | Teacher selection on Celeb-DF++ against the CDF test set is not quantified (M3) |
| Compute | Partial | Latency is careful (two sessions, interleaved rounds) but on cloud x86; training compute not reported |
| Code and data availability | Missing | No statement |
| Hyperparameter selection | Unclear | "Fixed in a pilot" whose evaluation used the development test sets |

Strengths an adversarial reviewer still has to acknowledge:
- Hash-locked held-out frames.
- A file-size confound audit on DF40.
- Paired seeds with equivalence margins.
- Pre-specified addenda with written reading rules.
- Honest reporting that the gain does not transfer to independent cohorts.

Every number I checked against the result files matched: Table 2 against `tables.md`; Table 3 against `addendum_results.json` and `fresh_tables.md`; Table 4 against both latency tables; the five-seed +3.45 [2.78, 4.13]; the "fifth of the gap" (3.41 / 15.66 = 22%).

# Falsification Test

The manuscript engages with the pre-registered falsification criteria only in part. It applies H2's criterion correctly to KD: the CI lies wholly above +1.5, so KD is "beneficial" and is reported as a method result, as the plan requires. It does not:
- report that H2 was a *null-equivalence* prediction, so the KD result falsifies the authors' own registered expectation;
- report H1's falsification (baseline below the reference), which bears directly on the strength of the baseline;
- report H3's falsification in the opposite direction, and instead misstates RES320 as "unchanged";
- report H4 (refuted) or the Addendum-1 control showing no teacher-specific transfer;
- report H5 (confirmed);
- obey the plan's ban on "no effect" wording for inconclusive levers (Contribution 1);
- obey Addendum 3's "draw no conclusion" rule for UADFV.

The abstract's final sentence is a commendable admission that the gain does not hold beyond the development benchmarks. It does, however, partly rest on the one cohort (UADFV) that the pre-specified rule says cannot carry that conclusion. Meanwhile the one pre-registered cohort where KD shows a large gain (DF40, confounded) is left out. Honest engagement would report every registered verdict in one table, keep the registered reading rules, and show DF40 with its caveat.

# Discipline-Specific Check (ML / image-forensics reproducibility)

- **Cross-dataset protocol.** Video-level AUROC, 32 frames, FF++ c23 training. The protocol is standard, but frame-level and video-level numbers are mixed across Tables 1 and 2. Comparisons with external numbers must match the frame count (Guo et al. use 8 frames) and the checkpoint rule (DeepfakeBench).
- **Teacher contamination.** This is the key forensics-specific threat (M3) and is not quantified.
- **Pipeline confounds.** The DF40 file-size audit is excellent practice. Apply the same audit to UADFV and report it.
- **Edge-deployment realism.** Not shown: no ARM or mobile measurement, and no per-video pipeline cost.

# Cited Evidence Audit

The spot-check uses the verification notes and metadata in `output/bibtex/references.bib`; the primary PDFs were not re-read in this review.

| # | Citation | Claim in manuscript | Check | Verdict |
|---|---|---|---|---|
| 1 | [21] Guo et al. (guo-2024) | EfficientNet-B0 reference CDF 82.77 | Bib note: Table I, video AUC **8 frames**, CDF 82.77, DFDC 73.57 | Number correct; comparison uses 32 frames and omits DFDC, so "calibrated" is overstated |
| 2 | [9] Yermakov et al. (GenD) | CLIP ViT-L/14, alignment/uniformity; model selection involved Celeb-DF++ | Bib: WACV 2026, DOI verified; log records selection on Celeb-DF++/DeepSpeak/FFIW, checked against paper and model card | Supported |
| 3 | [27] Yuan et al. (yuan-ls) | Part of KD's benefit can be matched by label smoothing | Consistent with the paper's thesis (KD as learned LSR); DOI verified | Supported |
| 4 | [13] Lv et al. (SFMFNet) | "report higher scores" | Bib note: frame-level CDF 81.11, DFDCP 86.03, DFDC 73.07, 6.64M parameters | Supported, but under-reported: it beats the student on all three sets at under 7M parameters (M5) |
| 5 | [16] Li et al. (Face X-ray) | Blending-boundary line of work | Bib entry is a placeholder ("short title only … complete before citing"); rendered as "Li et al., 'face x ray'" | Citation is fine in substance, but the reference is malformed |

# Overall Recommendation (adversarial)

**Reject in current form (major revision needed before it is acceptable at ICIP).** Score: about 4/10, confidence 4/5.

The experimental discipline (locks, paired seeds, equivalence margins, written addenda) is better than typical for the venue, and the data are honestly computed. The manuscript, however, recasts a pre-registered negative study as a method paper and omits four of five registered verdicts. It hides a code-version confound under which the baseline equals KD, and it leaves the CDF/teacher-selection explanation of the headline unaddressed. It also makes comparative claims ("outperforms", "only lever", "matches", "calibrated", "safest default") that the variance and protocol differences do not support.

Fixing M1, M2 (at least by disclosure), M3, M4 and M8 is necessary. M5-M7 and M9 are mostly rewording plus a few numbers the authors already have. Resolving M2 by experiment, i.e. old-code E0/KD on the confirmatory seeds, would turn this into a solid empirical short paper.
