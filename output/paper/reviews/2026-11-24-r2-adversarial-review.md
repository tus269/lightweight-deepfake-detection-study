---
title: "Round-2 adversarial review: What Helps a Lightweight Deepfake Detector Generalise? A Pre-Registered Multi-Seed Study of Distillation, Self-Blending and Input Changes"
reviewer: "peer-reviewer subagent (Reviewer 2), round 2"
role: adversarial
date: 2026-11-24
manuscript: output/paper/main.qmd (revised after round 1; reviewed as source, not rendered)
reporting_standard: "ML reproducibility checklist (data, splits, hyper-parameters, seeds, compute, code/data availability) + pre-registration reporting (hypotheses, decision rules, deviations, timing of registration)"
---

# Summary

The paper trains a 2.49 M-parameter MobileNetV4-Conv-Small on FF++ c23 and compares five training levers: SBI, cached CLIP-teacher distillation (KD), SBI plus KD (BAKD), degradation augmentation (DEG) and a 320 px input (RES320). It uses 3–4 confirmatory seeds and pre-registered decision rules. Its main claim is that KD is the only lever whose gain on the mean of three development benchmarks clears a ±1.5-point margin (+3.41, 90 % CI [2.46, 4.37]). The gain is not confirmed on the clean held-out sets.

The round-1 revision is honest and mostly well executed. Every number I checked against `heldout_results.json` and the log matches. The verdict labels follow the stated rules, and the claims are now much narrower.

The narrowing exposes a different problem: the remaining contribution is small for a conference.
- **Scope.** The study covers one architecture, one teacher, one training set and 3–4 seeds.
- **The positive result is untested against the obvious alternatives.** It is not compared with a soft-label/regularisation control, any other KD recipe, or any lightweight detector run under the same protocol.
- **The held-out sets do not favour the winning lever.** On the clean held-out sets, KD ranks below RES320 on DFD and last among the five arms on WildDeepfake.
- **The best student only roughly matches the weakest published sub-10 M baseline.** It does not approach SBI's own small-backbone result or SFMFNet.
- **The conclusion contradicts the results.** It says changing the input "gives none", but RES320 is the only arm whose held-out intervals exclude zero on both clean sets.

Recommendation: **weak reject at a CORE-B venue (ICIP-class); reject at a CORE-A\* venue (ICCV-class).** Scores and reasoning are in the last section.

# Round-1 issues resolved?

| R1 # | Issue | Status | Evidence / what remains |
|---|---|---|---|
| M1 | Title/abstract overclaim; held-out sets do not confirm KD | **Largely resolved** | The title is now a question. The abstract (line 4), contribution 1 (line 19) and the conclusion (line 98) all add "development benchmarks" and "not confirmed on held-out". **Remaining:** "Pre-Registered" in the title (see Major 5). Contribution 1 calls the held-out gain "small", but WildDF is +2.85, which is imprecise rather than small. Nowhere does the paper say that the held-out ranking *reverses* the development ranking (Major 2). |
| M2 | "No confirmed gain" read as "no effect"; RES320 untested; "does not change" | **Partially resolved; one regression** | SBI and BAKD are now "positive but inconclusive" (lines 20, 66) ✓. Line 70 adds "Whether either changes out-of-domain AUROC was not tested" ✓. **Not done:** BAKD's lower bound is still printed as 1.50, which decides the verdict, so it needs three decimals. RES320's +1.50 on 3-OOD still has no t-CI or bootstrap CI. **Regression:** the conclusion (line 98) says "changing the input gives none", the untested no-effect claim that round 1 asked to remove (Major 3). |
| M3 | Seed-42 confound; 5-seed sensitivity; "7 sd" | **Resolved** | Line 88 now reports that the anomaly is specific to E0, the code-version confound, and the 5-seed sensitivity (+2.69 [1.00, 4.37], inconclusive). "7 sd" is gone. Contribution 3 is reworded. A residual risk remains: the headline verdict holds only under the pre-registered exclusion of the one extra seed. This is disclosed in the Discussion but not in the abstract. |
| M4 | KD vs soft-label regularisation; H4 restates the AUROC gain | **Text resolved; science not resolved** | Lines 68 and 90 now concede that H4 does not isolate teacher-specific transfer and that the logit, feature and gate terms were not ablated. The exploratory H4 control covers only 2 of 3 OOD sets. No new runs were made. The paper's only positive claim is therefore still unattributed (Major 1). |
| M5 | Pre-registration/deviation reporting | **Resolved in content** | The deviation paragraph (line 37) is complete and candid. It is now a reviewer-facing liability in its own right (Major 5). |
| M6 | Teacher numbers from an old run; teacher training data | **Mostly resolved** | Teacher numbers now come from the paper run (95.34 / 86.79 / 90.96; held-out 96.74 / 89.19 / 86.37) ✓. The teacher's training data are still not stated. Line 94 says overlap "we did not check". |
| M7 | DFD wording, DF40 pooled vs method-mean, TOST p | **Resolved** | DFD wording fixed (line 72). DF40 KD +9.31 [5.82, 12.80] matches `paired_vs_E0.KD.DF40_method_mean` (9.309, [5.819, 12.799]) ✓. E0 DF40 59.12 and unflagged 44.60 match ✓. The p-value is now the one-sided p for exceeding the margin ✓. |
| M8 | Unvalidated SBI; weak baseline; no frame-level / SFMFNet table | **Disclosed only** | Line 92 adds the re-implementation caveat. Its framing is now misleading, however, because it attributes SBI's published success to "a much larger EfficientNet-B4 backbone" (Major 4). No frame-level table and no same-protocol comparison were added. |
| minor | Input size, compute, versions, code availability, bib, template, cohort sizes | **Partly** | Added: input size, GPU-hours, versions, timm checkpoint ✓. **Still missing:** code/data availability, an explanation of the cohort sizes (DFDC 4,704 of 5,000; DFDCP 654), the spconf template (still `IEEEtran`), and a completed bib entry (`almuhaideb-2025` still carries "full title to complete from DOI"). |

# Major Issues

## 1. The single positive finding is unattributed, so the contribution may be "soft-label regularisation helps a weak baseline"

- **The claim.** Contribution 1 and the abstract rest on KD = +3.41 on 3-OOD.
- **What the paper itself concedes** (line 90): "our controls cannot yet separate it from soft-label regularisation".
- **Why that concession is not enough.** In a lever-comparison paper this is the result. With the gate $g = \mathbb{1}[p_t(y|x) \ge 0.7]$, the KL term pulls the student towards the teacher's confident probability, which equals the true label softened at T = 2. A label-smoothing run at matched target entropy is about 30 GPU-minutes per seed under the stated budget (10 GPU-hours for 21 runs). The gate modes already exist in `bakd_core.kd_gate`. An ICIP reviewer will ask for this before anything else. An ICCV reviewer will treat its absence as disqualifying.
- **Minimum required.** Run four seeds each of:
  - label smoothing (or a temperature-matched constant soft target);
  - logit-only KD (β = 0);
  - feature-only KD (α = 0);
  - ungated KD.

  Without these, contribution 1 should read "an unablated distillation recipe".
- **Location.** Abstract; line 19; line 90; line 98.

## 2. The held-out evidence ranks the "winning" lever *below* the levers the paper dismisses, and the paper never says so

**Clean held-out sets, Δ vs E0** (`paired_vs_E0` and Table 3):

| Arm | DFD | WildDF | Rank on DFD | Rank on WildDF |
|---|---|---|---|---|
| RES320 | +2.20 [0.68, 3.72] | +5.03 [0.40, 9.65] | 1st | 2nd |
| KD | +0.68 [−0.28, 1.65] | +2.85 [−0.60, 6.31] | 3rd | last |

- **RES320 is the only arm whose interval excludes zero on both clean sets.**
- **KD ranks third on DFD**, behind RES320 and SBI.
- **KD ranks last on WildDF**: DEG +5.88 > RES320 > SBI > BAKD > KD.

**Where KD stands out.**
- **DF40.** This set is flagged as pipeline-confounded (bytes AUROC 0.81). Its *only* reals are the 178 Celeb-DFv2 test reals used in development (log 2026-11-23 lock entry). Its fakes are Celeb-DF-domain.
- **Celeb-DFv2.** Two-thirds of the 3-OOD gain comes from here (+6.8 vs +2.4 and +1.1).
- **Together.** The evidence for KD is concentrated on the Celeb-DF domain.

**Why this matters.**
- **The held-out sets were meant to adjudicate.** The plan locked them precisely to check generalisation beyond the development sets. Line 72's "do not independently confirm the KD gain" is true, but it understates the result: on fresh data, the ranking of levers is reversed.
- **The dismissals rest on the development sets only.** The abstract's "only KD" and the conclusion's "changing the input gives none" survive only by restricting attention to those sets.

**Required.**
- State the reversal explicitly in the Results and the Discussion.
- Remove "changing the input gives none".
- Say in the abstract that on the clean held-out sets no lever is distinguishable from the others with 3–4 seeds.
- Consider presenting the held-out sets as evidence *against* a stable lever ranking rather than as "secondary".

**Location.** Abstract; line 72; line 92 ("Neither removing detail … nor enlarging the input …" is fine; "KD … cheapest lever to keep" presumes KD is the lever worth keeping); line 98.

## 3. The claims are still inconsistent across title, abstract, contributions and conclusion

| Location | Claim about DEG/RES320 | Consistent with data? |
|---|---|---|
| Contribution 2 (line 20) | "do not lower out-of-domain AUROC" | Yes |
| Results (line 70) | "Whether either changes out-of-domain AUROC was not tested" | Yes |
| Discussion (line 92) | "Neither … lowered out-of-domain AUROC" | Yes |
| **Conclusion (line 98)** | **"changing the input gives none"** | **No.** RES320 is +1.50 on 3-OOD (untested), +2.20 on DFD and +5.03 on WildDF (both CIs exclude 0). DEG is −3.91 on DFD and +5.88 on WildDF (both exclude 0). |

Other inconsistencies:
- **H3 verdict row.** Table 1 lists H3 as simply "Refuted", but the FF++ sub-prediction ("RES320 above E0 on FF++") is *confirmed* (+0.81, p = 0.018). Split the row.
- **Abstract vs results on SBI.** The abstract says SBI gives "positive but inconclusive gains". The Discussion's line 92 heading "Why the other levers do not help more" then explains them away as if null. Pick one stance.
- **The intro's novelty claim** (line 15: "no study has tested … whether self-blending … helps a small detector generalise") is contradicted by SBI's own paper (Major 4).

## 4. Missing comparisons any deepfake-detection reviewer will demand

The paper places none of its numbers next to any lightweight detector run under the same, or even a stated comparable, protocol, apart from a single H1 reference. Yet the project has locked published targets (`work/BAKD_eval/targets_lightweight.md`). Against them:

| Model | Params | Protocol | CDF | DFDC | DFDCP | DFD |
|---|---|---|---|---|---|---|
| EfficientNet-b0 [Guo 2024, Tab. I] | 5.3 M | video, 8 fr | 82.77 | 73.57 | – | – |
| SFMFNet [Lv 2025, Tab. 2] | 6.64 M | frame (DeepfakeBench) | 81.11 | 73.07 | **86.03** | 87.81 |
| SBI + EfficientNet-b1 [Shiohara 2022, Tab. 7] | ~7.8 M | video | **91.16** | – | **84.58** | – |
| This paper, best arm (KD) | 2.49 M | video, 32 fr | 84.16 | 74.61 | 77.56 | 88.67 |

- **Against EfficientNet-b0.** The best student only matches this 2024 baseline: +1.4 on CDF and +1.0 on DFDC, with no CI against a published point estimate.
- **Against SBI-b1 and SFMFNet.** The best student is ~7 points behind SBI-b1 on CDF and ~7–8.5 behind both on DFDCP. The SFMFNet comparison crosses frame and video level, which is exactly why a frame-level table is needed.
- **The baseline is weak.** H1 is refuted: E0 is 5.4 below EfficientNet-b0 on CDF. Gains measured over a weak baseline are known to shrink or vanish over a strong one. The KD gain may partly be recovering what a better recipe already gets.
- **The SBI comparison is misleading.** Line 92 says the official SBI detector "uses a much larger EfficientNet-B4 backbone". That is true of the released checkpoint, but the same paper's Table 7 reports SBI on EfficientNet-b1 (~7.8 M, about 3× this student) at 91.16 CDF / 84.58 DFDCP. Their SBI reaches 81.62 / 75.77. A ~10-point gap at comparable scale points to the re-implementation or the pipeline, not to "SBI repeats a lesson the baseline already knows". The H5-based mechanism story (line 92) therefore explains a result that may be an implementation artefact. The intro's novelty claim also needs revision, since SBI has been tested on a sub-10 M backbone.

**Missing baselines a reviewer will list.**
- **Same-protocol lightweight detectors.** EfficientNet-b0, and SFMFNet or LDFnet where code exists, retrained in this pipeline.
- **A frame-level AUROC table under DeepfakeBench conventions** (yan-2023), so that readers can place the numbers.
- **Official SBI code** on MobileNetV4-S, or at minimum on EfficientNet-b1, to validate the re-implementation.
- **Other KD baselines:**
  - vanilla Hinton logit KD without the gate;
  - KD from a same-domain CNN teacher (e.g. EfficientNet-B4 trained on FF++);
  - an online or "consistent" teacher on the augmented views (the Beyer et al. setting the paper itself cites as stronger);
  - a feature-KD baseline from the KD literature (e.g. CRD/DKD-style).

  The related-work section cites one distillation-for-forgery paper (zhou-2023), and that is an in-dataset study. The "to our knowledge, no study" sentence needs a targeted search of 2023–2026 CLIP-to-small-student forgery-detection work. As written, it is the kind of claim a reviewer refutes with a single citation.
- **The obvious alternative to distilling a CLIP teacher.** Fine-tune or linearly probe a *small* pretrained vision-language backbone (e.g. a MobileCLIP- or TinyCLIP-class model under 10 M parameters) with the GenD recipe. If the lever is "foundation-model knowledge", this is the direct competitor.

## 5. The "pre-registered" label and the deviations paragraph: transparent, but as written they will hurt more than help

**What the deviation paragraph (line 37) discloses.**
- The study began as a method paper on BAKD, and BAKD did not beat KD.
- Hypotheses were frozen *after* an exploratory seed.
- The ±1.5 margin and two of the five arms were chosen after seeing that seed.
- The confirmatory test sets were the development sets.
- The registration is a local, unpublished git commit, "available on request".
- The framing changed after the results.

**How reviewers will read it.** Each item is honest, and the plan's rules were followed. A typical reviewer will instead read:
- **(a)** "pre-registered" in the title as a credibility claim that cannot be verified, because no public timestamp exists;
- **(b)** a post-hoc margin plus post-hoc arms plus reused test sets as forking paths that the label "pre-registered" papers over;
- **(c)** "began as a method paper on BAKD" as a failed method paper repackaged as an empirical study.

At ICIP, (a)–(c) are survivable if the label is softened. At ICCV, (c) combined with the small effect is close to fatal.

**What the paper gets right, and what it should change.** The *content* of the disclosure should stay, because removing it would be worse. What should change:
- **The title and the label.** Drop "Pre-Registered" from the title, or make it verifiable. Push the commit to a public timestamped archive (OSF, or Zenodo with a DOI) before submission and cite it anonymously. If that is impossible, call the protocol "pre-specified" and keep the full disclosure.
- **The scope of the "confirmatory" label.** Say plainly that only the new-seed draw and the decision rules were fixed in advance. The test data and the margin were not.
- **Seed allocation.** Unequal seed allocation is undisclosed as a design choice and biases the headline (Major 6).

## 6. Statistics with n = 3–4: the design cannot deliver the comparative claim it is used for

- **Unequal seeds bias the comparison.** E0, KD and BAKD got 4 seeds; SBI, DEG and RES320 got 3. The 90 % t half-width per unit sd is t(0.95, 3)/√4 = 1.18 for four seeds and t(0.95, 2)/√3 = 1.69 for three, so the three-seed arms' intervals are about 43 % wider. SBI's +1.91 has half-width 1.46. With KD's paired sd (~0.81) and a fourth seed, SBI's lower bound would be about 0.95: still inside the margin, but far closer. Conversely, a three-seed arm needs a point estimate above ~2.9 to clear +1.5. The arms that came from the original method paper received more seeds, and "only KD clears the margin" is partly a property of the allocation. Disclose this and justify it, or add the fourth seed (about 1.5 GPU-hours).
- **The pairing buys little power.** The sd of the paired KD − E0 difference (~0.81, back-computed from the CI) is close to the unpaired value √(0.45² + 0.74²) ≈ 0.87. That implies little correlation between arms within a seed. "Paired by seed" is fine, but it does not tighten the intervals much.
- **The bootstrap adds nothing at the seed level.** The hierarchical bootstrap draws over 4 seeds, which allows only 35 distinct multisets. Its CI ([2.42, 4.48]) is not independent corroboration of the t-interval and should not be presented as one (line 66).
- **The verdict depends on one seed.** It survives the pre-registered exclusion of seed 42 but not its inclusion (+2.69 [1.00, 4.37], line 88). With df = 3 and no way to check normality, one seed decides the verdict. The abstract should carry this sensitivity in one clause.
- **Multiplicity is not the problem.** KD's p = 0.009 survives Bonferroni over three levers (0.027) and over five hypotheses (0.045). Say so, as it is a point in the paper's favour. The real fragility is the seed count, not multiplicity.
- **H1 is reported with the wrong bound.** Table 1 reports one-sided *lower* bounds, but refuting "E0 is above the reference" requires an *upper* bound below the reference. Those are CDF 80.02 vs 82.77 and DFDC 73.25 vs 73.57; the DFDC margin is 0.32 points. Report the upper bounds. Note that the H1 reference is a point estimate from another pipeline with its own unreported variance.
- **H4 intervals are mislabelled.** H4 is described as "one-sided 95 % bounds" but printed as a two-ended interval. Label it as a 90 % interval, or print the single bound.

# Minor Issues

1. **Cohort sizes.** DFDC 4,704 of the 5,000-video test set, and DFDCP 654: state the exclusion rule (face-detection failure?) and whether it differs between real and fake videos. Selective face-detection failure is a known AUROC confound.
2. **DF40 method count.** DF40 has 22 methods in the inventory, but 20 are used. State that deepfacelab and heygen were excluded and why (no CDF-domain frames, per the log). DF40's class balance is also extreme: 178 real vs 12,639 fake units.
3. **Teacher training data.** The GenD teacher's training data must be stated. If it saw DFDC or Celeb-DF, both the teacher column and the KD gain are contaminated. "We did not check" is not acceptable for the sole positive lever.
4. **Latency.** The latency figures (20.3 vs 13.5 ms) need a CPU model, thread count, batch size and runtime.
5. **Training-time cost of KD.** "KD adds nothing at inference, which makes it the cheapest lever" ignores the one-off ~300 M-parameter teacher pass over the training set and the dependence on a released foundation-model detector. State the training-time cost.
6. **Checkpoint selection.** Selection uses FF++ validation AUROC, and the H5 probe uses the same validation reals. The bias is small, but it is a deviation and is disclosed. Fine as is.
7. **Bootstrap draw count.** 2,000 draws over videos and then seeds: state whether frames within a video are resampled, since the AUROC unit is the video.
8. **Exploratory H4 control.** It omits DFDC ("predictions not retrievable"). Either recover them or drop the numbers. A control computed on a different subset from the main test is hard to read.
9. **The trivial-baseline audit.** It uses only file size and area. A JPEG-quantisation-table or resolution-history check would be the stronger confound test for DF40 and WildDF.

# Editorial

- **Template.** ICIP requires the `spconf` template, not `IEEEtran`. This affects the page budget: the paper is already at ~4 pages with three tables.
- **Bibliography.** `almuhaideb-2025` is incomplete ("full title to complete from DOI"). Check author lists and venues in all entries.
- **Code and data availability.** Add a statement. Its absence is a checklist failure at both venues.
- **Table 1.** It is dense. A forest plot of the paired Δs (3-OOD plus the two clean held-out sets, every arm) would make the ranking reversal of Major 2 visible and save space.
- **Phrasing to replace.** "Refuted for KD (beneficial)" is confusing for readers outside pre-registration culture. Add one sentence explaining that H2 was a null hypothesis of no benefit.
- **Precision.** Report BAKD's 3-OOD lower bound to three decimals.

# Methodological Assessment

**ML reproducibility checklist.**

| Item | Status |
|---|---|
| Data, splits, frame sampling | Reported ✓ |
| Cohort exclusions | Missing (minor 1) |
| Hyper-parameters, optimiser, schedule, augmentation | Reported ✓ |
| KD loss and constants | Reported ✓ (provenance "from our pilot protocol" is vague) |
| Seeds and what they control | Reported ✓ (honest about init, SBI bank and teacher cache being fixed) |
| Compute | ✓ (10 GPU-hours, T4) |
| Software versions | ✓ |
| Code / data availability | **Missing** |
| Statistical tests named and justified | ✓ |
| Power / seed-count justification | **Missing**, unequal allocation unexplained |
| Variance sources not covered | Disclosed ✓ |
| Comparison with SOTA under same protocol | **Missing** |

**Pre-registration reporting.**

| Item | Status |
|---|---|
| Hypotheses and decision rules | Reported ✓ |
| Timing relative to data | Disclosed ✓ (after the exploratory seed; dev sets reused) |
| Deviations, pre- and post-result | Disclosed ✓ |
| Public, verifiable registration | **No** |
| Outcome-switching | Framing changed per plan rule, disclosed ✓ |
| Excluded runs | Disclosed (SBI+KD uniform, RES256 on seed 42 only) ✓ |

**Cited-evidence audit (5 citations spot-checked).**

| Citation | Claim in paper | Check | Verdict |
|---|---|---|---|
| guo-2024 | EfficientNet-b0 video CDF 82.77 / DFDC 73.57, 8 frames | Log 2026-11-23: verified against Table I | Supported |
| shiohara-2022 | Released SBI detector uses EfficientNet-B4 (line 92) | True of the release, but the same paper's Table 7 reports SBI on EfficientNet-b1 at CDF 91.16 / DFDCP 84.58 (project targets file) | **Misleading by omission** |
| beyer-2022 | Fixed (pre-computed) teacher is the weakest setting | Consistent with the "patient and consistent" findings | Supported |
| lv-2025 | SFMFNet 6.64 M parameters | Project targets file: 6.64 M / 1.27 GFLOPs | Supported. Its accuracy (frame-level DFDCP 86.03) goes unreported, which matters for Major 4. |
| qin-2024-mobilenetv4 | MobileNetV4-Conv-Small, 0.18 GMACs at 224 px; 2.49 M with binary head | The ImageNet model is ~3.8 M with a 1000-class head; removing ~1.28 M head parameters gives ~2.5 M | Plausible / consistent |

# Falsification Test

**Did the paper apply its own rules?**
- **Verdicts.** Every label in Table 1 follows from the stated rule and the printed interval. H2 was a null hypothesis (no lever exceeds ±1.5) and was honestly declared refuted for KD. H1 and H3 are reported as refuted against the authors' original expectations, and H5 as confirmed. No verdict was massaged. The paper also reports the 5-seed sensitivity that would flip its headline. This is creditable.

**What would falsify the surviving claim** ("cached CLIP-teacher distillation improves cross-dataset AUROC of a lightweight detector beyond 1.5 points")?

| Test | Outcome |
|---|---|
| (a) The gain fails to reappear on data not used in development | **Already happened.** DFD +0.68 [−0.28, 1.65]; WildDF +2.85 [−0.60, 6.31]. On WildDF KD is the weakest arm. |
| (b) The gain disappears with the one additional seed that exists | **Already happened** (+2.69 [1.00, 4.37], inconclusive), with the code-version confound acknowledged. |
| (c) Label smoothing or ungated soft targets reproduce the gain | **Not tested.** |
| (d) A same-protocol EfficientNet-b0 or official-SBI student matches KD | **Not tested.** |

**Assessment.** The claim has survived only the test it was designed to pass: new seeds on the development sets under pre-specified rules. It has failed, or not faced, every test that would establish it as a property of distillation rather than of the development benchmarks, this baseline or this seed set. The honest one-line summary is narrower than the abstract's: "on these three benchmarks, with these four seeds, an unablated cached-teacher KD recipe added ~3.4 AUROC points to a weak 2.5 M baseline; nothing generalised measurably beyond them." That is a legitimate workshop finding, and a thin conference contribution.

# Scores

**CORE-B signal-processing venue (ICIP-class; 4 + 1 pages; scale 1–10 / reject–accept).**
- **Score: 4/10, weak reject** (borderline at best).
- **For:**
  - unusually rigorous protocol for the venue;
  - multi-seed paired statistics;
  - hash-locked held-out sets;
  - candid deviations;
  - correct numbers;
  - a practically relevant setting (2.5 M parameters, 0.18 GMACs).

  ICIP accepts empirical and negative studies.
- **Against:**
  - one architecture and one teacher;
  - an unablated positive result (Major 1);
  - held-out evidence that reverses the ranking (Major 2);
  - no same-protocol or SOTA comparison, with a best student that only matches a 2024 EfficientNet-b0 and is ~7–8 points behind SBI-b1/SFMFNet on CDF/DFDCP (Major 4);
  - a conclusion that contradicts the data (Major 3).
- **Path to 6/10 (weak accept)** with ~10 more GPU-hours:
  - a label-smoothing / logit-only / ungated KD control on 4 seeds;
  - a fourth seed for SBI, DEG and RES320;
  - a same-pipeline EfficientNet-b0 row;
  - a frame-level table with SFMFNet;
  - a fixed conclusion;
  - a public timestamp for the pre-registration, or the softer label "pre-specified".

**CORE-A\* vision venue (ICCV-class; scale 1–10).**
- **Score: 2/10, reject** (ICCV 6-point scale: 1–2, reject / weak reject).
- **Why.** ICCV expects either a new method with state-of-the-art results or an analysis whose conclusions generalise across architectures, teachers and benchmarks. This paper offers neither:
  - **no new method.** BAKD, the original method, adds nothing over KD.
  - **one backbone, one teacher, one training set.**
  - **an effect of ~3 points that is not reproduced on held-out data and not attributed to its mechanism.**
  - **absolute numbers well below published lightweight detectors.**
- **What reviewers will do with the disclosures.** They will read the pre-registration disclosures, especially "began as a method paper on BAKD", as confirming a repackaged negative result.
- **What a resubmission would need to be competitive:**
  - at least 3 student architectures and at least 2 teachers;
  - a DeepfakeBench-protocol comparison table;
  - full KD ablations;
  - multi-dataset training or newer test sets (DF40 with clean reals, Deepfake-Eval-2024);
  - a mechanism result explaining *why* held-out rankings differ from development rankings.

  Rigour alone does not carry an A\* paper.

**Venue recommendation.** Retarget to an ICIP/ICASSP-class venue or a workshop on forensics, reproducibility or negative results (e.g. a CVPR/ICCV workshop on media forensics), after the Major 1–3 fixes. Do not submit to an A\* main track in this form.
