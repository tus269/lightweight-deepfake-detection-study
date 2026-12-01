---
title: "Adversarial Review, Round 3 — Does Foundation-Model Distillation Make Lightweight Deepfake Detectors Generalize? A Matched Study"
reviewer: "Reviewer 2 (adversarial subagent)"
role: adversarial
round: 3
date: 2026-12-01
manuscript: output/paper/icip/main.qmd (rendered main.pdf, 6 pages; HEAD bff69d9)
reporting_standard: ML reproducibility checklist + pre-registration fidelity
---

# Summary

**Recommendation:** borderline, weak reject as submitted. It would be a weak accept if Major 1 and Major 2 are fixed in the text. Fixing them needs one cheap experiment (about 1.5 T4-hours) or a substantially more cautious abstract.
**Score:** 5/10. **Confidence:** 4/5. I checked every number in Tables 1, 3, 4 and 5, the Fig. 3a labels, and all CIs quoted in Sections 4.1 to 4.4 against the result files.

The paper trains a MobileNetV4-Conv-Small detector on FF++ c23. It compares, under pre-registered hypotheses, distillation from a frozen GenD CLIP ViT-L/14 detector (KD) with SBI, a blending-aware KD variant (BAKD), degradation augmentation and 320 px inputs. KD is the only registered lever whose 90% CI on the mean video AUROC over CDF, DFDC and DFDCP lies above the ±1.5 margin (+3.41 [2.46, 4.37]). Post-hoc controls attribute the gain to the logit term. On independent cohorts (DFD, WildDeepfake, UADFV) the gain is not reliable.

The reporting is unusually honest: verdict table, caveats in the abstract, DF40 confound audit. Every number I checked matches the files (see Methodological Assessment).

My concern is with what the evidence licenses. The headline gain is (a) measured against a baseline that dropped 3.7 points when the training code changed, at the same seed, while KD did not move; (b) concentrated on the one benchmark exposed to teacher model selection; and (c) not replicated on the second backbone the authors themselves ran. Together these make "distillation helps a lightweight detector" a weaker claim than the abstract and contributions imply. As a contribution, an empirical study with one corpus, one teacher and one student, whose positive finding is plain logit KD, is thin for ICIP unless the negative and diagnostic content is made the main point.

# Major Issues

**1. The pilot-versus-confirmatory baseline drop is misdescribed, and it undercuts the headline gain (Section 4.1, paragraph 2; Abstract; Limitations).**
Section 4.1 says the cause could not be identified "or separate[d] from seed variance". The data contradict the second half of that sentence:
- **Same seed, two codes.** Seed 42 was retrained under both code versions (rerun42_tables.md). E0 went from 78.54 to 74.85 (−3.70), while KD went from 78.33 to 78.46 (+0.13).
- **Runs are reproducible.** The KD rerun reproduces to 0.13 points, so run-to-run nondeterminism under a fixed seed is small.
- **The drop is far outside seed variation.** The between-seed SD of confirmatory E0 on 3-OOD is 0.45 (tables.md). The drop is about 8 SDs.
- **The pre-specified reading says code effect.** Addendum 2's own rule (E0-cur − E0-old ≤ −1.5 → "the earlier code favoured seed-42 E0 (code-version effect)") gives "code-version effect". The paper does not report that pre-specified reading.
- **The held-out cohorts show the same pattern.** Seed-42 legacy E0 scores 74.0 on WildDeepfake against a confirmatory mean of 67.25. On DFD the figures are 89.1 against 88.0 (heldout_results.json, per_arm_confirmatory.*.seed42).

The more natural reading is that the final pipeline contains a change that hurts the plain-BCE baseline but not the distilled student. Under the pilot code, KD − E0 = −0.21. The same-pipeline EfficientNet-B0 baseline (78.80) is almost exactly the pilot MobileNetV4 baseline (78.54). That raises a second possibility: a correctly working MobileNetV4 baseline may already be at "EfficientNet-B0 level". If so, the Section 4.3 claim that "distillation buys EfficientNet-B0-level development accuracy at MobileNetV4 cost" would not hold.

**Required:**
- (a) Replace "seed variance" with what Addendum 2 pre-specified: a code-version effect of unknown cause that affects E0 but not KD.
- (b) Either diff the legacy code against code a8a43503 and name the change, or retrain E0 under the pilot code on the confirmatory seeds and report KD − E0-old. That is four runs of about 23 minutes each. If E0-old reaches about 78.5 across seeds, the headline result is gone.
- (c) Without (b), the abstract should say that the gain is measured against a baseline that is 3.7 points below the pilot pipeline's baseline at the same seed. "Part of it may stem from" understates this.

**2. The KD gain does not replicate on the second backbone, and the abstract and contributions omit this (Abstract; Introduction contributions; Section 4.3; Conclusion).**
The authors registered EfficientNet-B0 + KD before running it, to test whether the gain carries over (Addendum 1, revision 1). It does not:
- **3-OOD:** +0.33 [−0.32, 0.98], within the margin.
- **CDF:** KD lowers it, −1.77 [−2.70, −0.84] (addendum_results.json, second_backbone).

So the effect is backbone-specific. On the backbone where it appears, it is entangled with Major 1. On the backbone where it does not appear, CDF, the benchmark that carries the MobileNetV4 gain, moves the wrong way. That argues against the "teacher knowledge about CDF transfers" reading. Section 4.3 reports these numbers, but the abstract, the second contribution bullet and the Conclusion present KD as a general recipe ("worth trying for a lightweight detector").

**Required:** state the failed replication in the abstract and the contributions, and frame the finding as specific to MobileNetV4 under this pipeline.

**3. The comparison with DeepfakeBench is a protocol artefact and should not appear in the abstract (Abstract; Contribution 2; Section 3.4; Table 2; Fig. 2).**
"On par with the best heavier Xception-based detectors" rests on three weak supports:
- **The margin is negligible.** It is a frame-level difference of +0.17 against UCF, well below the authors' own seed SD of 0.62.
- **Checkpoint selection and sampling differ.** The DeepfakeBench numbers come from different checkpoint selection and frame sampling.
- **The pipeline, not KD, explains the standing.** The same-pipeline EfficientNet-B0 without any teacher beats every DeepfakeBench row (75.80 against 74.37 for UCF). The plain MobileNetV4 baseline sits only 0.73 below the plain Xception row, with eight times fewer parameters. So the pipeline places all lightweight models favourably, and the comparison says little about KD.

Row selection is also convenient:
- **The most relevant comparator is missing.** Restricting the table to Xception and EfficientNet-B4 backbones leaves out SFMFNet, a 6.6M-parameter lightweight model (CDF 81.11, DFDCP 86.03, DFDC 73.07 by its own protocol). It appears only as a clause in the text.
- **Stronger detectors are absent.** SBI-, CLIP- and later DeepfakeBench detectors are not in the table, although they are the comparison an edge-deployment reader cares about.

The abstract also mixes levels: this claim is frame-level, while the rest of the abstract is video-level.

**Required:** remove the claim from the abstract and the contribution bullet, or qualify it as "under a different protocol, indicative only". Add SFMFNet to Table 2 and Fig. 2 with a protocol flag.

**4. The equivalence rule is applied post hoc to H3 levers, which inflates "the only lever" (Abstract; Contribution 1; Section 4.1; Conclusion).**
H2's equivalence test (±1.5, TOST) was registered for SBI, KD and BAKD only. Degradation and 320 px were registered under H3, a one-sided "lower than E0" test, and H3 is refuted. Section 4.1 and Contribution 1 nonetheless call 320 px and Degradation "inconclusive" against the margin. That is an equivalence reading the plan never specified for them.

This matters for the sentence "distillation is the only lever whose gain clears the margin", for three reasons:
- **Only three registered levers were eligible.** One of them, BAKD, misses by 0.0001 (lower bound 1.4999).
- **The KD/BAKD split is not meaningful.** The difference between KD and BAKD (+0.91) is not tested.
- **Other models also clear the margin.** Post-hoc arms do (logit-only, ungated, EfficientNet-B0 +3.43 [3.15, 3.71]).

**Required:**
- Say "the only one of the three levers registered under H2".
- Label the margin reading for Degradation and 320 px as post hoc.
- Acknowledge that the KD-versus-BAKD distinction rests on the fourth decimal.

**5. The statistical treatment supports verdicts but not the mechanistic conclusions drawn from it (Sections 3.3, 4.2 and 4.4).**
- (a) **Test-set sampling uncertainty is missing.** Every interval is a seed-level t-interval with df of 2 or 3, which treats the 518-video CDF test set (178 real) as fixed. The hierarchical seed→video bootstrap is computed in tables.md (KD [2.42, 4.48]; BAKD [1.30, 3.64]) but not reported. For a gain "concentrated on CDF", video sampling uncertainty is the relevant uncertainty.
- (b) **Uncorrected post-hoc intervals drive recommendations.** About 40 post-hoc intervals are uncorrected. That is acknowledged, but they still produce a prescriptive recommendation ("We therefore recommend plain logit distillation") and a negative transfer claim on WildDeepfake ("the logit-only conclusion does not transfer"). The latter rests on un-intervalled differences of 0.48 points between ablations (Table 4: feature-only 71.36 against logit-only 70.88). Logit-only also beats the registered loss there (70.88 against 70.11). The WildDeepfake intervals for KD-logit (+3.63 [0.74, 6.52]) and KD-feat (+4.11 [1.46, 6.76]) overlap almost entirely.
- (c) **The margin and levers came from the development sets.** The pilot fixed them after scoring on CDF, DFDC and DFDCP, so the development benchmarks are not out-of-distribution for the design. The label "3-OOD" overstates their status.
- (d) **Inconclusive verdicts were nearly guaranteed.** With n = 3 and df = 2, the 90% interval half-width for SBI is ±1.46 even for a lever with SD 0.87. Most "inconclusive" verdicts were therefore close to certain by design. The paper should say so rather than present them as findings.
- (e) **The plan's "no seeds added after seeing results" rule was broken.** The fourth seeds and the seed-42 rerun break it. Both are labelled post hoc, which is correct. Yet the five-seed +3.45 [2.78, 4.13] appears in Section 4.1 as reassurance, and Fig. 3b and the +5.73 Degradation figure in Section 4.4 use the post-hoc fourth seed. The registered three-seed value is +5.88 [1.06, 10.69].
- (f) **H4 uses thresholds chosen on test labels.** The H4 rates use EER thresholds set on test labels (h4h5.json note). This should be stated where H4 is reported.

**6. The prespecification cannot be verified, and the code is not available (Section 3.3).**
"Prespecified" is the paper's main methodological selling point. But the registration is only described as "a version-controlled commit". Reviewers cannot inspect the plan, the addenda, or the frozen hash locks. An anonymised, time-stamped copy should be linked (for example an anonymous OSF or anonymous-repository link). The same applies to code and the teacher cache.

Without these, a reviewer must take the following on trust:
- the H1–H5 rules;
- the Addendum 2 reading rule (see Major 1);
- the claim that the held-out frame lists were "hash-locked before training".

# Minor Issues

1. **Section 4.1, last sentence:** "consistent with SBI adding little" conflicts with Table 3. SBI is the second-best registered lever (+1.91 [0.45, 3.37], excluding zero) and adds +4.2 on CDF. H5 shows that the baseline separates the blends. It does not show that SBI adds little.
2. **Section 4.4:** "+Degradation leads on WildDeepfake" is reported, but Degradation is also the only lever that clears the margin on UADFV (+5.42 [2.17, 8.68], fresh_tables.md). The UADFV half of Fig. 3b shows it, but the text does not mention it. On the independent cohorts that are not near-domain, Degradation, not KD, has the strongest evidence. That bears directly on the title question and should be stated.
3. **Section 4.3:** "At frame level it trails EfficientNet-B0 by 1.26 points, and on WildDeepfake by 4.35". The WildDeepfake figure is video-level (Table 4). Say so.
4. **Section 4.3:** "Our EfficientNet-B0 reaches the published CDF reference (82.51% … vs. 82.77%)". It is 0.26 below, at a different frame count. Use "approaches".
5. **Table 1, H4 row:** "cut … by ≤2 pp" reverses the registered phrasing ("not lower than E0 by more than 2 pp, one-sided"). Readers will misread "refuted". Write "reduce by no more than 2 pp".
6. **Fig. 3 caption:** "four seeds" holds only because the post-hoc fourth seed is included for SBI, Degradation and 320 px. Say so, consistent with "verdicts use only the registered seeds".
7. **Addendum 1, analysis 5, is missing:** the slope of rate change against AUROC change across arms is not reported. The Section 4.2 sentence about EfficientNet-B0 (2.53) is a one-point stand-in for it.
8. **Section 3.2:** the class weights of the "class-weighted BCE" are not given. Also not given: the BAKD gate down-weighting factor and the SBI blend parameters. Each needs one clause for reproducibility.
9. **Table 2:** FWA is cited to DeepfakeBench rather than to the original paper by Li and Lyu (CVPRW 2019).
10. **Fig. 1 shows an identifiable real face** from FF++ (video 000). Check that the FF++ terms of use permit reproduction in a publication, or blur or replace the image. This is not a double-blind problem, but camera-ready reviewers sometimes flag it.
11. **Double-blind, low risk:** the PDF and figure metadata carry the creation time-zone offset `+07:00`. Strip it (for example with `\hypersetup{pdfcreationdate=…}` or `qpdf`). No author names, hashes, "Colab", Drive paths or URLs appear in the PDF text (checked).
12. **Section 3.1:** "UADFV … was added after training" is accurate, but Addendum 3 pre-specified its reading rule before scoring. Say so; it strengthens the "too small to decide" statement.

# Editorial

- **Naming:** "3-OOD" suggests out-of-distribution, but the pilot used these sets for design. Consider "Dev-3" or "development mean".
- **Section 3.3 places a measurement protocol** (latency) inside the statistical protocol paragraph. Move it to Section 4.3 or the Table 5 caption.
- **Abstract:** "Contrary to our registered expectation" should name the expectation once ("of no lever exceeding ±1.5 points").
- **Table 3:** the 1.4999 footnote is good practice. Add one equally short note that DEG and RES320 have three registered seeds.
- **References:** [13] has no pages and [11] no volume or issue. The bib key `guo-2024` has year 2026 (invisible in print, but untidy).
- **Layout:** within limits. Content ends at the top of page 5, references run onto page 6, and the 6th page holds only references.

# Methodological Assessment

**Reporting standard: ML reproducibility checklist and pre-registration fidelity**

| Item | Status |
|---|---|
| Hypotheses, rules and verdicts reported in full (H1–H5) | Yes (Table 1). Numbers match tables.md and h4h5.json |
| Confirmatory and exploratory runs separated | Mostly. Two exceptions: the H3 levers get an H2-style reading (Major 4), and post-hoc seeds are used in text and figures (Major 5e) |
| Deviations from addenda reported | **No.** The Addendum 2 reading rule ("code-version effect") is not reported (Major 1) |
| Seeds, variance and CIs | Seed-level t-intervals only. Bootstrap computed but not reported (Major 5a) |
| Multiplicity | Pre-registered tests are fine (Holm for H3). About 40 post-hoc intervals are uncorrected; acknowledged, but used prescriptively (Major 5b) |
| Equivalence testing | TOST at 90% CI correctly applied to the registered H2 levers. Power with df 2–3 is not discussed (Major 5d) |
| Compute and latency | Two sessions, both reported. The ratio is defined per Addendum 3 rule 2, and "3–4×" complies (ONNX median ratios 3.98 and 4.04; Torch 2.54 and 2.46) |
| Code, data and pre-registration availability | Not provided or linked (Major 6) |
| Data leakage | Disclosed for CDF (teacher model selection) and for DF40 (shares the CDF real videos). The file-size audit is a good practice |

**Numbers verified against the files:**
- **Table 3:** all cells (tables.md).
- **Table 1:** all cells (tables.md, h4h5.json).
- **Table 4:** 3-OOD = E0 + Δ for every arm (addendum_results.json), and the DFD and UADFV columns (heldout_results.json, fresh_tables.md).
- **Table 5:** both latency files. Ratios 2.54/2.46, 3.98/4.04 and 1.53/1.52.
- **Fig. 3a:** labels +3.41, +3.07, +0.92, +3.90, +1.14 and +0.33.
- **Section 4.1:**
  - DFDC+DFDCP gain +1.73 [0.53, 2.94], recomputed from per-seed values.
  - Pilot −0.21 and rerun +3.62; five-seed +3.45 [2.78, 4.13].
- **Section 4.2:** KD − LS +2.27 [0.66, 3.88]; H4 for EfficientNet-B0 −2.53; "about a fifth" = 3.41/15.66 = 0.22.
- **Section 4.3:** KD − EfficientNet-B0 −0.02 [−1.13, 1.09], recomputed; −1.77 and +2.84; frame-level 1.26 and WildDeepfake 4.35; 48% of GMACs.
- **Section 4.4:**
  - DF40 +9.31 and +15.31; byte AUROC 0.81 and range 0.59–0.73 over the six unflagged methods; DFD 0.49.
  - E0 mean on the unflagged DF40 methods 0.446.
  - Teacher margins over the student: 8.07, 19.08 and 8.84.
- **No numerical errors found.**

**Cited Evidence Audit (5 citations):**

| Citation | Claim in paper | Check | Verdict |
|---|---|---|---|
| [26] Beyer et al., CVPR 2022 | KD works best when teacher and student see consistent views | Core thesis of "patient and consistent" | Supported |
| [27] Yuan et al., CVPR 2020 | Part of KD's benefit can be matched by label smoothing | The paper's central argument (KD as learned label-smoothing regularisation) | Supported |
| [9] Yermakov et al., WACV 2026 (GenD) | CLIP ViT-L/14 tuned with alignment and uniformity losses; model selection used Celeb-DF++ | Bib metadata verified (DOI). Addendum 3 records validation on Celeb-DF++, DeepSpeak and FFIW splits. Note that GenD tunes only the LayerNorm parameters, so "tunes" is loose but not wrong | Supported |
| [21] Guo et al., TPAMI 2026 | EfficientNet-B0 at CDF 82.77 / DFDC 73.57, video level, 8 frames | Bib annote records Table I verified (SL-1K pretraining) | Supported. The pretraining difference (SL-1K against the authors' IN-1k) is not mentioned. Add it, because it partly explains H1 |
| [13] Lv et al., PRCV 2025 (SFMFNet) | "reports higher scores under its own protocol" | Bib annote: CDF 81.11, DFDCP 86.03, DFDC 73.07, 6.64M parameters | Supported, but the omission from Table 2 is selective (Major 3) |

# Falsification Test

**Did the authors engage the pre-registered hypotheses honestly?** Largely yes.
- **Refutations reported plainly.** H1, H2 (for KD), H3 and H4 (for KD) are reported as refuted, including the refutation of the authors' own expectation and the failure of their proposed BAKD.
- **The knife-edge BAKD bound is footnoted** rather than rounded into a win.
- **The DF40 confound is reported symmetrically.**

Three fidelity problems remain:
1. **The Addendum 2 reading rule.** Its result (a code-version effect) was replaced by a weaker phrase ("seed variance") that the data contradict (Major 1).
2. **The equivalence rule was extended** to levers registered under a different test (Major 4).
3. **A post-hoc seed is used** in text and figure values while the paper says verdicts use only the registered seeds (Major 5e).

**What would falsify the headline claim, and is it cheap?** Yes, it is cheap. The claim is that KD improves the development-benchmark AUROC of MobileNetV4 beyond ±1.5 points. The test is to retrain E0 under the pilot (legacy) code on seeds 123, 456, 789 and 2026, about 1.5 T4-hours. Outcomes:
- **If E0-old − E0-cur ≈ +3.7 on average**, the confirmatory gain is a baseline artefact. The paper would then become a clean negative result, which is arguably more valuable for ICIP.
- **If E0-old ≈ E0-cur**, seed 42 was an outlier under the old code, and the headline stands, much more firmly than now.

Either outcome improves the paper. Without the experiment, the strongest claim the evidence supports is: "under our final pipeline, logit distillation raised MobileNetV4's development AUROC by about 3.4 points, mostly on Celeb-DF; the same gain was absent on EfficientNet-B0, under an earlier pipeline version at one seed, and on independent cohorts."

**Is the contribution enough for ICIP?** As a methods paper, no: plain logit KD from a published detector, and the proposed BAKD does not beat it. As a negative or empirical study, possibly, but only if it leans into what is actually new:
- the matched, prespecified protocol;
- the evidence that development-benchmark gains for lightweight detectors are fragile (sensitive to the code version, the backbone and the benchmark);
- the finding that independent cohorts reorder the levers;
- the DF40 file-size confound.

The current framing (title, abstract, contributions) still leads with the positive KD result. That is the weakest-supported part of the paper.
