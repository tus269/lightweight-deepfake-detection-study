---
title: "Constructive review: Foundation-Model Distillation Improves Cross-Dataset Generalization of a Lightweight Deepfake Detector"
reviewer: "peer-reviewer subagent (constructive)"
role: constructive
date: 2026-11-24
manuscript: output/paper/main.qmd (4-page short version; context from output/paper/main.full-2026-11-24.qmd)
reporting_standard: "Computational reproducibility audit + NeurIPS-style ML reproducibility checklist (data, splits, hyper-parameters, seeds, statistics, compute) + pre-registration reporting (hypotheses, deviations, verdict rules)"
---

# Summary

The paper compares five training levers (SBI, cached GenD-CLIP distillation KD, SBI+KD "BAKD", degradation augmentation DEG, 320 px input RES320) for a 2.49 M-parameter MobileNetV4-Conv-Small trained on FF++ c23. It uses pre-registered hypotheses H1–H5, 3–4 new seeds per arm, paired statistics and three hash-locked held-out sets. The headline result is that KD gives a seed-paired +3.41 AUROC-point gain on the Celeb-DFv2/DFDC/DFDCP mean (90 % CI [2.46, 4.37]), wholly above the pre-registered +1.5 margin. The other levers are inconclusive or null, and E0 already separates SBI from real (H5).

This is an honest, unusually well-controlled small study. The pre-registration, the write-once held-out lock and the pipeline-confound audit are real strengths, and an ICIP/ICASSP audience will value them. Every number I could check against the held-out JSON and the plan's verdict rules is correct (see Methodological Assessment). The weakest point is also the most important one. The title and abstract claim *cross-dataset generalization* for KD. The confirmatory evidence for that claim comes from the same three test sets the exploratory seed was developed on. On the two clean held-out sets, KD's gains are small and their intervals include zero. Most of what follows is about making that central claim match its evidence, and making the pre-registration verifiable from outside.

# Major Issues

## 1. The generalization claim rests on the development test sets; the held-out evidence for KD is weak and should shape the framing

- **Why it matters.** The research log (2026-11-23, "scope") says that "confirmatory" means new seeds on the *same four test sets* that seed 42 was explored on, and that the ±1.5 margin was fixed after seeing the seed-42 deltas. It also records: "To be stated in the paper". Neither the short nor the full version states it. The held-out sets are the only test of generalization beyond those sets. There, KD − E0 is +0.68 [−0.28, 1.65] on DFD and +2.85 [−0.60, 6.31] on WildDeepfake: both intervals include zero. On WildDeepfake, DEG (+5.88 [1.06, 10.69]) and RES320 (+5.03 [0.40, 9.65]) are the only arms whose intervals exclude zero. KD's only clear held-out gain is on DF40, which the paper itself flags as pipeline-confounded and which reuses the Celeb-DFv2 test reals. A signal-processing reviewer who reads Table 3 next to the title will notice this.
- **Location.** Title; Abstract sentences 3–4; Contribution bullet 1 (Sec. 1); "Held-out sets (descriptive)" paragraph (Sec. 3); Conclusion sentence 1.
- **Suggested resolution.**
  1. Add one sentence to Method/Evaluation: the confirmatory seeds were evaluated on the same test sets used during exploration; the margin and the DEG/RES320 arms were chosen after seed 42; generalization beyond these sets rests on the held-out analysis.
  2. Qualify the title/abstract claim, e.g. "...improves out-of-domain AUROC of a lightweight detector on three benchmark sets", or keep the title and add a clause in the abstract: "On three held-out sets locked before training, KD's gains are positive but not resolved (DFD +0.7, WildDeepfake +2.9 points)".
  3. In the held-out paragraph, state plainly that the held-out sets do not independently confirm the KD gain, and that DEG/RES320 show the clearest WildDeepfake gains, which is the opposite of their 3-OOD pattern. This is an interesting finding in its own right: lever rankings are not stable across target sets.

  This makes the paper more credible, not weaker. The pre-registered result stands on its own terms.

## 2. Pre-registration reporting is incomplete: no external timestamp, no deviations statement, undisclosed post-hoc choices

- **Why it matters.** "Pre-registered" is the paper's main methodological selling point (Contribution 3). The plan, however, is time-stamped only by a local git commit and tag (`3d53a08`, `prereg-paper-run-2026-11-23`; log says "no remote push"), so a reviewer cannot verify it. The log records several deviations and interpretations that the paper does not mention:
  - the 8-frame variant is derived from the ≤32 scored frames rather than re-sampled;
  - the H5 protocol deviates from D1 (SBI bank variant 0 with bank_seed 7; FF++ val reals that were also used for checkpoint selection; GPU 256→224 resize). The paper nevertheless writes "Under protocol D1";
  - the H2 reading (CI entirely beyond a margin ⇒ refuted, straddling ⇒ inconclusive) and the H3 reading (OOD pass + FF++ not significant ⇒ inconclusive);
  - the DF40 source change and the pipeline-confound audit, both added after sign-off but before any scoring;
  - the held-out analysis-rule addendum;
  - the failure policy.

  The log also lists two limitations as "must be stated in the paper" (2026-11-23): seeds vary only the training trajectory, so CIs are conditional on the fixed ImageNet init, SBI bank and teacher cache; and DEG/RES were selected from seed-42 results. Only "the SBI bank is fixed" survives in Method.
- **Location.** Sec. 2 "Evaluation and statistics"; Sec. 3 "Run integrity"; Sec. 4 "Limitations"; H5 paragraph ("Under protocol D1").
- **Suggested resolution.**
  1. Before submission, deposit the plan (with its hash) on OSF or in an anonymised repository or Zenodo record with a public timestamp, and cite it. If that is not possible, write "internally time-stamped (git commit hash)" instead of implying external registration.
  2. Add a compact "Deviations" sentence or footnote (about 60 words): 8-frame derivation; H5 protocol differences; DF40 source and confound audit added before scoring; verdict-reading conventions.
  3. Replace "Under protocol D1" with "with a fixed SBI variant of the FF++ validation reals (both classes JPEG Q75)".
  4. Add to Limitations: "CIs reflect training-trajectory variance only (fixed initialisation, SBI bank and teacher cache); DEG and RES320 were selected after the exploratory seed."

## 3. The H4 "mechanism" check cannot separate transfer from a generally better student

- **Why it matters.** The share of OOD videos that are "student wrong, teacher right" falls whenever the student makes fewer errors for *any* reason. With a strong teacher (~85–90 % correct), an AUROC gain of ~3 points should lower that share by roughly the observed 2–3 points even if the student's errors are independent of the teacher's. The KD−E0 drop of 2.79 points is therefore what one would expect from the AUROC gain alone. The paper calls it "If KD transfers knowledge..." evidence. The log shows that the pipeline already computes non-pre-registered secondary H4 outputs: P(student wrong | teacher right), and the excess over independence. A non-distilled control is also already available: SBI, DEG and RES320 have predictions on the same videos.
- **Location.** Sec. 3 "H5 and H4: mechanism checks"; Contribution bullet 1 ("reduces the videos that the student gets wrong and the teacher gets right"); Abstract sentence 5; Discussion "Distillation helps, but only partly".
- **Suggested resolution.** Keep the pre-registered verdict as is, and add one of the following as a clearly labelled secondary analysis:
  - (a) the same H4 share for SBI, DEG and RES320. If KD's reduction exceeds what equally accurate non-distilled arms achieve, that is transfer-specific evidence;
  - (b) the excess-over-independence statistic for E0 versus KD.

  If neither fits, soften the wording to "consistent with" and drop the H4 claim from the abstract.
- **Related point.** The teacher OOD AUROCs used for "closes 39 %, 16 %, 7 % of the gap" (94.9/87.5/90.9) come from an earlier diagnostic run. The log (2026-11-23, final pre-run review) says the paper run scored `GenD_teacher` on all four test sets, so confirmatory-run teacher numbers exist. Use them and remove one "exploratory" caveat.

## 4. Alternative explanations for the KD gain are not discussed

- **Why it matters.** The confident-correct gate (p_t(y|x) ≥ 0.7, T = 2) makes the logit term close to label smoothing toward the true label, and the β-weighted CLIP-feature cosine term is a separate representational regulariser. Without an α/β ablation or a label-smoothing control, the paper cannot say which part produces the +3.41. An IEEE reviewer will also ask how T, α, β, the 0.7 gate and the 1280→1024 projector were chosen. If they were tuned on seed-42 OOD numbers, that is another post-hoc choice that should be disclosed (see Issue 2).
- **Location.** Sec. 2 "Levers" (KD); Sec. 4 "Distillation helps, but only partly"; Limitations.
- **Suggested resolution.** State where the KD hyper-parameters came from (pilot, prior work, or fixed a priori). Add one Limitations sentence: "We did not ablate the logit and feature terms, so the gain may partly reflect soft-label regularisation rather than teacher-specific knowledge." If compute allows a 3-seed exploratory α = 0 (feature-only) or label-smoothing arm, report it as exploratory. It would directly support the title's mechanism.

## 5. "One seed was not enough" (Contribution 3) is confounded by the code version, and the evidence could come from confirmatory data instead

- **Why it matters.** The paper itself says seed 42 "was also trained with an earlier code version that we could not verify, so we cannot attribute the gap to seed variance alone". The reversal is therefore not clean evidence about single-seed evaluation. The "about seven standard deviations" statistic also uses an SD estimated from four seeds, which makes it fragile and invites a skeptical reading. It may suggest that the code version, not the seed, explains the gap.
- **Location.** Abstract last sentence; Contribution bullet 3; Discussion "One seed was not enough"; H1 paragraph ("about three standard deviations").
- **Suggested resolution.** Support the claim with the confirmatory data, where code and environment are fixed. For each confirmatory seed alone, report the single-seed KD−E0, SBI−E0 and DEG−E0 deltas, or the fraction of single seeds whose naive verdict matches the multi-seed verdict. The held-out JSON already shows large per-seed spread: for example, KD−E0 on WildDeepfake is +4.31, +6.28, +0.23 and +0.59 across the four seeds. One small inline sentence or a column in Table 2 would do. Drop "seven standard deviations", or replace it with the raw gap (3.2 points on 3-OOD).

## 6. Held-out reporting departs from the pre-registered addendum in two places

- **Why it matters.**
  1. The addendum (log 2026-11-23) fixes "DF40 summary = unweighted mean over methods … pooled DF40 AUROC reference only". Table 3 reports the pooled AUROC instead: E0 58.75, KD +9.43, DEG +9.98. The method means in the JSON are E0 59.12, KD +9.31 [5.82, 12.80], BAKD +8.33 [5.69, 10.98], DEG +9.76 [6.04, 13.48], SBI +5.36 [0.44, 10.27] and RES320 +2.78 [−2.83, 8.40]. The conclusions do not change, but this deviates from the rule.
  2. "On DFD, KD, BAKD and SBI stay within the margin." Under the paper's own H2 reading, equivalence requires the whole 90 % CI inside ±1.5. All three intervals cross +1.5 (KD up to 1.65, BAKD 1.75, SBI 2.44), and the JSON flags `within_1p5: false` for each. The correct reading is "point estimates within the margin; intervals unresolved".
- **Location.** Table 3 (DF40 column and caption); "Held-out sets (descriptive)" paragraph, sentence 3.
- **Suggested resolution.** Switch the DF40 column to the method mean (or report both, and label which one is pre-registered). Reword the DFD sentence to: "on DFD only DEG (−3.91) and RES320 (+2.20) have intervals excluding zero; the other arms' point estimates are within ±1.5 but their intervals are unresolved".

# Minor Issues

1. **Table 2 vs paired deltas.** For the 3-seed arms, the table means do not reproduce the reported paired Δ. For example, SBI 77.11 − 75.37 = 1.74 in the table, but Δ is +1.91; DEG gives −0.14 versus Δ +0.04; RES320 gives 1.33 versus Δ +1.50. The reason is that E0 is averaged over 4 seeds but paired over 3. Add a caption note, or add a "Δ 3-OOD (paired)" column.
2. **Paired and unpaired numbers are mixed.** "+4.2 on Celeb-DFv2, −0.7 on DFDCP" (Discussion) and "+6.8 / +2.4 / +1.1" (H2 paragraph) are unpaired mean differences. State this, or use paired values.
3. **TOST p = 0.991** (H2 paragraph) is the equivalence p-value and is easily misread as "not significant". For KD, report the one-sided p for Δ > +1.5 instead, or drop the p-value and keep the CI.
4. **The Table 1 caption** says "H4: one-sided 95 % bounds", but shows a two-sided-looking pair [−3.51, −2.08]. Say "90 % interval; the upper end is the one-sided 95 % bound tested against −2".
5. **H5 unit is inconsistent.** Table 1 says "real from SBI *frames*", while the text and plan say *videos*. The teacher premise 0.938 is also called "frames".
6. **Network input size is never stated for E0.** The code (`gpu_view(size=224)`; protocol.md) shows that E0 downsizes the 256 px crops to 224 px. The Conclusion's "distilling at 224 px" is the first mention of 224. State it in Method, which also makes RES320's "upsamples to 320" clearer.
7. **The face-cropping pipeline is missing.** Detector, margin and landmark model are not given, and neither is why DFDC has 4,704 rather than 5,000 test videos, or DFDCP 654. These are central to cross-dataset reproducibility (Deng et al. 2024 is cited exactly for this fragility).
8. **Compute and software are missing.** Total T4 GPU-hours (the plan estimates ~12–14 h plus teacher caching), torch/timm versions, the GenD checkpoint revision/SHA (pinned in code), and the CPU model used for the 13.5/20.3 ms latency.
9. **The efficiency data has no compact home.** The plan (Task 10) asked for a cost table (parameters, GMACs, latency). In 4 pages, one row in Table 2 or two columns (GMACs, CPU ms) would cover it. Signal-processing readers expect it for an "on-device" motivation.
10. **The ±1.5-point margin is not justified.** Give one clause on why 1.5 points is the smallest effect of interest, and state that it was fixed after seed 42 (see Major 2).
11. **No multiplicity statement for H2.** It tests three levers without correction. That is pre-registered and fine, but say so explicitly.
12. **The H1 framing reads oddly.** "Refuted" for a baseline-adequacy check sounds odd. Consider labelling H1 as "baseline check (not met)" in Table 1, while keeping the pre-registered word in the text.
13. **Novelty claim.** "To our knowledge, no study has tested..." A brief targeted search for CLIP/VFM-to-small-CNN distillation in deepfake or AI-generated-image detection would protect this sentence, which is a common reviewer target.
14. **Bibliography quality.** Several entries carry "Surname and others" without initials (yermakov-2026b, beyer-2022, shiohara-2022, deng-2024, chandra-2025, lv-2025, chen-2022-dfhpp, zhou-2023), so IEEE style will render incomplete author names. Peer-reviewed venues are recorded as `@misc`/arXiv: Shiohara (CVPR 2022), Beyer (CVPR 2022), Deng (IEEE TDSC, DOI present). The venue of DefakeHop++ is unverified per its bib note. Fix these before submission.

# Editorial

- **Template.** ICASSP and ICIP use the SPS `spconf.sty` + `IEEEbib.bst` template, not `IEEEtran`. Page count must be checked in the venue template. With Quarto not installed, the 4-page fit is unverified. My estimate: about 2,200 body words plus abstract (≈ 2.6–2.8 pages of text in SPS two-column 9–10 pt). Tables 1 and 2 almost certainly need to span both columns (`table*`) at their current widths: Table 2 has seven columns of "mean ± sd", and Table 1 has long text cells. Table 3 fits one column. Add the equation and the title block, and the total is roughly 3.8–4.2 pages, with the 23 references on page 5 (allowed at ICASSP/ICIP). It likely fits, but with little slack. Render before making further cuts.
- **No figure.** For an SPS venue, consider replacing Table 1's prose cells with a one-column forest plot of paired Δ (3-OOD) per lever, with 90 % CIs and the ±1.5 band. It shows the H2/H3 verdicts at a glance, saves width, and makes the KD result visually unambiguous. The verdict table can then shrink to H / prediction / verdict.
- **Spelling.** The title uses "Generalization", the body "generalise"/"normalised"/"initialised". Use US spelling throughout for IEEE.
- **Abbreviations.** "DFDCP" appears in Table 2 before it is defined, so define it at first use. "WildDF" (Table 3) should match "WildDeepfake".
- **Scale.** AUROC alternates between 0–1 (0.914, 0.938, 0.81) and points (77.40). Pick one, or state the convention once.
- **Abstract.** At ~165 words it is a little long for ICASSP (their form field has a limit; check the current CFP). The final sentence could move into the contributions.
- **Wording.** "lowest seed 0.891" → "lowest single seed 0.891".
- **Contribution 2.** "a 320 px input doubles the compute for an in-domain gain only" is slightly stronger than the evidence: RES320's 3-OOD +1.50 was simply untested. "...for a confirmed in-domain gain only" is safer.

# Methodological Assessment

**Numbers checked against the plan's verdict rules (Vietnamese plan, Falsification Criteria):**

| Hypothesis | Rule in plan | Paper's numbers | Verdict correct? |
|---|---|---|---|
| H1 | refuted if E0 mean ≤ 82.77 (CDF) or ≤ 73.57 (DFDC) | 77.40, 72.19 (LB 74.77, 71.13; LB recomputed with t₃ = 2.353: 74.78, 71.13) | Yes |
| H2 | lower CI bound > +1.5 ⇒ beneficial; CI containing ±1.5 ⇒ inconclusive | KD [2.46, 4.37] ⇒ beneficial; SBI [0.45, 3.37], BAKD [1.50, 3.50] straddle ⇒ inconclusive | Yes; the method-result reframing follows the plan's own rule, and the title change is logged as a deviation |
| H3 | refuted if either Δ is not significantly negative after Holm | DEG +0.04, RES320 +1.50, Holm p = 1.0 | Yes |
| H4 | refuted if reduction > 2 pp with one-sided CI excluding −2 | KD upper −2.08 < −2 ⇒ refuted; BAKD upper −1.47 ⇒ inconclusive | Yes (but see Major 3 on interpretation) |
| H5 | refuted if mean < 0.85 | 0.914 | Yes, confirmed |

**Internal arithmetic (Table 2):**
- E0 3-OOD = mean(77.40, 72.19, 76.51) = 75.37 ✓
- KD = 78.78 ✓; SBI 77.11 ✓; BAKD 77.87 ✓; DEG 75.23 ✓; RES320 76.70 ✓
- KD per-set gains 6.76 / 2.42 / 1.05, mean 3.41 ✓
- Gap closure against the diagnostic teacher numbers: 38.6 %, 15.8 %, 7.3 % ✓
- RES320 cost: 0.376 / 0.185 = 2.03× ✓; 20.3 / 13.5 = 1.50× ✓

**Held-out table vs `heldout_results.json`:** All E0 means/SDs, all 15 paired Δ with 90 % CIs, the teacher values (96.74 / 89.19 / 86.27), the file-size AUROCs (0.49 / 0.55 / 0.81), "14 of 20 methods ≥ 0.75" and "E0 44.60 on the six unflagged methods" match the JSON. The DF40 column uses the pooled AUROC, not the pre-registered method mean (Major 6).

**Not independently checkable here:** Table 2 per-arm means/SDs, H4 per-seed ranges, the H5 per-seed minimum, the bootstrap CI and the 8-frame numbers. `tables.md`, `seed_stats.json` and `h4h5.json` are not in the local repo (`output/data-analysis/results/` is empty), although the log says they were checked. Recommend pulling the frozen `paper_results` bundle (with its MANIFEST SHA 3bf0a5c1…) into the repo so the paper's numbers can be audited from the repository.

**Method descriptions vs code:**
- The loss, the gate (τ = 0.7), T = 2, α = 1, β = 0.5, λ_SBI = 0.25, the 1280→1024 projector, the batch-mean (not renormalised) gate, the SBI blend-ratio set {0.25, 0.5, 0.75, 1, 1, 1}, the 4-variant bank, the DEG parameters (p 0.5, scale 0.35–0.7, blur 0–1.2, JPEG 20–60) and the optimiser/schedule all match `bakd_core.py` and `notebook_cells.py` CFG.
- Undocumented detail: E0's 224 px network input (Minor 6).
- Undocumented detail: for DEG, the standard JPEG augmentation applies only to images that are *not* degraded (`elif` branch).

**ML reproducibility checklist:**

| Item | Status |
|---|---|
| Data and splits | Official FF++ split ✓; cohort sizes ✓; face-crop pipeline ✗ (Minor 7) |
| Hyper-parameters | Reported ✓; selection provenance ✗ (Major 4) |
| Seeds | Listed ✓; what seeds vary is partly stated (Major 2) |
| Statistics | Paired t, TOST, Holm and hierarchical bootstrap, appropriate for n = 3–4. Power is low and acknowledged ✓. Normality with df = 2–3 is assumed; the bootstrap is a reasonable cross-check, reported only for KD. Add it for SBI/BAKD in one clause. |
| Compute | GPU type ✓; hours, CPU model and software versions ✗ (Minor 8) |
| Code/data availability | No statement ✗. Add an anonymised repository link, or a sentence promising release of code, frame lists and lock hashes. |
| Pre-registration | Hypotheses, rules and confirmatory seeds reported ✓; external timestamp and deviations ✗ (Major 2) |

# Falsification Test

The paper engages the pre-registered falsification criteria honestly, and in one respect admirably. It reports H1, H3 and H4 (for KD) as refuted, although those refutations work against the original "negative analysis" framing. It applies the plan's own rule that a lower bound above +1.5 turns a null hypothesis into a method result. It keeps SBI and BAKD as "inconclusive" rather than "no effect", as the plan requires ("không được viết là 'không có tác dụng'"). And it discloses that the exploratory seed's conclusions reversed. The retitling is logged as a deviation with the correct justification.

Three places fall short of full engagement:
1. **Retitling.** The pre-registered null for H2 had a dual: if KD is beneficial, it must hold up beyond the sets it was tuned on. The paper's generalization framing goes beyond what the falsification structure licenses, given that the confirmatory sets equal the exploration sets (Major 1).
2. **H4.** The refutation is correct under the rule, but the paper reads it as mechanistic evidence that the metric cannot provide on its own (Major 3).
3. **Undisclosed post-hoc elements.** The margin was fixed after seeing the seed-42 deltas, and DEG/RES320 were selected from seed-42 results. Both weaken the severity of the H2/H3 tests and should be visible to the reader (Major 2).

None of these changes a verdict. All of them change how much the verdicts can carry.

# Discipline-Specific Check (DH / computational reproducibility)

- **Hash-locked held-out lists.** LOCK_SHA 5809dd74…, written 2026-11-23T11:56:04Z before training, matches the `lock_sha` field in the held-out JSON ✓.
- **Training-code hash.** a8a43503… is pinned in the lock receipt ✓.
- **Run integrity.** Write-once results with no mixed environment ✓.
- **Missing in the paper.** None of these hashes or artefacts is cited. One sentence with the LOCK_SHA prefix and an artefact link would turn the run-integrity paragraph from assertion into evidence.
- **Repository gap.** The frozen result tables (`tables.md`, `seed_stats.json`, `h4h5.json`) are not in the repository, so the main-table numbers cannot be re-derived locally.

# Cited Evidence Audit

The audit uses bib notes only; no source pages exist.

| Citation | Claim in paper | Bib-note evidence | Assessment |
|---|---|---|---|
| guo-2024 | EfficientNet-b0, FF++ c23, video AUC 82.77 (CDF) / 73.57 (DFDC), 8 frames | Note: "Table I verified 2026-11-22: … CDF 82.77, DFDC 73.57" (8 frames) | Supported |
| lv-2025 | SFMFNet 6.64 M | Note: "6.64M … Table 2 verified" | Supported |
| shiohara-2022 | Released SBI detector uses EfficientNet-B4 | Note: checked in the official repo README; paper text not checked | Supported as narrowed ("released detector") |
| beyer-2022 | "fixed teacher" setting found weakest | Note: "verified by scout"; consistent with Beyer et al.'s finding that precomputed-teacher distillation underperforms consistent/augmented teaching | Plausibly supported; page/figure not recorded |
| chen-2022-dfhpp | ~238 K parameters | Keyword "238K"; venue "not verified" | Parameter count plausible; venue unverified (Minor 14) |
| zhou-2023 | Distillation into small students evaluated in-dataset only | Keyword "small students in-dataset only", grade C, no verification note | Unverified; confirm before submission |

# Overall Recommendation (constructive)

**Minor-to-major revision before submission.** The work is sound, transparent and verdict-correct. The revisions are mostly about honest calibration of the headline:
1. Scope the generalization claim to what the held-out sets support.
2. Make the pre-registration externally verifiable and list the deviations.
3. Add a non-distilled control or an independence baseline for H4.
4. Report DF40 as pre-registered.

Each fits in a few sentences or one table column, and together they would make this a strong, credible short paper for an SPS venue.
