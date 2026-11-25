---
title: "Round-2 constructive review — What Helps a Lightweight Deepfake Detector Generalise? A Pre-Registered Multi-Seed Study of Distillation, Self-Blending and Input Changes"
reviewer: peer-reviewer subagent (constructive, round 2)
role: constructive
date: 2026-11-24
manuscript: output/paper/main.qmd
reporting_standard: ML reproducibility checklist + pre-registration reporting
render_status: not rendered (Quarto not installed); reviewed as source (~3,100 words incl. tables and YAML)
---

# Summary

The revision is a clear improvement. The title, abstract and contributions now limit the KD claim to the three development benchmarks. A deviations paragraph is in place, the teacher numbers come from the paper run, the DF40 column is the pre-specified mean over methods, and the H4 reading is honestly limited. I recomputed every held-out entry from `heldout_results.json` (DFD, WildDF, `DF40_method_mean`, teacher row, file-size AUROCs, E0 = 44.60 on unflagged methods); all match. The Table 2 arithmetic, the gap-closure percentages (37.7 / 16.6 / 7.3 %) and every verdict in Table 1 match the pre-registered rules in the plan.

One substantive interpretive problem is left. The paper now treats KD carefully but treats DEG and RES320 loosely. "Do not lower out-of-domain AUROC" and "changing the input gives none" do not match its own held-out table. RES320 is the only arm whose interval excludes zero on both clean held-out sets, and DEG loses 3.9 points on DFD. Several round-1 minor items were also not carried through. Recommendation: **minor revision** (text-only) before submission. Two optional experiments would materially raise the paper's odds (see Venue fit).

# Round-1 issues resolved?

| Round-1 item | Status | Evidence / remaining gap |
|---|---|---|
| M1 overclaim of KD generalisation | **Resolved** | Title, abstract (l. 4), contribution 1 (l. 19), Conclusion (l. 98) all scope the gain to the development benchmarks and say held-out sets do not confirm it. |
| M2 "no gain" read as "no effect" | **Partly resolved** | SBI/BAKD are now "positive but inconclusive" (l. 20, 66), and H3 now says "was not tested" (l. 70). But contribution 2 (l. 20, "degradation and a larger input do not lower out-of-domain AUROC"), Discussion l. 92 and Conclusion l. 98 ("changing the input gives none") still make untested no-harm/no-gain claims, and these clash with the held-out results. See Major 1. |
| M3 seed-42 reversal | **Resolved** | Demoted to a disclosed observation. The 5-seed sensitivity (+2.69 [1.00, 4.37]) and the code-version confound are both reported (l. 88). |
| M4 KD vs soft-label regularisation; H4 restates AUROC | **Resolved in text** | The paper states the alternative (l. 90). It adds an exploratory H4 for the non-KD arms (l. 68) and concludes that H4 "does not isolate teacher-specific transfer". DFDC is omitted from that control; say why in one clause (data not retrieved), or complete it. |
| M5 pre-registration and deviations | **Resolved, with one framing risk** | A full paragraph covers the post-hoc margin, the DEG/RES320 screen, H5/H4/DF40 deviations, the retitling and the unreported arms (l. 37). The record is a local commit "available on request". See Major 2. |
| M6 teacher numbers | **Resolved** | Paper-run values 95.34 / 86.79 / 90.96. The log confirms the source is `video_auroc_per_checkpoint.csv`. |
| M7 factual errors (DFD margin, DF40 pooled, TOST p) | **Resolved** | I checked against the JSON. The DFD wording is now correct ("cross +1.5"), DF40 is the method mean (59.12, teacher 86.37), and the one-sided p = 0.009 replaces the TOST p. |
| M8 SBI re-implementation; same-pipeline baseline | **Resolved as limitations** | l. 92, 94. |
| Minor: Table 2 means vs paired Δ for 3-seed arms | **Not resolved** | 77.11 − 75.37 = 1.74 vs Δ +1.91; DEG −0.14 vs +0.04; RES320 1.33 vs 1.50. Still unexplained. |
| Minor: H4 "one-sided 95 % bounds [a, b]" | **Not resolved** | The Table 1 caption and l. 68 still give a pair of numbers as "one-sided bounds". |
| Minor: H5 unit (frames vs videos) | **Not resolved** | Table 1 H5 row says "frames"; l. 68 says "videos". The teacher premise (l. 41) says "frames". |
| Minor: 224 px input, compute, versions, multiplicity | **Resolved** | l. 27, 35. |
| Minor: face-crop pipeline, DFDC 4,704 / DFDCP 654 cohort sizes | **Partly** | Detector, margin and landmark model are still not named. Cohort sizes are still not explained. |
| Minor: CPU model for latency; GenD checkpoint hash | **Not resolved** | l. 70 gives ms with no CPU named. "pinned" (l. 29) gives no revision. |
| Minor: margin justification | **Partly** | Its post-hoc status is disclosed, but there is still no clause on why 1.5 points is the smallest effect of interest. |
| Minor: novelty sentence protected by a targeted search | **Not resolved** | l. 15 "To our knowledge, no study…" is unchanged. |
| Minor: bibliography ("Surname and others", @misc for CVPR papers), spconf template | **Not resolved** | `references.bib` still has abbreviated author lists (beyer-2022, yermakov-2026b, chandra-2025, deng-2024, zhou-2023, lv-2025, chen-2022-dfhpp, li-2023, yan-2023, afchar-2018). `almuhaideb-2025` has an incomplete title. The YAML still uses `IEEEtran`. |
| Code availability statement | **Deferred, still missing** | Reviewers at every listed venue will ask. |

# Major Issues

## 1. The input-change levers are summarised more strongly than the evidence allows, and against the held-out table

- Contribution 2 (l. 20) says DEG and RES320 "do not lower out-of-domain AUROC". Discussion (l. 92) repeats it, and the Conclusion (l. 98) says "changing the input gives none". H3 tested only whether they *lower* 3-OOD AUROC. A failure to reject does not show no harm, and the paper itself says so at l. 70 ("Whether either changes out-of-domain AUROC was not tested").
- The held-out table (Table 3) points the other way for these arms:
  - **RES320** is the *only* arm whose 90 % interval excludes zero on both clean held-out sets: DFD +2.20 [0.68, 3.72] and WildDF +5.03 [0.40, 9.65]. Its 3-OOD point estimate is +1.50, exactly at the margin.
  - **DEG** clearly *hurts* DFD (−3.91 [−5.32, −2.49]), helps WildDF (+5.88 [1.06, 10.69]) and costs ~1 point in-domain (96.75 vs 97.74).
- So the honest summary is not "input changes give nothing". It is: RES320 is the most consistent held-out gainer, at 2× compute; DEG trades near-domain accuracy for in-the-wild robustness. Both are descriptive and unconfirmed, just as for KD. The held-out evidence should be read the same way for every arm. As written, the held-out sets are used to temper KD but not to temper the dismissal of RES320 and DEG.
- **Fix (text only):** rewrite contribution 2, Discussion l. 92 and the Conclusion's "changing the input gives none". For example: "neither DEG nor RES320 lowered 3-OOD AUROC (H3 refuted); on the held-out sets RES320 gives the most consistent, unconfirmed gains, at twice the compute, while DEG trades DFD accuracy for WildDeepfake robustness." This also gives the paper a more interesting second finding.

## 2. "Pre-registered" in the title rests on a record readers cannot verify

- The plan and lock are a local commit "available on request but not publicly registered" (l. 37). This is honestly disclosed, which is good. But the title's headline word is "Pre-Registered", and forensics/ML reviewers will test it first.
- The lock does have verifiable artefacts: LOCK_SHA `5809dd74…`, train-code SHA `a8a43503…` and stats-script SHAs, all recorded in the log.
- **Fix (text, plus an upload):**
  - (a) Report the hashes in the paper or supplement.
  - (b) Archive the plan, the lock file and the stats scripts in an anonymised repository at submission, so that a reviewer can check the hashes against the files.
  - (c) If you keep the word in the title, define it once as "internally pre-registered (time-stamped, hash-locked)".
- Without this, a sceptical reviewer can treat the paper as a standard multi-seed study. Its main methodological contribution (contribution 3) then weakens.

## 3. The KD mechanism story could be sharpened with analysis the authors already have (optional, low cost)

- The exploratory H4 control (l. 68) gives SBI −1.5, RES320 −1.5, DEG −0.7 and KD −3.2, against 3-OOD gains of roughly +1.9, +1.5, +0.0 and +3.4. That is close to a straight line. Plotting or regressing the H4 change on the 3-OOD change across the six arms (per seed) would show directly whether KD sits *on* the line (a generally better student) or *below* it (teacher-specific error reduction). This uses only existing predictions. Adding DFDC would make it a three-dataset check.
- This is the cheapest way to say something positive about mechanism, rather than only "cannot separate".

# Minor Issues

1. **Table 2 caption.** Add: "Paired Δ in the text uses only the seeds shared with E0, so for the 3-seed arms it differs from the difference of the column means." (l. 64)
2. **H4 interval wording** (Table 1 caption, l. 68). Write "90 % interval [−3.51, −2.08]; its upper end is the one-sided 95 % bound tested against −2".
3. **H5 unit.** Use "videos" consistently in Table 1, as the protocol is video-level. Check whether the teacher premise 0.938 (l. 41) is frame- or video-level and label it.
4. **Face-crop pipeline.** Name the detector, crop margin and landmark model, and explain DFDC 4,704 and DFDCP 654 (for example, videos with no detected face). This matters most for a paper that cites @deng-2024 on protocol fragility.
5. **Margin rationale.** Add one clause, for example: "1.5 points ≈ the seed SD of E0 on Celeb-DFv2, the smallest gain we considered worth a training change". Keep the disclosure that it was set after seed 42.
6. **Parameter count.** MobileNetV4-Conv-Small has about 3.8 M parameters with its 1000-class head. Say that 2.49 M is with the binary head, so reviewers do not flag a mismatch with @qin-2024-mobilenetv4.
7. **Latency.** Name the CPU and the batch size and thread setting behind 13.5 / 20.3 ms.
8. **Software versions.** Check "PyTorch 2.14, timm 1.0.31" against the `completed.json` provenance records before submission.
9. **Teacher training data.** State what GenD was trained on, as reported by @yermakov-2026b. If it includes FF++, say so; that matters for reading KD as "foundation-model knowledge" rather than "more FF++ fitting".
10. **DF40 sentence** (l. 72). "These gains mainly show escape from an E0 failure" is good. Add that on the six unflagged methods E0's SD is 5.6, so the per-arm intervals there are wide (SBI [−3.4, 23.7]).
11. **DFD "near-out-of-domain"** (l. 94). Give the reason in a few words (for example, the same producer and pipeline family as FF++).
12. **Novelty sentence** (l. 15). Run a short targeted search for distillation from CLIP or other foundation models into compact deepfake or AI-generated-image detectors. Then cite what it finds, or keep the hedge.
13. **Bibliography and template.** Complete the author lists. Move CVPR papers (Shiohara 2022, Beyer 2022) and TDSC (Deng 2024) to their venues. Fix `almuhaideb-2025`. Switch to the template required by the chosen venue (ICIP/ICASSP use `spconf`).
14. **Code availability.** Add a statement, even "code and lock files will be released; anonymised copy for reviewers at …".

# Editorial

- l. 4 (abstract): "Hypotheses were pre-registered after one exploratory seed and tested on three to four new seeds on Celeb-DFv2, DFDC and DFDC Preview, which were also used during development". The clause order makes it look as if the seeds were used in development; consider "…tested on three to four new seeds. The test sets (Celeb-DFv2, DFDC, DFDC Preview) were also used during development."
- l. 46, Table 1 H2 verdict: "Refuted for KD (beneficial)" is precise. Consider adding a column legend: "Refuted = prediction failed".
- l. 66: "The verdicts are unchanged at 8 frames" — give KD's 8-frame Δ in parentheses for symmetry with H1.
- l. 70: "Holm p = 1.0 for both" is correct for a one-sided test of a positive Δ, but readers may find it odd. Consider "one-sided p ≥ 0.5 before correction".
- l. 92: "SBI largely repeats a lesson" — fine, but add "on our implementation", as the next sentence does.
- Contribution 3 says "fully reported". Prefer "openly reported", given Major 2.
- Render once before submission. Three tables, an equation and 3,100 words is tight for 4 pages plus references in two-column format.

# Methodological Assessment

**Pre-registered verdicts vs the plan's falsification criteria** (plan l. 19–32; interpretations logged 2026-11-23):

| H | Rule (plan) | Reported | Correct? |
|---|---|---|---|
| H1 | refuted if E0 mean ≤ 82.77 (CDF) or ≤ 73.57 (DFDC) | 77.40, 72.19 | Yes |
| H2 | refuted for L if the 90 % CI lies outside ±1.5; lower > +1.5 ⇒ beneficial; CI straddling ⇒ inconclusive | KD [2.46, 4.37] beneficial; SBI [0.45, 3.37] and BAKD [1.50, 3.50] inconclusive | Yes (BAKD's lower bound equals the margin to two decimals; "inconclusive" is the conservative reading) |
| H3 | refuted if either Δ is not significantly negative after Holm | DEG +0.04, RES320 +1.50 | Yes |
| H4 | refuted if the reduction is > 2 pp with a one-sided CI excluding −2 | KD upper −2.08 refuted; BAKD upper −1.47 inconclusive | Yes |
| H5 | refuted if mean < 0.85 | 0.914 | Yes |

**ML reproducibility checklist**

| Item | Status |
|---|---|
| Data, splits, frame sampling | ✓ (face-crop pipeline ✗, Minor 4) |
| Architecture, initialisation, input size | ✓ (parameter-count note, Minor 6) |
| Hyperparameters, selection rule | ✓; KD hyperparameters "from pilot protocol", not tuned on test ✓ |
| Seeds and what they vary | ✓, explicitly limited to data order, augmentation and projection |
| Statistics (tests, intervals, margin, multiplicity) | ✓ (margin rationale ✗, Minor 5) |
| Compute | ✓ GPU-hours; CPU for latency ✗ |
| Software versions | ✓ (verify, Minor 8) |
| Code and data availability | ✗ (Minor 14) |
| Pre-registration, deviations | ✓ deviations; public verifiability ✗ (Major 2) |
| Negative and inconclusive results reported | ✓, exemplary |

# Falsification Test

The paper engages its pre-registered falsification criteria honestly, which is its main strength. It reports a refuted H1 baseline check, a refuted H3, and it retitles when the H2 rule turned the study from a negative result into a method result, as the plan demanded.

There are two places where the falsification structure is still stretched:
1. **Asymmetric use of the held-out sets** (Major 1). The plan made the held-out analysis descriptive for *all* arms. The paper uses it to discount KD but not to qualify the H3-based dismissal of RES320 and DEG. Applying it evenly does not change any verdict; it changes only the prose.
2. **Severity of H2/H3.** The margin and the H3 arms were chosen after seed 42, and the confirmatory test sets are the exploration sets. This is now disclosed (l. 37, 94). A reader should take the KD result as a confirmatory replication *across seeds* on fixed benchmarks, not across data. The abstract's last sentence could say this in five words.

# Discipline-Specific Check (ML / multimedia forensics reproducibility)

- **Data leakage.** DF40 reuses the Celeb-DFv2 test reals that were used in development, and this is disclosed. The teacher's training data is unchecked against the test sets (disclosed). Its composition should be stated (Minor 9).
- **Shortcut and confound audit.** The file-size/area audit is a good practice that few forensics papers report. Keep it.
- **Protocol comparability.** H1 compares against a published number from a different pipeline. This is disclosed, and the 8-frame protocol is reproduced.
- **Locking.** Held-out frame lists, code SHAs and stats SHAs were locked before training (log, 2026-11-23). This is a genuine strength once it is made verifiable (Major 2).

# Cited Evidence Audit (spot-check, 5 citations)

| Citation | Claim in paper | Check | Verdict |
|---|---|---|---|
| @guo-2024 | EfficientNet-b0 on FF++ c23 reaches CDF 82.77 / DFDC 73.57, 8-frame video AUC (l. 45, 53) | bib note: "Table I verified 2026-11-22: EfficientNet-b0 SL-1K … CDF 82.77, DFDC 73.57" | Supported |
| @beyer-2022 | a "fixed teacher" (predictions precomputed on fixed views) is the weakest distillation setting (l. 90) | Matches the paper's comparison of fixed teacher vs consistent teaching / function matching | Supported |
| @lv-2025 | SFMFNet has 6.64 M parameters (l. 15) | bib note: "1.27 GFLOPs, 6.64M" (Table 2 verified) | Supported |
| @chen-2022-dfhpp | DefakeHop++ has about 238 K parameters (l. 15) | Number consistent with my recollection, but the log (2026-11-24) lists "DefakeHop++ 238 K unverified" and the bib venue is unverified | Plausible; verify before submission |
| @zhou-2023 | distillation into small students is evaluated only within the training dataset (l. 15) | Not checkable here; the bib entry has no verification note | Unverified; check that the paper has no cross-dataset table, or soften to "mainly" |

Also checked: @shiohara-2022's released detector uses EfficientNet-B4 (l. 92). Supported.

# Venue fit

Fit is judged on topic, paper type (a careful empirical, partly negative study with no new architecture) and length (~4 two-column pages). I give no deadlines or ranks; check each current call for page limits and templates.

| Venue | Fit | Main reviewer objections to expect |
|---|---|---|
| **WIFS 2027** (IEEE Workshop on Information Forensics and Security) | **Best topical fit.** A forensics audience that values careful evaluation, confound audits and negative results. A short paper format is close to the draft; it may allow a little more space for the KD ablation. | Dataset reuse in development; DF40 confound; unvalidated SBI re-implementation; why should forensics care about a 2.5 M model without a deployment study; weak E0 vs published baselines. |
| **ICIP 2027** | **Good fit on format** (4-page short paper with the IEEE `spconf` template). Deepfake/image-forensics papers are common. | Limited novelty ("no new method"); one backbone, one training set; 3–4 seeds; gains only on development sets; no same-pipeline baseline. Benchmark-style papers need a crisp take-away. Major 1 and the KD ablation help most here. |
| **EUSIPCO 2027** | **Reasonable fit.** Signal-processing venue with a short-paper format close to this length, and a forensics/security audience exists. | As for ICIP, plus the deepfake specialist pool is smaller, so expect "incremental empirical study" comments. Efficiency analysis (MACs, latency) will be valued; make it a compact table. |
| **ICME 2027** | **Moderate fit.** Multimedia venue where deepfake detection is in scope; full papers are longer than this draft, so it would need expanding. | Would expect more experiments for the length: ablations, a second backbone, frame-level comparison with SFMFNet. "Negative result" framing is less common there. |
| **IJCNN 2027** | **Moderate fit.** Neural-network venue; KD into small networks and the statistics of multi-seed evaluation are on-topic. Longer format than the draft. | Reviewers may be less forensics-literate (expect "why these datasets?"). They will ask for a KD ablation and a label-smoothing control, as the KD vs regularisation question is central for an NN audience. |
| **FG 2027** (Face and Gesture) | **Moderate topical fit** (face manipulation detection). Longer papers than the draft. | Face-processing reviewers will ask about the face-crop/landmark pipeline (currently missing), per-manipulation analysis and demographic or quality strata. Novelty concerns as above. |
| **IJCB 2027** (biometrics) | **Moderate fit** if framed as biometric-system security (face manipulation attacks). Longer format. | Expect biometric-style reporting (EER, error rates at fixed operating points, not only AUROC); threat-model framing; deployment conditions. The H4 EER-threshold analysis helps. |
| **ACM Multimedia 2027** | **Weak fit as is.** Highly selective full-paper venue for which a 4-page study with no new method is under-length and under-scoped. | "Insufficient novelty/contribution for a full paper"; one backbone; no new method. Only realistic after major expansion, for example a method contribution built on the KD finding. |
| **ICCV 2027** | **Poor fit for the main conference.** Full papers expect a substantial methodological contribution; a 4-page, single-backbone empirical study is very unlikely to pass. A relevant ICCV *workshop* on media forensics or deepfakes, if one is held, would be a much better target. | Novelty; scale (one backbone, small seeds); no comparison with current state-of-the-art lightweight detectors under one protocol. |

**Changes that would most raise acceptance odds (in order):**

1. **Rebalance the claims and make the pre-registration verifiable** (Major 1 + Major 2, plus the unresolved minors: Table 2 caption, H4/H5 wording, face-crop pipeline, bib, template, code statement). *Cost: text only, plus uploading the hashed plan, lock and scripts to an anonymised repository. About half a day.* This removes the easiest rejection reasons at every venue.
2. **A KD ablation with a label-smoothing control.** For example, KD-logit-only, KD-feature-only, KD without the gate, and E0 with label smoothing (or soft targets from a weak teacher), each on the same 4 confirmatory seeds. Pre-register it as an addendum before running. *Cost: new experiments. At the logged ~67 min per E0/KD-type run on a T4, four arms × four seeds ≈ 18 GPU-hours, plus scoring.* This turns the paper's main open caveat ("cannot separate teacher knowledge from soft-label regularisation") into a finding. It is the single change most likely to move ICIP/WIFS/IJCNN reviewers from "interesting but incomplete" to accept.
3. **Same-pipeline reference and mechanism analysis.** Either (a) one same-pipeline EfficientNet-b0 or official-SBI run (*new experiments, roughly 5–7 GPU-hours for 3–4 seeds*), which answers the "weak baseline / unvalidated SBI" objection; or, more cheaply, (b) the cross-arm H4-vs-AUROC analysis with DFDC included (Major 3; *analysis only, from existing predictions*). Option (b) costs almost nothing and strengthens the mechanism section. Option (a) matters mostly for forensics-specialist venues (WIFS, ICIP).

# Overall recommendation (constructive)

**Minor revision before submission.** The round-1 framing problems are fixed, the numbers check out against the frozen files, and the verdicts follow the pre-registered rules. What remains is mostly editing:

- read the held-out sets evenly across arms (Major 1);
- make "pre-registered" verifiable (Major 2);
- clear the carried-over minors.

With change 1 alone, the paper is a sound submission to WIFS, ICIP or EUSIPCO. Adding the KD ablation (change 2) would make it competitive rather than borderline.
