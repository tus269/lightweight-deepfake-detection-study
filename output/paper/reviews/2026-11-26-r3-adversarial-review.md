---
title: "Round-3 adversarial review: What Helps a Lightweight Deepfake Detector Generalise? A Pre-Registered Multi-Seed Study of Distillation, Self-Blending and Input Changes"
reviewer: "peer-reviewer subagent (Reviewer 2), round 3"
role: adversarial
date: 2026-11-26
manuscript: output/paper/main.qmd (128 lines; rendered main.pdf = 6 pages IEEEtran two-column incl. references)
reporting_standard: "ML empirical-study reproducibility (data, splits, recipe, seeds, compute, code/data availability, same-protocol baselines) + pre-registration reporting (confirmatory vs exploratory separation, deviations, HARKing risk, multiplicity, severity of tests)"
discipline: "computer vision / media forensics (deepfake detection, efficient deep learning)"
---

# Summary

The paper trains MobileNetV4-Conv-Small (2.49 M) on FF++ c23 and compares five training levers (SBI, cached-teacher distillation from GenD-CLIP "KD", SBI+KD "BAKD", degradation "DEG", 320 px input "RES320") over 3–4 confirmatory seeds under rules frozen after one exploratory seed. The headline: KD is the only lever whose 3-OOD gain clears a ±1.5-point margin (+3.41 [2.46, 4.37]); the gain is not confirmed on the clean held-out sets. A post-review exploratory addendum (27 runs) shows the gain comes from the logit term, does not clearly beat label smoothing, is matched by a plain same-pipeline EfficientNet-b0, and does not transfer to EfficientNet-b0 as a student.

The paper is now honest, internally consistent and numerically clean: every addendum number I could check against `work/BAKD_addendum/results/addendum_results.json` matches (table below). The round-2 text issues are mostly fixed. But the revision has made the scientific yield smaller rather than larger. The addendum shows that the one positive lever (i) is ordinary logit KD whose superiority over label smoothing is formally "unresolved", (ii) buys exactly what a 2019 off-the-shelf backbone gives for free with the same recipe, and (iii) does not reproduce on the held-out sets. A new, cheap-to-fix but potentially fatal confound also remains unaddressed: the confirmatory E0 is ~6.6 AUROC points below the exploratory seed-42 E0 on Celeb-DFv2 under an earlier code version, while KD did not move — so the "KD gain" may be partly a baseline regression introduced by a code change.

**Recommendation (adversarial):** reject at ICPR/IJCNN/ICIP-class CORE-B venues in the current form (score 3.5–4/10); reject (or major revision at best) at Q2 journals because the 6-page scope is below the typical journal contribution. A weak accept at a CORE-B conference is reachable with ~3–6 T4-hours of targeted runs plus text changes (see "Minimal path").

# Round-2 issues: resolved or reworded?

| R2 # | Issue | Status in r3 | Evidence |
|---|---|---|---|
| N1 | Held-out ranking reversal not stated | **Resolved** | Abstract l.4 and Results l.92 now say RES320 is the only lever improving on both clean sets and that KD ranks 3rd on DFD, last on WildDF (verified: KD +2.85 is the lowest WildDF Δ). |
| N2 | Conclusion contradicts results; H3 row; novelty claim | **Resolved** | Conclusion l.123 rewritten; Table 1 H3 row now "Refuted (OOD part); FF++ part holds"; intro l.28 now acknowledges SBI on EfficientNet-b1 and restricts novelty to "<3 M" and "under one protocol". |
| N3 | KD unablated (logit/feature/gate/LS) | **Addressed by experiment, but the answer weakens the paper** | Addendum runs exist; result: logit-only ≈ KD, gate useless, LS comparison "unresolved" by the pre-specified rule. See Major 2. |
| N4 | No same-protocol reference; no frame-level table | **Partly** | Same-pipeline EffB0 added (good). Frame-level numbers appear only in one Limitations sentence (l.119); no comparison table with published lightweight detectors. See Major 3. |
| N5 | "Pre-registered" rests on a local commit | **Reworded only** | l.57 still "committed to a local repository"; now "provided as supplementary material". No public, third-party timestamp (OSF/Zenodo DOI). Title still says "Pre-Registered". See Major 5. |
| N6 | Seed imbalance (4 vs 3) | **Resolved** | Justified by budget (l.57) and a fourth seed added as exploratory; four-seed verdicts unchanged (verified). |
| minor | H1 upper bounds | Resolved (l.73: 80.02 / 73.25). |
| minor | Teacher training data | **Not resolved, and now avoidably so**: l.119 "whose training data we did not check". The GenD paper states its standard model is trained on FF++ c23 (see Cited Evidence Audit). This matters for mechanism (Major 2c). |
| minor | Cohort exclusions (DFDC 4,704 of 5,000) | Not resolved. |
| minor | CPU model / runtime for latency | Not resolved; now also internally inconsistent (Minor 1). |
| minor | Code availability | Partly: plan, frame lists, analysis scripts as supplement; training code not mentioned. |
| editorial | Template (`spconf` for ICIP) | Not resolved (still IEEEtran; 6 pages). |

# Major Issues

## 1. [Serious → potentially fatal; fixable with ~1–2 T4-hours] The KD "gain" may be a baseline regression introduced by a code change

- **Facts in the paper (l.113):** seed-42 E0 reached 78.54 on 3-OOD, above all four confirmatory E0 runs (74.79–75.88), while seed-42 KD (78.33) is close to the confirmatory KD mean (78.78). Seed 42 "was also trained with an earlier code version, so seed variance and code changes cannot be separated."
- **Facts from the project log** (`knowledge/_meta/log.md`, 2026-11-24 result entry): seed-42 E0 Celeb-DFv2 was 84.04, i.e. ~3 sd above the confirmatory E0 mean of 77.40 ± 2.23; the confirmatory E0 also sits 5.4 points below the published EfficientNet-b0 (H1 refuted).
- **Why it matters.** The entire headline is a difference KD − E0. If the code change between the exploratory and confirmatory runs depressed E0 (e.g. an augmentation, selection or class-weighting change that KD's soft targets happen to compensate for), then the confirmatory "+3.41" is partly the repair of a regression, not a property of distillation. Under the old code, E0 ≈ KD. The paper treats this as a seed-variance curiosity ("a reminder that a single baseline run can mislead"), but a 6.6-point Celeb-DFv2 drop that is *specific to the arm without a teacher* is exactly the pattern a confound would produce. Four confirmatory E0 seeds span only 1.1 points on 3-OOD; seed 42 is ~4.6 sd of that spread above them. "Seed variance" is not a credible explanation at that distance.
- **What a reviewer will ask.** (a) What exactly changed between the "earlier code version" and `TRAIN_CODE_SHA a8a43503…`? This must be stated as a diff in the paper. (b) Re-run seed 42 with the current code (E0 and KD: 2 runs, ~1 T4-hour) and, ideally, seed 123 with the old code. If current-code seed-42 E0 lands near 75, the confound is gone and the paper becomes much stronger; if it lands near 78.5, the headline is in serious trouble.
- **Classification:** text alone cannot fix it (it can only disclose it more prominently); a 2-run experiment can.

## 2. [Serious; mostly text, one cheap experiment] After the addendum, the sole positive finding reduces to "ordinary logit KD from a strong teacher, not separable from label smoothing, worth exactly one backbone step"

a. **Not separable from label smoothing under the authors' own rule.** The addendum pre-specified (analysis 2): "KD's gain is not explained by generic label smoothing" only if KD − LS is wholly above 0 *and* LS − E0 lies within ±1.5. LS − E0 = +1.14 [−0.37, 2.65] crosses the margin, so the pre-specified reading is **"unresolved"** (`soft_label_reading: "unresolved"` in the JSON). The Results paragraph (l.96) reports this correctly. But the **abstract** (l.4: "the logit term carries the gain, which exceeds label smoothing on the development sets") and the **Discussion/Conclusion** (l.115 "so the teacher's soft labels carry more than generic smoothing"; l.123 "exceeds label smoothing on the development sets") state the favourable reading as a finding. This is a selective reading of a pre-specified rule, in the abstract — exactly the kind of drift a pre-registration-literate reviewer will flag as spin. Only one ε (0.1) was tried; the teacher's effective target entropy at T = 2 was not matched. Text fix: use "unresolved" wording in abstract/discussion/conclusion. Optional experiment: LS at matched entropy (ε chosen to equal mean teacher-target entropy), 4 seeds ≈ 2 T4-hours.

b. **The gate, the feature term and the BAKD idea all fail.** KD-nogate (79.27) ≥ KD (78.78); KD-feat ≈ +0.92 over E0 (inconclusive); BAKD < KD. The method the study was built around is refuted on every component except the textbook Hinton logit term. Reported honestly, but it removes any methodological novelty.

c. **Mechanism: the teacher sees its own training data.** The GenD paper states that its standard model is trained on FF++ c23 (the student's training set). The teacher logits were cached once on un-augmented FF++ *training* frames — i.e. on the teacher's own training data, where its outputs are near-saturated. Such targets carry little "dark knowledge" and behave much like a confidence-weighted label-smoothing signal, which is consistent with (a). The paper instead says the teacher's training data were "not checked" (l.119) and attributes weak transfer to the "fixed teacher" setting (l.115). Text fix: verify the HF revision's training data, state it, and discuss the train-set-teacher effect. This is also a leakage *reassurance* (teacher not trained on Celeb-DF/DFDC), which the paper currently forgoes.

d. **KD buys one backbone step and nothing more.** Same-pipeline EffB0 with the plain E0 recipe reaches 78.80 on 3-OOD (= KD-MNV4 78.78), is better on WildDeepfake (+7.21 vs +2.85), and distillation adds nothing to it (+0.33 [−0.32, 0.98]; −1.77 on Celeb-DFv2). The paper's own interpretation (l.115: "distillation mainly closes a backbone gap") is fair — but then the practical contribution hinges on the claim that MNV4+KD is "four times slower" … for EffB0 (Major 4).

## 3. [Serious; text + table from existing numbers] Absolute performance is far below published lightweight detectors, and the paper hides this in one Limitations sentence

| Model (params) | Protocol | CDF | DFDC | DFDCP | DFD |
|---|---|---|---|---|---|
| This paper, best arm KD (2.49 M) | video, 32 fr | 84.16 | 74.61 | 77.56 | 88.67 (87.99+0.68) |
| This paper, KD (2.49 M) | frame | 76.89 | 72.52 | 74.22 | – |
| Same-pipeline EffB0 (4.0 M) | video | 82.51 | 75.69 | 78.19 | – |
| EfficientNet-b0, Guo 2024 (≈5.3 M) | video, 8 fr | 82.77 | 73.57 | – | – |
| SFMFNet, Lv 2025 (6.64 M) | frame | 81.11 | 73.07 | 86.03 | 87.81 |
| SBI + EfficientNet-b1, Shiohara 2022 (≈6.5–7.8 M) | video | 91.16 | – | 84.58 | – |
| GenD teacher (≈304 M) | video | 95.34 | 86.79 | 90.96 | 96.74 |

- At frame level KD trails SFMFNet by 4.2 / 0.6 / 11.8 points; at video level it trails SBI-b1 by 7 / 7 points. A rank-B reviewer reads the paper's own numbers as "a weak lightweight detector, made less weak by KD". The paper's defence ("protocols differ") is legitimate but must be shown in a table with explicit protocol flags, not buried.
- The DFDCP gap of ~12 points to SFMFNet is suspicious enough (project targets file already notes DeepfakeBench's DFDCP set may differ) that the paper should state which DFDCP split it uses and whether 654 videos match DeepfakeBench's.
- Both rank-B conferences and Q2 journals routinely desk-review on "no SOTA table". Fixable with text and a table; the numbers exist.

## 4. [Serious; text + small measurement] The deployment claim ("four times slower on a CPU thread") is weakly measured and internally inconsistent

- Two different single-thread CPU latencies are given for the same MobileNetV4 at 224 px: 13.5 ms (l.90, vs RES320 20.3 ms) and 15.3 ms (l.96, vs EffB0 62.8 ms). Neither is in the shared results file, so neither can be verified; the CPU model of "the Colab host" is unstated; runtime (PyTorch eager? ONNX? TFLite?) is unstated.
- The 4.1× ratio (62.8/15.3) exceeds the 2.1× GMAC ratio and the 1.6× T4 ratio (11.5/7.1). PyTorch-eager single-thread fp32 on a server CPU over-penalises EfficientNet's SE blocks and depthwise convolutions; on mobile runtimes (TFLite/XNNPACK, Core ML, NNAPI) the gap is typically much smaller. Since this ratio is now the *only* reason to prefer MNV4+KD over plain EffB0, it carries the paper's practical claim and must be measured on a deployment runtime (ONNX Runtime or TFLite on an ARM device or at least multi-thread x86 with the CPU model named), with mean ± sd over repeated runs.
- The word "four times slower" also appears in the abstract and conclusion. Fixable with a ~1-hour measurement.

## 5. [Serious for framing; text-only] Title, "pre-registered" label and confirmatory scope still over-sell the design

- **"What Helps a Lightweight Deepfake Detector Generalise?"** promises an answer about generalisation. The confirmatory evidence is on three benchmarks that were used during development (seed-42 exploration, DEG/RES320 screening, choice of the ±1.5 margin — log entry 2026-11-23 "scope"), and the only fresh data (DFD, WildDeepfake) do not confirm KD and rank the levers differently. The honest answer to the title's question is "on the sets we developed on, KD; on fresh sets, we cannot tell". A reviewer will see the title as overclaiming relative to Findings.
- **"Pre-Registered".** The registration is a local git commit (l.57), not a public, third-party-timestamped registry. The margin and two of five arms were chosen after seeing seed-42 data. H5 (threshold 0.85) and H1 were frozen after seed-42 diagnostics had already shown the SBI cue and the baseline level (memory/log: D1 found the blend-boundary cue on seed 42), making them low-severity predictions. In CV/ML venues, where pre-registration is rare, an unverifiable "pre-registered" in the title invites a credibility audit that this design only partly survives. Text fixes: (i) deposit plan + lock + scripts on OSF/Zenodo now (anonymised for review) and cite the DOI with its date, stating plainly that the deposit post-dates the runs and that the git commit hash is the only pre-run timestamp; or (ii) use "pre-specified".
- **Stop criterion breach, undisclosed as such.** The plan states "Không thêm seed sau khi xem kết quả" (no seeds added after seeing results). The addendum adds seed 2026 for SBI/DEG/RES320. This is legitimately labelled exploratory and changes no verdict (verified), but the paper should say that the plan's stop rule forbade it and why it is reported anyway.
- **"Began as a method paper on BAKD"** (l.57). Commendably honest; reviewers will nonetheless read the arc "method failed → reframed as a pre-registered study" as a repackaged negative result. The paper should lean into the negative result explicitly (BAKD/gate/SBI/feature-KD do not help) rather than headline a 3-point KD gain that its own addendum deflates.

## 6. [Serious for journals; fixable only with new experiments] Single training set, single teacher, single recipe, low power

- One training set (FF++ c23), one teacher (GenD-CLIP, trained on that same set), one student recipe, essentially one student (EffB0-KD is exploratory). Seeds control only data order/augmentation/projection; init, SBI bank and teacher cache are fixed (disclosed, l.42), so intervals understate variance.
- n = 4 (df = 3) or 3 (df = 2). KD's H2 verdict survives the pre-registered exclusion of seed 42 but not its inclusion (+2.69 [1.00, 4.37], l.113). H4 for KD is refuted by 0.08 points (upper bound −2.08 vs −2.00).
- The addendum adds ~40 intervals (8 arms × 3-OOD/per-set/held-out) with no multiplicity control; the paper reads several of them as findings ("logit term carries the gain", "gate adds nothing") — fine as exploratory, but they appear in the abstract and conclusion with confirmatory-sounding verbs.
- For a Q2 journal, reviewers will expect at least a second training set (e.g. train on DFDC or FF++ raw / a DeepfakeBench protocol) or a second teacher (a non-CLIP or FF++-free detector) to make the "lever comparison" general. This cannot be fixed with text.

## 7. [Serious; experiment needed for full fix] Held-out non-confirmation is the most informative result and is under-exploited

- DFD (near-OOD; E0 87.99) and WildDeepfake (806 sequences) are the only uncontaminated tests. KD: +0.68 [−0.28, 1.65], +2.85 [−0.60, 6.31]; KD−LS: +0.92 [−0.87, 2.70], +0.59 [−1.63, 2.80] (CIs not in the shared JSON; point estimates verified). On WildDF the *feature-only* arm (+4.11 [1.46, 6.76]) and the ungated arm (+4.79 [3.10, 6.49]) beat KD, which contradicts "the logit term carries the gain" outside the development sets. The abstract states the logit claim without this qualifier.
- DF40 is pipeline-confounded and reuses the Celeb-DFv2 test reals; it should be removed from any "held-out" sentence or presented purely as a confound demonstration.
- A rank-B reviewer will ask for one genuinely fresh, modern benchmark (e.g. Deepfake-Eval-2024 [chandra-2025, already cited], FFIW, or DF40 with its own reals). Scoring existing checkpoints is cheap (no training).

# Minor Issues

1. **Latency inconsistency** — 13.5 ms (l.90) vs 15.3 ms (l.96) for the same model/setting; reconcile or explain (different sessions?), give CPU model, runtime, repetitions (see Major 4).
2. **H4 now self-declared uninformative** (l.88: "H4 does not isolate teacher-specific transfer"). Keep, but drop "Refuted for KD" from any sentence that implies transfer; Table 1 should mark H4 "Refuted (not diagnostic; see text)".
3. **DFDC 4,704 / DFDCP 654 cohort definitions** still unexplained; state the exclusion rule and whether it is class-balanced.
4. **"The teacher separates real from SBI frames at 0.938"** (l.61) — frames, while H5 is at video level; clarify.
5. **Paired vs column means** — Table 2 caption explains it; the addendum table mixes 4-seed SBI/DEG/RES320 elsewhere in text with 3-seed values in Table 2 and Fig. 2; state which seed set each figure uses.
6. **WildDeepfake "every arm exceeds E0 by 2.85 to 5.88"** uses 3-seed values for SBI/DEG/RES320; with four seeds DEG is +5.73 and SBI +3.57 — say which.
7. **BAKD lower bound "1.50"** (Table 1): JSON gives 1.49989; print 1.4999 or "1.50 (just below)" since it decides the verdict.
8. **LDFnet "963 K"** (l.28) is not verified in any reference file; check against the TCSVT paper.
9. **EfficientNet-b0 parameter count**: 4.0 M (binary head, this paper) vs ≈5.3 M (Guo, 1000-class head). Note the difference once to pre-empt a "wrong number" comment.
10. **"KD adds nothing at inference, which makes it the cheapest lever to keep"** (l.117) ignores the one-off ~304 M-parameter teacher pass and the dependency on a released foundation-model checkpoint (and its licence).
11. **Training code availability**: supplementary lists plan, frame lists, analysis scripts — add training/notebook code, or state why not.
12. **Seed-42 code diff** must be described (Major 1).

# Editorial

- Template: ICIP uses the `spconf` style; IJCNN/ICPR use IEEE conference templates. Page limits: the 6-page length fits IJCNN-style limits but likely not ICIP if ICIP keeps a 4 + 1 format (the round-2 collated table records "6 incl." for ICIP 2027 — **uncertain; verify in the 2027 call**).
- Abstract (~230 words) packs confirmatory and exploratory claims into one paragraph; separate them with "Pre-registered tests show … Exploratory controls added after review suggest …".
- "Refuted for KD (beneficial)" is still opaque for CV readers; add a one-line gloss in Table 1's caption that H2 was an equivalence (null-effect) prediction.
- Fig. 2 (forest) is the most persuasive object in the paper; add the addendum arms (KD-logit, LS, EffB0) to it and drop part of the dense addendum paragraph (l.96, ~250 words).
- Contribution 3 ("A fully reported pre-registered, multi-seed protocol") is a process, not a result; rank-B reviewers rarely accept this as a contribution. Merge into contribution 1 or reframe as "a reusable evaluation protocol with released frame lists and scripts".

# Methodological Assessment

**ML reproducibility**

| Item | Status |
|---|---|
| Data, splits, frame sampling, crop size | Reported |
| Cohort exclusions (DFDC 4,704, DFDCP 654) | Missing |
| Full recipe (optimiser, schedule, aug, loss, selection) | Reported |
| KD constants and provenance | Reported ("from our pilot protocol") |
| Teacher checkpoint pin | Reported (HF revision 891ce014) |
| Teacher training data | Not stated (available in GenD paper: FF++ c23) |
| Seeds and what they cover | Reported, limitations disclosed |
| Compute | Reported (~10 GPU-h confirmatory; addendum ~13–14 T4-h per addendum file, not in paper) |
| Software versions | Reported |
| Latency protocol | Incomplete (CPU model, runtime, repetitions) and inconsistent |
| Code / data release | Partial (no training code statement) |
| Same-protocol baselines | One (EffB0); no SOTA table |

**Pre-registration reporting**

| Item | Status |
|---|---|
| Hypotheses and decision rules frozen before confirmatory runs | Yes (local commit; hash-locked lists) |
| Public, verifiable timestamp | **No** |
| Confirmatory vs exploratory separation | Good in Results; **blurred in abstract/conclusion** (LS, logit claims) |
| Deviations listed | Yes, unusually complete (l.57) |
| Post-hoc elements disclosed (margin, arms, test-set reuse) | Yes |
| Stop-rule breach (added seeds) disclosed as breach | No (only as "exploratory") |
| Multiplicity | Confirmatory: none across levers (stated; KD survives Bonferroni anyway). Exploratory: none, ~40 intervals |
| HARKing risk | Moderate: title/framing changed after results (allowed by plan rule); H1/H5 frozen after seed-42 diagnostics (low-severity tests); abstract adopts favourable reading of an "unresolved" addendum rule |

# Falsification Test

I checked each verdict against the plan's falsification criteria (plan l.25–30) and the numbers.

| H | Plan criterion | Paper verdict | Does it follow? |
|---|---|---|---|
| H1 | Refuted if E0 mean ≤ 82.77 (CDF) or ≤ 73.57 (DFDC) | Refuted (77.40; 72.19) | Yes. Upper bounds 80.02 / 73.25 also below. Caveat: severity low, and the confound in Major 1 makes "baseline below reference" partly a property of the code version. |
| H2 | Refuted for L if 90 % CI wholly outside ±1.5; lower > +1.5 ⇒ beneficial | KD beneficial; SBI, BAKD inconclusive | Yes. KD lower 2.46 > 1.5; BAKD lower 1.49989 < 1.5 (correctly inconclusive). Robust to 8 frames; **not** robust to including seed 42. |
| H3 | Refuted if either Δ is not significantly negative after Holm | Refuted (OOD); FF++ part holds | Yes. |
| H4 | Refuted if KD or BAKD reduce rate by > 2 pp with one-sided CI excluding −2 | Refuted for KD; BAKD inconclusive | Yes, by 0.08 pp. The authors' own addendum control shows the measure tracks AUROC (slope −0.60/pt; predicted −2.44 vs observed −2.79; non-distilled EffB0 −2.53), so the test is not diagnostic of transfer — the hypothesis was mis-specified, which the paper now admits. |
| H5 | Refuted if mean < 0.85 | Confirmed (0.914) | Yes; but the prediction was set after the seed-42 D1 diagnostic and uses validation reals that also drive checkpoint selection (disclosed). Low severity. |

The verdicts are honestly derived. The problem is not rule-following; it is that two of five hypotheses (H1, H5) were low-risk, one (H4) was non-diagnostic, and the one informative verdict (H2-KD) rests on development sets and on a baseline whose level is confounded with a code change.

# Evidence grading — headline claims (abstract and contributions)

Grades: A = strong (confirmatory, robust, independent data); B = moderate (confirmatory but limited/fragile); C = weak (exploratory, small n, or unverifiable inputs); D = overstated relative to the authors' own rules/data.

| # | Claim (location) | Evidence | Grade |
|---|---|---|---|
| 1 | "Only KD exceeds a ±1.5-point equivalence margin: +3.41 … (90 % CI 2.46–4.37)" on the three development sets (abstract; contribution 1) | 4 confirmatory seeds, paired t, positive on every seed (2.25–4.14), bootstrap concordant, robust to 8 frames. Weakened by: sets used in development; margin chosen after seed 42; fixed init/teacher cache; becomes inconclusive with seed 42 included; baseline level confounded with code version (Major 1). | **B−** (would rise to B+ if a current-code seed-42 rerun removes the confound) |
| 2 | "The logit term carries the gain, which exceeds label smoothing on the development sets … lifts the student to a same-pipeline EfficientNet-b0 that is four times slower on a CPU thread" (abstract; contribution 1) | Exploratory, post-review, 4 seeds. Logit: KD-logit − KD −0.34 [−1.22, 0.54] supports "logit ≈ KD" on dev sets; contradicted on WildDF where KD-feat/KD-nogate do better. LS: pre-specified reading = "unresolved"; abstract states the favourable reading. EffB0 parity: verified (78.80 vs 78.78). Latency: not in results file, two inconsistent MNV4 values, unspecified CPU/runtime. | **D** for the LS clause; **C** for logit and latency; **B** for EffB0 parity on 3-OOD |
| 3 | "SBI and its combination with distillation give positive but inconclusive gains; degradation and a larger input do not lower OOD AUROC; on the clean held-out sets … the larger input is the only lever that improves on both; the baseline already detects SBI images (0.914)" (abstract; contribution 2) | SBI/BAKD inconclusive: correct per rule. DEG/RES320 not lower: correct (H3 refuted). RES320 on held-out: descriptive, 3 seeds, no multiplicity control, but holds with 4 seeds (DFD +2.40 [1.41, 3.40]; WildDF +4.50 [1.59, 7.41]). H5: confirmatory but low-severity. | **B** (SBI/DEG/RES320 on dev sets); **C** (held-out ranking); **B−** (H5) |
| 4 | "A fully reported pre-registered, multi-seed protocol, including its deviations" (contribution 3) | Deviations are genuinely thorough (l.57). "Pre-registered" rests on a local git commit, not a public registry; margin/arms post-seed-42; added seeds breach the stop rule (exploratory). | **C** for "pre-registered"; **A−** for "deviations fully reported" |

## Addendum number verification (paper vs `addendum_results.json`)

All checked values match to the printed precision: KD-logit +3.07 [2.06, 4.09]; KD-feat +0.92 [−0.36, 2.21]; KD-nogate +3.90 [2.78, 5.03]; LS +1.14 [−0.37, 2.65]; EffB0 +3.43 [3.15, 3.71]; EffB0-KD +3.76 [3.39, 4.13]; KD-logit − KD −0.34 [−1.22, 0.54]; KD-nogate − KD +0.49 [−1.05, 2.04]; KD − LS +2.27 [0.66, 3.88]; EffB0-KD − EffB0 +0.33 [−0.32, 0.98], CDF −1.77, DFDCP +2.84; EffB0 CDF 82.51 / DFDC 75.69; 4-seed SBI +1.72 [0.77, 2.67], RES320 +1.44 [0.97, 1.91], DEG −0.16 [−1.13, 0.80], DEG DFD −3.79 [−4.64, −2.93]; H4 slope −0.60, predicted −2.44, observed −2.79, EffB0 −2.53; all held-out Δ point estimates in Table 3 (DFD/WildDF); 3-OOD means ± sd for all eight Table-3 rows (recomputed from per-seed values); frame-level KD 76.89 / 72.52 / 74.22; teacher held-out 96.74 / 89.19 / 86.37; 3-seed Table-2 3-OOD means for SBI/DEG/RES320 (77.11 / 75.23 / 76.70) and their paired Δ.
**Not verifiable from the file:** KD − LS held-out CIs [−0.87, 2.70] and [−1.63, 2.80] (point estimates +0.92 / +0.59 match); all latencies (15.3, 62.8, 7.1, 11.5, 13.5, 20.3 ms) and GMACs.

# Discipline-Specific Check (media forensics / ML reproducibility)

- **Pipeline confound audit**: good practice (file-size/area AUROC); DF40 correctly flagged. Extend to JPEG quantisation tables / resolution history for WildDF.
- **Video vs frame level**: both now available; comparison table missing (Major 3).
- **Face-detection failure bias**: DFDC/DFDCP exclusions unexplained (Minor 3).
- **Teacher–test leakage**: resolvable from the GenD paper (FF++ c23); currently "not checked".
- **Deployment realism**: single-thread PyTorch CPU on a cloud host is not a device measurement (Major 4).
- **SBI re-implementation**: still unvalidated against official code; the ~10-point gap to SBI-b1 makes SBI conclusions implementation-dependent (disclosed, l.117).

# Cited Evidence Audit (5 spot checks)

| Citation | Claim in manuscript | Source check | Verdict |
|---|---|---|---|
| shiohara-2022 (references/SBI.pdf, Table 7) | SBI with EfficientNet-b1 reaches 91.16 CDF and 84.58 DFDCP (l.28, l.117) | Table 7 row "EfficientNet-b1 99.10 91.16 84.58 80.23 88.77" | **Supported.** "About 6.5 M" is plausible for B1 with a binary head (7.8 M with ImageNet head); state the basis. |
| yermakov-2026b (references/2026_GenD.pdf) | Released GenD teacher uses CLIP ViT-L/14 (l.44); training data "not checked" (l.119) | Paper lists CLIP ViT-L/14-224 (~304 M params) and states "Following the standard protocol, we train the model on the FaceForensics++ dataset … c23"; ablations also train on FFIW and DSv2 | **Supported for backbone; manuscript under-uses the source** — teacher training data is documented (FF++ c23) for the standard model; verify the HF revision corresponds to it. |
| guo-2024 | EfficientNet-b0 video AUROC 82.77 CDF / 73.57 DFDC, 8 frames (l.73) | No PDF in references/; bib annote records Table I verified 2026-11-22 with these values | **Consistent with project record; not independently re-checked** in this round. |
| lv-2025 | SFMFNet 6.64 M; frame-level 81.11 / 73.07 / 86.03 (l.119) | No PDF; bib annote records Table 2 values .8111 / .7307 / .8603, 6.64 M | **Consistent with project record; not re-checked.** DFDCP split comparability unverified (Major 3). |
| beyer-2022 | "Fixed teacher" setting found weakest (l.115) | Not in references/; from my knowledge of the paper, precomputed teacher predictions on fixed crops ("fixed teacher") performed worst among the compared teaching settings and overfit | **Likely supported** (from reviewer knowledge; not verified against a local PDF). |

# Venue assessment (rank B / Q2)

**Venue facts.** From the round-2 collated table (verified 2026-11-24 against ICORE2026/official calls): ICIP, IJCNN, IJCB, FG are CORE B; FG 2027 deadline (9 Oct 2026) has passed; ICIP 2027 deadline 31 Mar 2027; IJCNN 2027 31 Jan 2027; IJCB ~9 Apr 2027 (third-party source). **Uncertain:** ICPR's current CORE rank and 2026/2027 cycle (ICPR is biennial; I cannot confirm the next deadline); ICIP 2027 page format (4 + 1 vs 6 incl.). Journal quartiles for MTAP, JVCIR, SPIC, IET Image Processing and J. Imaging vary by subject category and year in SJR/JCR — **treat "Q2" as uncertain per journal and check the current SJR category you target.**

## Reasons a rank-B / Q2 reviewer would reject

| # | Reason | Severity | Fix type |
|---|---|---|---|
| R1 | **Novelty**: the only positive lever is standard logit KD from a stronger teacher; gate/BAKD/feature-KD fail; contribution is an empirical comparison on one setup | Serious (borderline fatal at ICIP/ICPR if framed as "method"; survivable if framed as a careful negative/benchmark study) | Text (reframe) |
| R2 | **Absolute AUROC vs SOTA lightweight**: 7–12 points below SBI-b1/SFMFNet on CDF/DFDCP; equal to a same-pipeline EffB0 | Serious | Text + table (fixable); closing the gap needs experiments (out of scope) |
| R3 | **Baseline/code-version confound** (Major 1) | Serious → fatal if the rerun shows E0 ≈ KD | Experiment (~1–2 T4-h) |
| R4 | **Held-out non-confirmation** of the headline lever; ranking reversal | Serious (it undercuts the title's question) | Text (reframe as "development-set gain that does not transfer"); experiment for a fresh benchmark (scoring only, cheap) |
| R5 | **Post-hoc addendum** carries the abstract's mechanism claims; LS reading "unresolved" stated favourably | Serious but text-fixable | Text |
| R6 | **Single training set / teacher / recipe; n = 3–4; fixed init and teacher cache** | Serious at Q2 journals; fixable-by-disclosure at rank-B conferences | Experiments (second training set or teacher) for a journal |
| R7 | **"Pre-registered" not publicly verifiable; margin/arms post-hoc; stop-rule breach** | Fixable | Text + public deposit |
| R8 | **Deployment claim** (4× CPU) weakly measured, inconsistent | Fixable | Small measurement |
| R9 | **Title/framing vs findings** ("What helps … generalise?" when generalisation is not confirmed) | Fixable | Text |
| R10 | **Template/length** (IEEEtran 6 pages; ICIP format uncertain) | Fixable | Text/format |

None is fatal *by itself* except possibly R3, depending on the rerun outcome. The combination R1 + R2 + R4 is what produces a reject: "small, non-novel, non-transferring gain on a weak lightweight baseline".

## Acceptance estimates (reviewer judgment, not data)

| Venue type | Current manuscript | After text-only fixes | After text + minimal runs (below) |
|---|---|---|---|
| ICIP (CORE B; large, signal-processing audience) | 15–25 % | 25–35 % | 35–50 % |
| IJCNN (CORE B; broad NN audience, empirical studies accepted) | 20–30 % | 30–40 % | 40–55 % |
| ICPR (rank uncertain; broad) | 15–25 % | 25–35 % | 35–45 % |
| IJCB (CORE B; biometrics/face-security) | 10–20 % (weak biometric angle) | 20–30 % | 30–40 % |
| FG (CORE B) | Deadline for 2027 passed | – | – |
| Q2 journal (MTAP / JVCIR / SPIC / IET IP / J. Imaging) as a 6-page paper | 5–15 % (reject or major revision: too thin) | 10–20 % | 30–50 % only with a journal-length extension (second training set or teacher, SOTA table, device latency, fresh benchmark) |

Ranges reflect the paper's quality relative to typical submissions at these venues as I judge it; they are not based on published acceptance statistics.

## Minimal changes to move me from reject to weak accept (CORE-B conference)

**Experiments (≈3–6 T4-hours total):**
1. **Resolve the code-version confound** (Major 1): re-run seed 42 (E0, KD) on the current code; report the code diff. If E0 drops to ~75, say so in one sentence and the KD headline is strengthened; if not, the paper must be reframed around the confound.
2. **Device-realistic latency** (Major 4): ONNX Runtime/TFLite (or at least named CPU, 1 and 4 threads, repeated runs) for MNV4, MNV4-RES320 and EffB0; reconcile 13.5 vs 15.3 ms.
3. **One fresh benchmark, scoring only** (Major 7): score the existing 40+ checkpoints on a dataset never used in development (e.g. Deepfake-Eval-2024 video subset or FFIW). No training needed.
4. *(Optional, strengthens Major 2)* Label smoothing at teacher-matched entropy, 4 seeds (~2 T4-h).

**Text only:**
5. Retitle to match the findings, e.g. "Distillation, Self-Blending and Input Changes for a 2.5 M-Parameter Deepfake Detector: Gains on Development Benchmarks Do Not Transfer" — and drop "Pre-Registered" from the title unless a public, dated deposit (OSF/Zenodo DOI) is cited; keep "pre-specified" in the body.
6. Abstract/discussion/conclusion: replace "exceeds label smoothing" with the pre-specified "unresolved"; qualify "logit term carries the gain" with "on the development sets"; separate confirmatory and exploratory sentences.
7. Add a one-column comparison table with published lightweight detectors (params, GMACs, level, frames, CDF/DFDC/DFDCP/DFD) with explicit protocol flags; state the DFDCP split.
8. State the teacher's training data (FF++ c23 per GenD paper, after checking the HF revision) and discuss train-set-teacher targets as a reason for LS-like behaviour.
9. Disclose the added-seed stop-rule breach; explain DFDC/DFDCP cohort sizes; add training-code availability; fix template.
10. Reframe the contribution list around the most defensible message: "for a <3 M detector, none of the popular generalisation levers yields a gain that survives fresh data; KD's development-set gain equals one backbone step and is not separable from label smoothing" — a clear, useful negative result is more acceptable at CORE B than a weak positive one.

For a **Q2 journal**, additionally: a second training set or second teacher (≥3 seeds), a second student family (MobileNetV3/EdgeNeXt-XS), official-SBI validation of the re-implementation, and an expanded related-work section on KD for forgery detection (2023–2026).

# Overall recommendation (adversarial)

**Reject in current form** for CORE-B conferences (3.5–4/10) and Q2 journals. The work is careful and transparent, and every number I could check is correct; but after the addendum the positive finding is small, conventional, not separable from label smoothing under the authors' own rule, matched by a same-pipeline EfficientNet-b0, not confirmed on fresh data, and possibly inflated by an unexplained baseline drop tied to a code change. With the code-version rerun, a device-level latency measurement, one fresh benchmark and an honest re-titling around a negative result, I would move to **weak accept (5.5–6/10) at IJCNN/ICIP-class venues**.
