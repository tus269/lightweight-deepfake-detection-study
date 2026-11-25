---
title: "Constructive review, round 3: What Helps a Lightweight Deepfake Detector Generalise?"
reviewer: peer-reviewer subagent (constructive)
role: constructive
date: 2026-11-26
manuscript: output/paper/main.qmd (rendered main.pdf, 6 pages IEEEtran incl. references)
reporting_standard: ML reproducibility checklist (NeurIPS-style) + pre-registration reporting (deviations, confirmatory/exploratory separation)
discipline: computer vision / media forensics
inputs_checked:
  - input/ideas/lightweight-negative-analysis-plan.md (H1–H5, falsification criteria)
  - input/ideas/lightweight-negative-analysis-addendum-1.md
  - work/BAKD_addendum/results/addendum_results.json
  - output/paper/reviews/2026-11-24-*.md and 2026-11-24-r2-*.md
  - references/SBI.pdf, references/2026_GenD.pdf, literature/pdfs/2302.10437_TwoInOneKD.pdf, knowledge/_meta/log.md
---

# Summary

The paper tests five training levers (SBI, foundation-model KD, SBI+KD, degradation augmentation, 320 px input) on a 2.49 M MobileNetV4-Conv-Small trained on FF++ c23. It uses hypotheses frozen after one exploratory seed, 3–4 confirmatory seeds, and three held-out sets locked before training. Only KD clears the ±1.5-point equivalence margin on the development 3-OOD mean (+3.41 [2.46, 4.37]). The held-out sets do not confirm this and rank the levers differently. Exploratory controls run after review attribute the gain to the logit term, show that the gate is useless, and put MobileNetV4+KD level with a same-pipeline EfficientNet-b0 at about a quarter of its single-thread CPU latency.

Round-3 verdict: **minor revision, text only.** Every number I checked against `addendum_results.json` and the log matches. All five verdicts follow the plan's rules. All round-2 majors are resolved or reduced to disclosure wording, except one: the teacher's training data. The GenD paper itself settles that question, so it is a one-sentence fix (Major 2).

## Round-2 status

| R2 item | Status in r3 | Where |
|---|---|---|
| N1 held-out ranking reversal not stated | **Resolved.** Stated in the abstract, contribution 2, the held-out paragraph and the Conclusion | Abstract; §1 bullet 2; §3 "Held-out sets"; §5 |
| N2 claim inconsistencies (Conclusion vs Results, H3 row, novelty vs SBI-b1) | **Resolved.** H3 row shows that the FF++ part holds; the intro is qualified with "down to EfficientNet-b1" | Tbl. 1 row H3; §1 para 2 |
| N3 KD unablated | **Resolved** by Addendum 1 (KD-logit, KD-feat, KD-nogate, LS) | §3 "Exploratory controls"; Tbl. 3 |
| N4 no same-protocol comparison | **Largely resolved.** Same-pipeline EffB0 reproduces the published numbers; SFMFNet and SBI-b1 gaps stated | §3 last para; §4 para 3; Limitations |
| N5 "pre-registered" rests on a local commit | **Partly.** Disclosed honestly, but there is still no public timestamp | §2 "Pre-registration and deviations" |
| N6 seed imbalance | **Resolved.** Budget reason stated; 4th seed run as exploratory, and verdicts are stable | §2; §3 last para |
| Teacher training data | **Not resolved.** Still "did not check"; easy fix, see Major 2 | §4 Limitations |
| CPU model / latency protocol, DFDC cohort exclusion rule, data licences | Not resolved (minor) | §2, §3 |

# Major Issues

These are the issues most likely to decide acceptance at a rank-B or Q2 venue. Each comes with the smallest fix.

1. **The headline contribution needs a sharper "so what" for a rank-B reviewer (text only).** As written, the take-home is "KD from a stronger detector helps a small student on dev sets, but not on held-out sets, and the gain equals a slightly larger backbone". A reviewer can read that as an expected result. The repository already holds three stronger and better-supported messages. The paper states each of them, but only in passing:
   - (a) **Calibrated pipeline.** The same-pipeline EffB0 reproduces the published EfficientNet-b0 numbers (82.51 vs 82.77 on CDF; 75.69 vs 73.57 on DFDC; §3 "Exploratory controls"). So the low E0 baseline (H1 refuted) is a property of the backbone, not a broken pipeline. This is the strongest defence against the usual "your baseline is weak" objection. Say it in one sentence in the H1 paragraph and in the Limitations.
   - (b) **Accuracy/cost result.** MNV4+KD = 78.78 vs EffB0 = 78.80 on 3-OOD, at 0.18 vs 0.38 GMACs and 15.3 vs 62.8 ms on one CPU thread. A deployment-oriented reviewer (ICIP, IJCNN, MTAP, JVCIR) values exactly this. Promote it to contribution 1, stated as "matches EfficientNet-b0 at 4× lower CPU latency on development sets", with the WildDF caveat (EffB0 +7.21 vs KD +2.85).
   - (c) **Methodological warning.** Development-set rankings do not survive locked held-out sets (RES320 is the only lever whose interval excludes zero on both clean sets; KD ranks 3rd and last). This is the most citable finding and fits the "Pre-registered protocol" bullet. Consider making it the opening sentence of the Discussion.

   A small Pareto plot or a 2-row cost table (params / GMACs / CPU ms / 3-OOD / DFD / WildDF for MNV4, MNV4+KD, EffB0) would cost about 0.15 page. All of its data exist in `addendum_results.json` and §3.

2. **Teacher training data: state it, because the GenD paper answers the question (text only).** §4 Limitations says the teacher's training data was not checked for overlap. The GenD paper (references/2026_GenD.pdf, "Training data" and "Validation data" paragraphs) states that the model is trained on FF++ under the standard protocol. Model selection used a custom validation set built from CDFv3 (Celeb-DF++), DeepSpeak v1/v2 and FFIW, "ensuring that test samples from these datasets are not present". So the teacher was **not trained** on Celeb-DFv2, DFDC or DFDCP. It was **selected** on data from the Celeb-DF family, which may share identities or source videos with Celeb-DFv2 test (uncertain; Celeb-DF++ extends Celeb-DF). Replace "did not check" with roughly this: "GenD is trained on FF++ and its checkpoint was selected on a validation set that includes Celeb-DF++ [yermakov-2026b]; indirect exposure to Celeb-DF-domain data cannot be excluded, which may inflate the teacher's and KD's Celeb-DFv2 numbers." This also explains why KD's gain concentrates on Celeb-DFv2 (+6.8) and is smallest on DFDCP (+1.1), which is a useful insight rather than a weakness. Also verify that the pinned Hugging Face revision (891ce014) is the FF++-trained CLIP ViT-L/14 checkpoint and not a variant trained on more data. If you cannot verify it, say so.

3. **The KD-vs-label-smoothing wording runs ahead of the pre-specified reading rule (text only).** The addendum's rule 2 classifies the outcome as *unresolved*, because LS − E0 (+1.14 [−0.37, 2.65]) crosses the margin, and `soft_label_reading = "unresolved"` in the JSON. The Results paragraph reports this correctly. The abstract ("which exceeds label smoothing on the development sets") and the Discussion ("so the teacher's soft labels carry more than generic smoothing") read as a resolved finding. A strict reviewer will spot the tension, because the paper's selling point is rule-following. Fix: "KD − LS is positive on the development sets (+2.27 [0.66, 3.88]), but under our pre-specified rule the soft-label question is unresolved". In the Discussion, use "suggests" instead of "so … carry more".

4. **Pre-registration credibility (text, plus an archive upload).** The disclosure in §2 is exemplary, but "committed to a local repository" invites the objection that the plan was rewritten after the fact. Minimal fix: deposit the plan, the addendum, the lock file (SHA 5809dd74…) and the analysis scripts in an anonymised archive (anonymous.4open.science for double-blind; OSF/Zenodo at camera-ready). Cite the git commit hashes and the lock SHA in the text. An archive created now does not back-date the plan, so say "time-stamped by commit hash; archived at submission" rather than "registered". Consider "pre-specified" in body text if a venue's reviewers are strict about registries. "Pre-registered" in the title is defensible given the dated lock and the explicit deviation list.

# Minor Issues

1. **CPU latency inconsistency.** §3 H3 gives MNV4 at 13.5 ms on one CPU thread; §3 Exploratory gives 15.3 ms. These are presumably different sessions, since the addendum says "same session" only for the EffB0 comparison. State the CPU model, the runtime (PyTorch eager? `torch.set_num_threads(1)`), warm-up and repetitions, and either use one session for all latencies or say that they differ by session.
2. **Cohort sizes.** DFDC 4,704 of 5,000 and DFDCP 654: state the exclusion rule (face-detection failure?) and whether it differs by class (raised in r2 and still open).
3. **Face preprocessing.** "DeepfakeBench-style landmarks" does not name the detector, the crop margin or the alignment. One clause is enough.
4. **H4 control.** The slope analysis (−0.60 pp per AUROC point; KD predicted −2.44, observed −2.79) is the right control. Two small additions: (i) say that the fit uses five non-distilled arms, one of them a different backbone (EffB0); (ii) KD-nogate (−3.65 observed vs ≈ −2.33 predicted from +3.90) and KD-logit (−2.36 vs ≈ −1.83) lie further below the line than KD. That hints at some teacher-specific transfer, without intervals. Mention it in one clause or leave it for the journal version. Do not overclaim.
5. **KD-feat − KD** (−2.49 [−4.06, −0.92]) is in the JSON but not in the text. It is the direct evidence that removing the logit term hurts. One parenthesis.
6. **Frame-level comparison.** The Limitations quote frame-level KD (76.89 / 72.52 / 74.22). A reviewer may also want frame-level E0 and EffB0 (71.22…; 77.08 / 73.57 / 76.76), because frame-level EffB0 3-OOD (75.80) > KD (74.54), while video-level they tie. One sentence keeps the parity claim honest.
7. **Data licences / ethics.** FF++, DFDC and Celeb-DF are released under research agreements. IJCB and FG-type venues usually expect a short ethics or data-use statement. Two lines.
8. **Code availability.** "Supplementary material" is fine for review. Add an anonymised link and a camera-ready promise.
9. **EER-threshold metrics.** Many rank-B forensics reviewers look for ACC/EER next to AUROC. The predictions exist, so a supplementary table is cheap.

# Editorial

- The abstract is dense (≈ 230 words with nested qualifiers). Split the sentence "Exploratory controls added after review show that …" into two, and drop "(AUROC 0.914)" from the abstract.
- §1 bullet 1 mixes confirmatory and exploratory evidence in one bullet. Put the EffB0 parity in its own "exploratory" bullet so the separation is visible at a glance.
- Tbl. 3 caption: "MobileNetV4 arms have 2.49 M parameters, EffB0 arms 4.01 M" — the text says 4.0 M. Harmonise.
- "Held-out (descriptive)" vs "clean held-out sets": define "clean" once (= not flagged by the file-size audit).
- §4 heading "What limits self-blending, and what the input changes do" covers two topics. Splitting it adds clarity at no length cost.

# Methodological Assessment (ML reproducibility + pre-registration reporting)

| Checklist item | Status | Evidence |
|---|---|---|
| Hypotheses and decision rules stated before confirmatory runs | Yes (local, dated, hash-locked) | §2 "Pre-registration and deviations"; plan file |
| Confirmatory vs exploratory clearly separated | Yes, with one wording lapse (Major 3) | Tbl. 1 vs Tbl. 3; "Exploratory controls added after review" |
| All deviations listed, split before/after results | Yes, exemplary | §2 last paragraph |
| Multiple seeds, paired tests, intervals | Yes (3–4 seeds; 90 % t-CI; hierarchical bootstrap secondary) | §2 "Evaluation and statistics"; §3 H2 |
| Sources of variance not covered stated | Yes (init weights, SBI bank, teacher cache fixed) | §2 "Shared recipe"; Limitations |
| Hyperparameters, software versions, hardware, compute budget | Yes (15 ep, AdamW 2e-4, PyTorch 2.14, timm 1.0.31, T4, ~10 GPU-h) | §2 "Shared recipe" |
| Pinned external model versions | Yes (timm tags; GenD HF revision 891ce014) | §2 |
| Test-set leakage controls | Good (held-out lock before training; file-size/area confound audit) | §2; §3 "Run integrity", "Held-out" |
| Teacher training data / contamination | **Missing, but answerable** (Major 2) | Limitations |
| Latency protocol (CPU model, runtime) | Incomplete (Minor 1) | §2, §3 |
| Data preprocessing (detector, crop) | Incomplete (Minor 3) | §2 "Data" |
| Code/data availability | Supplementary only (Minor 8) | §2 |
| Negative/inconclusive results reported | Yes, fully (SBI, BAKD inconclusive; held-out non-confirmation) | §3 |

Overall, reporting quality is well above the norm for the venues in question. The deviations paragraph and the confound audit are practices rank-B reviewers rarely see.

# Falsification Test

I re-derived each verdict from the plan's falsification criteria (plan lines 25–30) and the reported numbers:

| H | Plan criterion | Reported | Correct verdict? |
|---|---|---|---|
| H1 | Refuted if E0 mean ≤ 82.77 (CDF) or ≤ 73.57 (DFDC) | 77.40, 72.19 (also at 8 frames: 76.61, 71.80) | **Refuted — correct** |
| H2 | Beneficial if 90 % CI lower bound > +1.5; inconclusive if CI contains ±1.5; must not write "no effect" | KD [2.46, 4.37]; SBI [0.45, 3.37]; BAKD [1.50, 3.50] | **KD refuted (beneficial), SBI/BAKD inconclusive — correct.** The plan's rule that a beneficial lever turns the paper into a method result was followed (title and framing changed, disclosed) |
| H3 | Refuted if either Δ is not significantly negative after Holm; FF++ sub-prediction separate | DEG +0.04, RES320 +1.50, Holm p = 1.0; FF++ +0.81, p = 0.018 | **Refuted (OOD), FF++ part holds — correct** |
| H4 | Refuted if KD or BAKD reduces the rate by > 2 pp with one-sided CI excluding −2 | KD upper bound −2.08; BAKD [−3.10, −1.47] | **Refuted for KD, BAKD inconclusive — correct.** The paper adds the necessary caveat that H4's operationalisation (own-EER thresholds) cannot isolate teacher-specific transfer, supported by the slope control. This is honest engagement with a flawed hypothesis, not a rescue |
| H5 | Refuted if mean < 0.85 | 0.914, min 0.891 | **Confirmed — correct** |

The H5 probe deviation (validation reals reused, fixed bank) was declared before scores were seen. Its bias would favour confirmation, but the margin (0.914 vs 0.85, lowest seed 0.891) is large enough that it is unlikely to matter. The addendum is labelled exploratory throughout and changes no verdict, and the seed-42 sensitivity (+2.69 [1.00, 4.37] with seed 42 included) is reported openly. I find no verdict that was massaged.

# Discipline-Specific Check (CV / media forensics reproducibility)

- **Dataset protocol.** FF++ c23 official split; full test cohorts; 32 frames at test with an 8-frame variant matching the reference protocol. Good. The cohort exclusion rule is missing (Minor 2).
- **Shortcut and confound audit.** The file-size/area AUROC audit (DFD 0.49, WildDF 0.55, DF40 0.81) is a strong forensics practice, and the DF40 downgrade follows from it. A JPEG-quantisation-table check would strengthen it (r2 suggestion; journal version).
- **Comparison fairness.** External numbers (Guo 2024, SFMFNet, SBI-b1) are explicitly flagged as from other pipelines. The same-pipeline EffB0 anchors the comparison. Good.
- **SBI re-implementation.** It is disclosed as not validated against the official code, and the ~10-point gap to SBI-b1 is acknowledged with three candidate causes. A reviewer may still say that SBI is under-implemented. Mitigation for the journal version: one run with the official SBI generator (see Venue §4).
- **Teacher contamination.** See Major 2.

# Cited Evidence Audit

| # | Citation in manuscript | Claim | Check | Result |
|---|---|---|---|---|
| 1 | shiohara-2022 (§4 para 3) | SBI with EfficientNet-b1: 91.16 CDF, 84.58 DFDCP | references/SBI.pdf, Table 7 "Performance of different network architectures": EfficientNet-b1 row FF++ 99.10, CDF 91.16, DFDCP 84.58 | **Supported** |
| 2 | yermakov-2026b (§1, §2) | CLIP-based detector that generalises across benchmarks; ViT-L/14 backbone | references/2026_GenD.pdf: abstract (14 benchmarks, SOTA average cross-dataset AUROC); supplementary figure uses CLIP ViT-L/14 | **Supported.** The same source also answers the training-data question (Major 2) |
| 3 | guo-2024 (H1, Tbl. 1) | EfficientNet-b0 video AUROC 82.77 CDF / 73.57 DFDC | Not re-opened (PDF not in references/); knowledge/_meta/log.md line 56 records that Table I was checked by the orchestrator | **Supported (secondary check)** |
| 4 | lv-2025 (Limitations) | SFMFNet frame-level 81.11 / 73.07 / 86.03 | log.md line 56: Table 2 CDF2 .8111 / DFDC .7307 / DFDCP .8603 | **Supported (secondary check)** |
| 5 | zhou-2023 (§1 para 2) | Distillation into small forgery detectors has been studied | literature/pdfs/2302.10437_TwoInOneKD.pdf abstract: distils a dual-branch network into a small single-branch forgery detector, FF++ and Celeb-DF | **Supported** |
| (extra) | beyer-2022 (§4 para 2) | The "fixed teacher" setting was the weakest | Not re-opened; consistent with my knowledge of the paper (fixed teacher on pre-computed un-augmented views underperforms consistent/function-matching teaching) | Plausible; worth a page-specific check |

# Venue assessment (rank B / Q2)

Venue facts below come either from the r2 collated table (`2026-11-24-r2-review.md`, which records ICORE2026 ranks and official calls checked on 2026-11-24) or are marked *uncertain*. I did not re-verify any venue fact online in this round. Acceptance-rate figures are my rough recollection and are marked uncertain. All acceptance estimates are subjective judgements, not statistics.

## 1. Strengths a rank-B / Q2 reviewer would value

1. **Rigour well above venue norms.** Hypotheses with numeric falsification criteria, a ±1.5 TOST margin, seed-paired intervals, Holm correction, a held-out lock with SHA before training, and a deviation list split into before/after results (§2 "Pre-registration and deviations"; Tbl. 1). Rank-B deepfake papers almost never report seeds or intervals. A reviewer who has seen many single-seed "+1.2 % AUC" papers will notice this.
2. **Calibrated pipeline with a same-pipeline reference.** EffB0 in this pipeline reproduces the published numbers (82.51 vs 82.77; 75.69 vs 73.57; §3 "Exploratory controls"). This pre-empts "your pipeline is broken" and makes every lever comparison credible.
3. **Useful deployment result.** MNV4+KD ties EffB0 on 3-OOD (78.78 vs 78.80) at 0.18 vs 0.38 GMACs and 15.3 vs 62.8 ms per CPU thread (§3, Tbl. 3), with no inference cost for KD (§4). This is concrete, actionable evidence for on-device forensics, the stated motivation (§1 para 1).
4. **Honest, informative negative and inconclusive findings.** Dev-set rankings do not survive held-out sets (§3 "Held-out sets"); SBI is redundant for a baseline that already separates SBI images (H5, 0.914); the gating idea behind the authors' own method is not supported (KD-nogate). Reviewers in media forensics have repeatedly called for exactly this kind of evidence (cf. deng-2024 on protocol fragility, cited §1).
5. **Mechanistic controls.** The ablation shows that the logit term carries the gain. The H4 slope control explicitly defuses the authors' own mechanism claim (§3 "H5 and H4"). This shows self-critique and reads well.
6. **Shortcut audit of held-out sets.** The file-size confound check that downgrades DF40 (§2 last sentence of "Evaluation"; §3) is a forensics-specific good practice.

## 2. Acceptance estimates by venue type

The estimates assume Majors 1–3 are fixed (text only) and no new runs.

| Venue (type) | Fit | Estimate | Reasoning |
|---|---|---|---|
| **ICIP 2027** (CORE B per r2 table; deadline 31 Mar 2027 per r2 table; page limit recorded as "6 incl." in r2 table — *re-check, since ICIP has historically used 4 + 1 refs*; acceptance historically ~40–45 %, *uncertain*) | Good: image forensics track, empirical studies accepted | **35–50 %** | Rigour and clarity score well. The main risk is a reviewer who rates "novelty" low because no new method is proposed. A sharpened contribution framing (Major 1) helps directly. If the limit is 4 + 1, use `main.4plus1.qmd` and move the addendum table to supplementary, which costs some persuasiveness |
| **IJCNN 2027** (CORE B; deadline 31 Jan 2027; 6 pages per r2 table; acceptance rate *uncertain*, my recollection is roughly 40–50 %) | Moderate–good: efficient-DL / KD angle fits the neural-networks audience | **40–55 %** | The 6-page format matches the current PDF with no cuts. Reviewers there are less domain-specialised and will value the KD ablation and the cost result. They may ask for more architectures. Earliest realistic deadline |
| **IJCB 2027** (CORE B; deadline ~9 Apr 2027, third-party source, *uncertain*) | Good: face anti-spoofing/deepfake is in scope | **30–45 %** | Biometrics reviewers expect EER/APCER-style reporting and an ethics/data statement (Minor 7, 9). Smaller program, competition from method papers |
| **FG 2027** | — | **not available** | Deadline 9 Oct 2026 has passed (r2 table) |
| **ICPR** | Moderate | *uncertain timing* | ICPR is biennial; I cannot verify the next edition's dates or CORE rank from the repository. Check before planning |
| **EUSIPCO 2027** (CORE B in CORE2018 only, not in ICORE2026; 5 pages incl. refs; 6 Feb 2027) | Moderate | 35–45 % | Rank status is ambiguous for "rank B" purposes, so confirm whether your institution accepts a CORE2018 rank |
| **Multimedia Tools and Applications** (Springer; Q2 status *uncertain* — please verify its current Scopus/WoS indexing, which I recall being questioned recently) | Good topical fit | **45–60 %** with a journal-length version | Broad scope, empirical studies are common. Review is slow. Indexing status needs verification before you commit |
| **Journal of Imaging** (MDPI; quartile *uncertain*) | Good | **55–70 %** | Fast, open access, receptive to careful empirical studies. APC applies |
| **IET Image Processing / IET Biometrics** (Wiley/IET; quartiles *uncertain*) | Good (Biometrics especially) | **40–55 %** | Moderate selectivity; a journal version with frame-level, cost and per-dataset tables is enough. Biometrics will want ethics and EER |
| **J. Visual Communication and Image Representation; Signal Processing: Image Communication** (Elsevier; quartiles *uncertain*) | Moderate | **25–40 %** | More selective, and reviewers expect either a method or a broader study (more students and teachers). Needs the new-run extensions in §4 below to be competitive |
| **Applied Intelligence** (Springer; quartile *uncertain*) | Weak–moderate | **20–35 %** | Favours algorithmic novelty; an evaluation-protocol paper is a harder sell |

Why acceptance at rank B / Q2 is realistic despite modest novelty: these venues routinely accept well-executed empirical and benchmarking studies, and they rarely see pre-registration, multi-seed TOST or held-out locking. The paper has a clean deployment story (KD ≈ a bigger backbone at 4× lower CPU cost) and a clear warning (dev-set rankings mislead). It pre-empts the two standard rejection reasons: weak baseline (answered by the calibrated EffB0) and cherry-picking (answered by the lock and the deviation list). It is unlikely at A/A* venues without broader experiments, but that is not the target here.

## 3. Remaining issues that most threaten acceptance, with minimal fixes

| Rank | Threat | Minimal fix | Type |
|---|---|---|---|
| 1 | "No new method / expected result" novelty objection | Reframe contributions around (a) calibrated pipeline, (b) KD ≈ EffB0 at 4× lower CPU latency, (c) dev-vs-held-out ranking reversal; add a small cost/accuracy table or Pareto plot from existing data (Major 1) | Text + figure from existing data |
| 2 | Teacher contamination / generality (one teacher, fixed cache, one student family plus EffB0) | State GenD's FF++ training and its Celeb-DF++ validation set (Major 2); keep the "fixed teacher" limitation explicit | Text. Full answer needs new runs (online/augmented teacher; a second teacher) — journal version |
| 3 | Absolute numbers below published lightweight SOTA (SBI-b1 91.16 CDF; SFMFNet frame 81.11) | Already disclosed; add one line that the paper studies *levers under one protocol*, not SOTA, and that EffB0 calibration shows the gap is protocol- and backbone-driven, not a pipeline bug | Text |
| 4 | Rule-following credibility (KD vs LS wording; local-only pre-registration) | Majors 3 and 4: align wording with the "unresolved" rule; anonymised archive with commit/lock hashes | Text + upload |
| 5 | Small n (3–4 seeds) | Already disclosed and mitigated with the 4th seed. Do not add more confirmatory seeds now (the plan forbids it); more seeds can go in a journal version as exploratory | None for the conference version |

None of threats 1–4 needs new GPU runs for a conference submission.

## 4. What a journal version needs beyond the conference version

**Length and structure.** Typically 10–20 journal pages (Elsevier/Springer/IET single column, *journal-specific limits uncertain*). Add a full Related Work section covering lightweight detectors, KD for forensics (zhou-2023 and successors), SBI and its variants, and foundation-model detectors. Also add an expanded Method (face preprocessing, SBI generator details) and a reproducibility appendix.

**Analyses already available in the repository (no new runs):**
- Frame-level table for all 12 arms (`addendum_results.json → frame_level`), set beside DeepfakeBench and SFMFNet numbers.
- Full addendum per-dataset tables, including EffB0-KD per set (−1.77 CDF, +2.84 DFDCP) and KD-feat − KD.
- H4 control as a scatter plot of rate change vs AUROC change over all arms, with the regression line (`h4_control`), noting that KD-nogate and KD-logit lie below it.
- 3-seed vs 4-seed sensitivity table (`four_seed`).
- Held-out per-arm tables with intervals for DFD, WildDF and DF40, including DF40 per-method AUROC and the per-method confound audit (log.md line 101).
- Seed-42 diagnostics D1–D4 (geometry vs colour SBI variants, teacher–student gap), labelled exploratory.
- Hierarchical bootstrap intervals beside t-intervals for every comparison.
- Cost table: params, GMACs, GPU fp16 and CPU fp32 latency for all arms, including RES320.
- The 8-frame vs 32-frame sensitivity for all verdicts.

**New runs that would materially raise a journal's assessment** (in priority order; budget estimates assume ~25–35 min per T4 run as measured):
1. **Teacher on augmented views** (online or per-epoch cached on the augmented crops), testing the "fixed teacher" explanation from beyer-2022. This is the paper's own named next step and the most informative single experiment.
2. **Official SBI generator** on MobileNetV4 (and ideally EfficientNet-b1 at its native resolution), to rule out the re-implementation explanation for the ~10-point gap.
3. **A second student family or size** (e.g., MobileNetV4-Conv-Medium or a ViT-tiny), so that "KD closes a backbone gap" is shown on more than two points.
4. **More seeds (≥5)** for KD, E0 and EffB0 as an exploratory extension, plus variation of initialisation and teacher cache.
5. **On-device latency** (ARM CPU / phone via ONNX or TFLite) to substantiate the deployment motivation.
6. **ACC/EER and robustness under perturbation** (compression and blur levels), which journal reviewers in forensics commonly request.

# Overall recommendation (constructive)

**Minor revision (text only) for a rank-B conference submission.** The study is careful, honest and reproducible. Its findings — KD matches a 4× slower backbone, dev-set rankings mislead, SBI is redundant for this baseline — are useful to the lightweight-forensics community. Fix the contribution framing, the teacher-data statement and the KD-vs-LS wording, and archive the pre-registration. Then it is a credible submission to IJCNN 2027 (the nearest deadline, and the format fits) or ICIP 2027. For a Q2 journal, expand it using the analyses already in the repository, plus at least run 1 (augmented-view teacher) from the list above.
