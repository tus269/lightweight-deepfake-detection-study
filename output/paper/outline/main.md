---
title: "Results — lightweight-negative-analysis paper"
type: outline
target: output/paper/main.qmd
plan_task: "Draft paper (output/paper/main.qmd) — Results section"
created: 2026-11-24
updated: 2026-11-24
target_words: 1300
status: approved
---

# Outline: Results

Numbers source (only): Drive `newResearch/work/BAKD_eval/` — `results/tables.md`, `results/h4h5.json`,
`heldout/heldout_results.json`, `paper_results/report.json` (run completed 2026-11-24T06:23Z,
LOCK_SHA 5809dd74…, MANIFEST 3bf0a5c1…). All AUROC = video-level, 32 frames, best-val checkpoint,
confirmatory seeds, mean ± sd, unless stated.

## Thesis

Under a pre-registered multi-seed protocol, a 2.5 M-parameter MobileNetV4-Conv-Small trained on FF++ c23
falls short of the EfficientNet-b0 reference, and of the five levers only logit distillation from the
GenD-CLIP teacher gives a reliable out-of-domain gain — a gain that coincides with the student inheriting
teacher-correct decisions — while the single exploratory seed that motivated the study overstated the
baseline.

## Claim chain

The run is first shown to be clean (lock before scoring, 21/21 runs pass sanity, one environment), so the
verdicts that follow can be read at face value. The baseline is weaker than the reference (H1 refuted), and
the exploratory seed had hidden this. Against that baseline, KD is the only lever whose gain clears the
±1.5 pp equivalence margin (H2 refuted for KD); SBI and BAKD move in the same direction but their intervals
straddle the margin. The mechanism checks explain the ranking: E0 already separates SBI images (H5), which
caps what SBI can add, while KD measurably reduces "student wrong – teacher right" errors (H4 refuted for
KD). The detail trade-off predicted for DEG and RES320 does not appear (H3 refuted), and the held-out sets,
read descriptively, are consistent with all of this except that DF40 is pipeline-confounded and only
secondary.

## Sections

### R1 — Run integrity and sanity checks

- **Claim:** the confirmatory run executed as pre-registered, so its verdicts are confirmatory.
- **Evidence:** report.json (21 runs, `runs_with_mixed_env` = [], FF++ test ≥ 0.90 for 21/21, teacher premise 0.938); heldout_lock (written 2026-11-23T11:56Z before any confirmatory training); train_code_sha a8a43503…; stats-script SHA in receipt.
- **Function:** licenses reading R2–R6 as confirmatory.
- **Not here:** methodology of the lock (belongs to Methods); DF40 confound detail (R6).
- **Budget:** ~120 words
- **Status:** approved

#### Argument (approved 2026-11-24)

- **Claim:** the confirmatory run is complete and executed as pre-registered; nothing was re-scored or re-selected.
- **Steps:**
  1. Held-out frame lists were hashed and locked (2026-11-23 11:56 UTC) before any confirmatory training or held-out scoring; the receipt also fixes the training-code and statistics-script hashes — `heldout_lock_receipt.json`.
  2. All 21 planned confirmatory runs finished (E0/KD/BAKD × 4 seeds, SBI/DEG/RES320 × 3) on one environment (T4, fp16, same library versions; no mixed-environment run) — `report.json`.
  3. Sanity criteria from the plan hold: FF++ test video AUROC ≥ 0.90 for 21/21 checkpoints; teacher's real-vs-SBI premise AUROC 0.938 ≥ 0.90 — `report.json`.
  4. Seed 42 (exploratory, hypotheses formed after it) is shown only in the supplementary table and never enters a test.
- **Concrete material:** the counts (21/21, 0 mixed-env runs) and the 0.938 premise value.
- **Counter-position:** "a single run is fragile" → answered by the write-once results and manifest (SHA-256 of every file); stated in one clause, details in Methods.
- **Hands to next:** "With the protocol intact, we first examine the baseline itself."

### R2 — H1: the baseline is below the reference

- **Claim:** E0 reaches 77.40 ± 2.23 on Celeb-DFv2 and 72.19 ± 0.90 on DFDC, below EfficientNet-b0's 82.77 / 73.57 [@guo-2024]; H1 refuted (also at 8 frames, the reference's protocol: 76.61 / 71.80).
- **Evidence:** tables.md H1 table; seed-42 exploratory E0 CDF 84.04 (~3 sd above the confirmatory mean).
- **Function:** fixes the reference point every lever is measured against; motivates multi-seed reporting.
- **Not here:** why the baseline is weak (Discussion).
- **Budget:** ~200 words
- **Status:** approved

#### Argument (approved 2026-11-24)

- **Claim:** the MobileNetV4-S baseline does not reach the EfficientNet-b0 reference on either pre-specified set; H1 is refuted.
- **Steps:**
  1. Reference: EfficientNet-b0 trained on FF++ c23, video AUROC with 8 frames, Celeb-DFv2 82.77 and DFDC 73.57 [@guo-2024].
  2. E0, 32 frames (primary): Celeb-DFv2 77.40 ± 2.23 (one-sided 95 % lower bound 74.77), DFDC 72.19 ± 0.90 (LB 71.13); both means below the reference → refuted by the pre-registered rule (mean ≤ threshold on either set) — `tables.md`.
  3. Same verdict under the reference's own protocol (8 frames): 76.61 / 71.80, so frame count does not explain the gap.
  4. The gap is set-specific: −5.4 pp on Celeb-DFv2, −1.4 pp on DFDC; E0 is strong in-domain (FF++ test 97.74 ± 0.29).
  5. The exploratory seed 42 gave E0 84.04 on Celeb-DFv2, ~3 sd above the confirmatory mean; a single-seed comparison would have placed E0 above the reference.
- **Concrete material:** the four numbers 77.40 / 82.77 and 72.19 / 73.57, plus seed-42 84.04.
- **Counter-position:** the reference is a different paper's pipeline (crop, frame sampling, training length) → conceded as a limitation in one clause; H1 compares against a published number, as pre-registered, not a re-trained EfficientNet.
- **Hands to next:** "Every lever below is therefore measured against a baseline that is weaker than the published reference."

### R3 — H2: only KD clears the equivalence margin

- **Claim:** KD +3.41 pp on 3-OOD, 90 % CI [2.46, 4.37], entirely above +1.5 → beneficial, H2 refuted for KD; SBI +1.91 [0.45, 3.37] and BAKD +2.50 [1.50, 3.50] inconclusive (positive, cross the margin). Same verdicts at 8 frames.
- **Evidence:** tables.md H2; main AUROC table (Table 1: all arms × FF++/CDF/DFDC/DFDCP/3-OOD); KD gain concentrated on CDF (84.16 vs 77.40).
- **Counter-position:** with 3–4 seeds TOST has low power — "inconclusive" is not "no effect"; stated plainly.
- **Function:** hands the "why KD, not SBI/BAKD" question to R4.
- **Not here:** mechanism interpretation (R4); held-out (R6).
- **Budget:** ~300 words
- **Status:** approved

#### Argument (approved 2026-11-24)

- **Claim:** of the three training-signal levers, only KD gives a gain that clears the ±1.5 pp equivalence margin on the 3-OOD mean; H2 is refuted for KD, inconclusive for SBI and BAKD.
- **Steps:**
  1. Table 1 (video32, mean ± sd over confirmatory seeds): 3-OOD E0 75.37 ± 0.45, SBI 77.11 ± 0.72, KD 78.78 ± 0.74, BAKD 77.87 ± 0.88 (DEG, RES320 shown, discussed in R5). Arm means use each arm's own seeds; the tests use seed-paired differences.
  2. KD − E0: +3.41 pp, 90 % t-CI [2.46, 4.37], wholly above +1.5 → "beneficial"; TOST p = 0.991 (equivalence rejected the other way); bootstrap CI [2.42, 4.48] agrees.
  3. SBI − E0: +1.91 [0.45, 3.37] (3 paired seeds); BAKD − E0: +2.50 [1.50, 3.50]. Both positive, both intervals straddle +1.5 → neither equivalence nor benefit can be claimed → inconclusive.
  4. Same three verdicts at 8 frames (KD +3.27 [2.43, 4.10]; SBI +2.01; BAKD +2.38).
  5. Where KD gains: Celeb-DFv2 84.16 vs 77.40 (+6.8), DFDC 74.61 vs 72.19 (+2.4), DFDCP 77.56 vs 76.51 (+1.1); in-domain unchanged (97.84 vs 97.74). KD's means lie above the H1 reference on both sets (Celeb-DFv2 84.16 > 82.77; DFDC 74.61 > 73.57) — descriptive only, H1 was pre-registered for E0.
  6. BAKD (boundary-aware KD) does not add to KD: its point estimate is lower (77.87 vs 78.78) and it costs ~0.7 pp in-domain (97.05).
- **Concrete material:** Table 1 + the KD interval [2.46, 4.37].
- **Counter-position:** with 3–4 seeds TOST has little power, so "inconclusive" for SBI/BAKD is not "no effect" — stated explicitly; the SBI/BAKD point estimates are all positive.
- **Hands to next:** "Two mechanism checks explain why KD, and not SBI, moves the baseline."

### R4 — H5 and H4: mechanism checks

- **Claim:** E0 separates real from SBI images at 0.914 (every seed ≥ 0.89; threshold 0.85) → H5 confirmed, SBI largely redundant with what E0 learns; KD lowers the OOD "student wrong – teacher right" rate by 2.79 pp (upper 95 % −2.08 < −2) → H4 refuted for KD; BAKD −2.28 [−3.10, −1.47] inconclusive.
- **Evidence:** h4h5.json (rates per seed: E0 ≈ 22.8–23.6 %, KD ≈ 19.4–21.0 %).
- **Counter-position:** H4 uses EER thresholds set on test labels (descriptive, as pre-registered); secondary "excess over independence" is negative for all arms — reported, not interpreted causally.
- **Function:** closes the lever story; hands to the detail levers.
- **Not here:** comparison with the earlier seed-42 diagnostics (Discussion).
- **Budget:** ~250 words
- **Status:** approved

#### Argument (approved 2026-11-24)

- **Claim:** E0 already separates SBI images (H5 confirmed), which limits what SBI can add; KD measurably reduces OOD errors the teacher does not make (H4 refuted for KD), consistent with real transfer from the teacher.
- **Steps:**
  1. H5 (protocol D1: FF++ val, real vs SBI-blended, both JPEG Q75): E0 video AUROC 0.914 mean; per seed 0.891, 0.944, 0.907, 0.914 — every seed above 0.85 → confirmed. — `h4h5.json`
  2. Reading: SBI's synthetic blend cue is largely learned from FF++ fakes alone, so SBI training adds a partly redundant signal — consistent with its smaller, inconclusive gain (R3). Stated as consistency, not proof.
  3. H4 (protocol D4): OOD videos the student gets wrong while the teacher gets right, thresholds at EER, averaged over Celeb-DFv2/DFDC/DFDCP. E0 22.75–23.63 % per seed; KD 19.37–20.95 %; BAKD 20.45–21.89 %.
  4. KD − E0 = −2.79 pp (95 % [−3.51, −2.08]); upper bound below the −2 pp margin → H4 refuted for KD. BAKD − E0 = −2.28 [−3.10, −1.47] crosses −2 → inconclusive.
  5. Together with R3: the lever with the clear AUROC gain is also the one that clearly reduces teacher-correct errors.
- **Concrete material:** the per-seed H4 rates (E0 ~23 % → KD ~20 %).
- **Counter-position:** EER thresholds are set on test labels (descriptive, as pre-registered); the secondary "excess over independence" is negative (≈ −2.8 to −3.9 pp) for every arm including E0, so student errors are not specially concentrated where the teacher is right for any arm — reported, not interpreted causally.
- **Hands to next:** "The remaining pre-registered question concerns input detail rather than the training signal."

### R5 — H3: no detail trade-off

- **Claim:** DEG (+0.04) and RES320 (+1.50) do not lower 3-OOD (Holm p = 1.0) → H3 refuted; RES320 does raise FF++ test (+0.81, p = 0.018) at 2.0× GMACs (0.376 vs 0.185) and ~1.5× CPU latency.
- **Evidence:** tables.md H3; report.json efficiency.
- **Function:** completes the confirmatory set; hands to held-out.
- **Budget:** ~180 words
- **Status:** approved

#### Argument (approved 2026-11-24)

- **Claim:** neither less detail (DEG) nor more detail (RES320) lowers out-of-domain AUROC; H3 is refuted. RES320 buys a small in-domain gain at about twice the compute.
- **Steps:**
  1. H3 predicted DEG − E0 < 0 and RES320 − E0 < 0 on 3-OOD (one-sided, Holm over the two), plus RES320 − E0 > 0 on FF++ test.
  2. DEG − E0 = +0.04 pp (t = 0.07, Holm p = 1.0, bootstrap [−1.24, 1.34]); RES320 − E0 = +1.50 (t = 5.60 in the wrong direction, Holm p = 1.0) → neither negative → H3 refuted. — `tables.md`
  3. The in-domain half holds: RES320 − E0 = +0.81 on FF++ test (p = 0.018); FF++ 98.55, the highest of all arms.
  4. Same verdict at 8 frames (DEG −0.13, RES320 +1.28 on 3-OOD).
  5. Cost: RES320 at 320 px needs 0.376 GMACs vs 0.185 at 224 (2.0×) and 20.3 vs 13.5 ms single-thread CPU latency (1.5×); parameters unchanged (2.49 M). — `report.json`
- **Concrete material:** the two Δ values with wrong-direction t, and the GMAC/latency pair.
- **Counter-position:** RES320's +1.50 is near the H2 margin but was not a pre-registered benefit test → reported, not claimed as a gain.
- **Hands to next:** "The held-out sets, scored once after the lock, provide a descriptive check on all of the above."

### R6 — Held-out sets (descriptive)

- **Claim:** read against ±1.5 pp: on DFD all arms are near E0 (87.99) except DEG −3.91 [−5.32, −2.49] and RES320 +2.20 [0.68, 3.72]; on WildDF every arm is above E0 (67.25) but only DEG (+5.88) and RES320 (+5.03) have CIs excluding 0; DF40 is pipeline-confounded (bytes AUROC 0.81) and reported as secondary — there KD +9.43, BAKD +8.46, DEG +9.98, and E0 is below chance (44.60) on the six unflagged methods. Teacher for reference: DFD 96.74, WildDF 89.19, DF40 86.27.
- **Evidence:** heldout_results.json (paired_vs_E0, per_arm_confirmatory, trivial_baseline, pipeline_audit).
- **Counter-position:** DF40 reals are Celeb-DF test reals, seen in development → near-held-out only; DFD near-OOD.
- **Function:** ends Results; hands to Discussion.
- **Budget:** ~250 words
- **Status:** approved

#### Argument (approved 2026-11-24)

- **Claim:** on the held-out sets, read descriptively, no arm is worse than E0 out of domain except DEG on DFD; the KD advantage seen on 3-OOD is not separable from noise on DFD/WildDF, and the large DF40 gains cannot be trusted because DF40 is pipeline-confounded.
- **Steps:**
  1. Rule (pre-registered addendum): scored once after the lock, arm − E0 paired by seed, mean and 90 % t-interval, read against ±1.5; no hypothesis test. Sets: DFD (Google/Jigsaw, near-OOD, 3,429 videos), WildDF (806 internet sequences), DF40 (20 methods, CDF-domain fakes vs Celeb-DFv2 test reals). — `heldout_results.json`
  2. Pipeline audit: a trivial classifier using only video-mean frame file size reaches AUROC 0.49 (DFD), 0.55 (WildDF), 0.81 (DF40) → DF40 flagged, secondary; 14 of 20 DF40 methods individually ≥ 0.75.
  3. Table 3 (Δ vs E0, 90 % CI): DFD — E0 87.99; KD +0.68, BAKD +0.56, SBI +1.07 (all within margin, CIs cross 0); DEG −3.91 [−5.32, −2.49]; RES320 +2.20 [0.68, 3.72].
  4. WildDF — E0 67.25 ± 2.44; every arm above E0 (SBI +4.88, KD +2.85, BAKD +3.80, DEG +5.88, RES320 +5.03), but only DEG [1.06, 10.69] and RES320 [0.40, 9.65] exclude 0; wide intervals from 806 sequences and 3–4 seeds.
  5. DF40 (secondary): KD +9.43, BAKD +8.46, DEG +9.98, SBI +5.36, RES320 +2.81. On the 6 unflagged methods E0 reaches 44.60 — below chance — so DF40 Δ mostly measures how far each arm escapes an E0 failure, not clean generalisation.
  6. Teacher reference (single model): DFD 96.74, WildDF 89.19, DF40 86.27 — every student is far below.
- **Concrete material:** Table 3 + the 0.81 file-size AUROC on DF40.
- **Counter-position:** DFD is classed near-OOD in the pre-registered held-out rule and DF40 reals are the Celeb-DFv2 test reals used during development → stated as limits; held-out results do not overturn or confirm H1–H5.
- **Hands to next:** end of Results → Discussion.

Tables: **T1** (`@tbl-main`) video32 AUROC per arm × test set — teacher row dropped (no teacher AUROC on CDF/DFDC/DFDCP in the result tables); **T2** (`@tbl-verdicts`) hypothesis-verdict table, placed after R1 (added 2026-11-24); **T3** (`@tbl-heldout`) held-out Δ vs E0 with CIs and confound flag.

---

# Outline: Discussion (target_words ≈ 800, status: approved 2026-11-24)

Sources: confirmatory numbers as in Results; exploratory seed-42 numbers from `knowledge/_meta/log.md`
(eval-v1 results 2026-11-22, diagnostics D1–D5, DEG screen) — always labelled exploratory.
Citations: shiohara-2022, beyer-2022, yermakov-2026b, guo-2024 (all in references.bib).

## Thesis

The study was designed as a negative analysis on the strength of one exploratory seed, and the
confirmatory seeds overturn that premise: the exploratory baseline was unusually strong, and against a
four-seed baseline, logit distillation from a vision-foundation-model teacher is a real but partial lever
for a 2.5 M-parameter detector, while self-blending and input-detail changes are not.

## Claim chain

First, the reversal itself: one seed made every lever look null because it inflated the baseline, and the
seed spread of E0 is as large as most lever effects — so single-seed lever screens for small detectors
mislead (D1). Second, what does work: KD gives the only clear OOD gain and moves the student toward the
teacher's correct decisions, but leaves most of the teacher's advantage untransferred, and boundary-aware
weighting adds nothing (D2). Third, why the other levers fail: the baseline already detects the SBI cue,
and neither removing nor adding input detail changes OOD AUROC (D3). Finally, the limits on how far these
claims reach (D4).

## Sections

### D1 — One seed was not enough

- **Claim:** the exploratory single-seed picture ("no lever beats E0", "KD transfers nothing", "DEG hurts") was an artefact of an inflated baseline seed; lever comparisons for small detectors need several seeds.
- **Evidence:** seed 42 E0 3-OOD 78.54 vs confirmatory 75.37 ± 0.45; CDF 84.04 vs 77.40 ± 2.23; exploratory DEG screen −2.45 [−3.9, −1.0] vs confirmatory +0.04; exploratory D4 "no KD arm reduces student-wrong–teacher-right" vs confirmatory −2.79 for KD.
- **Function:** reframes the paper from "negative result" to "what survives confirmation".
- **Not here:** statistics details (Methods/Results).
- **Budget:** ~220 words
- **Status:** approved

#### Argument (approved 2026-11-24)

- **Claim:** the hypotheses were written after one exploratory seed whose baseline was unusually strong; against four seeds the picture changes, so single-seed lever screens for small detectors are unreliable.
- **Steps:**
  1. Exploratory picture (seed 42, logged 2026-11-22): every lever within ~1 point of E0 on 3-OOD (E0 78.54); a degradation screen gave −2.45 [−3.9, −1.0]; diagnostic D4 found no KD arm reducing student-wrong/teacher-right errors. Hence a "negative analysis".
  2. Confirmatory: E0 3-OOD 75.37 ± 0.45; seed 42 sits 3.2 points above it (CDF 84.04 vs 77.40, ~3 sd). KD +3.41, DEG +0.04, KD −2.79 on H4 — all three exploratory readings reversed.
  3. Why: E0's seed spread on Celeb-DFv2 (sd 2.23) is as large as the SBI and BAKD effects (+1.91, +2.50); one high baseline draw hides them. The levers were compared to one baseline draw, not to its distribution.
  4. Lesson: for small detectors evaluated out of domain, lever comparisons need paired multi-seed designs; pre-registration is what kept the reversal visible instead of being explained away.
- **Concrete material:** seed 42 vs confirmatory E0 (78.54 vs 75.37; 84.04 vs 77.40) and the three reversed readings.
- **Counter-position:** (a) "maybe the confirmatory seeds are the unlucky ones" → four seeds against one, sd 0.45 on 3-OOD, seed 42 ~7 sd above their mean. (b) Seed 42 was trained with the earlier code version (provenance `legacy-pre`, unverified), so seed luck and code version are confounded for seed 42 → stated plainly; the lesson (one baseline draw misled) holds either way, the attribution to seed variance alone does not.
- **Hands to next:** "What survives confirmation is distillation."

### D2 — Distillation helps, but only part of the teacher's advantage transfers

- **Claim:** KD is the one lever with a confirmed OOD gain and a confirmed shift toward teacher-correct decisions, yet students stay far below the teacher; boundary-aware KD adds nothing.
- **Evidence:** KD +3.41 (H2), −2.79 (H4); KD CDF 84.16 vs teacher held-out/OOD numbers (DFD 96.74 vs 88.67; WildDF 89.19 vs 70.11); BAKD ≤ KD. Teacher [@yermakov-2026b]. Cached clean-view teacher = the "fixed teacher" setting that [@beyer-2022] found weakest → candidate explanation for the residual gap, stated as hypothesis.
- **Not here:** new experiments (future work only, one sentence).
- **Budget:** ~220 words
- **Status:** approved

#### Argument (approved 2026-11-24)

- **Claim:** distillation from the GenD-CLIP teacher [@yermakov-2026b] is the one confirmed lever, and it works the way distillation should (fewer teacher-correct errors), but it transfers only a fraction of the teacher's out-of-domain advantage.
- **Steps:**
  1. KD: +3.41 on 3-OOD (H2) and −2.79 points of student-wrong/teacher-right videos (H4) — the AUROC gain and the error shift point the same way.
  2. Fraction of the gap closed, using the teacher's own AUROC on the same sets (94.9 / 87.5 / 90.9 on Celeb-DFv2 / DFDC / DFDCP; the pinned teacher is deterministic, values from the diagnostic run): KD closes ~39 % of the E0–teacher gap on Celeb-DFv2, ~16 % on DFDC, ~7 % on DFDCP. Held-out: KD 88.67 vs teacher 96.74 (DFD), 70.11 vs 89.19 (WildDF).
  3. Even with KD, about one OOD video in five is still one the student gets wrong and the teacher gets right (19.4–21.0 %).
  4. Boundary-aware weighting (BAKD) adds nothing: lower point estimate than KD, H4 inconclusive, ~0.7 in-domain cost.
  5. Candidate explanation (hypothesis): our teacher outputs were cached once on clean, un-augmented frames — the "fixed teacher" setting that [@beyer-2022] found weakest; a consistent teacher (same augmented view) is the natural next test. Caution from exploratory D5: on degraded or mixed FF++ inputs the teacher itself is unreliable, so consistency on source-domain inputs alone may not be enough.
- **Concrete material:** the 39 / 16 / 7 % gap-closure figures.
- **Counter-position:** "a 2.5 M student simply lacks capacity" → cannot be excluded with one architecture; noted, deferred to D4.
- **Hands to next:** "The other levers fail for a different reason: they add little that E0 has not already learned."

### D3 — Why self-blending and input detail do not help a small detector

- **Claim:** SBI's cue is largely learned from FF++ fakes already (H5 0.914); exploratory D1 points to a resampling/geometry cue rather than colour; DEG and RES320 leave OOD unchanged, and RES320's in-domain gain costs 2× GMACs — not worth it for deployment.
- **Evidence:** H5; seed-42 D1 (real-vs-SBI 0.897; blended geometry-only 0.81, colour-only 0.57 — exploratory); H3; efficiency. SBI design [@shiohara-2022].
- **Counter-position:** SBI's reported gains are for larger backbones [@shiohara-2022] → our claim is scoped to a 2.5 M model.
- **Budget:** ~200 words
- **Status:** approved

#### Argument (approved 2026-11-24)

- **Claim:** SBI adds little because the baseline already detects its cue, and input detail is not the bottleneck for a small detector; for deployment, E0 at 224 px plus KD is the efficient point.
- **Steps:**
  1. SBI synthesises blending artefacts from real faces [@shiohara-2022]; it can only help if the detector has not learned those artefacts already. H5: E0 separates real from SBI at 0.914 without ever seeing SBI images.
  2. What E0 uses (exploratory D1, seed 42, JPEG Q75 both classes): geometric/resampling inconsistency, not colour — blended geometry-only 0.81 vs colour-only 0.57; whole-image resampling with no boundary still 0.71. FF++ fakes already carry such resampling traces, so SBI largely repeats a lesson.
  3. SBI's gain is set-specific: +4.2 on Celeb-DFv2 (81.62 vs 77.40) but −0.7 on DFDCP — consistent with a cue that matches some forgery pipelines and not others (descriptive).
  4. Detail: removing it (DEG) or adding it (RES320) leaves 3-OOD unchanged (H3). The exploratory reading that degradation "throws away a cue that generalises" (seed-42 screen) does not survive confirmation.
  5. Cost view: RES320's +0.81 in-domain and its untested +1.50 OOD cost 2.0× GMACs and 1.5× CPU latency; KD costs nothing at inference. For a deployment budget of ~0.19 GMACs, KD is the only lever that pays.
- **Concrete material:** D1 geometry-only 0.81 vs colour-only 0.57; SBI per-set +4.2 / −0.7.
- **Counter-position:** SBI's reported gains are for larger backbones and its own training recipe [@shiohara-2022] → our claim is scoped to a 2.5 M model under one shared recipe.
- **Hands to next:** "These conclusions have clear limits."

### D4 — Limitations

- **Claim:** the conclusions are scoped by the design.
- **Points:** 3–4 seeds (low power; inconclusive ≠ null); one architecture and one training set (FF++ c23); H1 reference from a different pipeline [@guo-2024]; H4 thresholds on test labels; DF40 pipeline-confounded and its reals reused; DFD near-OOD; diagnostics D1–D5 exploratory (seed 42 only); teacher is a single model.
- **Budget:** ~160 words
- **Status:** approved

#### Argument (approved 2026-11-24)

- **Claim:** each conclusion is bounded by a named design choice; none of the limits reverses a confirmed verdict, but several bound how far it generalises.
- **Steps (grouped, one or two clauses each):**
  1. Statistical: 3–4 seeds → low power; SBI/BAKD "inconclusive" ≠ null; intervals for held-out sets wide.
  2. Scope: one architecture (MobileNetV4-Conv-Small), one training set (FF++ c23), one shared recipe, one teacher; capacity explanation for the KD gap untested.
  3. Comparisons: H1 reference is a published number from a different pipeline [@guo-2024]; H4 thresholds set on test labels (descriptive by design).
  4. Held-out: DFD classed near-OOD; DF40 pipeline-confounded and its reals reused from development → secondary only.
  5. Exploratory material: diagnostics D1–D5, teacher AUROC on the OOD sets, and seed 42 come from one seed trained with an earlier code version; they inform interpretation, never a verdict.
- **Concrete material:** none new — the section names limits already shown with numbers in Results.
- **Counter-position:** n/a (the section is the counter-position).
- **Hands to next:** end of Discussion → Conclusion.

---

# Outline: Introduction (target_words ≈ 550, status: approved 2026-11-24)

Claims about cited papers rest only on what references.bib records for them (verified notes / scout
keywords); no knowledge/sources pages exist yet. Entries with only scout-level notes are used for
one-clause positioning, never for numbers.

## Thesis

Distilling a vision-foundation-model detector into a lightweight student is the one training lever that,
under a pre-registered multi-seed test, reliably improves the student's cross-dataset generalization;
self-blending, boundary-aware distillation, degradation and higher resolution do not.

## Claim chain

Deepfake detectors lose much of their accuracy on unseen datasets, and the methods that generalise best
rely on large backbones or foundation models that do not fit on-device budgets (I1). Compact detectors
exist but are mostly evaluated in-dataset or with single runs, so it is unknown which generalisation
levers carry over to a small model (I2). We answer this with a pre-registered, multi-seed comparison of
five levers on one lightweight detector (I3), and find that only distillation from a foundation-model
teacher survives confirmation (I4, contributions).

## Sections

### I1 — The generalization problem and why large models solve it better

- **Claim:** cross-dataset drop is the central weakness of deepfake detectors; the strongest generalisers use large backbones / foundation models or synthetic training data.
- **Evidence:** [@yan-2023; @li-2023] (generalization benchmarks), [@chandra-2025] (drop in the wild); [@yermakov-2026b] (GenD, foundation-model detector, our teacher); [@shiohara-2022] (SBI).
- **Not here:** numbers from those papers (none verified beyond keywords).
- **Budget:** ~130 words
- **Status:** approved

#### Argument (approved 2026-11-24)

- **Claim:** the hard part of deepfake detection is generalising to unseen forgeries and capture conditions, and today's best generalisers buy that with model size or with synthetic training data.
- **Steps:**
  1. Detectors trained on one dataset lose accuracy on others; benchmarks and empirical studies document this [@yan-2023; @li-2023], and the drop grows on deepfakes collected in the wild [@chandra-2025].
  2. Two routes help: synthetic training data that exposes generic blending artefacts, e.g. self-blended images [@shiohara-2022]; and large pretrained representations, e.g. a CLIP-based detector that generalises across many benchmarks [@yermakov-2026b].
  3. Both are developed and reported on large backbones; a foundation-model detector is far beyond an on-device budget (expository: phones, browsers, content-moderation edge filters).
- **Concrete material:** GenD as the named example of a foundation-model detector (later our teacher).
- **Counter-position:** none needed at this level (positioning paragraph).
- **Hands to next:** "Lightweight detectors exist, but whether these routes carry over to them is unclear."

### I2 — The lightweight gap

- **Claim:** compact detectors exist but their cross-dataset behaviour and the effect of generalization levers on them are poorly established.
- **Evidence:** compact designs [@afchar-2018; @chen-2022-dfhpp; @guo-2024-ldfnet; @lv-2025]; in-dataset-only evaluation [@chen-2021-dfh; @almuhaideb-2025]; KD into small students evaluated in-dataset only [@zhou-2023]; inconsistent evaluation practice [@deng-2024]; EfficientNet-b0 cross-dataset reference [@guo-2024].
- **Not here:** the seed-variance lesson (Discussion D1).
- **Budget:** ~140 words
- **Status:** approved

#### Argument (approved 2026-11-24)

- **Claim:** compact detectors exist, but their cross-dataset behaviour — and whether the generalisation levers above help them — has not been tested systematically.
- **Steps:**
  1. Compact designs range from very small networks [@afchar-2018] and green-learning models [@chen-2022-dfhpp] to sub-10 M CNNs [@guo-2024-ldfnet; @lv-2025].
  2. Several are evaluated only within the training dataset [@chen-2021-dfh; @almuhaideb-2025]; knowledge distillation into small students has likewise been studied in-dataset [@zhou-2023].
  3. Where cross-dataset numbers exist, protocols differ (frame vs video level, frame counts, test sets), which makes comparisons fragile [@deng-2024]; an EfficientNet-b0 trained on FF++ c23 gives one video-level reference point [@guo-2024].
  4. Gap (expository): no study has tested, under one protocol, whether self-blending or foundation-model distillation helps a small detector generalise.
- **Concrete material:** the parameter range named via the bib notes: 238 K (DefakeHop++), 963 K (LDFnet), 6.64 M (SFMFNet).
- **Counter-position:** "maybe someone has" → scope the gap claim to "to our knowledge" and to the five levers under one protocol.
- **Hands to next:** "We address this gap with a pre-registered comparison."

### I3 — This work

- **Claim:** we test five levers (SBI, KD, BAKD, DEG, RES320) on MobileNetV4-Conv-Small (2.49 M params, 0.18 GMACs) trained on FF++ c23, with hypotheses fixed after one exploratory seed and tested on 3–4 new seeds; held-out sets locked before scoring.
- **Evidence:** own design (plan, lock receipt).
- **Open citation need:** MobileNetV4, FF++, DFDC/DFDCP, DFD entries are **not in references.bib** — must be added (Methods needs them too).
- **Budget:** ~120 words
- **Status:** approved

#### Argument (approved 2026-11-24)

- **Claim:** one lightweight student, five levers, one shared recipe, hypotheses fixed before the confirmatory seeds, held-out sets locked before scoring.
- **Steps:**
  1. Student: MobileNetV4-Conv-Small (2.49 M parameters, 0.18 GMACs at 224 px) [MobileNetV4 — bib entry needed], trained on FF++ c23 [FF++ — bib entry needed].
  2. Levers, one line each: self-blended training images (SBI); logit distillation from the GenD-CLIP teacher (KD); KD weighted toward blending boundaries (BAKD); strong degradation augmentation (DEG); training and testing at 320 px (RES320).
  3. Out-of-domain test: Celeb-DFv2 [@li-2020-celebdf], DFDC and DFDCP [bib entries needed], video-level AUROC.
  4. Protocol: five hypotheses written after one exploratory seed, then tested on 3–4 new seeds with seed-paired statistics; three further held-out sets (DFD, WildDeepfake, DF40 [@yan-2024-df40]) locked by hash before any confirmatory training.
- **Concrete material:** 2.49 M / 0.18 GMACs; "3–4 new seeds"; "locked by hash".
- **Counter-position:** n/a (design summary).
- **Hands to next:** "Our findings are as follows."
- **Citation plan:** before drafting prose, add verified entries for MobileNetV4, FaceForensics++, DFDC, DFDC Preview, DeepFakeDetection (Google/Jigsaw), WildDeepfake (metadata from arXiv/DOI, checked by fetch, not from memory).

### I4 — Contributions

- **Claim (3 bullets):**
  1. Foundation-model distillation is the only lever with a confirmed out-of-domain gain (+3.41 AUROC points on three unseen datasets) and it measurably transfers teacher-correct decisions.
  2. SBI, boundary-aware KD, degradation and higher resolution give no confirmed out-of-domain gain; the baseline already detects the SBI cue.
  3. A pre-registered multi-seed protocol for lightweight detectors, under which conclusions drawn from one exploratory seed were reversed.
- **Not here:** descriptive "matches EfficientNet-b0" claim (Results only, descriptive).
- **Budget:** ~160 words
- **Status:** approved

#### Argument (approved 2026-11-24)

- **Claim:** three contributions, each tied to a confirmatory verdict or the protocol itself; nothing descriptive is promoted to a contribution.
- **Form:** a short bulleted list (IEEE style), each bullet 1–2 sentences with its number.
  1. **Distillation works for a small detector.** Foundation-model KD is the only lever with a confirmed out-of-domain gain: +3.41 AUROC points on the mean of three unseen datasets, 90 % CI [2.46, 4.37]. It also reduces the videos the student gets wrong and the teacher gets right by 2.79 points, i.e. it transfers teacher-correct decisions — though only part of the teacher's advantage (Sec. Discussion).
  2. **The other levers do not.** SBI, boundary-aware KD, degradation and 320 px input give no confirmed out-of-domain gain; the baseline already separates SBI images (AUROC 0.914), and higher resolution doubles compute for an in-domain gain only.
  3. **A pre-registered multi-seed protocol** for lightweight detectors — hypotheses frozen before confirmatory seeds, held-out sets hash-locked before training — under which conclusions drawn from one exploratory seed were reversed.
- **Counter-position:** "inconclusive" for SBI/BAKD must not read as "no effect" → bullet 2 says "no confirmed gain", not "no gain".
- **Hands to next:** end of Introduction → Method (not yet written; Results currently follows).

---

# Outline: Method (target_words ≈ 600, status: approved 2026-11-24)

Sources: work/BAKD_eval/protocol.md, notebook_cells.py (CFG, ARMS, EXTRA_CFG), BAKD_pilot/bakd_core.py
(loss, gate, SBI), plan H1–H5, output/data-analysis/seed_stats.py and h4h5_stats.py. Placed between
Introduction and Results.

## Thesis

All arms share one student, one data pipeline and one training recipe, and differ only in the lever, so
every confirmatory difference is attributable to the lever and is tested with pre-registered,
seed-paired statistics.

## Claim chain

Data and frame sampling are fixed for all arms (M1); the student and its recipe are fixed (M2); each lever
is a precisely defined change to that recipe (M3); evaluation and statistics were fixed before the
confirmatory seeds (M4).

## Sections

### M1 — Data
- FF++ c23 train/val/test split (four manipulation methods), face crops stored at 256 px with landmarks; 8 frames/video for training and validation, 32 evenly spaced frames/video at test (all if fewer). Test cohorts: FF++ test 700, Celeb-DFv2 518, DFDC 4,704, DFDCP 654 videos. Held-out: DFD 3,429 videos, WildDeepfake 806 sequences, DF40 20 methods (CDF-domain fakes vs Celeb-DFv2 test reals).
- **Budget:** ~110 words · **Status:** approved

#### Argument (approved 2026-11-24)
- **Claim:** every arm sees the same videos, frames and splits; only the lever changes.
- **Steps:**
  1. Training data: FF++ c23 [@rossler-2019], official train/val/test split, real videos plus four manipulation methods (Deepfakes, Face2Face, FaceSwap, NeuralTextures); face crops stored at 256 px with facial landmarks (landmarks are needed for SBI).
  2. Frame sampling: 8 frames per video, evenly spaced by frame index, for training and per-epoch validation; 32 evenly spaced frames per video at test (all frames if fewer).
  3. Out-of-domain test sets (full test cohorts): Celeb-DFv2 518 videos [@li-2020-celebdf], DFDC 4,704 [@dolhansky-2020], DFDCP 654 [@dolhansky-2019]; FF++ test 700 as the in-domain check.
  4. Held-out sets (scored once, after the lock): DFD 3,429 videos [@dufour-2019], WildDeepfake 806 sequences [@zi-2021-wilddeepfake], DF40 20 methods with Celeb-DF-domain fakes paired with the Celeb-DFv2 test reals [@yan-2024-df40].
  5. All data come from one fixed copy with locked manifests; the only external download is the teacher's pinned weights.
- **Concrete material:** the video counts.
- **Counter-position:** n/a.
- **Hands to next:** "On these data we train one student with one recipe."

### M2 — Student and shared recipe
- MobileNetV4-Conv-Small, ImageNet-pretrained, zero-initialised head; 15 epochs, batch 64, AdamW (lr 2e-4, wd 0.05), 1 warm-up epoch then cosine decay, gradient clipping 1.0, fp16 on one T4. Augmentation: random resized crop (scale 0.8–1) + flip, JPEG Q40–100 with p = 0.3. BCE with class-balancing weight. Checkpoint = epoch with best FF++ validation video AUROC (ties → earlier). 224 px input.
- **Budget:** ~110 words · **Status:** approved

#### Argument (approved 2026-11-24)
- **Claim:** one student and one recipe for every arm; seeds change only the stochastic parts.
- **Steps:**
  1. Student: MobileNetV4-Conv-Small [@qin-2024-mobilenetv4], ImageNet-1k weights (timm `mobilenetv4_conv_small.e2400_r224_in1k`), binary head initialised to zero; 2.49 M parameters, 0.18 GMACs at 224 px.
  2. Optimisation: 15 epochs, batch 64, AdamW (lr 2×10⁻⁴, weight decay 0.05, none on biases/norms), 1 warm-up epoch then cosine decay to 0, gradient clipping at 1.0, fp16 mixed precision on one NVIDIA T4.
  3. Augmentation: random resized crop (scale 0.8–1.0) to the input size (224 px) and horizontal flip; JPEG re-compression (quality 40–100) with probability 0.3.
  4. Loss: binary cross-entropy weighted by the real/fake ratio of each epoch, identical in all arms.
  5. Checkpoint: the epoch with the highest FF++ validation video AUROC (8 frames), earlier epoch on ties; no test label is used.
  6. Seeds set data order, augmentation and the initialisation of the training-only projection layer; the backbone starts from the same pretrained checkpoint in every run, and the SBI bank is fixed (its own seed) across runs.
- **Concrete material:** the hyper-parameter values.
- **Counter-position:** "recipe tuned for E0" → the recipe was fixed before the levers were compared and is shared; noted in one clause.
- **Hands to next:** "Each lever is one change to this recipe."

### M3 — Levers
- **SBI:** our re-implementation of self-blending (landmark hull mask, random erode/dilate and blur, colour/frequency/small geometric changes to the source copy); a fixed bank of 4 variants per real frame, one used per epoch.
- **KD:** frozen GenD-CLIP teacher (pinned weights), run once on clean frames to cache its logit and L2-normalised CLS feature. Loss L = BCE + α·T²·KL(Bern) + β·(1 − cos(P f_s, f_t)), T = 2, α = 1, β = 0.5, P a training-only linear projection; the distillation terms apply only where the teacher is correct with p_t(y|x) ≥ 0.7.
- **BAKD:** SBI + KD, with the distillation terms on self-blended samples scaled by 0.25.
- **DEG:** with p = 0.5, downscale-upscale (0.35–0.7), Gaussian blur (radius 0–1.2) and JPEG Q20–60 before the crop.
- **RES320:** identical to E0 but the 256 px crops are upsampled to 320 px (larger feature maps, no new image detail).
- **Budget:** ~220 words · **Status:** approved

#### Argument (approved 2026-11-24)
- **Claim:** each lever is defined exactly as implemented, so a reader can reproduce it.
- **Steps:**
  1. **SBI** (our re-implementation of [@shiohara-2022], not the official code): a soft mask from the convex hull of the facial landmarks (random scaling, erosion/dilation, Gaussian blur, blend ratio drawn from {0.25, 0.5, 0.75, 1, 1, 1}); the source copy receives colour, frequency (down/up-sampling or sharpening) and small geometric changes. A fixed bank of 4 variants per real frame; epoch e uses variant e mod 4, so each real frame contributes one SBI image (label fake) per epoch.
  2. **KD**: teacher = GenD with a CLIP ViT-L/14 backbone [@yermakov-2026b], frozen and pinned; run once in fp16 on the un-augmented training images (including the SBI bank) to cache its logit z_t and L2-normalised CLS feature f_t. Loss L = BCE + α·mean(g·T²·KL(Bern(σ(z_t/T)) ‖ Bern(σ(z_s/T)))) + β·mean(g·(1 − cos(P f_s, f_t))), T = 2, α = 1, β = 0.5; P is a linear map 1280→1024 used only in training (dropped at inference). The gate g = 1[p_t(y|x) ≥ 0.7] keeps distillation only where the teacher is right and confident.
  3. **BAKD**: SBI data + KD, with g multiplied by 0.25 on SBI samples (λ_sbi; the "blending-aware" gate). No further rationale is claimed.
  4. **DEG**: with probability 0.5 a training image is downscaled and re-upscaled (factor 0.35–0.7), Gaussian-blurred (radius 0–1.2) and JPEG-compressed (quality 20–60) before cropping; other images get the standard JPEG augmentation. Parameters fixed in advance, not tuned on test data.
  5. **RES320**: as E0, but crops are resized from 256 to 320 px at training and test; parameters unchanged, compute 0.38 GMACs.
- **Concrete material:** the loss equation (one display line).
- **Counter-position:** cached clean-view teacher is a known weakness [@beyer-2022] → stated here as a design choice, discussed in D2.
- **Hands to next:** "We evaluate all arms with one protocol, fixed before the confirmatory seeds."

### M4 — Evaluation and statistics
- Video score = mean frame probability; video-level AUROC primary, 8-frame variant secondary, frame level separate. 3-OOD = mean over Celeb-DFv2, DFDC, DFDCP. Hypotheses H1–H5 fixed after seed 42; confirmatory seeds {123, 456, 789, 2026} (E0/KD/BAKD) and {123, 456, 789} (SBI/DEG/RES320). Seed-paired differences with t-intervals; TOST (±1.5) for H2; one-sided tests with Holm for H3; H4 student-wrong/teacher-right rate at EER thresholds (margin −2); H5 real-vs-SBI AUROC ≥ 0.85; hierarchical bootstrap (2,000 draws) secondary. Held-out: hash-locked before training, scored once, descriptive. Efficiency: parameters, GMACs, batch-1 latency (GPU fp16, CPU fp32 single thread).
- **Budget:** ~160 words · **Status:** approved

#### Argument (approved 2026-11-24)
- **Claim:** metrics, hypotheses, seeds and tests were fixed before the confirmatory runs; nothing was chosen after seeing them.
- **Steps:**
  1. Scoring: video score = mean frame probability; primary metric video-level AUROC with 32 frames; 8-frame variant reported alongside; frame-level AUROC in a separate table. 3-OOD = unweighted mean over Celeb-DFv2, DFDC, DFDCP.
  2. Pre-registration: H1–H5 and their decision rules were written after the exploratory seed 42 and frozen in a time-stamped plan before any confirmatory run. Confirmatory seeds {123, 456, 789, 2026} for E0/KD/BAKD and {123, 456, 789} for SBI/DEG/RES320; seed 42 is reported only as exploratory.
  3. Tests: differences paired by seed. H1: one-sided 95 % lower bound vs the reference. H2: TOST with margin ±1.5 points on 3-OOD (90 % t-interval). H3: one-sided t-tests, Holm over the two OOD comparisons. H4: share of OOD videos the student gets wrong and the teacher gets right, thresholds at each model's equal-error rate on the test labels, margin −2 points (one-sided 95 %). H5: E0's video AUROC separating real from SBI FF++ validation videos, both JPEG-compressed at quality 75, threshold 0.85.
  4. Secondary: hierarchical bootstrap (2,000 draws: class-stratified videos per test set, then seeds with replacement).
  5. Held-out: frame lists hash-locked before training; scored once; analysed descriptively (paired difference + 90 % t-interval); a set is flagged pipeline-confounded if mean file size or image area separates real from fake with AUROC ≥ 0.75.
  6. Efficiency: inference parameters, GMACs, batch-1 latency on GPU (fp16) and CPU (fp32, one thread).
- **Counter-position:** "seed 42 shaped the hypotheses" → acknowledged; that is why only new seeds are confirmatory.
- **Hands to next:** Results.

## Corrections to already-approved text (found while reading the code) — APPLIED 2026-11-24
1. **BAKD is mis-described** in I3 ("weights that distillation toward blending boundaries"), I4 ("boundary-aware distillation"), R3 ("Boundary-aware distillation adds nothing on top of plain KD") and D2 ("Weighting the distillation loss toward blending boundaries"). In the code BAKD = SBI training data + KD whose terms on SBI samples are scaled down to 0.25. BAKD − KD therefore mixes adding SBI with the down-weighting; it is not a pure "boundary weighting" test.
2. **KD is not logit-only**: it also matches the teacher's CLS feature (β = 0.5). I3 "distils the logits" and I4 "Logit distillation" must say "distils the teacher's logits and features" / "distillation".
3. **RES320 adds no new detail**: it upsamples the 256 px crops to 320. R5 ("so they remove and add fine detail") and D3 ("adding it (RES320)") must say RES320 enlarges the input/feature maps without adding image detail.

---

# Outline: Conclusion and Abstract (status: approved 2026-11-24; prose approved and inserted)

## Conclusion (~100 words, placed after Discussion)
- **Claim:** for a lightweight detector, foundation-model distillation is the lever worth using; the others are not, and single-seed screening is unreliable.
- **Steps:** (1) restate the confirmed KD gain (+3.41 3-OOD) and its partial transfer; (2) SBI, SBI+KD, DEG, RES320: no confirmed OOD gain; (3) practical recommendation: distil, keep 224 px, evaluate with paired multi-seed designs; (4) next step: a consistent (same-view) teacher and larger students.
- **Not here:** new numbers.

## Abstract (~180 words, in YAML front matter)
- Problem (generalisation of lightweight detectors) → setup (MobileNetV4-Conv-Small, 2.49 M params, FF++ c23, five levers, pre-registered, 3–4 confirmatory seeds, three unseen test sets + three locked held-out sets) → findings (KD +3.41 AUROC points [2.46, 4.37] on 3-OOD and fewer teacher-correct errors; SBI, BAKD, DEG, RES320 no confirmed gain; baseline already detects the SBI cue at 0.914) → lesson (the exploratory single seed reversed).
