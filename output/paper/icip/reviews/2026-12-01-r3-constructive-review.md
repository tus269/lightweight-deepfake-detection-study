---
title: "Constructive Review, Round 3: Does Foundation-Model Distillation Make Lightweight Deepfake Detectors Generalize? A Matched Study"
reviewer: "peer-reviewer subagent (constructive)"
role: constructive
round: 3
date: 2026-12-01
manuscript: output/paper/icip/main.qmd (rendered main.pdf; HEAD bff69d9)
reporting_standard: ML reproducibility checklist + pre-registration fidelity
---

## Summary

The paper asks whether distilling a frozen CLIP-based detector (GenD, ViT-L/14) into a 2.5M-parameter MobileNetV4-Conv-Small trained on FF++ helps it generalize. It compares distillation with self-blending, blending-aware distillation, degradation augmentation, and 320 px inputs under one prespecified protocol. Distillation is the only lever whose development-benchmark gain clears the ±1.5-point margin (+3.41 [2.46, 4.37] video AUROC). The gain comes from the logit term, is concentrated on Celeb-DF (where the teacher's model selection may leak information), and is not reliable on the independent cohorts. A same-pipeline EfficientNet-B0 reaches the same development accuracy without a teacher, at 2.5–4× the single-thread CPU latency.

The round-1 and round-2 fixes are in place and none has regressed. I re-checked every number in Tables 1, 3, 4 and 5 and the effect sizes quoted in Sections 4.1–4.4 against the result files. All match except one figure, which uses a post-hoc seed without saying so (Minor 3). The paper is honest, and its design is better than most ICIP submissions in this area.

This round's problems are about presentation, not substance:
- The decision rule behind every verdict is never stated in prose.
- The story leads with a positive result and then hedges it in a pile of caveats.
- An indicative frame-level comparison sits in the Methods section and supports an abstract claim.
- Three paragraphs carry too many numbers for a first read.

All four can be fixed with no net page cost (see "Page budget" below).

**Overall recommendation (constructive):** accept after minor revision. The contribution is worth an ICIP slot as a careful, matched, prespecified study with a clear negative or mixed answer. It earns that slot only if the reader can see the answer within the first half-page.

## Major Issues

### 1. The decision rule behind every verdict is never stated in the text, and the verdict vocabulary mixes two frameworks

- **Where:** Section 3.3; Table 1; contributions bullet 1; Section 4.1, paragraph 1.
- **Problem:** The reader meets "clears the equivalence margin", "inconclusive", "TOST" and "Holm" without being told what they mean. TOST and Holm appear only inside Table 1. Section 3.3 says only "We report seed-paired differences with 90% t-intervals." The three-way verdict is therefore implicit: beneficial if the lower 90% bound is above +1.5, equivalent if the whole interval lies within ±1.5, inconclusive otherwise. An ICIP reader who does not know equivalence testing cannot reconstruct why +2.50 [1.50*, 3.50] is "inconclusive".
- **Inconsistency:** The H2 margin rule is applied to levers that H2 does not cover.
  - Contributions bullet 1 and Section 4.1 call 320 px "inconclusive" (margin reading), while Table 1 gives H3 for 320 px as "refuted" (a one-sided test for a decrease).
  - Section 4.1 calls +Degradation "inconclusive … on its three registered seeds", but no margin hypothesis was registered for Degradation.
  - A careful reader sees "refuted" and "inconclusive" for the same lever.
- **Fix (about 2 lines):** Add one sentence to Section 3.3, for example: "A lever is *beneficial* if the lower 90% bound exceeds +1.5 points, *equivalent* if the interval lies within ±1.5 (two one-sided tests, TOST), and *inconclusive* otherwise; H3 instead tests for a decrease (one-sided, Holm-corrected)." Then label the margin readings for 320 px and Degradation as descriptive ("its interval also crosses the margin"). In contributions bullet 1, replace "larger inputs stay inconclusive" with "self-blending and BAKD stay inconclusive, and neither larger inputs nor degradation lowers generalization".

### 2. The story does not answer its own title until the end, and the "registered expectation of no gain" is unmotivated

- **Where:** title; abstract; contributions; Section 3.3; Discussion ("Practical takeaway").
- **Title and structure:** The title asks a yes/no question. The paper's answer is "partly on the development benchmarks, not reliably on independent cohorts". The abstract leads with the positive result and then piles three caveats into its last two sentences (CDF concentration, a pilot/confirmatory discrepancy, and the independent cohorts). A reader finishes the abstract unsure whether this is a positive or a cautionary paper.
- **Unmotivated expectation:** A reader will also wonder why the authors expected no gain from distillation. The reason is in the paper but scattered: in the pilot (seed 42), distillation gained −0.21 (rerun42_tables.md: KD − E0 under earlier code = −0.21). That pilot null is what motivated the registered equivalence hypothesis. The discrepancy between the pilot and confirmatory baselines is therefore not a side caveat; it is the hinge of the story.
- **Suggested arc:** the pilot showed no distillation gain → we registered equivalence → the confirmatory seeds refuted it (+3.41) → but the pilot baseline was 3.70 points higher under the pilot code for reasons we could not find, the gain sits mostly on CDF, and it does not hold on independent cohorts.
- **Fix, abstract and Section 3.3:** Tell this arc explicitly in one sentence in Section 3.3 and one clause in the abstract.
- **Fix, title:** Consider a title that carries the answer, for example:
  - "Foundation-Model Distillation for Lightweight Deepfake Detectors: Development Gains That Do Not Transfer", or
  - "Does Foundation-Model Distillation Help Lightweight Deepfake Detectors Generalize? A Prespecified Matched Study".

  If the question form is kept, "help … generalize" is more accurate than "make … generalize", and "prespecified" tells the reader more than "matched" alone.
- **Fix, Practical takeaway:** The takeaway reads as two competing recommendations ("worth trying" and "a slightly larger backbone gives similar development gains without a teacher"). State the trade-off once: "Distillation keeps MobileNetV4 cost; EfficientNet-B0 reaches the same development accuracy without a teacher but at 2.5–4× single-thread CPU latency; neither is reliably better on independent cohorts."

### 3. The comparison with DeepfakeBench is a result placed in the Methods section, at a different evaluation level, and it carries an abstract claim

- **Where:** Section 3.4; Table 2; Fig. 2; abstract ("on par with the best heavier Xception-based detectors"); contributions bullet 2.
- **Placement:** Section 3.4 sits under "Experimental design" and comes before the primary result (Table 3). It reports frame-level AUROC, while the primary outcome and every other table use video level. The reader therefore meets the paper's only "positive vs. prior work" figure first, at the wrong level, in the methods section.
- **Inconsistency with Section 4.3:** Fig. 2 shows EfficientNet-B0 above the student, while Section 4.3 says the student is equivalent to EfficientNet-B0. Both are true, at frame level and video level respectively, but a reader skimming the figures sees a contradiction.
- **Abstract claim:** The abstract states parity with the best Xception detectors without the "indicative only" caveat that the body correctly attaches: mixed protocols, single runs vs. four-seed means, and a teacher that saw extra data.
- **Fix (net zero space):**
  - Move Section 3.4 into Results, as Section 4.3 or merged with the current Section 4.3 under the title "How does the student compare with larger detectors?".
  - Add one clause on why frame level is used: "DeepfakeBench reports frame-level AUROC".
  - In the abstract, write "on par, in an indicative frame-level comparison, with the best Xception-based detectors in DeepfakeBench".

### 4. Three paragraphs are too dense with numbers for a first read

- **Where:** Section 4.1, paragraph 2 (pilot caveat, 6 numbers in 5 sentences); Section 4.3, paragraph 1 (14 numbers); Section 4.4 (about 15 numbers, with one DF40 sentence of 70+ words).
- **Problem:** The pilot paragraph is the hardest to parse in the paper. "Under the pilot code, the baseline scored 3.70 points higher" leaves "higher than what?" open: it means seed 42's baseline under pilot vs. final code, 78.54 vs. 74.85 (rerun42_tables.md).
- **Suggested rewrites:**
  - **Section 4.1, pilot paragraph:** "Seed 42 also served as the pilot. Under the pilot code its baseline scored 78.54, 3.70 points above the same seed retrained with the final code, and distillation gained nothing (−0.21). Under the final code, seed 42 behaves like the confirmatory seeds (+3.62; five-seed gain +3.45 [2.78, 4.13]). Re-scoring the pilot checkpoints reproduces their scores, so the difference arises in training; we could not find its cause, and part of the gain may reflect a weaker baseline under the final code."
  - **Section 4.4, DF40 (saves about 4 lines):** "DF40 shares the CDF real videos and is confounded: frame file size alone separates real and fake (AUROC 0.81, vs. 0.49 on DFD), and the baseline is below chance on the less-confounded methods. Distillation gains there (+9.31 over all methods) therefore mix transfer, recovery from a collapsed baseline and the shared real videos, and we do not count them." Dropping the +15.31 and 0.59–0.73 figures is defensible because the conclusion does not depend on them. If kept, move them into a parenthesis.
  - **Section 4.3:** Lead with the claim and the latency, and move the Guo et al. reference check to the end of Section 3.2 or into Table 5's caption. Keep one CI in the EfficientNet-B0+KD sentence (the CDF drop) and drop the DFDCP one.

### Page budget

Content currently ends early on page 5, and references fill the rest of page 5 and about one column of page 6. Any net growth pushes references onto more of page 6, which allows only about two columns. Fixes 1 and 2 add about 4 lines. Fixes 3 and 4 remove about 6–8 lines. Overall the changes are neutral or save space.

## Minor Issues

1. **Table 1, H3 and H4 rows are cryptic.**
   - "H4: KD, BAKD cut student-wrong/teacher-right by ≤2 pp" reads as a prediction of a cut. The registered hypothesis is that KD and BAKD do *not* lower the rate by more than 2 pp (plan, H4: equivalence margin −2, one-sided). Suggested wording: "H4: KD, BAKD lower the student-wrong/teacher-right rate by <2 pp".
   - Neither the table nor Section 4.2 defines "wrong" (presumably the 0.5 threshold of the D4 protocol). Add three words.
   - H3 row: "(Holm p=1)" belongs to the 3-OOD tests only. Write "+0.04, +1.50 (Holm-adjusted p = 1.0 for both)".
2. **"3-OOD" is project jargon.** It is defined once in Section 3.1 and then used bare in four captions. Either rename it ("mean OOD AUROC" or "dev-mean") or add "(mean of CDF, DFDC, DFDCP)" to the captions of Table 1 and Table 4, so the captions stand alone. "MNV4-S" in Tables 2, 4 and 5 is never defined; add it in Section 3.2 or spell it out.
3. **A post-hoc seed is used without being flagged (Section 4.4).**
   - "+Degradation leads on WildDeepfake (+5.73 [2.96, 8.49])" is the four-seed value from addendum_results.json (heldout/WildDF/DEG, n = 4), which includes the post-hoc fourth seed. On the three registered seeds it is +5.88 [1.06, 10.69] (heldout_results.json, paired_vs_E0/DEG/WildDF). The direction is the same, but the plan forbids adding seeds after results, and Section 3.3 promises that verdicts use only registered seeds. Mark it "(four seeds, incl. post-hoc)" or quote the three-seed value.
   - Similarly, the Fig. 3 caption says "four seeds" for all rows, but +SBI, +Degradation and +320 px include their post-hoc fourth seed. Add "fourth seed post-hoc for SBI, Degradation, 320 px".
4. **The WildDeepfake sentence on loss components is muddled.** "The ungated and feature-only variants outscore the registered loss, so the logit-only conclusion does not transfer." Logit-only also outscores the registered loss there (+3.63 vs. +2.85, addendum heldout/WildDF). The real point is that feature-only (+4.11) beats logit-only, so the logit term is not what drives the WildDeepfake gain. Suggested wording: "On WildDeepfake, feature-only distillation (+4.11) does as well as logit-only (+3.63), so the logit-term conclusion holds only on the development benchmarks."
5. **The abstract says "The gain comes from the logit term alone".** Add "on the development benchmarks" (see Minor 4). The body already scopes it.
6. **Section 4.3:** "Our EfficientNet-B0 reaches the published CDF reference … (82.51% … vs. 82.77%)". 82.51 is below 82.77, so write "comes within 0.3 points of".
7. **Section 4.3:** "equivalent to a same-pipeline EfficientNet-B0 (−0.02 [−1.13, 1.09])". This is a post-hoc margin reading; write "within the ±1.5 margin (post-hoc)" for consistency with Section 3.3.
8. **The Table 4 caption calls all rows "post-hoc controls".** The baseline and registered-KD DFD/WildDeepfake cells are the registered held-out run. Suggested caption: "Video AUROC (%, four-seed means) on the development benchmarks (3-OOD) and independent cohorts. Ablations, label smoothing, EfficientNet-B0 and UADFV are post-hoc and descriptive."
9. **The Table 1 float splits the "Compared levers" sentence across columns** on page 2: "*BAKD* (blending-aware KD)" [Table 1] "combines SBI with …". Use `[t]`, or move the float source after that paragraph.
10. **Naming of the Celeb-DF datasets.** "Celeb-DFv2", "Celeb-DF" and "Celeb-DF++" all appear. Add one clause in Section 4.1 saying that Celeb-DF++ is a larger dataset that contains the Celeb-DFv2 identities. That clause is what makes the leakage concern legible to a reader who does not know it.
11. **Conclusion, "together with matched compute benchmarks", is vague.** Suggested wording: "and compared with a same-pipeline backbone of matched latency".
12. **Section 4.2:** "Distillation does reduce cases … (by 2.79 points …), but a non-distilled EfficientNet-B0 reduces them almost as much (2.53)." This is accurate (h4h5.json; addendum h4_control). Consider adding that the distilled EfficientNet-B0 reduces them by 3.06, which strengthens the "not teacher-specific" reading. This is optional, and only if space allows.

## Editorial

- **Abstract, last sentence:** "Part of it may stem from an unexplained baseline difference between pilot and confirmatory runs" is not understandable without the body. Suggested wording: "part of it may reflect an unexplained drop in baseline accuracy between our pilot and final training code".
- **Spelling:** "normalised" (Fig. 1 caption, Section 3.2) sits alongside "initialized" and "normalized". Use US spelling throughout for IEEE.
- **Abstract:** "a lightweight MobileNetV4-Conv-Small detector on FaceForensics++, comparing distillation … with self-blended images, blending-aware distillation, degradation augmentation, and larger inputs". This is one 45-word sentence; split it after "FaceForensics++".
- **Section 4.1:** "positive on every seed and unchanged in-domain". Add "(FF++ 97.84 vs. 97.74)" or drop "unchanged". Either is fine.
- **Fig. 1 caption:** "(snowflake)" and "(flame)" duplicate the in-figure legend and can be cut to save a line.
- **References:**
  - [3] prints the year twice ("Computer Vision – ECCV 2020. 2020").
  - [1], [10], [13], [15], [33] and [35] lack pages. This is acceptable for NeurIPS D&B and ICML, but it is inconsistent with the other entries.
  - [32] is a blog post; that is acceptable, but check whether a DFD citation in FF++ [28] would serve.
- **Table 5:** the "Par." and "GMAC" ratio columns (1.6, 2.1) are fine. The column header "CPU Torch" could be "CPU PyTorch" to match the text.

## Methodological Assessment

**ML reproducibility checklist.**

| Item | Status |
|---|---|
| Data splits, preprocessing, frame sampling | Stated (Section 3.1); test-set sizes given |
| Model, optimizer, schedule, augmentation, hardware | Stated (Section 3.2) |
| Distillation loss and hyperparameters, provenance (pilot) | Stated; pilot use of dev sets disclosed |
| Seeds and variance | 3–5 seeds, seed-paired 90% t-intervals; per-seed sign stated for KD |
| Checkpoint selection | Best FF++ validation; sensitivity untested (disclosed) |
| Statistical decision rule | **Not stated in prose** (Major 1) |
| Multiple comparisons | Holm for H3; post-hoc contrasts uncorrected (disclosed) |
| Latency protocol | Stated (Table 5 caption, Section 3.3); not edge hardware (disclosed) |
| Code/data availability | Not mentioned. Add one line ("code, frame lists and hashes will be released") if double-blind rules permit |
| Confounds | Teacher-selection leakage on CDF, pilot/confirmatory discrepancy, DF40 file-size confound: all disclosed |

**Pre-registration fidelity.** Registered seeds, arms and hypotheses match the plan (lightweight-negative-analysis-plan.md, lines 22–32). Seed 42 is treated as exploratory, as registered. Post-hoc additions are listed in Section 3.3. The one slip is the four-seed Degradation value in Section 4.4 (Minor 3).

**Number audit (re-checked this round against the result files).**

| Claim (location) | Source | Status |
|---|---|---|
| Table 3, all cells; Δ and CIs | tables.md (video32 summary, H2/H3 tables) | match |
| Table 1 H1–H5 results | tables.md; h4h5.json (KD −2.79, BAKD −2.28 [−3.10, −1.47]) | match |
| "3.70 points higher", −0.21, +3.62, +3.45 [2.78, 4.13] (Section 4.1) | rerun42_tables.md | match (but see Major 4 for wording) |
| DFDC+DFDCP gain +1.73 | tables.md (76.09 − 74.35) | match (point estimate) |
| Table 4, all cells; Fig. 3a deltas (+3.07, +0.92, +3.90, +1.14, +0.33) | addendum_results.json (auc_3ood, kd_components, heldout); fresh_tables.md | match |
| KD vs. LS +2.27 [0.66, 3.88] | addendum kd_components | match |
| EffB0+KD vs. EffB0: CDF −1.77, DFDCP +2.84 | addendum second_backbone | match |
| Frame-level EffB0 / EffB0+KD rows (Table 2) | addendum frame_level | match |
| "8 to 19 points", "about a fifth" (3.41/15.66 = 0.22) | Table 4, Table 3 | match |
| 1.26 (frame) and 4.35 (WildDF) gaps to EffB0 | Table 2, Table 4 | match |
| Table 5 latencies and ratios | latency_tables_20261130-060930.md (session 2) | match |
| +Degradation WildDF +5.73 [2.96, 8.49] | addendum heldout (4 seeds, incl. post-hoc) | matches, but unflagged post-hoc (Minor 3) |
| DF40 +9.31 [5.82, 12.80], +15.31 [6.89, 23.74], file-size AUROC 0.81 / 0.49 | heldout_results.json | match |

## Falsification Test

- **H1 (baseline beats the EfficientNet-B0 reference):** seed means 77.40 / 72.19 are below 82.77 / 73.57. Refuted, as reported.
- **H2 (SBI, KD, BAKD equivalent to the baseline within ±1.5):**
  - KD: the lower bound of 2.46 is above +1.5, so H2 is refuted for KD. The paper reports this as a failure of its own registered expectation, which is the honest reading.
  - BAKD: the lower bound is 1.4999. Calling it inconclusive is correct under the strict rule, and the asterisk discloses how close it is.
  - SBI: the interval [0.45, 3.37] crosses the margin, so SBI is inconclusive.
- **H3 (degradation and 320 px lower 3-OOD; 320 px raises FF++):** neither lowers 3-OOD (Holm-adjusted p = 1.0), so that half is refuted. 320 px raises FF++ (+0.81, p = 0.018), so that half is confirmed. Reported correctly.
- **H4 (KD and BAKD lower the student-wrong/teacher-right rate by less than 2 pp):** refuted for KD (upper bound −2.08 < −2). Inconclusive for BAKD (upper bound −1.47). Reported correctly. The post-hoc EfficientNet-B0 control (−2.53) is used appropriately to limit the mechanistic reading.
- **H5 (baseline separates real from SBI frames, AUROC ≥ 0.85):** 0.914, confirmed. The paper now uses "consistent with" rather than a causal claim.

**What would have falsified the paper's central reading?** A distillation gain that cleared the margin on DFD and WildDeepfake, or that held on DFDC/DFDCP alone, would have contradicted the reading that the gain is benchmark-specific. Neither happened:
- DFD: +0.68 [−0.28, 1.65].
- WildDeepfake: +2.85 [−0.60, 6.31].
- DFDC/DFDCP alone: +1.73 [0.53, 2.94], which does not clear the margin.

The paper states all three outcomes. The remaining threat to the positive half of the story is the unexplained pilot-baseline drop. It is disclosed in the abstract, Section 4.1 and Limitations, and Major 2 asks only that it be framed as the motivation for the registered null rather than as a trailing caveat.
