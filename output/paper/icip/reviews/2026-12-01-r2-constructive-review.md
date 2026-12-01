---
title: "Round-2 constructive review: Does foundation-model distillation make lightweight deepfake detectors generalize? A matched study"
reviewer: peer-reviewer subagent (constructive)
role: constructive
round: 2
date: 2026-12-01
manuscript: output/paper/icip/main.qmd (+ main.pdf; revision after commit 5b701f9)
reporting_standard: ML reproducibility checklist + pre-registration fidelity
---

## Summary

The revision does what the round-1 decisions promised. The paper now reports itself as a matched, prespecified study. It states H1–H5 and their verdicts, names the pilot and the code change, reports the gain without CDF (+1.73 [0.53, 2.94]), adds teacher and same-pipeline EfficientNet-B0 rows, and treats UADFV and DF40 with appropriate caution. All new numbers I checked match the result files, with one exception in presentation (the ONNX latency ratio, see Major 2). Most remaining problems are local: one wrong bold cell in Table 1; an abstract and conclusion that call the student "level with EfficientNet-B0" without saying this holds only at video level; a post-hoc fourth seed used inside the confirmatory paragraph; and a lever name ("+SBI+KD") that differs from the registered name (BAKD). About one page of the 5-page budget is unused. Its best use is a compact registration and deviations table, plus a per-dataset decomposition of the distillation gain.

## Status of round-1 issues

| ID | Round-1 issue | Status | Where in the revision | Residual |
|---|---|---|---|---|
| A | Pre-registration not reported | **Resolved** (wording residuals) | §3.3 (registration paragraph, H1–H5, pilot, margin, lever choice, post-hoc list); §4.1 (verdicts H1, H2, H3, H5); §4.2 (H4) | Verdicts are spread over three subsections, with no single place to read them. The post-hoc fourth seed is used in the confirmatory paragraph (§4.1, "with a fourth seed, +Degradation is equivalent…"), even though the registration says "no seeds added after seeing results". "+SBI+KD" is the registered arm **BAKD**; the registration's own "SBI+KD" is a different seed-42-only arm. The in-domain part of H3 (RES320 > E0 on FF++, confirmed, p = 0.018) is not reported. See Major 4. |
| B | Code-version confound | **Resolved (disclosure); partly (weight)** | §4.1 ¶2 ("under the pilot code, the baseline scored 3.70 points higher … −0.21 … +3.62 … +3.45 [2.78, 4.13]"); Limitations | The disclosure is accurate and well placed. However, the pilot-code baseline (78.54) is practically equal to the confirmatory KD mean (78.78). The abstract and conclusion carry the CDF caveat but not this one, though it is at least as consequential. See Major 5. |
| C | Gain driven by CDF; teacher model-selection leakage | **Resolved** | Abstract ("concentrated on Celeb-DF, where the teacher's model selection may leak information"); §4.1 ¶2; Limitations; Conclusion | None of substance. The CDF-excluded interval appears only in the text; a per-dataset row would make it easier to see (see "Use of remaining space"). |
| D | Overclaims (only lever, +320 px, SBI, outperforms, safest default, title) | **Largely resolved** | New title (question form); §4.1 "only lever whose interval clears the margin"; +320 px now "+1.50 [0.72, 2.28]" and "inconclusive"; §3.4 "on par with the best (UCF …)"; Discussion takeaway rewritten | Abstract "does not carry over to independent cohorts" is stronger than §4.4 and the conclusion ("not reliably better"; point estimates are +0.68 DFD and +2.85 WildDF). Abstract, contributions and conclusion say "level with … EfficientNet-B0", which holds at video level only; Table 1 and Fig. 2 show EfficientNet-B0 higher at frame level, and §3.4 says so. "which explains why SBI adds little" (§4.1) makes a causal claim from a correlational diagnostic, and the same paragraph says SBI improves 3-OOD. See Major 3 and Minor 1. |
| E | "Gated KD (ours)" contradicted by ablations | **Resolved** | Fig. 1 caption "Registered distillation configuration"; Table 2 "+ KD (gated, registered)"; §4.2 "We therefore recommend plain logit distillation; the gated loss is only the configuration we registered" | Table 1 still labels the gated student "+ KD (ours)". That is consistent with the decision ("ours" for the final student), but readers will equate it with the method. Consider "+ KD (gated)". |
| F | Selective reporting (teacher, EfficientNet-B0, H4 control, SFMFNet, DF40, FWA) | **Resolved** | Table 2 and Table 3 teacher rows; Table 1 EfficientNet-B0 rows and FWA; §3.4 SFMFNet sentence; §4.2 H4 vs EfficientNet-B0 (2.79 vs 2.53); §4.4 DF40 +9.31 with file-size confound | The registered H4 control (rate change predicted from the AUROC slope of the non-distilled arms: predicted −2.44, observed −2.79) is stronger than the single EfficientNet-B0 comparison and fits in one clause. |
| G | UADFV used for a conclusion it cannot support | **Resolved** | Table 3 caption "98 videos, descriptive"; §4.4 "UADFV is too small to decide"; non-transfer claim now rests on DFD and WildDeepfake | Fig. 3b plots UADFV next to the hash-locked cohorts without a marker; add "(post-hoc, 98 videos)" to the legend or caption. |

## Verification of numbers added in the revision

All checked against `work/BAKD_eval/paper_results/{tables.md, video_auroc_per_checkpoint.csv, metrics_long.csv, heldout_results.json, h4h5.md}`, `work/BAKD_addendum/results/addendum_results.json`, `work/BAKD_addendum3/results/{fresh_tables.md, latency_tables_*.md}`, and `work/BAKD_rerun42/results/rerun42_tables.md`. I recomputed paired t-intervals where the file reports only per-seed values.

| Claim (location) | Source value | Verdict |
|---|---|---|
| Teacher 97.50 / 95.34 / 86.79 / 90.96 / 91.03 (Table 2) | `video_auroc_per_checkpoint.csv` GenD_teacher 97.5, 95.339, 86.79, 90.957, 91.029 | match |
| Teacher DFD 96.74, WildDF 89.19, UADFV 99.17 (Table 3) | heldout 96.744, 89.193; fresh 99.167 | match |
| Table 3 absolutes (all 9 rows × 4 cols) | E0 + paired deltas from `addendum_results.json`/`heldout_results.json`; UADFV from `fresh_tables.md` | match (e.g. E0 DFD 87.99, WildDF 67.25; ungated WildDF 67.25 + 4.79 = 72.04/72.05) |
| Table 1 lower block (frame level, 4 rows) | `addendum_results.json` frame_level | match |
| "3.70 points higher", "−0.21", "+3.62", "+3.45 [2.78, 4.13]" (§4.1) | `rerun42_tables.md`: code effect −3.7; KD−E0 seed 42 −0.211 (old) / +3.617 (cur); five-seed +3.45 [2.78, 4.13] | match |
| "−0.16 [−1.13, 0.80]" fourth-seed Degradation (§4.1) | four_seed/DEG/seeds4 | match |
| H5 0.914 (§4.1) | `h4h5.md` 0.914 | match |
| +2.27 [0.66, 3.88] KD vs LS (§4.2) | kd_components; recomputed | match |
| 2.79 vs 2.53 (§4.2) | h4_control rate_change_vs_E0 KD −2.79, EffB0 −2.53 | match |
| "about a fifth of the gap" (§4.2) | 3.41 / (91.03 − 75.37) = 0.22 | match |
| −0.02 [−1.13, 1.09] KD vs EfficientNet-B0 (§4.3) | recomputed from per-seed 3-OOD | match |
| 48% GMACs; 1.26 frame-level; 4.35 WildDF (§4.3) | 0.185/0.385; 75.80 − 74.54; 74.46 − 70.11 | match |
| 82.51 / 75.69 (§4.3) | effb0 mean_auc CelebDFv2 82.511, DFDC 75.687 | match |
| +5.73 [2.96, 8.49]; +9.31 [5.82, 12.80]; 0.81 / 0.49; "below chance on unconfounded methods" (§4.4) | heldout DEG WildDF; KD DF40_method_mean; bytes_auc 0.813 / 0.488; E0 DF40 unflagged mean 0.446 | match |
| 7–8× fewer parameters (§3.4) | 20.8/2.5 = 8.3; 17.6/2.5 = 7.0 | match |
| Table 4 latencies (both sessions) | `latency_tables_20261130-014854.md` (S1) and `-060930.md` (S2) | match |
| Table 4 ratio "4.0 / 4.0" ONNX, "2.5 / 2.5" Torch | median of per-round ratios 3.98 / 4.04 and 2.54 / 2.46 | match to source, **but see Major 2**: the ratio of the printed medians is 16.9/5.3 = 3.2 in session 1 |
| "about 25 GPU-hours in total" (§3.2) | no source found in the result files | **unverified**: state its basis in the notes |
| CDF 518, DFDC 4,704, DFDCP 654 videos (§3.1) | tables.md inventory | match |

## Major Issues

1. **Table 1 bolds the wrong CDF cell.** The caption says "Best per column in bold", and 76.89 (+ KD, MNV4-S) is bold, but the same-pipeline EfficientNet-B0 baseline scores 77.08 in the same column (Table 1, CDF column, rows "+ KD (ours)" vs "Baseline EffNet-B0"). The error favours the authors' model, so a sceptical reader will notice it. Fix: bold 77.08. Alternatively, bold only within the DeepfakeBench block and within our pipeline, and say so in the caption.

2. **The headline ONNX speed-up cannot be checked from the table.** In Table 4, session 1 shows MNV4-S 5.3 ms and EfficientNet-B0 16.9 ms, a ratio of 3.2, yet the Ratio row prints 4.0. §4.3 says "4.0× (ONNX Runtime) lower … in both sessions". The source computes the median of per-round ratios (3.98), not the ratio of medians, and MNV4-S ONNX varies by 30% between sessions (5.3 vs 4.1). Fix: either print the ratio of medians (3.2 / 4.0) and write "3–4×" in §4.3, or state in the caption that the Ratio row is "median of per-round ratios". The first is more transparent. Torch (2.5 / 2.5) and T4 ratios agree under both definitions.

3. **The abstract, contributions and conclusion conflict with §3.4, Table 1 and Fig. 2 on EfficientNet-B0.** The abstract says "level with a same-pipeline EfficientNet-B0", the second contribution says "level with a same-pipeline EfficientNet-B0", and the conclusion says "level with heavier detectors and with EfficientNet-B0". But §3.4 says "The same-pipeline EfficientNet-B0 is higher with or without distillation", and Table 1 and Fig. 2 show it 1.26 points higher at frame level. The claim is correct only for video-level 3-OOD (§4.3, −0.02 [−1.13, 1.09]). Fix: write "matches a same-pipeline EfficientNet-B0 on video-level 3-OOD" in all three places. In the abstract, "does not carry over to independent cohorts" should match §4.4 and the conclusion: "is not reliably detectable on independent cohorts".

4. **Residual pre-registration fidelity problems (introduced or left by the revision).**
   - *Added seed in a confirmatory sentence.* The registration (plan, Stop Criterion) says no seeds are added after seeing results. §4.1 nevertheless reports the fourth-seed Degradation result in the confirmatory paragraph, and the second contribution groups levers without saying that, on its three registered seeds, Degradation is also inconclusive (upper bound 1.51, Table 2). Fix: "On its three registered seeds +Degradation is inconclusive (+0.04 [−1.44, 1.51]); a post-hoc fourth seed places it within the margin (−0.16 [−1.13, 0.80])." Degradation and 320 px are H3 levers, not H2 levers, so the equivalence reading is descriptive in any case.
   - *Arm name.* The registered H2 lever set is {SBI, KD, BAKD}. The registration also contains a separate, seed-42-only arm called "SBI+KD". The paper's "+SBI+KD" (Table 2, §3.2, §3.3, §4.1) is the registered **BAKD**, while the abstract and contributions call it "blending-aware distillation". A reader who checks the registration will match the name to the wrong arm. Fix: use one name everywhere, e.g. "+SBI+KD (blending-aware; BAKD in the registration)" at first use, then a consistent short form.
   - *The boundary case is shown as "1.4999".* Table 2 prints "[1.4999, 3.50]", and §4.1 says the interval "reach[es] below the margin". This is correct under the rule, but the four-decimal number looks odd and the prose overstates the distance. Fix: print "[1.50, 3.50]" with a note ("lower bound 1.4999, just below the margin; inconclusive by the registered rule"). The note helps the authors: it shows the rule was applied mechanically even when it cost a positive result.
   - *H3 in-domain part.* The registered H3 also predicted RES320 > E0 on FF++, which was confirmed (+0.81, p = 0.018). It costs half a sentence and shows that every part of every hypothesis is reported.

5. **The code-version caveat should reach the abstract, or be tested.** The disclosure in §4.1 is honest, but its implication is larger than the CDF caveat. Under the pilot code, the seed-42 baseline (78.54) equals the confirmatory KD mean (78.78), and KD itself is unchanged by the code change (+0.13). If the pilot pipeline is not simply worse in some identifiable way, the registered result could reflect a degraded baseline. Two options:
   - (a) *Preferred, if ~2–3 T4-hours are available.* Retrain the baseline under the pilot code on two or three confirmatory seeds, and report whether the −3.70 shift is systematic or a seed-42 accident. A systematic shift would also require naming which change (resize path, autocast, seed pinning) degrades the baseline and arguing which pipeline is "correct". This is the single most decision-relevant experiment left.
   - (b) *Minimum.* Add a clause to the abstract ("…and part of it may reflect a code change that lowered the baseline") and to the practical takeaway.

## Minor Issues

1. "which explains why SBI adds little" (§4.1): H5 shows that the baseline separates the SBI blends. It does not show why SBI adds less. SBI's +1.91 also excludes zero and exceeds +320 px. Suggest "consistent with SBI adding less than distillation".
2. In §4.3, "reaches the published CDF reference (82.51% at 32 frames vs. 82.77% at 8 frames)" is 0.26 below the reference and uses a different frame count. If the 8-frame EfficientNet-B0 score exists (the pipeline computes video8 for MNV4), report it like for like. Otherwise write "is within 0.3 points of".
3. Test-set sizes for DFD, WildDeepfake and DF40 are still missing (round-1 Minor 9 asked for test-set video counts). Only CDF, DFDC, DFDCP and UADFV are given. The note in `heldout_results.json` also says the DF40 real videos come from CDF ("near-held-out, CDF reals were used in development"); this belongs in §3.1 or §4.4.
4. The checkpoint-selection sensitivity (best vs final epoch) from round-1 Minor 9 is not addressed. One sentence would do: for KD, best = final at seed 42, while the baseline best and final differ by 0.75.
5. The Fig. 3 caption says "four seeds", which is true for the plotted arms, but +320 px and +Degradation reach four seeds only through the post-hoc seed. Add "(fourth seed post-hoc for +320 px and +Degradation; UADFV post-hoc)".
6. Fig. 3a omits the registered levers (+SBI, +SBI+KD, +320 px, +Degradation), so their four-seed intervals, which the text partly cites, appear in no figure. Adding four rows would show the whole lever comparison in one panel.
7. The H4 sentence (§4.2) does not define the denominator: rate over which videos, and at which threshold? A clause like "(share of out-of-domain videos, D4 protocol)" helps.
8. The independent-cohort CIs appear only graphically (Fig. 3b). Table 3 gives absolutes without intervals. Readers cannot check "intervals include zero" (KD DFD +0.68 [−0.28, 1.65]; WildDF +2.85 [−0.60, 6.31]) without the numbers. Quote them in §4.4.
9. §4.4 "+320 px leads on DFD": EfficientNet-B0 + KD (+1.21) and the other arms are below +2.40, so the claim holds, but say "among all arms" or "among training levers" consistently with the next clause.
10. "About 25 GPU-hours" has no traceable source in the result files. Keep a note of how it was computed. The registration estimated 12–14 T4-hours for the confirmatory part alone, so 25 is plausible once the addenda are included.
11. Fig. 1 says "0.18 GMAC" while §3.2 says "0.185 GMACs". Harmonize.

## Editorial

- Reference [16] still renders "Face x-ray" and [5] "Ucf", [19] "Core". IEEEbib lowercases titles. Protect capitals in the bib: `title={Face {X-Ray} for …}`, `{UCF}: …`, `{CORE}: …`. The round-1 decision replaced the li-2020 entry, but the casing problem remains.
- Refs [3], [4], [5], [17]–[20] print "p. 86–103" etc. Use `pages = {86--103}` so IEEEbib renders "pp.".
- Table 2 header "FF++ (in-domain)" is good. Consider "Δ 3-OOD [90% CI]" → "Δ 3-OOD vs. baseline [90% CI]".
- §3.3: "The pilot also fixed the ±1.5-point margin and the choice of the degradation and resolution levers, so the development sets are not untouched" is a key sentence. Keep it.
- "normalised" (§3.2, Fig. 1) vs "initialized", "generalize" elsewhere: use American spelling throughout for IEEE.

## Methodological Assessment

Against the ML reproducibility checklist and pre-registration fidelity:

| Item | Status |
|---|---|
| Hypotheses and decision rules stated | Yes (§3.3). A single verdict table would make this visible at a glance. |
| Deviations from registration disclosed | Mostly: pilot, margin, lever choice, code change, post-hoc arms. Not yet: the fourth seed used in a confirmatory sentence; the BAKD/SBI+KD name mapping. |
| Confirmatory vs exploratory separation | Good in §3.3; blurred once in §4.1 (Degradation fourth seed). |
| Seeds, variance, intervals | Seed-paired 90% t-intervals throughout; seed counts stated. Seed SDs are not in the tables; Table 2 could add ± SD at no cost. |
| Data splits and sizes | Development sets yes; DFD, WildDeepfake and DF40 sizes missing. |
| Hyperparameters | Complete (§3.2), including how they were fixed. |
| Compute | Hardware, GPU-hours (unverified), latency protocol and its limits stated. |
| Baselines with equal tuning | Matched pipeline; same-pipeline EfficientNet-B0 included. DeepfakeBench comparison flagged as indicative. |
| Multiple comparisons | Post-hoc contrasts declared uncorrected (Limitations). |
| Leakage | Teacher CDF++ model selection flagged; DF40 file-size confound flagged; DF40 shares CDF reals (not flagged). |
| Code/data availability | Deferred to camera-ready (double blind). An anonymized-repository sentence is acceptable at ICIP and costs one line. |

## Falsification Test

The registered predictions and their verdicts now appear in the paper, and each matches the registered rules and the result files:

- **H1** (baseline ≥ EfficientNet-B0 reference): refuted. The E0 means 77.40 (CDF) and 72.19 (DFDC) are below 82.77 and 73.57. Reported in §4.1. Correct.
- **H2** (no lever beyond ±1.5): refuted for KD, whose lower bound 2.46 is above +1.5, so it is "beneficial" by the registered rule. SBI and BAKD are inconclusive, because their CIs contain +1.5. Correct, including the BAKD boundary case (1.4999).
- **H3** (Degradation, 320 px < E0, Holm): refuted, since neither is significantly negative. Correct; the in-domain half (confirmed) is not reported.
- **H4** (KD/BAKD do not reduce student-wrong/teacher-right by more than 2 pp): refuted for KD (−2.79, one-sided bound −2.08); BAKD inconclusive (−2.28 [−3.10, −1.47]). The paper reports only the KD side; add "BAKD inconclusive".
- **H5** (E0 separates SBI ≥ 0.85): confirmed at 0.914. Correct.

The central registered expectation, that no lever helps, was falsified by distillation, and the paper now says so in the abstract. The remaining threat to that falsification is the code-version confound (Major 5), not the statistics. The paper's own evidence also partly undercuts the *teacher-specific* reading of the falsification: logit-only equals the registered loss, label smoothing is not separable from KD with confidence, and a plain EfficientNet-B0 matches the H4 reduction. The revised text states each of these honestly.

## Use of remaining space

Page 4 has about 40% of the right column free, and page 5 is available for content as long as the references (about 1.3 pages) finish on page 6. That leaves about one page. Ranked by value per line:

1. **Registration table (≈ ⅓ column).** Columns: H, registered prediction, rule, estimate [CI], verdict. Add rows for deviations (pilot-fixed margin and levers; code change; post-hoc fourth seed; UADFV added). This turns A from "resolved in prose" into a strength reviewers will notice.
2. **Per-dataset decomposition of the development gain (≈ ¼ column).** For KD−E0 and EffB0−E0: CDF, DFDC, DFDCP, and DFDC+DFDCP, each with its CI. It shows quantitatively that KD gains mainly on CDF while EfficientNet-B0 gains on CDF and DFDC (EffB0−E0: CDF +5.11, DFDC +3.49, DFDCP +1.68). That contrast supports the leakage reading better than the prose does.
3. **The pilot-code baseline experiment (Major 5a), if it can be run.** One sentence plus one number. No other result does as much to remove a reviewer's main objection.
4. **Complete Fig. 3** with the registered levers in (a) and SBI, SBI+KD, logit-only and LS in (b), and quote the KD cohort intervals in §4.4 (Minor 6, 8).
5. **Data and reproducibility line.** DFD, WildDeepfake and DF40 sizes, the DF40/CDF real overlap, an anonymized code statement, and the best-vs-final checkpoint note (Minor 3, 4).

Do not use the space for new claims or a longer related-work section. The paper's credibility now comes from showing everything, and these items extend that.
