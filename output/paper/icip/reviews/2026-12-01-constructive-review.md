---
title: "Constructive review: When Foundation-Model Distillation Helps Lightweight Deepfake Detection"
reviewer: peer-reviewer subagent (constructive)
role: constructive
date: 2026-12-01
manuscript: output/paper/icip/main.qmd (rendered main.pdf, 6 pp.)
reporting_standard: ML reproducibility checklist (NeurIPS-style) + pre-registration fidelity
---

# Summary

The paper compares five training levers for a 2.5M-parameter MobileNetV4-Conv-Small deepfake detector trained on FF++ c23. Seeds, decision rules and an equivalence margin were set in advance. Distillation from a cached GenD CLIP teacher is the only lever whose 3-OOD gain clears the ±1.5-point margin (+3.41 [2.46, 4.37]). Ablations put the gain in the logit term. On independent cohorts the gain is not reliable. The study is unusually honest for this area, and nearly every number checks out against the result files.

The weakest point that matters most is how the positive result is framed. The gain is concentrated on Celeb-DF, which is close to data the teacher saw during model selection. A pilot code version produced a much stronger baseline. And the two parts that make the method "gated distillation (ours)", the gate and the feature term, are shown to be unnecessary by the paper's own ablations. The paper has about 1.4 free columns on page 4, and possibly part of page 5. That space is enough to fix all of this.

# Major Issues

1. **The headline gain rests on Celeb-DF, where the teacher may have an advantage.**
   - *Why it matters:* The per-dataset gains in Table 2 are CDF +6.76, DFDC +2.42 and DFDCP +1.05. Without CDF, the two-dataset gain is about +1.7, which would probably not clear the 1.5 margin. The paper itself says GenD's model selection involved Celeb-DF++ data (§5). It also says there is no gain on UADFV, a dataset the teacher never saw. So the key confound is currently a parenthetical in the Limitations.
   - *Location:* §4.1 ("largest on CDF"), §5 Limitations, abstract.
   - *Suggested resolution:*
     - Report seed-paired CIs for KD − E0 per dataset (CDF, DFDC, DFDCP).
     - Add a sensitivity line for the DFDC+DFDCP mean, labelled exploratory.
     - State plainly whether Celeb-DF++ and Celeb-DFv2 share identities or test videos.
     - Move the point into §4.1 or §4.4 as part of the answer to "when does distillation help".

   The title promises a "when". "Small backbone + benchmarks near the teacher's selection data, but not EffNet-B0 and not in-the-wild cohorts" is that answer, and it is an interesting one.

2. **The pilot code version that changed the baseline gets only a parenthetical.**
   - *Why it matters:* Addendum 2 (`rerun42_tables.md`) shows the following for seed 42:
     - Under the earlier code, KD − E0 = −0.21.
     - The current code lowers E0 by 3.7 points on 3-OOD but leaves KD unchanged (+0.13).
     - Addendum 2's own rationale says part of KD's gain "could reflect a weaker baseline under the current code".

     A reviewer who learns this from the supplementary material will distrust the main claim. The text in §4.1 ("the earlier pilot code had given a higher baseline") does not say what changed or why it is acceptable.
   - *Location:* §4.1, last sentence; §5.
   - *Suggested resolution:* In one or two sentences, name the code difference that affected E0, or say it was not isolated. Report the five-seed result (already there). Argue why the current pipeline is the right reference. The strongest argument is that the same code reproduces Guo et al.'s EffNet-B0 on CDF (82.51 vs 82.77). If the cause is unknown, list it in Limitations as an open threat.

3. **Calling the method "Gated KD (ours)" does not match the evidence.**
   - *Why it matters:* The paper's own ablations show that the parts that make it "gated distillation" are unnecessary:
     - The ungated variant scores higher (79.27 vs 78.78; nogate − KD +0.49 [−1.05, 2.04]).
     - The feature term adds nothing (feature-only − E0 +0.92, crosses the margin).
     - The ungated variant is also better on WildDeepfake and UADFV.

     What remains is standard logit distillation [Hinton] from a cached teacher. Branding the gate as "ours" invites the objection "no novelty, and the novel parts do not help". It also undercuts the paper's real contribution, which is the matched, pre-registered comparison.
   - *Location:* Fig. 1 caption and title box, Tables 1–3 ("+ Gated KD (ours)"), §3.2 heading, contribution 2.
   - *Suggested resolution:*
     - Call the confirmatory arm "distillation (KD)" and describe its loss as the prespecified one.
     - Present "logit-only, ungated KD from a cached teacher" as the recommended simple recipe.
     - Make the contribution "which lever, and which part of it", not a new loss.
     - Drop "(ours)", or attach it to the protocol and study instead.

     Fig. 1 can stay as a description of the tested objective.

4. **"Outperform heavier detectors" overstates a cross-protocol comparison.**
   - *Why it matters:*
     - Table 1 compares our 4-seed means with single DeepfakeBench runs trained under a different recipe: different frames per video, input size, checkpoint rule and augmentation.
     - The margin over UCF is +0.17 frame AUROC, while the seed SD is 0.62.
     - Our same-pipeline EffNet-B0 *without* distillation already reaches 75.80 frame 3-OOD (`addendum_results.json`, frame_level). That beats every DeepfakeBench row and the distilled student (74.54).

     So the pipeline explains part of the advantage over DeepfakeBench. In addition, "report ours on the same frames" is only true if the frame lists are identical. Our DFDC test set has 4,704 videos.
   - *Location:* Abstract, contribution 2, §3.4, Table 1, Fig. 2, Conclusion.
   - *Suggested resolution:*
     - Add EffNet-B0 and EffNet-B0+KD (frame-level) rows to Table 1.
     - Change "outperform" to "on par with the best (UCF) and above the other Xception/EffNet-B4 detectors". Do the same in the abstract and conclusion.
     - Say "same test protocol" rather than "same frames", unless the frame lists were checked.
     - Report ± SD for our rows.

5. **The pre-registered hypotheses and their verdicts are never shown.**
   - *Why it matters:* The plan pre-registered H2 as a *null* hypothesis, that no lever helps. The study expected a negative result and the data overturned it for KD. That is the most persuasive fact in the paper, and it is invisible. Other verdicts are also missing or misstated:
     - H1 (refuted: the baseline is far below the EffNet-B0 reference) is missing.
     - H3 (refuted: DEG and RES320 do not hurt OOD) is misstated.
     - H4 (KD lowers the student-wrong/teacher-right rate by 2.8 pp, but the control shows this is what its AUROC gain predicts, so the effect is not teacher-specific) is missing.
     - H5 (confirmed: the baseline already separates real images from SBI at 0.914, which explains why SBI adds little) is missing.

     §3.3 says only that hypotheses were "frozen".
   - *Location:* §3.3, §4.
   - *Suggested resolution:*
     - Add a compact H1–H5 table, one line each: hypothesis, rule, verdict. It fits on page 4.
     - Give an anonymised pre-registration link or timestamp.
     - Use H5 in §4.1 to explain SBI's result, and the H4 control in §4.2. Together with label smoothing, it supports a "regularisation-like, not teacher-specific" reading.

6. **The +320 px result is misstated, and seed counts differ between tables.**
   - *Why it matters:* §4.1 says "+Degradation and +320 px leave 3-OOD unchanged". But RES320 − E0 = +1.50 [0.72, 2.28], and with four seeds +1.44 [0.97, 1.91]. That interval excludes zero, so the effect is positive but small. Meanwhile, with four seeds Degradation is formally *equivalent* to the baseline (−0.16 [−1.13, 0.80]), which is a stronger statement than the paper makes. Table 2 uses 3 seeds for SBI, DEG and RES320, while Fig. 3b and Table 3 use 4.
   - *Location:* §4.1, Table 2 caption, Fig. 3.
   - *Suggested resolution:* Keep the confirmatory 3-seed numbers in Table 2, but give the 4-seed exploratory Δ in the text or a column. Write "+320 px gives a small positive gain below the margin; Degradation is equivalent to the baseline".

# Minor Issues

- **"Matches EfficientNet-B0" (§4.3, abstract).** This holds at video level (78.78 vs 78.80). Our per-seed paired check gives MNV4+KD − EffB0 ≈ −0.02 [−1.13, 1.09], inside ±1.5: please state this equivalence formally. At frame level the student trails by 1.26 (74.54 vs 75.80), and on WildDeepfake EffB0 is far ahead (+7.21 vs +2.85 over E0). The practical takeaway in §5 should say so.
- **"Confirms that our pipeline is calibrated" (§4.3).** This rests on one number. DFDC is 75.69 vs 73.57, so our pipeline exceeds the reference by 2.1. Report both numbers and soften to "consistent with".
- **"Adding SBI to distillation lowers the score" (§4.1).** BAKD − KD was not tested. Say "numerically lower (77.87 vs 78.78)".
- **"The logit-only conclusion ... does not transfer" (§4.4).** This reads too much into WildDeepfake differences whose intervals are about 6 points wide. Logit-only (70.88) also scores above full KD (70.11). Rephrase as "the component ranking is not stable on WildDeepfake".
- **Hyperparameters "fixed in a pilot, not tuned on test sets" (§3.2).** The seed-42 pilot was scored on CDF, DFDC and DFDCP. Please state exactly what the pilot saw.
- **Teacher numbers are missing.** Add a teacher row to Tables 2/3: 3-OOD 91.03, DFD 96.74, WildDF 89.19, UADFV 99.17. Add its size and cost (ViT-L/14). Readers need these to judge "closes a fifth of the gap".
- **UADFV ties.** EffB0 and RES320 both read 87.45 and both have Δ −2.49 (`fresh_tables.md`), with different CIs. This could be a coincidence with 98 videos, but please check for a copy error.
- **Reproducibility details are missing:**
  - an anonymised code/data statement;
  - total GPU-hours;
  - video counts (real/fake) per test set, especially DFD and WildDeepfake;
  - the face detector and cropping source;
  - which seeds were used;
  - how the teacher cache handles the 224 vs 256 px crop.
- **Uncorrected exploratory intervals.** These are disclosed, which is good. A one-line note that the KD lower bound (2.46) would survive a Bonferroni correction over five levers would strengthen the claim.
- **Latency.** The reported medians hide wide per-round ratio ranges (Torch 1.64–3.22×). Consider giving the ranges in the caption. Report the RES320 cost (1.5–1.9× CPU), since 320 px is a compared lever.

# Editorial

- **Table 2:** "[1.4999, 3.50]" looks odd with only one 4-decimal entry. Add a footnote: "lower bound equals the margin to 4 d.p.; TOST p = 0.950 → inconclusive".
- **Abstract:**
  - "Clearly improves" should be "is the only lever whose gain exceeds the prespecified 1.5-point margin".
  - "With several times more parameters" should be "7–8×".
- **Intro, gap 2:** "rarely been compared" needs a citation, or a sentence on the closest prior work (CLIP-to-lightweight distillation for forgery detection).
- **§3.4 placement:** "Overall comparison" sits under Experimental design but reports results. Move it to §4.
- **Fig. 2:** The two diamonds share one label. Label them separately (baseline, +KD).
- **Fig. 3a:** Add KD − LS, the direct contrast cited in the text.
- **Terminology:** "+SBI+KD" (tables) vs "blending-aware distillation" (abstract) vs BAKD (files). Pick one name.

# Methodological Assessment

| Item | Status |
|---|---|
| Seeds and variance | 3–5 seeds; seed-paired t-intervals; SD shown in the result files but not in the paper's tables (add ± SD). |
| Statistical tests | TOST with a prespecified ±1.5 margin, which is good. Exploratory contrasts are uncorrected (disclosed). n = 3–4 gives wide intervals. The pre-registered bootstrap CIs (KD [2.42, 4.48]) agree with the t-CIs and could be mentioned. |
| Baselines | Same-pipeline baseline and EffNet-B0 are strong. The DeepfakeBench rows are cross-protocol (Major 4). The teacher is not reported (Minor). |
| Data provenance | Official FF++ split; hash-locked frame lists for the independent cohorts, which is excellent. Test-set video counts are missing. |
| Compute | Hardware is stated; total GPU-hours are not. |
| Code | No availability statement. |
| Pre-registration fidelity | Confirmatory and exploratory work are correctly separated. The positive KD result is reported as the plan required ("if the lower bound > +1.5 the lever is beneficial and must be reported as a method result"). But H1–H5 are never shown (Major 5), and H3 is misstated (Major 6). |

All numbers in Tables 2–4 and §4 that I checked match `tables.md`, `addendum_results.json`, `fresh_tables.md`, `rerun42_tables.md` and both latency files. This covers:

- the 3-OOD means and Δs;
- the five-seed +3.45 [2.78, 4.13];
- KD − LS +2.27 [0.66, 3.88];
- the WildDF/UADFV Degradation intervals;
- latencies of 14.4/15.1, 5.3/4.1, 37.0/37.2 and 16.9/16.4 ms, with ratios 2.5/4.0/1.5;
- 48 % of GMACs;
- 7–8× fewer parameters;
- "a fifth of the gap" (3.41/15.66 = 0.22).

There are no numeric inconsistencies. The problems are in wording (Major 4 and 6, Minor 1–2).

# Falsification Test

**Partly yes.** The manuscript follows the most important pre-registered rule: KD's interval lies above the margin, so it is reported as beneficial and not hidden. SBI and SBI+KD are correctly called inconclusive, not "ineffective". The negative transfer result goes into the abstract. That is honest.

It falls short in three ways:

- the hypotheses and verdicts are never stated;
- the refutation of H3 is misread as "unchanged";
- the H4 control is omitted, although it is the closest the study comes to testing *why* KD helps (it does not support a teacher-specific mechanism).

The code-version finding from Addendum 2 is a self-generated falsification check of the main claim. It deserves equal prominence. The five-seed result survives it, but the earlier-code result (KD ≈ E0) does not, and the reader should see both.

# Use of remaining space (page 4: ~1.4 columns free)

In priority order:

1. An H1–H5 verdict table, plus 2–3 sentences on the H4/H5 mechanism.
2. Per-dataset KD − E0 CIs, plus the DFDC+DFDCP sensitivity check and the Celeb-DF++ overlap statement.
3. Teacher row and cost.
4. EffNet-B0 rows in Table 1.
5. Two sentences on the code-version effect.
6. A reproducibility and code statement.
