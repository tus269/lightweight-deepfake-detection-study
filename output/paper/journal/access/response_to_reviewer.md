# Response to the reviewer

We thank the reviewer for a careful report. Below, each point is followed by our response and the change made. Section, table and figure numbers refer to the revised manuscript; S-numbers refer to the Supplementary Material. All new analyses are post hoc, use existing checkpoint scores only, and are labelled as such; no registered verdict changed.

## Weaknesses

**W1. No new algorithm.** We agree. The Introduction now states that we do not propose a new detector or distillation loss and that the contribution is a replicated, confound-audited estimate of what one common recipe gives a compact student.

**W2. Nondeterminism and best-validation checkpoints.** Section V-B reports last-epoch checkpoints, which involve no selection: the KD gain is +2.39 in S1 but +0.91 in S6 and +0.85 in S7, and the S1 baseline is low at both checkpoints. We have not rerun sessions with deterministic FP32 kernels; the Limitations now say that session drift therefore cannot be split between nondeterminism and early stopping.

**W3. Cached targets on un-augmented views.** Section III-B now gives the reason: in the pilot the teacher labelled 84 to 90% of strongly degraded frames as fake. Consistent-view KD was not tested, which the Limitations state.

**W4. The ±1.5 margin.** Section III-B states that the margin was fixed after the pilot and was not derived from a variance estimate, and reports how verdicts change under ±1.0 and ±2.0.

**W5. Borrowed baselines (S2, S4, S5, S8).** Table 8 marks every cross-session row, and the text treats differences of the size of session drift as unresolved (for example, gated versus ungated KD).

**W6. Hyperparameters and gating.** Table 8 consolidates the KD design choices we varied (loss terms and gate) with AUROC and low-FPR results. The text states that the temperature, gate threshold and loss weights were not swept, so the registered setting is one point in that space.

**W7. 2D frame models, single training set.** Added to the Limitations.

**W8. Clarity.** The main takeaway is stated before the contribution list. Captions were shortened.

**Related work.** Section II now discusses teacher assistants and sample-wise adaptive temperature (CIST) for the capacity gap, and positions the study against LOGER and UniForensics, which raise accuracy at a higher test-time cost.

## Questions

**Q1. Deterministic FP32 reruns.** Not run in this revision; stated as a limitation (Section VIII-B).

**Q2. Consolidated ablation; adaptive temperature or teacher assistants.** Table 8 consolidates the ablations we ran. Adaptive-temperature and teacher-assistant distillation were not run and are named in the Limitations as ways that could narrow the capacity gap.

**Q3. Consistent-view KD.** Not run; see W3.

**Q4. TPR at low FPR.** Section IV and Table 8 report TPR at 1% and 5% FPR on the development sets, and Table S19 gives intervals under two threshold rules (one threshold per set, one pooled). At 1% FPR every MNV4-S student detects only 6 to 13% of fakes against 42% for the teacher. At 5% FPR gated KD detects 4.41 more fakes per hundred in S1 (2.03 to 6.80); the S6 replication is similar in size but its interval depends on the threshold rule. Both rules set thresholds on test reals, so these are oracle operating points. We did not compute TPR on the independent cohorts.

**Q5. DF26 adjustment details.** Table S20 lists the exact model form of all eight adjustment specifications, including bit-rate stratification and inverse-propensity weighting added for this revision, with diagnostics showing why these two are weak on DF26 (few strata, heavily clipped weights). The registered KD contrast stays negative under all eight, from −1.74 to −12.30 points.

**Q6. Deployment trade-off.** Section VIII-A now compares MNV4-S with EfficientNet-B0 (fewer parameters, fewer GMACs and lower CPU latency) and with MobileNetV3-Large (fewer parameters and GMACs only), recommends EfficientNet-B0, preferably distilled, when its cost is affordable, and gives per-video CPU cost at 32 face crops. ARM latency and energy were not measured; this is stated as a limitation.

**Q7. FF++-only teacher with a shuffled-logit control.** This test has not been run; the Discussion now says so.
