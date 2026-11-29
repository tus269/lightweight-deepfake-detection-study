---
title: "Addendum 3 — deployment latency and an independent benchmark (exploratory)"
type: plan-addendum
created: 2026-11-29
status: frozen before any run
parent: input/ideas/lightweight-negative-analysis-plan.md
---

# Addendum 3: two additions for the ICIP submission

**Why.** Review round 3 (output/paper/reviews/2026-11-26-r3-*.md) raised two points that need data and not only wording:
(R3-5) the "four times slower on a CPU thread" claim is the paper's only practical argument for MobileNetV4 + KD over
EfficientNet-b0, yet it rests on one eager-PyTorch measurement and the same model was timed at 13.5 and 15.3 ms in two
sessions; (R3-3, R3-8) the KD gain is largest on Celeb-DFv2, where the teacher's checkpoint selection may have indirect
exposure (its validation set used Celeb-DF++, DeepSpeak and FFIW splits), and the only data beyond the development
benchmarks are two held-out sets on which KD is not confirmed.

**Status of the evidence.** Exploratory. H1–H5 and their verdicts are final and are not re-tested. Nothing here changes a
pre-registered verdict. This file is committed before any addendum-3 run; later changes are logged as deviations.
Addendum 2 (seed-42 rerun) is separate and unchanged.

## 3a. Deployment latency

**Notebook:** `work/BAKD_addendum3/MobileNetV4_latency.ipynb` (no data, no Drive files needed).

**Protocol.** Models: MobileNetV4-Conv-Small at 224 px and at 320 px, and EfficientNet-b0 at 224 px, each with the
one-logit head used by the detector (random weights; weights do not change latency). Batch size 1, input in memory,
wall-clock time of one forward pass. Runtimes: eager PyTorch fp32 on one CPU thread and ONNX Runtime (CPU provider, one
intra-op thread, all graph optimisations, opset 17 export), plus eager fp16 on the T4 when a GPU is present. The exported
graph must agree with PyTorch to 1e-3 or the notebook stops. Ten rounds; in each round every (model, runtime) pair gets
20 warm-up passes and 100 timed passes, in a random order, so drift of the shared CPU affects all pairs alike. The CPU
model, logical CPU count and library versions are recorded.

**Sessions.** The notebook is run in **two separate Colab sessions** (new runtime each time). Both are reported; no session
is discarded. A failed session is reported, not silently rerun.

**Analysis and reading rules.**
1. For each runtime and session: median latency with the 10th–90th percentile; ratio EfficientNet-b0 / MobileNetV4 @224
   taken within each round, reported as median and min–max over rounds; ratio MobileNetV4 @320 / @224 likewise.
2. The paper states the EfficientNet-b0 / MobileNetV4 ratio as the **range of the median ratios over runtimes and
   sessions** (for example "3.1–4.1 times"); the words "four times" are used only if every median ratio is at least 3.75.
3. If two sessions give median latencies for the same pair that differ by more than 25 %, both are reported in the paper.

## 3b. Existing checkpoints scored on UADFV

**Notebook:** `work/BAKD_addendum3/MobileNetV4_fresh_uadfv.ipynb` (scoring only; no training).

**Benchmark.** UADFV from the DeepfakeBench-processed archive `rgb/UADFV.zip` on the project Drive, expected 49 real and
49 fake videos (the notebook stops if the counts differ). It is the only deepfake benchmark on the Drive that was (i) not
used in development (Celeb-DFv2, DFDC, DFDC Preview), (ii) not one of the held-out sets already scored (DFD,
WildDeepfake, DF40) and (iii) not among the datasets whose splits the GenD authors used to select the teacher's checkpoint
(Celeb-DF++, DeepSpeak v1/v2, FFIW). Celeb-DF-v1 is excluded because it shares its domain with Celeb-DFv2.

**Frames.** 32 evenly spaced frames per video (the paper's protocol). The frame list and the archive's SHA-256 are written to
`fresh_lock.json` **before any prediction exists**; a later session re-checks both and stops if either changed.

**Checkpoints.** All trained checkpoints of the paper run and of addendum 1 (best-validation epoch; the 21 + 27 runs
planned there) and the GenD teacher; none is retrained and none is selected or dropped after seeing UADFV scores.
Preprocessing is the paper run's evaluation path (direct PIL bilinear resize to the model's input size).

**Analyses (all descriptive).**
1. Video-level AUROC per checkpoint; per-arm mean over seeds; teacher AUROC.
2. Differences paired by seed with 90 % t-intervals, read against the ±1.5-point margin: KD, BAKD, SBI, DEG, RES320,
   KD-logit, KD-feat, KD-nogate, LS, EffB0, EffB0-KD each minus E0; KD − LS; KD-logit − KD; KD-nogate − KD;
   EffB0-KD − EffB0; KD − EffB0.
3. Because UADFV has only 98 videos, a stratified bootstrap over videos (2,000 draws, fixed seed 6207) of the difference
   between seed-averaged AUROCs, reported as a 90 % percentile interval.
4. Saturation check: if the mean E0 AUROC is at least 97, UADFV is reported as unable to discriminate and no
   replication statement is made.

**Reading rule for the KD gain (applies to UADFV only).**
- KD − E0: if the 90 % t-interval **and** the video-bootstrap interval both lie wholly above 0 → we write that the KD gain
  is also found on an independent benchmark.
- If either interval includes 0 → we write that it is not found on UADFV, which has low power (98 videos), and draw no
  conclusion about KD from it.
- If E0 is saturated (rule 4) → no statement.

## Reporting
Both parts are labelled "exploratory, added after review" in the paper and cite this file. A part that fails is reported as
failed. Results change no pre-registered verdict. The paper's latency sentences are rewritten from the 3a results whatever
they show; the UADFV result is reported whether or not it agrees with the development benchmarks.
