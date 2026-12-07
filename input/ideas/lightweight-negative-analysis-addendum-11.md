---
title: "Addendum 11 — existing checkpoints scored on DF26, a 2026 benchmark of generated talking-head video (exploratory)"
type: plan-addendum
created: 2026-12-07
status: frozen before any run
parent: input/ideas/lightweight-negative-analysis-plan.md
---

# Addendum 11: does anything carry over to modern generated video?

**Why.** The advisor's review (M7) notes that the evaluation sets are old and small. The paper names
Deepfake-Eval-2024 as the in-the-wild set it could not use, and access to it is gated by institutional email. DF26
(Shykula et al., arXiv 2609.07369, September 2026) is the closest available substitute. It holds talking-head videos
made by ten text-to-video and image-to-video generators of 2025–26, each paired with a real clip of the same scene. It
has real and fake videos from matched scenes, it postdates every model in this study, and it is not among the data used
to select either teacher. It tests a different kind of forgery from FF++ (fully generated clips, not face swaps or
reenactments of a real video), so a result here answers "does any lever carry over to modern generated video", not
"does the FF++ result replicate".

**Status of the evidence.** Exploratory and post-hoc: added after the paper run and Addenda 1–10 were known. No model is
trained; existing checkpoints are scored. H1–H5 and their verdicts are final and are not touched. This file is committed
before the addendum-11 notebook reads any DF26 video; later changes are logged as deviations.

## Data

- DF26, Hugging Face `DF26/DF26`, revision `a0f2408b74048faf13b1a26e05be768789a2a29e`, downloaded on 2026-12-07 with the
  user's own access, packed without the download cache as `newResearch/heldout_new/DF26.tar` (3,576,381,440 bytes).
  The notebook computes the SHA-256 of this file, writes it into the lock (below) before any prediction exists, and
  refuses any other file afterwards.
- Videos: `real/{scenario}/*.mp4` (271) and `fake/{scenario}/{generator}/*.mp4` (2,420; ten generators). The provided
  keyframes (`frames/`) are not used. The notebook stops if the counts differ.
- Licence: evaluation only, no redistribution. Face crops and predictions stay on the project Drive; only video ids,
  scores and statistics are released.
- Independence. DF26 is not among the data used to select the GenD teacher (Celeb-DF++, DeepSpeak, FFIW) or the test
  sets named in the Forensics Adapter code (Celeb-DF v1/v2, DFDC, DFDC Preview, DFD). DF26 shares an author with GenD
  and reports GenD scores; the notebook records the date of the pinned GenD revision and flags the set in the paper if
  that revision is not older than DF26's first release (2026-09-07). Real clips come from OpenVid-1M, MAVOS-DD and
  TalkingCelebs, none of which overlaps FF++.

## Frames and face crops (fixed before any scoring)

- Decoding: OpenCV, every frame in order. Frames in the first 0.5 s are skipped, because image-to-video clips start from
  the real clip's frame; from the remaining frames, 32 evenly spaced indices are taken (the paper's protocol), for real
  and fake videos alike.
- Face detection: the dlib HOG frontal face detector (`dlib.get_frontal_face_detector()`, the detector used in the
  DeepfakeBench preprocessing; part of the pip package, no weights downloaded), one upsampling, run on the frame
  downscaled by 2; the box is mapped back to full resolution. If several faces are found, the largest is kept.
- Crop: square box of 1.3 times the larger box side around the box centre, clipped to the frame, resized to 256 px with
  PIL bilinear and stored losslessly (PNG), so that no extra compression is added. No landmark alignment (the
  DeepfakeBench 81-point predictor would be a new download), so crops differ slightly from those of the other sets; this
  affects all models alike.
- Missing faces: a frame without a detection takes the box of the nearest frame of the same video that has one. A video
  with no detection in any of its 32 frames is excluded. Exclusions are counted per class and generator and reported; if
  more than 5% of the videos of any subset are excluded, that subset is reported as unreliable.
- Lock: before any model is scored, `df26_lock.json` stores the archive SHA-256, the revision, and for every video the
  frame indices, the boxes, whether each box was detected or borrowed, and the SHA-256 of every crop. Its hash goes into a
  write-once receipt; a later session re-checks the lock and stops if anything changed.

## Pipeline-confound audit (same rule as the held-out lock)

Before scoring, a video-level AUROC is computed from (i) the mean PNG file size of the 32 crops, (ii) the source file's
bit rate (bytes per second), and (iii) the face box side in pixels. If max(AUC, 1 − AUC) of any of them is at least 0.75,
the subset is flagged as confounded and reported only as secondary evidence. The audit is run on the pooled set and on
each generator subset (each against the 271 reals, or the reals of the scenarios that generator covers). Source
resolution is checked to be 1280×720 for every video; any other size is reported.

## Checkpoints (none trained, none selected or dropped after seeing DF26 scores)

All best-validation checkpoints on the project Drive of:
- the paper run (E0, KD, BAKD on four seeds; SBI, DEG, RES320 on four, with the post-hoc fourth seed marked);
- Addendum 1 (KD-logit, KD-feat, KD-nogate, LS, EffB0, EffB0-KD; four seeds), Addendum 5 (KD-logit-nogate), Addendum 6
  (MobileNetV3-Large without and with KD);
- Addendum 7 (E0, KD, BAKD, SBI on seeds 101, 202, 303, 404);
- Addendum 10 (E0-S, KDL-G, KDL-FA), if its runs are complete when this addendum is run; otherwise they are left out and
  the paper says so;
- the two teachers, GenD and Forensics Adapter, with their own preprocessing (as in Addendum 10).

Students use the paper's evaluation path (PIL bilinear resize to the model's input size). Video score = mean of the 32
frame probabilities. The final-epoch checkpoints are not scored.

## Analyses (all descriptive, seed-paired, 90% t-intervals, ±1.5 reading rule)

1. **Primary metric: macro AUROC**, the mean over the ten generator subsets of the video-level AUROC (each subset: its
   fakes against the reals of the scenarios it covers), as on the DF26 card. Also reported: pooled AUROC (all fakes
   against all reals) and per-generator AUROC.
2. Teachers: macro and per-generator AUROC of GenD and Forensics Adapter, beside the published values on the DF26 card
   (GenD-CLIP 55.6, ForAda 56.4), as a check of our decoding and cropping. A difference of more than 5 points is
   reported and discussed, not corrected.
3. Contrasts with the baseline: KD − E0 (four confirmatory seeds, and eight seeds with Addendum 7), BAKD − E0, SBI − E0,
   DEG − E0, RES320 − E0, KD-logit − E0, LS − E0, EffB0 − E0, EffB0-KD − EffB0, MNV3-KD − MNV3; Addendum 10, if
   available: KDL-FA − E0-S, KDL-G − E0-S, KDL-FA − KDL-G.
4. Because there are only 271 real videos, a stratified bootstrap over videos (2,000 draws, seed 6211) of the difference
   between seed-averaged macro AUROCs, reported as a 90% percentile interval for every contrast of item 3.
5. Chance check: if the teachers and the E0 mean all lie between 45 and 55 macro AUROC, DF26 is reported as beyond the
   reach of every model in the study, and contrasts are reported without a transfer reading.
6. Rank agreement (as in the paper's cohort analysis): Spearman correlation between the 3-OOD gains and the DF26 macro
   gains over the eleven variants of the paper's cohort figure, with the seed-resampling bootstrap used there.

**Reading rule for the KD gain.** If the 90% t-interval of KD − E0 (eight seeds) and its video-bootstrap interval both lie
wholly above 0, we write that the gain is also found on DF26; if either includes 0, we write that it is not found, and
draw no conclusion beyond that; under item 5, no statement. The same wording applies to KDL-FA − E0-S.

## Cost and order

Face cropping runs once on the Colab VM's CPUs (about 86,000 frames; about one hour with the downscaled detector and all
cores), then scoring of about 110 student checkpoints and two teachers on one T4 (about two hours). The notebook runs
after Addendum 10 has finished, in a fresh runtime, writing only to `work/BAKD_addendum11`; it reads the other work
folders read only and requires the paper run's code signature (`68cc3de2c292`).

## Reporting

Labelled exploratory and post-hoc. Reported whatever it shows, including a chance-level result. The paper's Limitations
sentence about newer in-the-wild sets is rewritten to cite DF26 and to state that it tests generated video, not face
swaps. Changes no registered verdict and does not enter the registered ranking.
