# Addendum 11 — how to run

Pre-specification: `input/ideas/lightweight-negative-analysis-addendum-11.md` (frozen before the notebook read any DF26
video). Exploratory and post-hoc: the paper's H1–H5 verdicts are final and are not touched.

## What it does
Nothing is trained. The notebook scores every best-validation checkpoint of the paper run and of Addenda 1, 5, 6, 7 and,
if all twelve of its runs are complete, Addendum 10, plus the GenD and Forensics Adapter teachers, on DF26 (271 real and
2,420 generated talking-head videos from ten generators).

- **Stage 1 (CPU only).** Pre-flight, then face crops: OpenCV decodes each video, skips the first 0.5 s and keeps 32
  evenly spaced frames; dlib's HOG detector (one upsampling, frame downscaled by 2) finds the face; a 1.3× square crop is
  resized to 256 px and stored as PNG in shards of 200 videos on Drive (about 12 GB). Then the lock
  (`df26_lock.json` + write-once receipt) and the pipeline-confound audit, both before any score exists.
- **Stage 2 (T4 GPU).** Scoring in groups of 24 checkpoints, then GenD, then Forensics Adapter, and the statistics.

On a runtime without a GPU the notebook stops after stage 1 with `STAGE 1 COMPLETE`; rerun it on a T4 and it goes
straight to stage 2. Cost: stage 1 roughly 1–3 hours on two vCPUs (dlib HOG dominates); stage 2 about 1.5 T4 hours.

From outside Drive come only: the dlib pip package (if Colab lacks it; it compiles in about 10 minutes), the GenD weights
from Hugging Face at the pinned revision (as in the paper run), the Forensics Adapter code from GitHub at commit
`a4cc94f` (approved 2026-12-07), and the commit list of the GenD repository (to record the date of the pinned revision).

## Order
Run only after Addendum 10 has finished (one GPU session at a time). Stage 1 needs no GPU, so it can run earlier in a
CPU-only runtime if Colab allows a second session beside the GPU one.

## Access the runner needs
- **Editor** access to `newResearch` (the notebook writes only to `newResearch/work/BAKD_addendum11`), with about 15 GB
  free on that Drive.
- `newResearch/heldout_new/DF26.tar` (3,576,381,440 bytes) and the shortcut `newResearch/ckpt_best.pth`.

## Steps
1. Optional: run `MobileNetV4_addendum11_dryrun.ipynb` (writes only to `work/BAKD_addendum11_dryrun`; 2 videos per
   generator and 12 reals, student weights replaced by random ones, so no DF26 result exists). It must end with
   `ADDENDUM 11 COMPLETE`.
2. Open `MobileNetV4_addendum11.ipynb` in Colab, choose a CPU runtime (stage 1 only) or **T4 GPU**, **Run all**, and
   approve Drive access.
3. The pre-flight cell must print `PRE-FLIGHT OK` with the archive SHA-256 and the GenD revision date. On
   `PRE-FLIGHT FAILED` (for example other video counts, a missing checkpoint, or two finished runs for one arm and seed),
   stop and send back the full message; nothing has been written to Drive.
4. The crop cell prints one line per shard and then `LOCK written before any scoring` (or `lock re-checked` in a later
   session). After a disconnect, reconnect and **Run all** again: finished shards, the lock, the audit and scored groups
   are skipped.
5. The last cell prints the tables and `ADDENDUM 11 COMPLETE -> …/results_addendum11`.

## Results
`newResearch/work/BAKD_addendum11/results_addendum11/` (`addendum11_results.json`, `addendum11_tables.md`, copies of
the lock, receipt and audit). The crops and frame scores stay on Drive (evaluation-only licence). Keep the executed
notebook (File → Download → .ipynb).

## Do not
- Edit any cell, change `MODE`, or change the checkpoint plan after any score exists.
- Write to, move or delete anything under the other `work/BAKD_*` folders (read only here).
- Copy DF26 videos or crops anywhere outside the project Drive.

## Tests (local, CPU)
`python work/BAKD_addendum11/build_addendum11.py` rebuilds both notebooks (their code must match apart from `MODE`);
`python work/BAKD_addendum11/test_addendum11.py` runs the pipeline on a synthetic DF26 with a stub detector and checks
the statistics against sklearn and scipy.
