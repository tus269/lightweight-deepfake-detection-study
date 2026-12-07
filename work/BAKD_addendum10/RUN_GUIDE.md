# Addendum 10 — how to run

Pre-specification: `input/ideas/lightweight-negative-analysis-addendum-10.md` (committed before any run).
Exploratory: the paper's H1–H5 verdicts are final and are not touched.

## What it does
Trains, in one session, the baseline (**E0-S**), logit-only distillation from GenD (**KDL-G**) and the same loss from
Forensics Adapter (**KDL-FA**), on seeds 123, 456, 789 and 2026 (12 runs, seed by seed). Before training it computes the
Forensics Adapter teacher logits once on the FF++ training and validation frames and caches them on Drive. It scores the
development sets (best and final checkpoints, plus Forensics Adapter's own scores) and the held-out cohorts DFD,
WildDeepfake and DF40, and writes the statistics. About 4.5 T4 hours of training, 0.5 hour for the teacher cache and
1.5 hours of scoring.

Only one thing comes from outside Drive: the official Forensics Adapter model code, cloned from GitHub at commit
`a4cc94f` (approved 2026-12-07). The checkpoint is read from Drive and checked by size and SHA-256; CLIP is built from
the checkpoint, so no weights are downloaded.

## Access the runner needs
- **Editor** access to `newResearch` (the notebook writes to `newResearch/work/BAKD_addendum10`), added to *My Drive*
  as a shortcut named `newResearch`.
- The shortcut `newResearch/ckpt_best.pth` to the official Forensics Adapter checkpoint (962,621,690 bytes).
- **Viewer** access to the folder `newResearch/rgb` points to (check that `rgb/FaceForensics++.zip` opens).
- A Colab account with a T4 GPU (Pro recommended).

## Steps
1. Optional: run `MobileNetV4_addendum10_dryrun.ipynb` first (writes only to `work/BAKD_addendum10_dryrun`; two seeds,
   two epochs). It must end with `ADDENDUM 10 COMPLETE`.
2. Open `MobileNetV4_addendum10.ipynb` in Colab, Runtime → Change runtime type → **T4 GPU**, then **Run all** and
   approve Drive access.
3. The Forensics Adapter cell prints both teachers' validation AUROC, logit quantiles and gate coverage. The pre-flight
   cell must print `PRE-FLIGHT OK`; it also checks that the three arms differ only as specified and that Forensics
   Adapter reaches AUROC > 0.9 on FF++ validation. On `PRE-FLIGHT FAILED`, stop and send back the full message.
4. Training prints one line per epoch; each run takes 20–25 minutes. A `grad-norm=inf` on the step-0 line is the fp16
   loss scaler calibrating (that step is skipped) and needs no action. After a disconnect, reconnect and **Run all**
   again: the teacher cache, finished runs and scored sets are skipped, and a run in progress resumes from its last epoch.
5. The last cell prints `ADDENDUM 10 COMPLETE -> …/results_addendum10`.

## Results
`newResearch/work/BAKD_addendum10/results_addendum10/` (`addendum10_results.json`, `addendum10_tables.md`,
`provenance.json` with the teacher hash, code commit and teacher diagnostics). Keep the executed notebook
(File → Download → .ipynb).

## Do not
- Edit any cell, change `MODE`, or rerun with other seeds.
- Write to, move or delete anything under `work/BAKD_eval` or `work/BAKD_addendum` (the notebook only reads them).
- Run it in the same Colab session as another addendum; use a fresh runtime.
