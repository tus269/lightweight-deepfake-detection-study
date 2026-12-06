# Addendum 8 — how to run

Pre-specification: `input/ideas/lightweight-negative-analysis-addendum-8.md` (must be committed before any run).
Exploratory: the paper's H1–H5 verdicts are final and are not touched.

## What it does
Trains three arms over seeds 123, 456, 789 and 2026 (12 runs):
- **E0-W**, **KD-W**: the registered E0 and KD recipes, with EMA and SWA weights kept beside training; five
  checkpoints are scored (best, final, ema, emabest, swa).
- **KD-FFHQ**: the registered KD recipe plus a distillation term on 32 unlabelled FFHQ images per step.

It scores the development sets and the held-out cohorts DFD, WildDeepfake and DF40, then writes the statistics.
About 6 T4 hours of training plus about 2 hours for FFHQ preparation (memmap and teacher outputs, cached once) and
scoring. Nothing is downloaded; FFHQ is read from `newResearch/FFHQ_20k` and checked against its manifest.

## Access the runner needs
- **Editor** access to `newResearch` (the notebook writes to `newResearch/work/BAKD_addendum8`), added to *My Drive*
  as a shortcut named `newResearch`.
- **Viewer** access to the folder `newResearch/rgb` points to (check that `rgb/FaceForensics++.zip` opens).
- `newResearch/FFHQ_20k/` with `ffhq_00000.zip` … `ffhq_19000.zip` and `manifest.json` (already there).
- A Colab account with a T4 GPU (Pro recommended) and about 25 GB of free local disk (the FFHQ zips are staged one
  at a time; the 256 px pack is about 3.9 GB).

## Steps
1. Optional: run `MobileNetV4_addendum8_dryrun.ipynb` first (writes only to `work/BAKD_addendum8_dryrun`; two seeds,
   short epochs, 256 FFHQ images). It must end with `ADDENDUM 8 COMPLETE`.
2. Open `MobileNetV4_addendum8.ipynb` in Colab, Runtime → Change runtime type → **T4 GPU**, then **Run all** and
   approve Drive access.
3. The FFHQ cell prints the measured FF++ inter-ocular ratio `r_FF` and the crop fraction `f`; it then builds the
   pack and the teacher cache (about 1 hour the first time, skipped afterwards).
4. The pre-flight cell must print `PRE-FLIGHT OK`. On `PRE-FLIGHT FAILED`, stop and send back the full message.
5. Training prints one line per epoch (losses and FF++ validation AUROC); the EMA validation AUROC and the FFHQ
   distillation losses go to the run history and MLflow.
   Each run takes 25–36 minutes. After a disconnect, reconnect and **Run all** again: finished runs, scored sets and
   caches are skipped, and a run in progress resumes from its last epoch with its EMA and SWA state.
6. The last cell prints `ADDENDUM 8 COMPLETE -> …/results_addendum8`.

## Results
`newResearch/work/BAKD_addendum8/results_addendum8/` (`addendum8_results.json`, `addendum8_tables.md`,
`provenance.json` with the crop fraction and `r_FF`). Keep the executed notebook (File → Download → .ipynb).

## Do not
- Edit any cell, change `MODE`, or rerun with other seeds.
- Write to, move or delete anything under `work/BAKD_eval`, `work/BAKD_addendum`, `work/BAKD_reanalysis` or
  `FFHQ_20k` (the notebook only reads them).
- Delete `work/BAKD_addendum8/ffhq_pack` or `teacher_cache` during the run; they are the cached FFHQ inputs.
