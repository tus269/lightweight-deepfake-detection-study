# Addendum 9 — how to run

Pre-specification: `input/ideas/lightweight-negative-analysis-addendum-9.md` (must be committed before any run).
Exploratory: the paper's H1–H5 verdicts are final and are not touched.

## What it does
Trains MobileNetV4-Conv-Small with an SRM high-frequency stream fused at the stem, with the baseline recipe (**SRM**)
and with the registered distillation recipe (**SRM-KD**), on seeds 123, 456, 789 and 2026 (8 runs). It scores the
development sets (best and final checkpoints) and the held-out cohorts DFD, WildDeepfake and DF40, measures the cost
with and without the stream, and writes the statistics. About 4 T4 hours of training plus about 1 hour of scoring.
Nothing is downloaded: the MobileNetV4 weights and the teacher cache come from Drive.

## Access the runner needs
- **Editor** access to `newResearch` (the notebook writes to `newResearch/work/BAKD_addendum9`), added to *My Drive*
  as a shortcut named `newResearch`.
- **Viewer** access to the folder `newResearch/rgb` points to (check that `rgb/FaceForensics++.zip` opens).
- A Colab account with a T4 GPU (Pro recommended).

## Steps
1. Optional: run `MobileNetV4_addendum9_dryrun.ipynb` first (writes only to `work/BAKD_addendum9_dryrun`; two seeds,
   two epochs). It must end with `ADDENDUM 9 COMPLETE`.
2. Open `MobileNetV4_addendum9.ipynb` in Colab, Runtime → Change runtime type → **T4 GPU**, then **Run all** and
   approve Drive access.
3. The pre-flight cell must print `PRE-FLIGHT OK`. It also checks that the SRM network starts exactly as the baseline
   and adds 864 parameters. On `PRE-FLIGHT FAILED`, stop and send back the full message.
4. Training prints one line per epoch; each run takes 25–30 minutes. A `grad-norm=inf` on the step-0 line is the fp16
   loss scaler calibrating (that step is skipped) and needs no action. After a disconnect, reconnect and **Run all**
   again: finished runs and scored sets are skipped, and a run in progress resumes from its last epoch.
5. The last cell prints `ADDENDUM 9 COMPLETE -> …/results_addendum9`.

## Results
`newResearch/work/BAKD_addendum9/results_addendum9/` (`addendum9_results.json`, `addendum9_tables.md`,
`provenance.json` with the cost measurements). Keep the executed notebook (File → Download → .ipynb).

## Do not
- Edit any cell, change `MODE`, or rerun with other seeds.
- Write to, move or delete anything under `work/BAKD_eval`, `work/BAKD_addendum` or `work/BAKD_reanalysis`
  (the notebook only reads them).
- Run it in the same Colab session as another addendum; use a fresh runtime.
