# Addendum 12 — how to run

Pre-specification: `input/ideas/lightweight-negative-analysis-addendum-12.md` (must be committed before any run).
Exploratory: the paper's H1–H5 verdicts are final and are not touched.

## What it does
Trains 21 runs in one deterministic session (deterministic cuDNN/cuBLAS kernels, fp16 autocast as in the paper):
- **E0-D**, **KD-D**: the registered E0 and KD recipes, seeds 123, 456, 789, 2026 (review Q1).
- **E0-DR**: E0-D repeated on seed 123; its checkpoints must be bit-identical to E0-D's (determinism check).
- **KDL-G-D**, **KDL-TA-D**: logit-only KD from GenD and from a teacher assistant, the addendum-1 EfficientNet-B0
  student of the same seed (review Q2).
- **KD-CV-D**: registered KD with GenD scoring the student's own augmented view at every step (review Q3).

It scores the development sets (best and final checkpoints) and the held-out cohorts DFD, WildDeepfake and DF40, then
writes the statistics, including true-positive rates at 1 % and 5 % false-positive rate on DFD and WildDeepfake for the
earlier sessions and the new arms (review Q4). About 14 T4 hours: plan on two or three Colab sessions.

## Access the runner needs
- **Editor** access to `newResearch` (the notebook writes to `newResearch/work/BAKD_addendum12`), added to *My Drive*
  as a shortcut named `newResearch`.
- Read access to `newResearch/rgb`, `work/BAKD_eval`, `work/BAKD_addendum` (including `runs/EffB0-KD_s*`), and,
  optionally, `work/BAKD_addendum7/heldout` (for the S6 rows of the cohort TPR table).
- A Colab account with a **Tesla T4** GPU. The notebook refuses any other GPU, because bitwise determinism holds on one
  GPU model only; every later session must also be a T4.

## Steps
1. Optional but recommended: run `MobileNetV4_addendum12_dryrun.ipynb` first (writes only to
   `work/BAKD_addendum12_dryrun`; two seeds, two epochs, tiny data). It must end with `ADDENDUM 12 COMPLETE`.
2. Open `MobileNetV4_addendum12.ipynb` in Colab, Runtime → Change runtime type → **T4 GPU**, then **Run all** and
   approve Drive access.
3. The teacher cell builds the four teacher-assistant caches (a few minutes, skipped afterwards) and checks the online
   GenD teacher against its cache.
4. The pre-flight cell must print `PRE-FLIGHT OK`. It includes the determinism check (three steps twice per arm,
   bitwise identical). On `PRE-FLIGHT FAILED`, stop and send back the full message.
5. Runs take about 25–30 minutes each, KD-CV-D about 55 minutes. After a disconnect, reconnect to a T4 and **Run all**
   again: finished runs, caches and scored sets are skipped, and a run in progress resumes from its last epoch.
6. The last cell prints whether E0-DR and E0-D have identical checkpoints, then `ADDENDUM 12 COMPLETE -> …/results_addendum12`.

## Results
`newResearch/work/BAKD_addendum12/results_addendum12/` (`addendum12_results.json`, `addendum12_tables.md`,
`provenance.json` with the determinism evidence, warnings, GPU per run and the teacher-assistant hashes).
Keep the executed notebook (File → Download → .ipynb).

## Do not
- Edit any cell, change `MODE`, or rerun with other seeds.
- Write to, move or delete anything under `work/BAKD_eval` or `work/BAKD_addendum` (the notebook only reads them).
- Delete `work/BAKD_addendum12/teacher_cache` during the run.
