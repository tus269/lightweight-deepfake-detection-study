# Addendum 2 notebook — seed 42 retrained with the confirmatory code

Pre-specification: `input/ideas/lightweight-negative-analysis-addendum-2.md` (committed before any run). Exploratory; H1–H5 are final.

## What it does
- Trains **E0-cur** and **KD-cur** on seed 42 with the *unchanged* training code of the paper run
  (TRAIN_CODE_SHA `a8a43503…`, checked by the builder and again in the pre-flight cell).
- Re-scores the earlier-code seed-42 checkpoints of the paper run (`work/BAKD_eval/runs/E0_s42_f28c361f51`,
  `KD_s42_2fbcf7c3da`, read only) with the current evaluation code as **E0-old** / **KD-old**.
- Scores all four on FF++ test, Celeb-DFv2, DFDC and DFDCP (32 frames) by appending columns to copies of the paper
  run's prediction files, then runs the four pre-specified analyses.

## Files
- `MobileNetV4_rerun42.ipynb` — the real run; writes only to `newResearch/work/BAKD_rerun42`.
- `MobileNetV4_rerun42_dryrun.ipynb` — same code on tiny data (optional).
- Built by `build_rerun42.py` from `../BAKD_eval/notebook_cells.py` + `rerun_cells.py`; tested by `test_rerun42.py`.

## How to run
1. Upload `MobileNetV4_rerun42.ipynb` to Drive and open it in Colab, GPU **T4**.
2. **Run all.** Cell 7b must print `PRE-FLIGHT OK`.
3. If the session ends, reconnect and Run all again: finished runs and scored columns are skipped.
4. The last cell prints `ADDENDUM 2 COMPLETE`. Results: `work/BAKD_rerun42/results_rerun42/rerun42_results.json` and `rerun42_tables.md`.

Expected time on a T4: about 40 minutes of training (E0 ≈ 18, KD ≈ 20) plus data staging and scoring, roughly 1.5–2 hours in total.
