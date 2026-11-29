# Running the three additions for ICIP

Pre-specifications (committed before any run): `input/ideas/lightweight-negative-analysis-addendum-2.md` (seed-42 rerun) and `input/ideas/lightweight-negative-analysis-addendum-3.md` (latency, UADFV). All are exploratory; H1–H5 are final.

| # | Notebook | Needs | GPU | Time | Writes to (Drive, `newResearch/work/…`) | Last line when done |
|---|---|---|---|---|---|---|
| 1 | `BAKD_rerun42/MobileNetV4_rerun42.ipynb` | paper-run folder, ~60 GB local disk | T4 | 1.5–2 h | `BAKD_rerun42/results_rerun42/` | `ADDENDUM 2 COMPLETE` |
| 2 | `BAKD_addendum3/MobileNetV4_fresh_uadfv.ipynb` | `rgb/UADFV.zip`, the run folders of the paper run and addendum 1 | T4 | about 1 h | `BAKD_fresh/` (`fresh_lock.json`, `UADFV.csv.gz`, `fresh_results.json`, `fresh_tables.md`) | `FRESH BENCHMARK COMPLETE` |
| 3 | `BAKD_addendum3/MobileNetV4_latency.ipynb` | nothing | optional | 10–15 min | `BAKD_latency/` (`latency_results_*.json`, `latency_tables_*.md`) | `LATENCY COMPLETE` |

## How to run
Upload the notebook to Drive, open it in Colab, choose the runtime, **Run all**. If a session ends, reconnect and Run all again; finished work is skipped.

- **#2** stops at the pre-flight cell with `PRE-FLIGHT FAILED` and a printed sample of the archive if the UADFV layout or its video counts (49 real / 49 fake) differ from the pre-specification, or if a planned checkpoint is missing. In that case paste the printed lines; do not edit the notebook. The frame list is locked before any scoring.
- **#3** must be run in **two separate Colab sessions** (reset the runtime between them, ideally on different occasions). Use a normal CPU or T4 runtime; do not run anything else in the session while it measures. Send back both result files.
- **Order:** any. #2 and #3 are cheap; #1 is the long one.

## What to send back
The `*_tables.md` / `*_results.json` files of each notebook (small). The paper's latency sentences and the new Table/paragraph are written from them.
