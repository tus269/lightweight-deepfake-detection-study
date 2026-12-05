# Addendum 4 — re-analysis notebook

Plan: `input/ideas/lightweight-negative-analysis-addendum-4.md`. Commit it before the first run.

1. Upload `MobileNetV4_reanalysis.ipynb` to Colab, pick a T4 GPU runtime, and use **Run all**.
2. Pre-flight checks the 48 runs, the four archives, the FF++ validation manifest and the frozen prediction files in
   `work/BAKD_addendum/eval/68cc3de2c292`. If it fails, it prints what is missing and stops before writing the lock.
3. The lock (`reanalysis_lock.json`) stores the frame lists and the SHA-256 of every `best.pt` and `final.pt`. It is
   written before the first score is computed.
4. Scoring resumes per column. After a lost session, run all again.
5. Outputs in `work/BAKD_reanalysis`:
   - `reanalysis_tables.md`
   - `reanalysis_results.json`
   - `reanalysis_per_checkpoint.csv`
   - `FFpp_val.csv.gz` and `<set>_final.csv.gz`
6. The first line of `reanalysis_tables.md` is a sanity check: the FF++ validation AUROC must match the values the
   training runs logged in `completed.json`. A difference above 0.5 points is printed as a warning; report it before the
   numbers are used.

Inputs are read only from Drive (`work/BAKD_eval`, `work/BAKD_addendum`, `work/baseline_JPEGaug_CSS/manifests`, `rgb/*.zip`).
Nothing is trained or downloaded apart from the pinned `timm` and `scikit-learn` packages.

CPU test: `python work/BAKD_reanalysis/test_reanalysis.py`. Rebuild after editing the cells: `python work/BAKD_reanalysis/build_reanalysis.py`.
