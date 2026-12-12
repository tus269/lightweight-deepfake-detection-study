# Result files

Everything the paper's tables and figures are computed from. `python ../analysis/check_paper_numbers.py` recomputes the main numbers from these files and checks their hashes.

## `paper_run/` — confirmatory run (21 runs, seeds 123/456/789/2026)

Copied unchanged from the result bundle the notebook wrote (`work/BAKD_eval/paper_results` on Google Drive). `MANIFEST.json` lists the SHA-256 of the bundle's files; the files kept here match it. The bundle's large files (per-frame predictions, held-out inventory, per-run training histories) are not included.

| File | Content |
|---|---|
| `video_auroc_per_checkpoint.csv` | video-level AUROC (%) per checkpoint on FF++ test, Celeb-DFv2, DFDC, DFDCP and their mean `ood3` (Table II) |
| `frame_auroc_per_checkpoint.csv` | the same at frame level |
| `metrics_long.csv` | video AUROC, AP and EER and frame AUROC per checkpoint and set, as fractions (not %) |
| `seed_stats.json`, `tables.md` | pre-registered statistics H1–H3 (paired differences, intervals, Holm p-values) |
| `h4h5.json`, `h4h5.md` | H4 (student-wrong / teacher-right share) and H5 (real vs. SBI) |
| `heldout_results.json` | held-out DFD, WildDeepfake and DF40 scores and paired differences from E0 (scored once) |
| `heldout_lock.json`, `heldout_lock_receipt.json` | the held-out lock written before any confirmatory training (SHA-256 `5809dd74…`) |
| `runs.csv`, `teacher_diagnostic.csv`, `report.json` | per-run training summary, teacher checks, run report |
| `paired_deltas_seed42_exploratory.csv` | exploratory seed-42 contrasts |
| `MANIFEST.json` | hashes of the full result bundle |

`seed_stats.json` and `tables.md` contain the Colab paths the notebook ran in (`/content/drive/MyDrive/newResearch/…`); they are kept as written so that the hashes match.

## `addendum2_seed42/` — seed 42 retrained with the final code (exploratory)

`rerun42_results.json`, `rerun42_tables.md`: E0 and KD retrained on seed 42 with the unchanged confirmatory training code, the earlier-code seed-42 checkpoints re-scored with the current evaluation, and the five-seed KD − E0 contrast.

## `addendum3/` — latency and UADFV (exploratory)

`fresh_results.json`, `fresh_tables.md`: all 48 trained checkpoints and the GenD teacher on UADFV (98 videos), paired contrasts and bootstrap over videos. `fresh_lock.json`: the frame list's and the archive's SHA-256, written before any score. `latency_results_*.json`, `latency_tables_*.md`: batch-1 latency of MobileNetV4-Conv-Small and EfficientNet-b0 (PyTorch, ONNX Runtime, T4), two sessions (two result files).

## `addendum/` — exploratory control runs after review

`addendum_results.json`: every analysis of addendum 1 (KD components, label smoothing, EfficientNet-b0 in the same pipeline, four-seed sensitivity, frame-level AUROC, H4-style control, held-out differences). Table III of the paper.

## Later addenda (exploratory; each specified before it ran)

Folders map to the working repository as `results/addendumN/` = `work/BAKD_addendumN/results/` and `results/addendum4_reanalysis/` = `work/BAKD_reanalysis/results/`. Each `addendumN_results.json` holds every analysis of that addendum, `addendumN_tables.md` a readable summary, and `provenance.json` the run environment and code hashes.

| Folder | Session | Content |
|---|---|---|
| `addendum4_reanalysis/` | – | final-epoch checkpoints, AP, EER, balanced accuracy, TPR at 1 % FPR, ECE and Brier score for S1 and S2 (`reanalysis_lock.json`: inputs hashed before scoring) |
| `addendum5/` | S4 | ungated logit-only KD |
| `addendum6/` | S5 | MobileNetV3-Large with and without KD |
| `addendum7/` | S6 | four new seeds for E0, KD, BAKD and SBI |
| `addendum8/` | S7 | matched-recipe rerun, EMA/SWA weight averaging, unlabelled FFHQ transfer set |
| `addendum9/` | S8 | SRM high-frequency input stem with and without KD |
| `addendum10/` | S9 | second teacher (Forensics Adapter) against GenD, with a same-session baseline |
| `addendum11/` | – | existing checkpoints and both teachers scored on DF26; `df26_lock.json` and receipt written before scoring, `df26_audit.json` the confound audit |

Addendum 12 (deterministic reruns, teacher assistant, consistent-view KD) is specified in `preregistration/` and has not been run.
