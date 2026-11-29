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

## `addendum/` — exploratory control runs after review

`addendum_results.json`: every analysis of addendum 1 (KD components, label smoothing, EfficientNet-b0 in the same pipeline, four-seed sensitivity, frame-level AUROC, H4-style control, held-out differences). Table III of the paper.
