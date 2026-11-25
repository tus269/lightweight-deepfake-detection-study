# Pre-registration archive (anonymised for review)

Contents, with SHA-256 in `SHA256SUMS.txt`:
- `lightweight-negative-analysis-plan.md` — pre-registered plan (H1–H5, falsification criteria, seeds), in Vietnamese.
- `lightweight-negative-analysis-addendum-1.md` — exploratory addendum, frozen before its runs.
- `seed_stats.py`, `h4h5_stats.py` — confirmatory statistics (their SHA-256 were fixed in the held-out lock receipt).
- `addendum_stats.py` — addendum statistics.
- `notebook_cells.py`, `build_notebook.py`, `bakd_core.py` — the paper-run notebook source.
- `plan_commits.txt`, `addendum_commit.txt` — local git commit hashes and times of the plan and addendum.

Recorded hashes of the confirmatory run:
- Held-out lock SHA-256: 5809dd74d1b485b8ac8994838eddc932b523823d69166843e410cc43446efd6b (written 2026-11-23T11:56:04Z, before any confirmatory training)
- Training-code SHA-256: a8a43503f700ca32ce804651b9166df3e993e689a65ed879300bc6a2526b97ee
- seed_stats.py: 53f8eeb004da20c89a097beaae52aa085ba1e660f91605f9dae42b386f084328
- h4h5_stats.py: 2e34c3d509a6be1737ddd845c38fe556c57c780bd48cb045b6ea91db1440eb4c

Note: the plan was frozen in a local repository before the confirmatory runs; this archive is a later public
copy, so its upload date does not by itself prove the freeze date.
