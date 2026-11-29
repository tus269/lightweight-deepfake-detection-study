# Seed statistics — lightweight-negative-analysis (Task 6)

Generated 2026-11-24T00:53:10Z from `/content/drive/MyDrive/newResearch/work/BAKD_eval/eval/68cc3de2c292`. AUROC in %, Δ in pp. Confirmatory seeds only unless marked *exploratory*. `(k/n)` = only k of n planned seeds present.

## Data inventory

| Test set | status | videos (real/fake) | frames |
|---|---|---|---|
| FFpp_test | ok | 700 (140/560) | 22388 |
| CelebDFv2 | ok | 518 (178/340) | 16420 |
| DFDC | ok | 4704 (2315/2389) | 132116 |
| DFDCP | ok | 654 (230/424) | 17222 |

## Confirmatory summaries (mean ± sd over seeds, @best)

### Video-level AUROC, 32 frames (PRIMARY)

| Arm | seeds | FFpp_test | CelebDFv2 | DFDC | DFDCP | 3-OOD |
|---|---|---|---|---|---|---|
| E0 | 4/4 | 97.74 ± 0.29 | 77.40 ± 2.23 | 72.19 ± 0.90 | 76.51 ± 1.83 | 75.37 ± 0.45 |
| SBI | 3/3 | 97.23 ± 0.37 | 81.62 ± 0.17 | 73.94 ± 0.93 | 75.77 ± 1.06 | 77.11 ± 0.72 |
| KD | 4/4 | 97.84 ± 0.19 | 84.16 ± 1.07 | 74.61 ± 0.82 | 77.56 ± 0.82 | 78.78 ± 0.74 |
| BAKD | 4/4 | 97.05 ± 0.20 | 81.41 ± 2.01 | 74.81 ± 0.80 | 77.38 ± 0.98 | 77.87 ± 0.88 |
| DEG | 3/3 | 96.75 ± 0.74 | 80.16 ± 1.20 | 72.07 ± 0.65 | 73.47 ± 2.24 | 75.23 ± 0.64 |
| RES320 | 3/3 | 98.55 ± 0.13 | 80.81 ± 1.32 | 73.20 ± 0.37 | 76.08 ± 0.23 | 76.70 ± 0.25 |

### Video-level AUROC, 8 frames

| Arm | seeds | FFpp_test | CelebDFv2 | DFDC | DFDCP | 3-OOD |
|---|---|---|---|---|---|---|
| E0 | 4/4 | 97.46 ± 0.27 | 76.61 ± 2.12 | 71.80 ± 0.84 | 76.25 ± 1.98 | 74.89 ± 0.33 |
| SBI | 3/3 | 96.84 ± 0.59 | 81.37 ± 0.04 | 73.68 ± 0.92 | 75.31 ± 1.11 | 76.79 ± 0.69 |
| KD | 4/4 | 97.58 ± 0.22 | 83.20 ± 1.13 | 74.20 ± 0.80 | 77.06 ± 0.88 | 78.15 ± 0.64 |
| BAKD | 4/4 | 96.74 ± 0.27 | 80.56 ± 1.88 | 74.41 ± 0.76 | 76.83 ± 0.92 | 77.27 ± 0.88 |
| DEG | 3/3 | 96.16 ± 0.81 | 79.51 ± 1.06 | 71.67 ± 0.66 | 72.78 ± 2.22 | 74.65 ± 0.63 |
| RES320 | 3/3 | 98.39 ± 0.32 | 79.38 ± 1.27 | 72.78 ± 0.39 | 76.02 ± 0.16 | 76.06 ± 0.24 |

*8-frame variant*: 8 frames evenly spaced by numeric frame index (positions round(i*(n-1)/7), i=0..7, Python round) **among the <=32 frames already scored** for the video -- not re-sampled from the full video; all scored frames if n <= 8.

### Frame-level AUROC (separate table; for SFMFNet / DeepfakeBench comparison only)

| Arm | seeds | FFpp_test | CelebDFv2 | DFDC | DFDCP | 3-OOD |
|---|---|---|---|---|---|---|
| E0 | 4/4 | 95.74 ± 0.58 | 71.22 ± 2.27 | 70.54 ± 1.08 | 73.30 ± 1.46 | 71.69 ± 0.67 |
| SBI | 3/3 | 95.32 ± 0.52 | 75.37 ± 0.61 | 72.09 ± 0.93 | 72.76 ± 0.92 | 73.40 ± 0.53 |
| KD | 4/4 | 95.58 ± 0.21 | 76.89 ± 1.17 | 72.52 ± 0.85 | 74.22 ± 0.27 | 74.54 ± 0.62 |
| BAKD | 4/4 | 94.51 ± 0.20 | 74.29 ± 1.29 | 73.08 ± 0.80 | 74.80 ± 0.71 | 74.06 ± 0.64 |
| DEG | 3/3 | 94.07 ± 0.74 | 75.60 ± 0.68 | 70.16 ± 0.60 | 70.34 ± 1.72 | 72.03 ± 0.48 |
| RES320 | 3/3 | 97.24 ± 0.10 | 73.59 ± 1.41 | 71.35 ± 0.48 | 72.32 ± 1.01 | 72.42 ± 0.62 |

## Seed 42 — *exploratory* (hypotheses were formed after seeing it)

### Video-level, 32 frames — exploratory

| Checkpoint | FFpp_test | CelebDFv2 | DFDC | DFDCP | 3-OOD |
|---|---|---|---|---|---|
| E0@best (legacy_unverified) | 97.40 | 84.04 | 73.59 | 77.99 | 78.54 |
| E0@final (legacy_unverified) | 97.48 | 83.32 | 73.24 | 76.82 | 77.79 |
| SBI@best (legacy_unverified) | 97.17 | 83.14 | 73.97 | 77.18 | 78.10 |
| SBI@final (legacy_unverified) | 97.18 | 81.73 | 74.49 | 78.10 | 78.11 |
| KD@best (legacy_unverified) | 97.77 | 82.00 | 74.88 | 78.11 | 78.33 |
| KD@final (legacy_unverified) | 97.77 | 82.00 | 74.88 | 78.11 | 78.33 |
| SBI+KD@best (legacy_unverified) | 96.54 | 84.02 | 74.26 | 78.94 | 79.07 |
| SBI+KD@final (legacy_unverified) | 97.08 | 81.82 | 74.37 | 78.23 | 78.14 |
| BAKD@best (legacy_unverified) | 97.13 | 84.45 | 75.14 | 77.37 | 78.99 |
| BAKD@final (legacy_unverified) | 97.22 | 84.56 | 74.88 | 77.84 | 79.09 |
| DEG@best (legacy_unverified) | 96.75 | 82.40 | 72.73 | 73.13 | 76.09 |
| DEG@final (legacy_unverified) | 96.75 | 82.40 | 72.73 | 73.13 | 76.09 |
| RES256@best (legacy_unverified) | 97.51 | 79.96 | 73.83 | 77.05 | 76.95 |
| RES256@final (legacy_unverified) | 97.65 | 79.87 | 73.78 | 76.52 | 76.72 |
| RES320@best (legacy_unverified) | 98.75 | 78.78 | 71.18 | 76.54 | 75.50 |
| RES320@final (legacy_unverified) | 98.82 | 79.30 | 71.35 | 76.46 | 75.70 |

### Video-level, 8 frames — exploratory

| Checkpoint | FFpp_test | CelebDFv2 | DFDC | DFDCP | 3-OOD |
|---|---|---|---|---|---|
| E0@best (legacy_unverified) | 97.42 | 83.70 | 73.33 | 77.41 | 78.15 |
| E0@final (legacy_unverified) | 97.54 | 82.99 | 72.95 | 76.23 | 77.39 |
| SBI@best (legacy_unverified) | 96.99 | 83.34 | 73.59 | 76.83 | 77.92 |
| SBI@final (legacy_unverified) | 96.77 | 81.88 | 74.09 | 77.71 | 77.89 |
| KD@best (legacy_unverified) | 97.60 | 81.38 | 74.46 | 77.76 | 77.87 |
| KD@final (legacy_unverified) | 97.60 | 81.38 | 74.46 | 77.76 | 77.87 |
| SBI+KD@best (legacy_unverified) | 96.19 | 83.99 | 73.91 | 78.46 | 78.79 |
| SBI+KD@final (legacy_unverified) | 96.95 | 81.79 | 74.03 | 77.65 | 77.82 |
| BAKD@best (legacy_unverified) | 96.85 | 84.86 | 74.81 | 76.60 | 78.76 |
| BAKD@final (legacy_unverified) | 96.97 | 85.08 | 74.55 | 77.09 | 78.91 |
| DEG@best (legacy_unverified) | 96.19 | 82.09 | 72.27 | 72.62 | 75.66 |
| DEG@final (legacy_unverified) | 96.19 | 82.09 | 72.27 | 72.62 | 75.66 |
| RES256@best (legacy_unverified) | 96.75 | 79.29 | 73.49 | 77.25 | 76.68 |
| RES256@final (legacy_unverified) | 97.03 | 79.14 | 73.42 | 76.59 | 76.38 |
| RES320@best (legacy_unverified) | 98.59 | 77.50 | 70.86 | 76.27 | 74.88 |
| RES320@final (legacy_unverified) | 98.69 | 78.11 | 70.97 | 76.19 | 75.09 |

### Frame-level — exploratory

| Checkpoint | FFpp_test | CelebDFv2 | DFDC | DFDCP | 3-OOD |
|---|---|---|---|---|---|
| E0@best (legacy_unverified) | 95.60 | 77.49 | 71.40 | 74.25 | 74.38 |
| E0@final (legacy_unverified) | 95.74 | 76.54 | 71.11 | 72.84 | 73.50 |
| SBI@best (legacy_unverified) | 95.39 | 75.84 | 71.80 | 72.78 | 73.48 |
| SBI@final (legacy_unverified) | 95.39 | 74.63 | 72.35 | 73.66 | 73.55 |
| KD@best (legacy_unverified) | 95.68 | 74.90 | 72.95 | 74.30 | 74.05 |
| KD@final (legacy_unverified) | 95.68 | 74.90 | 72.95 | 74.30 | 74.05 |
| SBI+KD@best (legacy_unverified) | 94.14 | 76.99 | 72.35 | 75.79 | 75.04 |
| SBI+KD@final (legacy_unverified) | 94.77 | 75.49 | 72.51 | 75.18 | 74.39 |
| BAKD@best (legacy_unverified) | 94.37 | 76.30 | 73.57 | 74.03 | 74.63 |
| BAKD@final (legacy_unverified) | 94.66 | 76.67 | 73.38 | 74.57 | 74.87 |
| DEG@best (legacy_unverified) | 94.26 | 77.48 | 70.96 | 70.20 | 72.88 |
| DEG@final (legacy_unverified) | 94.26 | 77.48 | 70.96 | 70.20 | 72.88 |
| RES256@best (legacy_unverified) | 95.38 | 74.16 | 72.12 | 73.79 | 73.36 |
| RES256@final (legacy_unverified) | 95.63 | 73.96 | 72.00 | 73.13 | 73.03 |
| RES320@best (legacy_unverified) | 97.53 | 72.53 | 70.85 | 74.02 | 72.47 |
| RES320@final (legacy_unverified) | 97.67 | 72.74 | 70.94 | 73.71 | 72.46 |

`(legacy_unverified)`: sidecar declares this seed-42 column's provenance without verification (legacy run); shown here only, never used in confirmatory computations.

E0 mean over seed 42 + the 4 confirmatory seeds (*exploratory sensitivity only*; H1 itself uses the 4 confirmatory seeds, df=3), video32: CelebDFv2 78.73 (n=5), DFDC 72.47 (n=5)

## H1 — E0 baseline vs EfficientNet-b0 (CDF 82.77, DFDC 73.57)

| Variant | Dataset | n | mean | sd | one-sided 95% LB | thr | mean>thr | LB>thr |
|---|---|---|---|---|---|---|---|---|
| video32 (primary) | CelebDFv2 | 4 | 77.40 | 2.23 | 74.77 | 82.77 | False | False |
| video32 (primary) | DFDC | 4 | 72.19 | 0.90 | 71.13 | 73.57 | False | False |
| video8 | CelebDFv2 | 4 | 76.61 | 2.12 | 74.12 | 82.77 | False | False |
| video8 | DFDC | 4 | 71.80 | 0.84 | 70.81 | 73.57 | False | False |

**H1 [video32, primary]: refuted** — seed-mean <= threshold on CelebDFv2 or DFDC

**H1 [video8, reported alongside]: refuted** — seed-mean <= threshold on CelebDFv2 or DFDC

## H2 — equivalence of SBI / KD / BAKD to E0 on 3-OOD (TOST, margin ±1.5 pp)

| Variant | Lever | paired seeds | mean Δ | sd | 90% t-CI | TOST p | boot 90% CI | verdict |
|---|---|---|---|---|---|---|---|---|
| video32 | SBI | 3/3 | 1.91 | 0.87 | [0.45, 3.37] | 0.7517 | [0.76, 3.15] | inconclusive |
| video32 | KD | 4/4 | 3.41 | 0.81 | [2.46, 4.37] | 0.9909 | [2.42, 4.48] | beneficial |
| video32 | BAKD | 4/4 | 2.50 | 0.85 | [1.50, 3.50] | 0.9500 | [1.30, 3.64] | inconclusive |
| video8 | SBI | 3/3 | 2.01 | 0.90 | [0.49, 3.52] | 0.7842 | — | inconclusive |
| video8 | KD | 4/4 | 3.27 | 0.71 | [2.43, 4.10] | 0.9923 | — | beneficial |
| video8 | BAKD | 4/4 | 2.38 | 0.98 | [1.23, 3.53] | 0.9155 | — | inconclusive |

**H2 overall [video32, primary]: refuted (for KD)**

**H2 overall [video8]: refuted (for KD)**

## H3 — detail trade-off (DEG, RES320 < E0 on 3-OOD, Holm; RES320 > E0 on FF++)

| Variant | Comparison | paired seeds | mean Δ | sd | t | p (one-sided) | p Holm | boot 90% CI | significant |
|---|---|---|---|---|---|---|---|---|---|
| video32 | DEG − E0, 3-OOD (<0) | 3/3 | 0.04 | 0.87 | 0.07 | 0.5250 | 1.0000 | [-1.24, 1.34] | False |
| video32 | RES320 − E0, 3-OOD (<0) | 3/3 | 1.50 | 0.46 | 5.60 | 0.9848 | 1.0000 | [0.49, 2.57] | False |
| video32 | RES320 − E0, FFpp_test (>0) | 3/3 | 0.81 | 0.28 | 5.12 | 0.0181 | — | [0.41, 1.30] | True |
| video8 | DEG − E0, 3-OOD (<0) | 3/3 | -0.13 | 0.68 | -0.32 | 0.3897 | 0.7794 | — | False |
| video8 | RES320 − E0, 3-OOD (<0) | 3/3 | 1.28 | 0.53 | 4.21 | 0.9740 | 0.9740 | — | False |
| video8 | RES320 − E0, FFpp_test (>0) | 3/3 | 0.92 | 0.18 | 8.86 | 0.0063 | — | — | True |

**H3 [video32, primary]: refuted** — at least one OOD Delta not significantly negative after Holm

**H3 [video8]: refuted** — at least one OOD Delta not significantly negative after Holm

## Provenance

| Hypothesis | provenance check | analysis status |
|---|---|---|
| H1 | ok | confirmatory |
| H2 | ok | confirmatory |
| H3 | ok | confirmatory |

Per run (amp / gpu / size / decode / code_sha; listed per test set when they differ):

| Run (arm, seed, ckpt) | status | provenance |
|---|---|---|
| BAKD, 123, best | confirmatory | amp=torch.float16, gpu=Tesla T4, size=224, decode=PIL-bilinear-direct, code=a8a43503f7 |
| BAKD, 2026, best | confirmatory | amp=torch.float16, gpu=Tesla T4, size=224, decode=PIL-bilinear-direct, code=a8a43503f7 |
| BAKD, 42, best | exploratory | amp=torch.float16, gpu=Tesla T4, size=224, decode=PIL-bilinear-direct, code=legacy-pre, LEGACY_UNVERIFIED |
| BAKD, 42, final | exploratory | amp=torch.float16, gpu=Tesla T4, size=224, decode=PIL-bilinear-direct, code=legacy-pre, LEGACY_UNVERIFIED |
| BAKD, 456, best | confirmatory | amp=torch.float16, gpu=Tesla T4, size=224, decode=PIL-bilinear-direct, code=a8a43503f7 |
| BAKD, 789, best | confirmatory | amp=torch.float16, gpu=Tesla T4, size=224, decode=PIL-bilinear-direct, code=a8a43503f7 |
| DEG, 123, best | confirmatory | amp=torch.float16, gpu=Tesla T4, size=224, decode=PIL-bilinear-direct, code=a8a43503f7 |
| DEG, 42, best | exploratory | amp=torch.float16, gpu=Tesla T4, size=224, decode=PIL-bilinear-direct, code=legacy-pre, LEGACY_UNVERIFIED |
| DEG, 42, final | exploratory | amp=torch.float16, gpu=Tesla T4, size=224, decode=PIL-bilinear-direct, code=legacy-pre, LEGACY_UNVERIFIED |
| DEG, 456, best | confirmatory | amp=torch.float16, gpu=Tesla T4, size=224, decode=PIL-bilinear-direct, code=a8a43503f7 |
| DEG, 789, best | confirmatory | amp=torch.float16, gpu=Tesla T4, size=224, decode=PIL-bilinear-direct, code=a8a43503f7 |
| E0, 123, best | confirmatory | amp=torch.float16, gpu=Tesla T4, size=224, decode=PIL-bilinear-direct, code=a8a43503f7 |
| E0, 2026, best | confirmatory | amp=torch.float16, gpu=Tesla T4, size=224, decode=PIL-bilinear-direct, code=a8a43503f7 |
| E0, 42, best | exploratory | amp=torch.float16, gpu=Tesla T4, size=224, decode=PIL-bilinear-direct, code=legacy-pre, LEGACY_UNVERIFIED |
| E0, 42, final | exploratory | amp=torch.float16, gpu=Tesla T4, size=224, decode=PIL-bilinear-direct, code=legacy-pre, LEGACY_UNVERIFIED |
| E0, 456, best | confirmatory | amp=torch.float16, gpu=Tesla T4, size=224, decode=PIL-bilinear-direct, code=a8a43503f7 |
| E0, 789, best | confirmatory | amp=torch.float16, gpu=Tesla T4, size=224, decode=PIL-bilinear-direct, code=a8a43503f7 |
| KD, 123, best | confirmatory | amp=torch.float16, gpu=Tesla T4, size=224, decode=PIL-bilinear-direct, code=a8a43503f7 |
| KD, 2026, best | confirmatory | amp=torch.float16, gpu=Tesla T4, size=224, decode=PIL-bilinear-direct, code=a8a43503f7 |
| KD, 42, best | exploratory | amp=torch.float16, gpu=Tesla T4, size=224, decode=PIL-bilinear-direct, code=legacy-pre, LEGACY_UNVERIFIED |
| KD, 42, final | exploratory | amp=torch.float16, gpu=Tesla T4, size=224, decode=PIL-bilinear-direct, code=legacy-pre, LEGACY_UNVERIFIED |
| KD, 456, best | confirmatory | amp=torch.float16, gpu=Tesla T4, size=224, decode=PIL-bilinear-direct, code=a8a43503f7 |
| KD, 789, best | confirmatory | amp=torch.float16, gpu=Tesla T4, size=224, decode=PIL-bilinear-direct, code=a8a43503f7 |
| RES256, 42, best | exploratory | amp=torch.float16, gpu=Tesla T4, size=256, decode=PIL-bilinear-320+GPU-antialias, code=legacy-pre, LEGACY_UNVERIFIED |
| RES256, 42, final | exploratory | amp=torch.float16, gpu=Tesla T4, size=256, decode=PIL-bilinear-320+GPU-antialias, code=legacy-pre, LEGACY_UNVERIFIED |
| RES320, 123, best | confirmatory | amp=torch.float16, gpu=Tesla T4, size=320, decode=PIL-bilinear-direct, code=a8a43503f7 |
| RES320, 42, best | exploratory | amp=torch.float16, gpu=Tesla T4, size=320, decode=PIL-bilinear-direct, code=legacy-pre, LEGACY_UNVERIFIED |
| RES320, 42, final | exploratory | amp=torch.float16, gpu=Tesla T4, size=320, decode=PIL-bilinear-direct, code=legacy-pre, LEGACY_UNVERIFIED |
| RES320, 456, best | confirmatory | amp=torch.float16, gpu=Tesla T4, size=320, decode=PIL-bilinear-direct, code=a8a43503f7 |
| RES320, 789, best | confirmatory | amp=torch.float16, gpu=Tesla T4, size=320, decode=PIL-bilinear-direct, code=a8a43503f7 |
| SBI+KD, 42, best | exploratory | amp=torch.float16, gpu=Tesla T4, size=224, decode=PIL-bilinear-direct, code=legacy-pre, LEGACY_UNVERIFIED |
| SBI+KD, 42, final | exploratory | amp=torch.float16, gpu=Tesla T4, size=224, decode=PIL-bilinear-direct, code=legacy-pre, LEGACY_UNVERIFIED |
| SBI, 123, best | confirmatory | amp=torch.float16, gpu=Tesla T4, size=224, decode=PIL-bilinear-direct, code=a8a43503f7 |
| SBI, 42, best | exploratory | amp=torch.float16, gpu=Tesla T4, size=224, decode=PIL-bilinear-direct, code=legacy-pre, LEGACY_UNVERIFIED |
| SBI, 42, final | exploratory | amp=torch.float16, gpu=Tesla T4, size=224, decode=PIL-bilinear-direct, code=legacy-pre, LEGACY_UNVERIFIED |
| SBI, 456, best | confirmatory | amp=torch.float16, gpu=Tesla T4, size=224, decode=PIL-bilinear-direct, code=a8a43503f7 |
| SBI, 789, best | confirmatory | amp=torch.float16, gpu=Tesla T4, size=224, decode=PIL-bilinear-direct, code=a8a43503f7 |

H4, H5: computed in Task 7 (`diag_by_seed.json`), not here.

Bootstrap: 2000 draws, RNG seed 20261123; per draw: class-stratified video resample per test set (shared by all arms/seeds), then seeds resampled with replacement from paired-seed set; percentile CIs. With 3–4 seeds the seed level of the bootstrap is coarse (secondary analysis only).
