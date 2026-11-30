# What Helps a Lightweight Deepfake Detector Generalise?

**A pre-registered multi-seed study of distillation, self-blending and input changes on MobileNetV4-Conv-Small (2.49 M parameters)**

<p align="center"><img src="paper/figures/fig_pipeline.png" width="90%" alt="Experimental design"></p>

This repository holds the paper, the pre-registration, the Colab notebooks that produced every number, and the statistics code for a study of five training levers for a lightweight deepfake detector trained on FaceForensics++ c23:

| Lever | What changes |
|---|---|
| **SBI** | self-blended images as extra fakes (re-implementation of Shiohara & Yamasaki, CVPR 2022) |
| **KD** | distillation of the logit and CLS feature of the frozen GenD CLIP ViT-L/14 teacher (WACV 2026) |
| **BAKD** | SBI + KD with a blending-aware gate |
| **DEG** | strong degradation augmentation (downscale, blur, JPEG) |
| **RES320** | 320 px input instead of 224 px |

Five hypotheses (H1–H5) were frozen after one exploratory seed and tested on three to four new seeds; three held-out sets were hash-locked before training. After peer review, three exploratory additions were specified and committed before they were run: 27 control runs (addendum 1), a seed-42 retraining with the final code (addendum 2) and a UADFV evaluation plus a latency measurement (addendum 3).

## Main results

Video-level AUROC (%), 32 frames per video, mean over seeds. 3-OOD = mean of Celeb-DFv2, DFDC and DFDC Preview. Δ = seed-paired difference from E0 with 90 % t-interval; the equivalence margin is ±1.5 points.

| Arm | Params | 3-OOD | Δ 3-OOD vs E0 | Status |
|---|---|---|---|---|
| E0 (baseline) | 2.49 M | 75.37 | – | confirmatory |
| SBI | 2.49 M | 77.11 | +1.91 [0.45, 3.37] | confirmatory, inconclusive |
| **KD** | 2.49 M | **78.78** | **+3.41 [2.46, 4.37]** | confirmatory, beneficial |
| BAKD | 2.49 M | 77.87 | +2.50 [1.50, 3.50] | confirmatory, inconclusive |
| DEG | 2.49 M | 75.23 | +0.04 [−1.44, 1.51] | confirmatory |
| RES320 | 2.49 M | 76.70 | +1.50 [0.72, 2.28] | confirmatory |
| KD-logit (no feature term) | 2.49 M | 78.44 | +3.07 [2.06, 4.09] | exploratory |
| KD-nogate | 2.49 M | 79.27 | +3.90 [2.78, 5.03] | exploratory |
| Label smoothing (ε = 0.1) | 2.49 M | 76.51 | +1.14 [−0.37, 2.65] | exploratory |
| EfficientNet-b0 (same pipeline) | 4.01 M | 78.80 | +3.43 [3.15, 3.71] | exploratory |
| EfficientNet-b0 + KD | 4.01 M | 79.13 | +3.76 [3.39, 4.13] | exploratory |

In short:
- Distillation is the only lever whose gain exceeds the margin on the development benchmarks. It comes from the teacher's logits; the feature term and the confidence gate add nothing.
- With KD, the 2.49 M student matches a same-pipeline EfficientNet-b0 (0.18 vs 0.38 GMACs). On one CPU thread EfficientNet-b0 needs 2.5 times as long in PyTorch and 4.0 times as long in ONNX Runtime, in both of two Colab sessions (first-session medians 37.0 vs 14.4 ms and 16.9 vs 5.3 ms). KD does not improve EfficientNet-b0 on the development sets.
- The exploratory seed 42 had a favourable baseline because of an earlier code version: retrained with the final code, E0 drops from 78.54 to 74.85 and the five-seed KD gain is +3.45 [2.78, 4.13].
- The KD gain is not found on three independent sets (DFD, WildDeepfake, UADFV with 98 videos); the best lever differs from set to set (RES320 on DFD, DEG on WildDeepfake and UADFV).
- The baseline already separates SBI images from real ones (AUROC 0.914), which limits what SBI can add.

All verdicts, intervals and deviations are in [`paper/main.pdf`](paper/main.pdf).

## Repository layout

```
paper/                  Quarto source (IEEEtran), PDF, bibliography, figures and their scripts
preregistration/        pre-registered plan (H1–H5), addenda 1–3, and archive/ (frozen sources + SHA256SUMS)
notebooks/              one folder per Colab notebook; names match the Google Drive work folders
  BAKD_eval/            confirmatory paper run (21 runs, evaluation, held-out sets, H1–H5)
  BAKD_addendum/        addendum 1: 27 exploratory control runs after review
  BAKD_rerun42/         addendum 2: E0 and KD retrained on seed 42 with the final code
  BAKD_addendum3/       addendum 3: latency (PyTorch, ONNX Runtime) and the UADFV evaluation
  BAKD_diag/            exploratory diagnostics (D1–D5)
  BAKD_pilot/           pilot notebook and the shared core (bakd_core.py)
analysis/               statistics scripts (seed_stats, h4h5_stats, addendum_stats), their tests, check_paper_numbers.py
results/                the files the paper's tables and figures come from (see results/README.md)
  paper_run/            confirmatory run: per-checkpoint AUROC, H1–H5 statistics, held-out results and lock
  addendum/             addendum 1: addendum_results.json (all analyses)
  addendum2_seed42/     addendum 2: seed 42 retrained with the final code
  addendum3/            addendum 3: UADFV scores and statistics, frame-list lock, latency
```

Every notebook is **generated** by the `build_*.py` script next to it from plain-Python cell sources (`*_cells.py`); edit those, never the `.ipynb`. The statistics scripts in `analysis/` are embedded into the notebooks at build time.

## Where the code is

The training and evaluation code lives in the notebook cell sources, not in an importable package: it is hashed (`TRAIN_CODE_SHA a8a43503…`) and tied to the pre-registration, so it is kept exactly as it ran.

| What | Where |
|---|---|
| SBI generation, KD loss and gate, LR schedule, AUROC/EER helpers | [`notebooks/BAKD_pilot/bakd_core.py`](notebooks/BAKD_pilot/bakd_core.py) |
| data selection and frame splits, teacher caching, held-out lock | [`notebooks/BAKD_eval/notebook_cells.py`](notebooks/BAKD_eval/notebook_cells.py), cells `data`, `heldout_lock`, `teacher` |
| student and deploy model, augmentation, DEG, training loop | same file, cell `student` (`Student`, `Deploy`, `gpu_view`, `degrade_cpu`, `train_arm`) |
| evaluation, H5 probe, held-out scoring, verdicts | same file, cells `eval`, `h5_probe`, `heldout_score`, `verdict` |
| H1–H5 statistics | [`analysis/seed_stats.py`](analysis/seed_stats.py), [`analysis/h4h5_stats.py`](analysis/h4h5_stats.py) |
| addendum arms (KD-logit, KD-feat, KD-nogate, LS, EfficientNet-b0) | [`notebooks/BAKD_addendum/build_addendum.py`](notebooks/BAKD_addendum/build_addendum.py) |

## Reproducing

**Compute.** A run takes roughly 20–55 minutes on a T4: the 21 confirmatory runs took about 10 GPU-hours, the 27 addendum runs about 13–14. Everything except the Colab notebooks runs on a laptop CPU.

**Check the paper's numbers without training.** The result files are in [`results/`](results/):

```bash
python analysis/check_paper_numbers.py
```

This verifies the file hashes and recomputes Table II, the seed-paired differences with their 90 % intervals and the main addendum differences from the released files.

**Environment.** The runs used Google Colab with one NVIDIA T4, Python 3.13, PyTorch 2.14.1, timm 1.0.31 and transformers 4.56.2 (fp16). `requirements.txt` lists the packages for running the notebooks, statistics and figures outside Colab.

**Data.** The datasets are not redistributed here. You need FaceForensics++ c23, Celeb-DFv2, DFDC, DFDC Preview, DFD, WildDeepfake and DF40 under their own licences, prepared as 256 px face crops with landmarks, in the Google Drive layout described in [`notebooks/BAKD_eval/PAPER_NOTEBOOK_GUIDE.md`](notebooks/BAKD_eval/PAPER_NOTEBOOK_GUIDE.md) (§3). The GenD teacher and the EfficientNet-b0 weights are downloaded from Hugging Face at pinned revisions and checked by SHA-256.

**Steps.**
1. Build the notebooks (optional; the generated `.ipynb` files are committed):
   ```bash
   python notebooks/BAKD_eval/build_notebook.py
   python notebooks/BAKD_addendum/build_addendum.py
   ```
2. Open `notebooks/BAKD_eval/MobileNetV4_paper_final.ipynb` in Colab (GPU runtime) and choose **Run all**. Re-run after a disconnect; finished work is skipped. The `*_dryrun.ipynb` variants run the same code on tiny data.
3. Run the addendum notebook the same way after the paper run.
4. Check the statistics code locally:
   ```bash
   python analysis/test_seed_stats.py
   python analysis/test_h4h5_stats.py
   python analysis/test_addendum_stats.py
   ```
5. Redraw the figures (the values are the ones in `results/paper_run/`):
   ```bash
   python paper/figures/gen_fig_forest.py
   python paper/figures/gen_fig_pipeline.py
   ```
6. Build the paper (Quarto ≥ 1.4 with a LuaLaTeX distribution that has IEEEtran and natbib):
   ```bash
   cd paper && quarto render main.qmd --to pdf
   ```

## Pre-registration

The plan in [`preregistration/`](preregistration/) fixed H1–H5, the ±1.5-point margin, the seeds and the decision rules before any confirmatory run. The held-out frame lists were hash-locked on 2026-11-23 (lock SHA-256 `5809dd74…`) together with the hashes of the training code and statistics scripts.

The commit times are kept in this repository's tags:
- `prereg-paper-run-2026-11-23` points to the commit that froze the plan (`3d53a08`, 2026-11-23 16:29 +07:00).
- `prereg-original-history` keeps the original working history. Its commits are the ones cited in `preregistration/archive/plan_commits.txt` and `addendum_commit.txt`.

The `master` branch holds the full working history; `main` holds this cleaned release.

`preregistration/archive/` is a byte-identical copy of the frozen sources; verify it with:

```bash
cd preregistration/archive && sha256sum -c SHA256SUMS.txt
```

Paths quoted inside the frozen sources refer to the original working layout: `input/ideas/` is now `preregistration/`, `output/data-analysis/` is now `analysis/`, and `work/` is now `notebooks/`.

## Acknowledgements

The experiments build on the [GenD](https://github.com/yermandy/GenD) CLIP detector (the teacher), the self-blended-images method of [Shiohara & Yamasaki](https://github.com/mapooon/SelfBlendedImages) (our SBI is a re-implementation, not their code), the data preparation conventions of [DeepfakeBench](https://github.com/SCLBD/DeepfakeBench), [timm](https://github.com/huggingface/pytorch-image-models) (MobileNetV4-Conv-Small and EfficientNet-b0 weights) and the FF++, Celeb-DF, DFDC, DFD, WildDeepfake and DF40 datasets. Please cite them when you use this work.

## Citation

```bibtex
@misc{lightweight-deepfake-prereg-2026,
  title  = {What Helps a Lightweight Deepfake Detector Generalise? A Pre-Registered Multi-Seed Study of Distillation, Self-Blending and Input Changes},
  author = {Anonymous},
  year   = {2026},
  note   = {Under review}
}
```

## License

Code is released under the [MIT License](LICENSE). The paper text, figures and pre-registration documents are released under [CC BY 4.0](LICENSE-CC-BY-4.0.md). Datasets, the GenD teacher and pretrained backbones keep their own licences.
