# Foundation-Model Distillation for a Lightweight Deepfake Detector

**Smaller gains on replication and uncertain transfer: a preregistered, multi-session study on MobileNetV4-Conv-Small (2.49 M parameters)**

<p align="center"><img src="paper/journal/figures/fig_replication.png" width="60%" alt="KD estimates across sessions"></p>

This repository holds the paper (IEEE Access submission and supplement), the preregistration with all twelve addenda, the Colab notebooks that produced every number, the result files, and the statistics and figure code.

We trained MobileNetV4-Conv-Small on FaceForensics++ c23 with hard labels alone or with cached targets from a frozen GenD CLIP ViT-L/14 detector, and compared distillation (KD) with four other training changes:

| Lever | What changes |
|---|---|
| **SBI** | self-blended images as extra fakes (re-implementation of Shiohara & Yamasaki, CVPR 2022) |
| **KD** | gated distillation of the GenD teacher's logit and CLS feature |
| **BAKD** | SBI + KD with a blending-aware gate |
| **DEG** | strong degradation augmentation (downscale, blur, JPEG) |
| **RES320** | 320 px input upsampled from the 256 px crops |

The registered comparison (session S1) was repeated in later sessions (S2–S9), each specified in an addendum committed before it ran.

## Main results

3-OOD = mean video AUROC (%) over Celeb-DF v2, DFDC and DFDC Preview. Δ = seed-paired difference to the baseline with a 90 % t-interval; the margin is ±1.5 points.

| KD − baseline on 3-OOD | Δ | 90 % interval |
|---|---|---|
| S1, registered (4 seeds) | **+3.41** | [2.46, 4.37] |
| S6, new seeds (101–404) | +0.79 | [−0.94, 2.53] |
| S7, matched-recipe rerun | +1.01 | [−0.69, 2.72] |
| Pooled 12 seed pairs (S1, S6, S7) | +1.74 | [0.86, 2.62] |
| Crossed mixed model (seeds × sessions) | +1.74 | [−0.21, 3.69] |
| S9, logit-only KD from GenD | +2.35 | [1.62, 3.08] |
| S9, logit-only KD from Forensics Adapter | +3.21 | [1.84, 4.58] |

In short:
- In S1, KD was the only lever whose interval cleared the margin; two-thirds of its gain came from Celeb-DF v2.
- Replications gained about one point each because the baselines rose; the session-aware interval includes zero, and the point estimate is about the size of the drift between sessions.
- At 5 % false-positive rate, S1 KD detected 4.41 more fakes per hundred (2.03 to 6.80).
- On independent cohorts, no session showed a reliable KD gain on DeepFakeDetection or WildDeepfake. On DF26 (2025–2026 generated video, every subset flagged by the confound audit) the registered distilled students scored lower than the baseline.
- With KD, the student matches a same-pipeline EfficientNet-B0 at video level and runs 2.5 (PyTorch) to 4 (ONNX Runtime) times faster on one CPU thread.

All verdicts, intervals and deviations are in [`paper/journal/access/main.pdf`](paper/journal/access/main.pdf) and [`paper/journal/supplement_short.pdf`](paper/journal/supplement_short.pdf). The earlier preprint version is [`paper/main.pdf`](paper/main.pdf).

## Repository layout

```
paper/
  journal/access/       IEEE Access manuscript (LaTeX source, PDF, figures, bibliography)
  journal/              supplement, tables, figures, and analysis/ (post-hoc analyses and figure scripts)
  main.qmd, main.pdf    earlier preprint version (Quarto) and figures/ with their scripts
preregistration/        plan (H1–H5), addenda 1–12, archive/ (frozen sources + SHA256SUMS)
notebooks/              one folder per Colab notebook; names match the Google Drive work folders
  BAKD_eval/            S1: registered run (21 runs, evaluation, held-out sets, H1–H5)
  BAKD_addendum/        addendum 1 (S2): loss ablations, label smoothing, EfficientNet-B0, fourth seeds
  BAKD_rerun42/         addendum 2 (S3): pilot seed retrained with the final code
  BAKD_addendum3/       addendum 3: latency and UADFV
  BAKD_reanalysis/      addendum 4: final-epoch checkpoints, threshold and calibration metrics
  BAKD_addendum5..11/   addenda 5–11 (S4–S9, DF26 scoring)
  BAKD_addendum12/      addendum 12: deterministic reruns, teacher assistant, consistent-view KD (not yet run)
  BAKD_diag/, BAKD_pilot/, BAKD_figures/, FFHQ_copy/   diagnostics, pilot and shared core, figure notebook, FFHQ copy helper
analysis/               registered statistics scripts and their tests, check_paper_numbers.py
results/                result files behind the tables and figures (see results/README.md)
```

Every notebook is **generated** by the `build_*.py` script next to it from plain-Python cell sources; edit those, never the `.ipynb`.

## Where the code is

| What | Where |
|---|---|
| SBI generation, KD loss and gate, LR schedule | [`notebooks/BAKD_pilot/bakd_core.py`](notebooks/BAKD_pilot/bakd_core.py) |
| data selection, teacher caching, training loop, evaluation, held-out lock | [`notebooks/BAKD_eval/notebook_cells.py`](notebooks/BAKD_eval/notebook_cells.py) |
| H1–H5 statistics | [`analysis/seed_stats.py`](analysis/seed_stats.py), [`analysis/h4h5_stats.py`](analysis/h4h5_stats.py) |
| arms of each addendum | `notebooks/BAKD_addendum*/build_*.py` and their `*_stats.py` |
| post-hoc analyses (pooling, mixed model, low-FPR, DF26 adjustment) | [`paper/journal/analysis/`](paper/journal/analysis/) |

The scripts in `paper/journal/analysis/` read result files at their working-repository paths: `work/<folder>/results/` corresponds to `results/` here (see `results/README.md` for the mapping) and `output/data-analysis/` to `analysis/`. `q1_reanalysis.py` and `dev_confound_audit.py` also need per-video score files from Google Drive; set `DRIVE_CACHE` to a local copy.

## Reproducing

**Compute.** One run takes about 20–55 minutes on a T4. The 21 registered runs took about 10 GPU-hours.

**Check the paper's numbers without training:**

```bash
python analysis/check_paper_numbers.py
```

**Environment.** Google Colab, one NVIDIA T4, Python 3.13.16, PyTorch 2.14.1 (CUDA 13.0), torchvision 0.29.1, timm 1.0.31 and transformers 4.56.2, FP16 autocast. `requirements.txt` lists the packages.

**Data.** Datasets are not redistributed. You need FaceForensics++ c23, Celeb-DF v2, DFDC, DFDC Preview, DFD, WildDeepfake, DF40, UADFV and DF26 under their own licences, prepared as 256 px face crops in the Drive layout described in [`notebooks/BAKD_eval/PAPER_NOTEBOOK_GUIDE.md`](notebooks/BAKD_eval/PAPER_NOTEBOOK_GUIDE.md). Teacher and backbone weights are downloaded at pinned revisions and checked by SHA-256.

**Steps.**
1. Open `notebooks/BAKD_eval/MobileNetV4_paper_final.ipynb` in Colab (GPU runtime) and choose **Run all**; finished work is skipped after a disconnect. `*_dryrun.ipynb` variants run the same code on tiny data.
2. Run each addendum notebook the same way; its `RUN_GUIDE.md` or guide file lists prerequisites.
3. Test the statistics code locally: `python analysis/test_seed_stats.py` (and the `test_*.py` files next to each addendum).
4. Build the manuscript: `cd paper/journal/access && latexmk -pdf main.tex` (needs the IEEE Access LaTeX template files, which are not included here).

## Preregistration

The plan in [`preregistration/`](preregistration/) fixed H1–H5, the ±1.5-point margin, the seeds and the decision rules before any registered run, and the held-out frame lists were hash-locked on 2026-11-23 (lock SHA-256 `5809dd74…`). Each addendum was committed before its run; later material is labelled post hoc in the paper. `preregistration/archive/` is a byte-identical copy of the frozen sources:

```bash
cd preregistration/archive && sha256sum -c SHA256SUMS.txt
```

Paths inside the frozen sources refer to the working layout: `input/ideas/` is `preregistration/`, `output/data-analysis/` is `analysis/`, and `work/` is `notebooks/`.

## Acknowledgements

The experiments build on [GenD](https://github.com/yermandy/GenD) (teacher), [Forensics Adapter](https://github.com/OUC-VAS/ForensicsAdapter) (second teacher), the self-blended-images method of [Shiohara & Yamasaki](https://github.com/mapooon/SelfBlendedImages) (re-implemented here), [DeepfakeBench](https://github.com/SCLBD/DeepfakeBench) data conventions, [timm](https://github.com/huggingface/pytorch-image-models), and the datasets listed above. Please cite them when you use this work.

## License

Code is released under the [MIT License](LICENSE). The paper text, figures and preregistration documents are released under [CC BY 4.0](LICENSE-CC-BY-4.0.md). Datasets, teachers and pretrained backbones keep their own licences.
