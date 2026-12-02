# Lightweight deepfake detection study (working branch)

This is the working branch of a prespecified study of training levers for a lightweight deepfake detector, MobileNetV4-Conv-Small (2.49M parameters), trained on FaceForensics++ c23. It compares distillation from a frozen GenD CLIP ViT-L/14 teacher with self-blended images (SBI), blending-aware distillation (BAKD), degradation augmentation and 320 px inputs.

**For the paper, notebooks and results in a clean layout, use the [`main`](../../tree/main) branch.** It is exported from this branch by `release/export_release.py` and has its own README with the main results, licences and citation.

## Layout of this branch

| Path | Contents |
|---|---|
| `input/ideas/` | Design document, pre-registered plan (`lightweight-negative-analysis-plan.md`) and addenda 1 to 3 |
| `work/BAKD_eval/` | Confirmatory paper run: notebook, builder, tests and `paper_results/` (all confirmatory numbers) |
| `work/BAKD_addendum/` | Addendum 1: ablations, label smoothing and EfficientNet-B0 controls |
| `work/BAKD_rerun42/` | Addendum 2: seed-42 retraining under the final code |
| `work/BAKD_addendum3/` | Addendum 3: UADFV evaluation and latency measurements |
| `work/BAKD_pilot/`, `work/BAKD_diag/` | Exploratory pilot (seed 42) and diagnostics |
| `output/paper/icip/` | ICIP 2027 manuscript (`main.qmd`, rendered `main.pdf`) |
| `output/paper/journal/` | IEEE journal manuscript (`main.qmd`), analysis scripts, tables and figures |
| `output/paper/` | Earlier IEEE-format manuscript and figure scripts (`figures/`) |
| `output/bibtex/references.bib` | Bibliography (entries verified against DOI, arXiv or Crossref) |
| `output/prereg_archive/` | Archived copies of the registration |
| `knowledge/_meta/log.md` | Dated log of every decision, deviation and run |
| `release/` | Templates and scripts that build the `main` branch |

## Main result in brief

Distillation is the only registered lever whose gain on the development benchmarks (mean video AUROC on Celeb-DFv2, DFDC and DFDC Preview) clears the ±1.5-point equivalence margin: +3.41 points, 90% CI [2.46, 4.37]. The gain comes from the logit term, is concentrated on Celeb-DF, does not help a same-pipeline EfficientNet-B0, and is not reliably better than the baseline on the independent cohorts (DFD, WildDeepfake, UADFV). The `main` branch README and the ICIP manuscript give the full tables.

## Rebuilding the paper

The ICIP manuscript renders with Quarto and LuaLaTeX:

```
cd output/paper/icip
quarto render main.qmd --to pdf
```

Figures are regenerated with the scripts in `output/paper/figures/` (`gen_fig_icip_method.py`, `gen_fig_icip_pareto.py`, `gen_fig_icip.py`), which read the result files under `work/`.

Datasets are not included. All experiments ran on Google Colab with data on Google Drive; see the notebooks for the expected Drive layout.
