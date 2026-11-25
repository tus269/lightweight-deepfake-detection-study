# Addendum 1 notebooks — how to run

Pre-specification: `preregistration/lightweight-negative-analysis-addendum-1.md` (committed 2d525b4 before any run).
Everything here is **exploratory**; the paper's H1–H5 verdicts are final and are not touched.

## Files
- `MobileNetV4_addendum_dryrun.ipynb` — tiny data, 2 seeds (123, 456), 2 epochs, all new arms + E0/KD/SBI.
  Writes only to `newResearch/work/BAKD_addendum_dryrun`. Numbers are not results.
- `MobileNetV4_addendum.ipynb` — the real runs. Writes only to `newResearch/work/BAKD_addendum`.
  Reads `newResearch/work/BAKD_eval` (paper run) **read-only**: teacher cache, frozen predictions, held-out lock.
- Built by `build_addendum.py` from `../BAKD_eval/notebook_cells.py` (every patch asserted) + `addendum_cells.py`.

## Runs (27, about 13–14 T4 hours plus evaluation; addendum revision 1)
LS (ε = 0.1), EffB0, EffB0-KD, KD-logit, KD-feat, KD-nogate on seeds 123/456/789/2026; SBI, DEG, RES320 on seed 2026.
Training order: LS → EffB0 → EffB0-KD → KD-logit → KD-feat → SBI/DEG/RES320 (2026) → KD-nogate, so the most informative runs finish first.
Evaluation, held-out scoring, cost and statistics run after all training is complete.

## Steps
The real notebook has a **pre-flight cell (7b)** before training: frozen files and hashes, held-out archives,
EfficientNet-b0 weights, two real optimisation steps and a save/load round trip for every arm. It stops with
`PRE-FLIGHT FAILED` before any long training if something is wrong; the dry run is therefore optional.
1. (optional) Colab, GPU T4, dry-run notebook, Run all; must end with `ADDENDUM COMPLETE`.
2. Upload `MobileNetV4_addendum.ipynb`, Run all; check that cell 7b prints `PRE-FLIGHT OK`.
   If the session ends, reconnect and Run all again: finished runs, scored sets and archives are skipped.
3. Outputs: `work/BAKD_addendum/results_addendum/addendum_results.json`, `addendum_tables.md`, `provenance.json`.

## What the notebook checks
- CODE_SIG equals the paper run's `68cc3de2c292` (same data, recipe, teacher) before copying frozen predictions.
- Held-out lock SHA equals `5809dd74…`; every frozen frame list is hash-checked; frame order matches.
- EfficientNet-b0 weights: `timm/efficientnet_b0.ra_in1k`, revision `1b5383e5…`, SHA-256 `d5698997…` (21,355,344 bytes).
- New columns are appended; existing (frozen) columns are never rewritten.

## Not done here
No new pre-registered test; the paper reports these results as "exploratory, added after review".
