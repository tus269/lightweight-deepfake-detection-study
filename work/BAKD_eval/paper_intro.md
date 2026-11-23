# (title inserted by build_notebook.py)

**Study.** Do self-blended images (SBI), distillation from a vision foundation model (GenD-CLIP ViT-L/14: KD and the blending-aware gate BAKD), strong degradation augmentation (DEG) or a higher input resolution (RES320) improve cross-dataset generalisation of an ultra-light deepfake detector, MobileNetV4-Conv-Small (2.49 M parameters, 0.18 GMACs at 224 px), trained on FaceForensics++ c23? Pre-registered plan: `input/ideas/lightweight-negative-analysis-plan.md` (signed 2026-11-23).

**Pre-registered hypotheses** (primary unit: video-level AUROC, mean of ≤32 frames; best-val checkpoint; confirmatory seeds only):

| | Hypothesis | Test |
|---|---|---|
| H1 | E0 beats the EfficientNet-b0 reference: > 82.77 on Celeb-DFv2 **and** > 73.57 on DFDC | one-sided 95 % t lower bound over seeds |
| H2 | SBI, KD and BAKD are each equivalent to E0 on the 3-OOD mean (Celeb-DFv2, DFDC, DFDCP) | TOST, margin ±1.5 pp, seed-paired |
| H3 | DEG − E0 < 0 and RES320 − E0 < 0 on 3-OOD (Holm), and RES320 − E0 > 0 on FF++ test | one-sided seed-paired t |
| H4 | KD and BAKD do not lower the OOD "student wrong – teacher right" video rate by more than 2 pp vs E0 | one-sided, margin −2 pp |
| H5 | E0 separates real vs SBI (FF++ val, both JPEG Q75) with mean video AUROC ≥ 0.85 | seed mean vs threshold |

**Seeds.** Confirmatory: {123, 456, 789, 2026} for E0, KD, BAKD; {123, 456, 789} for SBI, DEG, RES320. Seed 42 (all 8 arms) was seen during development: it is re-used, never retrained, and reported only as exploratory. No seed is added after seeing results.

**Held-out sets** (DFD, WildDeepfake, DF40): frame lists are hashed and locked before any training or scoring in this notebook, and scored exactly once, after H1–H5 are settled. A fixed pipeline-confound audit flags sets that a trivial statistic (file size or image area) can already separate.

**How to run.** Runtime → GPU, then **Run all**. If the session ends, reconnect and **Run all** again — every stage resumes and finished work is skipped. The run is complete when the last cell prints `complete: True` and `PAPER_RUN_COMPLETE.json` exists. Full description: `PAPER_NOTEBOOK_GUIDE.md`.
