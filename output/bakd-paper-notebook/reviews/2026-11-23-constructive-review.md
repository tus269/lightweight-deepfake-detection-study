---
title: "Constructive review: one-shot confirmatory notebook for the lightweight-negative-analysis study"
reviewer: peer-reviewer subagent (ML / deepfake-detection methodology)
role: constructive
date: 2026-11-23
manuscript: work/BAKD_eval/PAPER_NOTEBOOK_GUIDE.md
reporting_standard: REFORMS + pre-registration
---

# Summary

The notebook is an unusually careful confirmatory pipeline. The seed-42 exploratory/confirmatory split, write-once held-out lock with SHA-256 receipt, held-out gate behind settled H1–H5, per-column provenance sidecars, frozen-CFG signatures and "not yet available instead of imputation" are all better than standard practice in deepfake-detection papers. The decision rules in `seed_stats.py` and `h4h5_stats.py` match the plan's falsification criteria. I found no place where code and plan disagree on a threshold.

One run will give valid confirmatory verdicts for H1–H5. The weakest point is not the code. It is what an outside reader can verify, and what the held-out stage will be allowed to claim. Five changes would make the evidence much stronger, and all of them can be done before **Run all**:
1. Freeze and timestamp the plan, the code and the log in a tamper-evident place. Right now nothing is committed.
2. Pre-declare a held-out analysis (estimand, contrast, uncertainty). It currently has only per-arm means.
3. Remove the GPU/AMP and environment drift that can happen across Colab sessions.
4. Pre-declare how failed or diverging runs are handled.
5. Write down, before the run, how "confirmatory" is scoped: new seeds on the *same* test sets used for exploration.

# Major Issues

**M1. The pre-registration and its deviations cannot be verified by a third party (no frozen, timestamped record).**
- *What.* The plan says it was "signed 2026-11-23". Every deviation in `knowledge/_meta/log.md` (lines 67–87) carries the same date. The repository has **no commits** (`git log`: "does not have any commits yet"), and everything is untracked. The guide §13 asks to copy `LOCK_SHA` into the log only *after* the run.
- *Why it matters.* For the paper to call H1–H5 "pre-registered", a reviewer must be able to check that the hypotheses, thresholds, analysis code and held-out rules existed before the confirmatory results. A local markdown file on OneDrive, edited on the day of the run, cannot show that. The write-once lock protects against *you* changing things, but it proves nothing to a reader. This is the single cheapest change with the biggest effect on credibility.
- *Where.* `input/ideas/lightweight-negative-analysis-plan.md`; `knowledge/_meta/log.md`; `PAPER_NOTEBOOK_GUIDE.md` §13; repository root.
- *Fix (before Run all).*
  1. Make a git commit (and tag, e.g. `prereg-2026-11-23`) of the plan, the log, `notebook_cells.py`, `build_notebook.py`, `bakd_core.py`, `seed_stats.py`, `h4h5_stats.py`, their tests and the built `MobileNetV4_paper_final.ipynb`.
  2. Deposit a frozen copy (plan plus a hash list of these files, including `TRAIN_CODE_SHA`) on OSF Registries or Zenodo. These give an independent timestamp, and an OSF registration can stay embargoed until submission.
  3. Change §13: record `LOCK_SHA` and the per-set `confound_flag`s **as soon as section 3c prints them** in the first session, while training is still running. Commit that log line, so the lock provably comes before any trained confirmatory checkpoint.
  4. In the paper, cite the registration and attach the deviation log as supplementary material.

**M2. The held-out stage has no pre-specified estimand, contrast or uncertainty, so its interpretation is still a forking path.**
- *What.* The plan's Task 8 only says "report video AUROC per arm, mean over seeds; do not change anything after viewing". The scorer (`notebook_cells.py`, cell `heldout_score`, lines ~1302–1312) writes `per_arm_confirmatory` with mean, SD and n. It computes no paired Δ vs E0, no CI, no pooled "clean held-out" summary, and states no rule for what supports or contradicts H2/H3.
- *Why it matters.* The paper will almost certainly use the held-out table to argue "the levers do not help beyond the test sets used during development either". Without a pre-declared contrast, that argument is built after seeing the numbers: you would choose the set, the comparison, and whether seed SD or a CI is shown. The pipeline-confound rule makes this more pressing. In the dry run, DFD (0.81) and DF40 (0.93) already exceeded the 0.75 file-size threshold, so WildDF may well be the only "clean" held-out set. A reader needs to know in advance what the paper will say in that case.
- *Where.* `notebook_cells.py` cell `heldout_score` (per-arm block); plan Task 8; guide §9.
- *Fix (before Run all; leave all hypotheses unchanged).*
  1. Add a log entry that defines the held-out analysis as **descriptive/secondary**, with the same estimand as H2/H3: per seed, paired Δ = arm − E0 in video AUROC on each held-out set, with a 90% seed-paired t CI. Show it against the same ±1.5 pp band for SBI/KD/BAKD and as a one-sided direction for DEG/RES320, with no verdicts.
  2. State that sets with `confound_flag` are shown in a separate "secondary" block, and that any "held-out" claim in the abstract rests only on unflagged sets.
  3. Implement this in the cell. The per-checkpoint AUROCs are already in `HO_RESULTS`, so it is about 15 lines and adds no extra scoring pass. That way the bundle contains the numbers rather than a post-hoc computation.
  4. Also store the per-seed held-out AUROCs explicitly in `per_arm_confirmatory`, not only mean/SD. This makes the table reproducible from `heldout_results.json` alone.

**M3. Compute environment can drift across Colab sessions (GPU type → AMP dtype, torch/Colab image, unpinned packages), and resumed runs record only the last session.**
- *What.* `AMP_DTYPE` is picked per session from the GPU: fp16 on T4, bf16 on sm_80+ (`setup`, line 54; `probe_amp`). The guide encourages L4/A100. `completed.json` records `gpu`/`amp`/`torch` of the session that *finished* a run, so earlier epochs of a resumed run are not recorded (`train_arm`, lines 838–842, 906–909). `%pip install ... mlflow scikit-learn` is unpinned, and torch/torchvision come from whatever Colab image is current. The provenance check in `seed_stats.py` (A10, `PROV_KEYS_MUST_MATCH = ("decode", "code_sha")`) does not compare `amp`/`gpu`/`torch`, so this drift would go through silently.
- *Why it matters.* A 13–16 h run spread over several sessions and possibly several days can plausibly mix fp16 and bf16 training, or two torch versions, *within* and *between* arms. Seed pairing absorbs drift that lines up with seeds but not drift within a seed. More importantly, REFORMS asks for the computing environment to be fully reported. "Mostly T4, fp16, torch X" is a weaker statement than "all confirmatory runs: T4/fp16/torch X".
- *Where.* `notebook_cells.py` cells `setup` (lines 6, 54), `student` (`probe_amp`, `train_arm` history rows); `seed_stats.py` A10.
- *Fix (before Run all).*
  1. Use one AMP dtype for all confirmatory training and evaluation: `torch.float16` everywhere. This works on A100/L4 and matches the seed-42 development runs, whose legacy metadata says fp16/T4. Keep the probe only as a fallback that *stops* instead of silently switching.
  2. Write a write-once `WORK/env_lock.json` in the first session (torch, torchvision, timm, transformers, sklearn, CUDA, AMP dtype). Assert equality on every later session. Pin `mlflow` and `scikit-learn` versions in the `%pip` line.
  3. Add `gpu` and `amp` to every `history.csv` row.
  4. Make `amp` an informative field in the provenance report: list it per run in `tables.md`, even if it does not cause a hard failure.

  If you prefer to allow faster GPUs, say so in the log before the run and report the per-run hardware table in the supplement.

**M4. No pre-declared rule for failed, diverging or anomalous confirmatory runs.**
- *What.* A non-finite loss raises `FloatingPointError` and stops the notebook (`train_arm`, line 871). The final report computes a sanity diagnostic "FF++ test video AUROC ≥ 0.90 for every confirmatory checkpoint" (`verdict`, line 1426). The plan says nothing about what happens if either occurs: retrain the same seed? change the lr? exclude the run? use a replacement seed (forbidden by the Stop Criterion)?
- *Why it matters.* With 3–4 seeds per arm, one excluded or retrained run changes df and can flip a TOST or Holm verdict. A decision made after seeing that run would be the classic forking path that pre-registration is meant to prevent. REFORMS and preregistration templates both ask for exclusion criteria *a priori*.
- *Where.* Plan Stop Criterion; `notebook_cells.py` cells `student` (`train_arm`) and `verdict` (`SANITY`); guide §4 ("If a cell stops with an assertion").
- *Fix (before Run all).* Add one log line along these lines:
  - (a) A session loss is resumed from `last.pt`. This is not a deviation.
  - (b) A NaN/Inf loss: the same (arm, seed) is restarted once from scratch with an unchanged config. If it fails again, it is reported as a failed run, and the hypothesis using it is "not yet available"/reported with n−1 as exploratory. No hyperparameter changes and no substitute seeds.
  - (c) The FF++ ≥ 0.90 sanity check is a diagnostic only: **no run is ever excluded on the basis of test-set performance**.

  Mirror this in guide §4.

**M5. "Confirmatory" covers the seed dimension, not the test-set dimension. This must be stated up front, and it shapes how H1–H3 can be worded.**
- *What.* H1–H3 are tested on FF++ test, Celeb-DFv2, DFDC and DFDCP. These are the same test sets on which seed 42 was explored, the DEG/RES arms were screened (`DEG_RULE`, `SCREEN_ARMS` in `setup`), the pivot was decided (log line 61) and the hypotheses were formed. The log (line 72) notes the selection bias for DEG/RES. The guide and plan do not say plainly that new seeds remove seed-specific noise but not adaptive reuse of the test sets.
- *Why it matters.* This is the main validity threat a referee will raise about a "confirmatory negative result". H3 in particular predicts the direction already seen on seed 42 on the same videos, so confirming it shows the effect is stable across seeds on these test sets, not that it generalises. The held-out sets exist exactly to address this, which is a further reason why M2 matters.
- *Where.* Plan header / Stop Criterion; guide §2 and §12; paper Methods.
- *Fix.* Before the run, add a "scope of confirmation" sentence to the log: H1–H3 confirm *stability across training seeds on the development test sets*, and generalisation claims rest on the held-out analysis of M2. In the paper, use this wording consistently and keep the REFORMS "data leakage / test-set reuse" item explicit. No code change is needed.

# Minor Issues

1. **H1 compares against a literature constant measured under a different protocol.** The 82.77/73.57 thresholds (Guo 2024) come with their own face cropping, frame sampling and DFDC test subset; the DFDC count here is 4,704 videos. The test treats them as exact constants. *Fix (paper):* add a protocol-alignment table (crop, frames, test-set size and definition, compression) for the reference vs this study. Present the 8-frame variant as the closest match. Word a "confirmed" H1 as "under our protocol". `seed_stats.py` H1; plan Task 2.
2. **Low precision is predictable, so pre-declare how inconclusive results are shown.** df = 2–3 means a 90% t CI half-width of about 2.9·SD/√3 for SBI/DEG/RES320. TOST at ±1.5 pp needs a paired-Δ SD of roughly < 0.5 pp. *Fix (log now, paper later):* commit to reporting, for every H2 lever, the CI and the *smallest symmetric margin for which equivalence would have held*, plus the hierarchical bootstrap as sensitivity. These are descriptive, so the thresholds do not change. The plan already forbids "no effect" wording; extend that to H3, below.
3. **H3 "refuted" under low power means "trade-off not detected".** It is not evidence that no trade-off exists. The falsification rule is fixed, but the paper should say "refuted (not significant after Holm at n = 3)" and show the per-seed Δs. `seed_stats.py` `h3`.
4. **Held-out gate robustness.** `'not yet available' in str(vp.get(k))` passes if the key is missing (`str(None)`) (`heldout_score`, line 1223). Use `vp.get(k) is None or 'not yet available' in str(vp[k])`. It also does not check `seed_stats.json` provenance status: decide whether held-out scoring should go ahead when H1–H3 are "exploratory (mixed provenance)".
5. **WildDF count ≠ 806 is accepted silently.** `ACCEPT_WILD_COUNT = True` (`heldout_lock`). Its own assert message says "log a deviation". Make the lock cell print a prominent "LOG A DEVIATION: WildDF = n" line, and include it in the M1 log entry.
6. **H5 probe details.**
   - The val reals used in H5 are the same reals used to select the best-val checkpoint (FF++ val AUROC). The bias is small because selection used FF fakes, not SBI, but it should be stated.
   - H5 frames take the 256 → 224 GPU-antialias path (`predict`/`gpu_view`), not the `PIL-bilinear-direct` test path.

   Note both in the Methods (`h5_probe` cell). The deviation already logged on line 79 covers the bank variant but not these two points.
7. **H4 metric depends on AUROC through the per-model EER threshold.** Report the secondary `p_student_wrong_given_teacher_right` and `excess_over_independence` next to the pre-registered rate, clearly labelled as not pre-registered (they are already computed in `h4h5_stats.py` lines 97–104).
8. **Multiplicity across the family H1–H5 is per-hypothesis α.** Holm applies only inside H3. State this explicitly in the paper. No change is needed.
9. **MANIFEST coverage.**
   - `MANIFEST.json` hashes the bundle, the eval predictions and `best.pt`.
   - It does not hash `h5/*.json`, `final.pt`, the teacher cache, `heldout_rows_*.json`, the built `.ipynb` or the embedded statistics script texts.
   - `report.json` does not record `sha256(seed_stats.py)`/`sha256(h4h5_stats.py)` either.

   Add these entries (`verdict` cell, lines 1457–1460) so the bundle links every verdict to exact analysis code (REFORMS: code and data provenance).
10. **Leftover method-paper targets.** `TARGETS` (floor/solid) is still written to MLflow `protocol.json` (`mlflow` cell). Either drop it from the artifact or label it "superseded, not used in verdicts", so a reader of the MLflow record does not mistake it for a pre-registered criterion.
11. **Seed-conditional inference.** Backbone init, zero head, SBI bank (bank_seed = 7) and teacher cache are fixed (log line 72). The CIs are therefore conditional on these. The log already says this, so carry it into the paper's limitations and the REFORMS uncertainty item.
12. **Non-bitwise reproducibility.** `cudnn.benchmark = True` and TF32 make re-runs nondeterministic. State this, and give the `MANIFEST.json` checkpoint hashes as the reproducible artifact, rather than claiming rerun-exact results.

# Editorial

- Guide §8, H2 row: say "90% seed-paired t CI (equivalent to TOST at α = 0.05)" once. It is correct, but readers often confuse the 90% interval with α = 0.10.
- Guide §2: SBI is a confirmatory arm with 3 seeds (H2 lever). The arm table could add a "confirmatory seeds" column so this is visible at a glance.
- Guide §12 "Deviations": list them with their log line numbers or dates and times for traceability.
- Plan Verification still points to `seed_stats.json` "có kết quả H1–H5". H4/H5 actually live in `h4h5.json` (log line 82). Update the cross-reference.
- `CFG['selection']` is kept in Vietnamese for hash stability. Give the English translation in the paper's appendix, as the comment already does.

# Methodological Assessment (REFORMS + pre-registration)

| Item | Status | Comment |
|---|---|---|
| Study goal and claims stated (REFORMS 1) | Good | Research question and arms are clear (guide §2) |
| Computational reproducibility: code, env, seeds | Partial | Seeds and configs are hashed, but the env can drift across sessions (M3) and no frozen repository exists (M1) |
| Data provenance and splits | Good | Identity manifests, DATA_SIG, DFD leakage check |
| Data leakage / test-set reuse | Partial | Leakage is checked, but adaptive test-set reuse is not stated as a scope limit (M5); DF40 reuses CDF reals (noted) |
| Model selection procedure | Good | Best-val rule fixed in advance, FF++ val only, ties → earlier epoch |
| Metrics and unit of analysis | Good | Video AUROC primary; frame-level kept separate; 8-frame variant documented |
| Uncertainty quantification | Adequate | Seed t-CIs plus hierarchical bootstrap; precision limited by n (Minor 2); held-out has none (M2) |
| Comparison to baselines | Partial | External threshold under a different protocol (Minor 1) |
| Exclusion and failure rules | Missing | M4 |
| Pre-registration: hypotheses, rules, Stop Criterion | Good | Implemented faithfully, with "not yet available" instead of imputation |
| Pre-registration: verifiability and timestamp | Missing | M1 |
| Deviations log | Good, but dense | All entries come before results, but not independently timestamped (M1) |
| Held-out isolation | Very good | Two-phase lock, receipt, gate, write-once; the confound audit is fixed before scoring |
| Held-out analysis plan | Missing | M2 |

**Faithfulness of the code to the plan.**
- H1: one-sided 95% t lower bound against both thresholds, with mean ≤ threshold → refuted. Matches the plan.
- H2: 90% CI TOST with the beneficial and harmful branches. Matches.
- H3: one-sided t, Holm m = 2, with the RES320 FF++ component separate. Matches; the "OOD pass + FF++ n.s. → inconclusive" reading is logged (line 77).
- H4: lower bound > −2 confirmed, upper bound < −2 refuted. Matches.
- H5: mean ≥ 0.85. Matches.
- Seed sets in `CONFIRMATORY`, `SEEDS` and `CONFIRM_SEEDS` match the Stop Criterion.
- The seed-42 retrain guard and the legacy-column exclusion are correct.

# Falsification Test

Each hypothesis can genuinely fail with the code as written:
- **H1** fails if the E0 mean is ≤ 82.77 (CDF) or ≤ 73.57 (DFDC).
- **H2** fails per lever if the 90% CI lies wholly outside ±1.5. "Beneficial" is reported as a method result, which is a commendable two-sided commitment.
- **H3** fails if either OOD Δ is not significantly negative after Holm.
- **H4** fails if the upper bound is < −2.
- **H5** fails if the mean is < 0.85.

The asymmetry to keep in mind is power. With n = 3–4:
- H2 "equivalent" and H3 "confirmed" both need small seed variance. The most likely outcomes are H2 "inconclusive" and H3 possibly "refuted", which here means not detected.
- H1 "refuted" and H5 "refuted" are mean-based and well powered.

So the design can falsify, but its most probable "negative" verdicts are partly a product of low n. The paper must word them as such (Minor 2–3).

The held-out sets are the only independent check of the generalisation claim. That check is currently descriptive without a declared contrast (M2), and may rest on WildDF alone if the confound audit flags DFD/DF40. If M1 and M2 are fixed before the run, a single execution of this notebook will produce confirmatory evidence that is publishable and that a referee can verify.

**Overall recommendation (constructive):** ready to run after small pre-run changes. Do M1–M4 (about an hour of work, no hypothesis or threshold touched), record M5 in the log, and handle the Minor items in the paper.
