---
title: "Adversarial review — one-shot confirmatory notebook (MobileNetV4_paper_final)"
reviewer: peer-reviewer subagent (Reviewer 2, ML evaluation / deepfake detection methodologist)
role: adversarial
date: 2026-11-23
manuscript: work/BAKD_eval/PAPER_NOTEBOOK_GUIDE.md
reporting_standard: REFORMS + pre-registration
artefacts_reviewed:
  - work/BAKD_eval/PAPER_NOTEBOOK_GUIDE.md
  - work/BAKD_eval/notebook_cells.py (all cells)
  - work/BAKD_eval/build_notebook.py
  - work/BAKD_pilot/bakd_core.py (metrics / frame selection helpers)
  - output/data-analysis/seed_stats.py
  - output/data-analysis/h4h5_stats.py
  - input/ideas/lightweight-negative-analysis-plan.md
  - knowledge/_meta/log.md (entries 2026-11-23, lines 60–87)
---

# Adversarial review (Reviewer 2)

Notation: `cells:<line>` = `work/BAKD_eval/notebook_cells.py` line; `ss:<line>` = `seed_stats.py`; `h45:<line>` = `h4h5_stats.py`; `log:<line>` = `knowledge/_meta/log.md`. "Verified" = read in code; "suspected" = depends on Drive state I cannot see.

## Summary

The pipeline is unusually well engineered for a single-shot Colab run (signatures, sidecars, write-once outputs, a fail-closed held-out gate). The statistics for H1–H5 match the pre-registered decision rules, and seed 42 is cleanly excluded from every confirmatory computation. The confirmatory claim is still weaker than the guide says, for three reasons. First, the integrity safeguards are self-attesting, and the guide says several deviations are logged when they are not. Second, the "confirmatory" seeds re-measure the same test sets, with the same initialisation, SBI bank and teacher cache, that the hypotheses and margins were formed on. Third, the only fresh data (the held-out sets) has no pre-registered decision rule, and two of its three sets will very likely be flagged as confounded. Several seed-42 legacy code paths were never exercised by the dry run. They can crash after the write-once held-out step, which would leave the run permanently incomplete under the guide's "never edit" rule.

## Major Issues

### M1. Deviations the guide says are logged are not in the deviation log (verified)
- **What.** Guide §12 says: "Deviations (all logged in `knowledge/_meta/log.md` before any confirmatory result): … one-shot automation: automatic lock and receipt, automatic held-out gate, WildDF count recorded instead of enforced, all seeds in one run." No such entry exists. The log ends at log:87 (dry-run #2 decision). The latest *logged* design still says that full mode "requires EXPECTED_LOCK_SHA" (a human-recorded hash) and that "WildDF count must equal 806 unless ACCEPT_WILD_COUNT (+deviation)" (log:81). The code now sets `ACCEPT_WILD_COUNT = True` by default (cells:392), derives `EXPECTED_LOCK_SHA` automatically from a receipt written by the same code (cells:548–559, 1171–1172), and sets `HELDOUT_GO = True` (cells:1170).
- **Also undisclosed.** The dry run executed `heldout_score` without any gate (cells:1219 skips the gate when `DRY_RUN`). It scored the *real* GenD teacher and the trivial baselines on a capped subset of the real held-out frames. `cap_units` keeps the first *n* sorted units (cells:396–403), so those frames are part of the final locked lists. The plan's Stop Criterion says "Held-out chạy **một lần**" (held-out is run once). The log records the dry-run *bytes* audit (log:87) but not that held-out frames were scored.
- **Why it matters.** A pre-registration reviewer checks the guide against the log. A false claim that "all deviations were logged before any result" is the kind of discrepancy that sinks credibility, even when the deviations themselves are benign.
- **Fix.** Before the full run, add dated log entries for: (a) automatic lock + receipt replacing the human EXPECTED_LOCK_SHA; (b) the automatic gate; (c) the ACCEPT_WILD_COUNT default; (d) all seeds in one run; (e) the dry-run scoring of a held-out subset (teacher + dry-run students), with the list of units involved. Reword guide §12 to cite the log line numbers.
- **Confidence.** Verified (grep of the log for "one-shot", "receipt", "ACCEPT_WILD", "EXPECTED_LOCK" finds only log:80–81 and log:83, which describe the *old* behaviour).

### M2. The held-out gate is self-attesting, and H1–H5 stay re-computable after held-out results are visible (verified)
- **What.**
  1. The receipt is created by the same cell that creates the lock (cells:548–550). If the receipt is missing, it is silently back-filled from whatever lock is on disk (cells:556–559). The MLflow tag is re-set from the receipt on every run (cells:601–603). Deleting `heldout_lock.json` + `heldout_lock_receipt.json` (or editing the lock and deleting the receipt) therefore yields a new, internally consistent lock that passes `EXPECTED_LOCK_SHA == lock_sha` (cells:1220). The only external anchor, copying LOCK_SHA into the log, is scheduled *after* the run (guide §13, step 1).
  2. "H1–H5 settled" only means the scripts returned non-"not yet available" verdicts (cells:1221–1225). The stats cell re-runs and overwrites `results/seed_stats.json`, `tables.md` and `h4h5.json` on every Run all, including after completion (cells:1155–1162). The stats scripts are embedded as strings, but their SHA is recorded nowhere: not in `report.json` (cells:1451–1456), the MANIFEST, or `heldout_results.json`. log:76 states that the formal two-stage review of `seed_stats.py` was "deferred to the real run". So the confirmatory analysis code is expected to be reviewed, and possibly changed, after the held-out numbers are printed in the same session.
  3. The gate does not bind `seed_stats.json` to the current prediction files: there is no hash of the `eval/` files in the stats output. A stale results file from an earlier session would pass if the held-out cell were run on its own.
- **Why it matters.** "Peeking-proof held-out" and "H1–H5 fixed before held-out" are the two claims a methodologist will probe first. As written, neither is tamper-evident. Both rest on the operator not re-running cells, which is exactly what the guide tells them to do ("Run all again").
- **Fix (cheap, before the first session).**
  - (a) Record in the log, before any training: the notebook SHA, the SHA-256 of `seed_stats.py` and `h4h5_stats.py`, and the LOCK_SHA as soon as Step B prints it. Lock creation happens in session 1, before training, so this is possible.
  - (b) Remove the receipt back-fill (cells:556–559), or make it fail in full mode.
  - (c) Write `seed_stats.json` + `h4h5.json` + the stats-script SHAs + the SHA of each `eval/*.csv.gz` into a write-once `results/confirmatory_snapshot.json` *before* held-out scoring. Make the gate check that the snapshot exists and matches, and copy it into `heldout_results.json`.
  - (d) Either finish the formal review of `seed_stats.py` now, or state in the paper that any post-hoc correction to the stats code was made with held-out results known.
- **Confidence.** Verified in code. Exploitation needs deliberate action, so this is an integrity/evidence defect, not an accusation.

### M3. "Confirmatory" seeds replicate only training-trajectory noise on the same test sets used to form the hypotheses; the only fresh data has no decision rule (verified/design)
- **What.**
  - H1–H5 are tested on FF++ test / CDF / DFDC / DFDCP, the very sets on which seed 42 was inspected when the hypotheses, the ±1.5 pp TOST margin and the H5 0.85 threshold were chosen. The project memory says the eval-v1 arms all landed "within ~1 pp" of E0, so a ±1.5 margin was picked knowing the observed deltas.
  - The new seeds share the ImageNet init, zero head, SBI bank (bank_seed=7), teacher cache and test videos (log:72). The t-intervals (ss:125–139) contain only seed variance. Test-set sampling variance, and any test-set idiosyncrasy that produced the seed-42 pattern, is shared by every arm and seed and is invisible to the confirmatory test.
  - The hierarchical bootstrap that would capture it is secondary (ss:508–555).
  - The held-out sets are the only genuinely new data. Task 8 only says "report per-arm mean; change nothing after seeing", and `heldout_results.json` contains per-arm means/SD but no paired contrasts, CIs or decision rule (cells:1303–1312).
- **Why it matters.** A negative-results paper ("levers don't help") rests on equivalence claims. If the equivalence margin was tuned to seed-42 deltas on the same test sets, a reviewer can argue that the confirmatory TOST is not independent of the exploration. Seed replication protects against training-noise flukes, not against test-set-specific flukes.
- **Fix.**
  - (a) Log a justification for ±1.5 pp that does not depend on seed-42 results (for example, typical between-method gaps in DeepfakeBench Table 3, or 2× the bootstrap SE of a single-seed 3-OOD AUROC).
  - (b) Report the hierarchical bootstrap CI beside every TOST verdict in the main table, and state that verdicts are conditional on the fixed test sets.
  - (c) **Before the run**, pre-register a secondary held-out analysis: per-seed paired Δ (lever − E0) on WildDF, with the same ±1.5 TOST, and with DFD/DF40 descriptive only if flagged. Then the fresh data carries a pre-specified test instead of a post-hoc reading.
- **Confidence.** Verified (code + log). The "margin chosen after seeing ~1 pp deltas" point rests on the project memory and is suspected until the plan's design doc is checked.

### M4. The RES320 arm has a train/test preprocessing mismatch that can produce H3 by itself (verified mechanism)
- **What.**
  - Training/validation: frames are stored at 256 px (cells:252–281, `train_size=256`), then upsampled 256→320 on the GPU (`gpu_view`, cells:750–766, with `size=res`; val via `predict(..., size)` cells:780–784). The guide says it adds "no new detail" (cells:118, guide §2 table).
  - Test: every column is PIL-resized from the **native** frame straight to its own size (cells:1033–1039, 1079, 1089). If native crops are larger than 256 px, the RES320 model sees real high-frequency detail at test that it never saw in training. E0 sees a 224 downscale both times.
  - The eval cell prints the native sizes (cells:1088) but does not act on them.
- **Why it matters.** H3 asserts that RES320 − E0 < 0 OOD and > 0 on FF++. A test-only spectral shift specific to one arm is a confound that could produce either sign. It would be read as an "effect of resolution". The same mismatch affects checkpoint selection (val path ≠ test path).
- **Fix.** Before the run: either (i) score RES320 (and RES256 seed 42) through the training path (native → PIL 256 → GPU 320), or (ii) pre-register a second RES320 column scored that way as a sensitivity analysis. Report the native-size distribution per test set. Whichever path is primary must be logged before scoring.
- **Confidence.** The mechanism is verified in code. Its magnitude depends on native frame sizes (suspected > 256 for at least DFDC/CDF crops; check the printed `native_sizes`).

### M5. Late-crash paths on seed-42 legacy artefacts were never exercised by the dry run (verified paths; suspected trigger)
- **What.** The dry-run `RUN_PLAN` contains no seed 42 (cells:78–80). The following code is therefore untested end to end and runs *after* hours of GPU work:
  1. **Eval cell** (cells:1016–1021) unconditionally `torch.load`s `best.pt` **and** `final.pt` for all 8 seed-42 arms, even when their columns already exist. The seed-42 guard (cells:1005) only checks `completed.json`. A missing `final.pt` (for example for DEG/RES runs trained in the D5 notebook) crashes after ~8.5 h of training, on every subsequent Run all.
  2. **Metrics cell** `train_min={r['model']: r['train_min'] for r in TRAINED}` (cells:1400) raises `KeyError` if any legacy `completed.json` lacks `train_min`. The only test (`test_final_report.py:40`) writes a stub that *has* `train_min`.
  3. The metrics cell runs **after** the write-once held-out step (cells:1207–1208). A crash there means held-out is done, the bundle and `PAPER_RUN_COMPLETE.json` are never written, and the guide forbids the code edit needed to finish.
  4. Seed-42 `@final` legacy columns, `legacy_meta` and the seed-42 contrasts (cells:1046–1053, 1358–1365) are likewise only CPU-tested.
- **Fix.**
  - Add a pre-flight block in the setup cell. For every seed-42 arm, assert that `best.pt`, `final.pt` and `completed.json` exist and that `completed.json` has the keys used downstream. Check that the existing eval files have the expected seed-42 columns or that their checkpoints load.
  - Use `.get()` in cells:1400.
  - Run one more dry run that includes a fake seed-42 run with a legacy-shaped `completed.json`.
  - Consider moving metrics/efficiency *before* held-out scoring, so the write-once step is the last step that can fail.
- **Confidence.** The code paths are verified. Whether the Drive artefacts trigger them cannot be checked from here.

### M6. The pipeline-confound audit is neither sufficient nor specific, and leaves a forking path for DF40 (verified)
- **What.**
  1. DF40 fakes are DeepfakeBench face crops (`cdf/frames/...` from `DF40/<m>.zip`). DF40 reals are this project's own CDF extraction (cells:521–524). The audit checks only mean file bytes and pixel area (cells:440–456). It cannot detect differences in crop margin, alignment, colour handling or encoder history, all of which a CNN can exploit at equal file size and area: false negatives.
  2. For DFD, all frames come from the same FF++ zip and pipeline. The 0.81 dry-run bytes separability is more plausibly *content* (smoother blends compress better) than pipeline. The rule would demote a legitimately informative set: a false positive. The log itself says so (log:87).
  3. Per-method DF40 audits are computed (cells:540–543), but no rule says how they are used. After seeing scores, authors could report only "clean" DF40 methods. This is a textbook forking path.
  4. Net effect: with dry-run separabilities of 0.93 (DF40) and 0.81 (DFD), WildDF is very likely the only "clean" held-out set. The expensive DF40 pass (the largest share of the 2–4 h held-out budget) will produce secondary evidence only.
- **Fix (before locking).** Log that per-method DF40 flags are descriptive only, and that no DF40 method is included or excluded on their basis. Declare WildDF the primary held-out set now. For DF40, state in the paper that the comparison is real-pipeline vs fake-pipeline and that AUROC is an upper bound on detection. Optionally pre-register a crop-geometry check (face bounding-box ratio from the stored landmarks or a detector) as an additional exploratory audit.
- **Confidence.** Verified in code. The interpretation of DFD bytes as content is suspected.

## Minor Issues

1. **DF40 estimand does not match the locked rule.** The inventory rule says "AUROC per method + mean" (cells:371), and guide §9 says "Results are given per method and averaged". The code reports a *pooled* AUROC over all fakes (cells:1292), plus per-method values (cells:1295–1301). No mean over methods is computed, and `per_arm_confirmatory` uses the pooled value. This can be recovered from the saved per-method values, but fix it before the run (add a `DF40_mean_over_methods` entry and use it in `per_arm`). Verified.
2. **Teacher column exempt from the legacy check.** `h4h5_stats.check_provenance` skips the legacy test for `GenD_teacher` (h45:68, 70). The eval cell reuses an existing teacher column if one is present (cells:1072). If an eval-v1 file already holds a legacy teacher column, H4 silently uses an unverified teacher. Fix: require `meta['GenD_teacher']['weight_sha'] == TCFG['weight_sha']` and `decode == DECODE_TAG`. Suspected trigger, verified loophole.
3. **Teacher preprocessing at test is not the validated path.** Check (b) validates the train-cache path (256 → GPU bicubic 224; cells:935–957). At test the teacher receives PIL-bilinear 224 from the native frame, then a same-size bicubic pass (cells:1041, 638). H4's "teacher right" set depends on this unvalidated path. Fix: report teacher test AUROCs against published GenD numbers, or run check (b) on a test batch. Verified.
4. **Pairing assumption A2 is only nominal for SBI/BAKD.** ss:25–26 claims that same-seed arms share data order. `epoch_indices` returns a different-length index for SBI arms (cells:786–789), so `rng.shuffle` gives an unrelated order. `degrade_cpu` and `jpeg_cpu` also consume the RNG differently (cells:744–748, 804–818). The paired t remains valid but gains nothing from pairing. Correct the stated assumption; the real shared factor is the test set. Verified.
5. **AMP/GPU heterogeneity is not checked and is misrecorded.** `PROV_KEYS_MUST_MATCH = ("decode", "code_sha")` (ss:413): runs trained on T4 fp16 and A100 bf16 are mixed silently. A run resumed across GPUs records only the last session's `amp`/`gpu` (cells:906–907). Record per-epoch amp/gpu in `history.csv`, and report the mix. Verified.
6. **Resume ordering.** `best.pt` is copied to Drive (cells:898) before `last.pt` (cells:902). A disconnect in between leaves a `best.pt` from a trajectory that is then re-run nondeterministically (`cudnn.benchmark=True`, cells:55). `best` in `last.pt` then points to an earlier epoch than the weights in `best.pt`. Also, `last.pt` is unlinked before `completed.json` is written (cells:912–913), so a disconnect there retrains the whole run. Fix: save `last.pt` first, include the best state in it, and write `completed.json` before the unlink. Verified, low probability.
7. **Unpinned packages across sessions.** `%pip install ... mlflow scikit-learn` and torch are unpinned (cells:6). A new MLflow release with a schema migration would stop `mlflow.set_tracking_uri` on the Drive SQLite store at resume. scipy/sklearn drift changes the stats environment between sessions. Pin `mlflow`, `scikit-learn` and `scipy`, and record `pip freeze` in the bundle. Verified (pinning absent); trigger suspected.
8. **H5 selection overlap and protocol change.** The H5 probe uses the FF++ val reals that also selected the best-val checkpoint (cells:1130–1143 vs 896–898), and it uses the training/val GPU resize path, not the test path. The switch from D1's SBI to bank variant 0 changes the instrument on which the 0.85 threshold was set. It is logged as an "interpretation" (log:79) but is a measurement deviation. Re-label it as a deviation.
9. **Verdict wording.** H1 "refuted" rests on a point mean (ss:290–291). H3 "refuted" rests on non-significance at df = 2 (ss:398–399). H2 "refuted (for L)" can fire from any one of three uncorrected tests (ss:343–345). This matches the pre-registered text, but the paper should say "not supported" / "no evidence at α = .05" and report power. Verified.
10. **H1 reference is unverified.** The thresholds 82.77/73.57 (Guo 2024) are compared as constants with no uncertainty. The reference protocol (frames, DFDC subset, crop) is not yet checked, because Task 2 (ingest Guo 2024) is still open in the plan. Do Task 2 before writing H1 up.
11. **Three hard-coded copies of the confirmatory seed set.** `RUN_PLAN` (cells:70), `CONFIRM_SEEDS` (cells:1175), `CONFIRMATORY` (ss:72) and `SEEDS` (h45:22). Add one assertion in the stats cell that they agree.
12. **DFD leakage check is path-based.** cells:353–355 cannot fail by construction, since DFD paths contain `actors`/`DeepFakeDetection`. It says nothing about identity or source overlap. Guide §9's "guarantees" overstates it.
13. **Guide §10 points readers to `results/*`,** which is overwritten on every Run all (cells:1155–1162). Point readers to the hashed copies in `paper_results/`.
14. **Checkpoint selection on a saturated criterion.** FF++ val video AUROC is typically ≥ 0.99, so best-epoch choice among near-ties is nearly arbitrary. This is unbiased but inflates seed variance and so lowers TOST power. Report best-epoch and final-epoch spread per arm (descriptive). Not a defect.

## Editorial

- Guide §8, H2 row: add the fourth outcome the code can return, "harmful-not-equivalent" (ss:324–325).
- Guide §5 row 9d and the md cell (cells:1167) say "only scores when every hypothesis has a verdict". Add that verdicts are recomputed on each Run all (see M2).
- seed_stats.py still says that H4/H5 are in `diag_by_seed.json` (ss:7–8, 685, 738). The location changed (log:82). Update the strings, since they end up in `tables.md`.
- Guide §11: DFD is a single archive with no intra-archive resume (log:84). Say that a disconnect during DFD scoring loses the whole DFD pass, not "at most one epoch".

## Methodological Assessment (REFORMS + pre-registration)

| REFORMS / pre-reg item | Status | Note |
|---|---|---|
| Study goal & hypotheses fixed before data | Partial | Hypotheses formed after seed 42 on the same test sets (M3). Stated honestly in the plan. |
| Data provenance & splits | Good | Official FF++ split, identity manifests, `DATA_SIG`. Test frame lists deterministic. |
| Leakage (train/val/test/held-out) | Good / partial | No frame overlap. DFD/DF40 near-OOD acknowledged. DF40 reals are the CDF test reals already scored in the confirmatory evaluation (cells:521–524), so DF40 is half "seen". |
| Pre-specified model selection | Good | Best-val rule fixed and verified (cells:780–784, 896). Final epoch not used for confirmatory seeds. |
| Pre-specified analysis | Good for H1–H5 | Code matches the decision rules: H1 (ss:273–300), TOST (ss:303–349), Holm (ss:352–361), H4 (h45:112–122), H5 (h45:127–139). Held-out has no analysis rule (M3). |
| Uncertainty quantification | Partial | Seed-only t-CIs at df = 2–3. Test-set variance only in the secondary bootstrap. |
| Multiplicity | Partial | Holm for H3 only. H2 "refuted" not adjusted (Minor 9). |
| Computational reproducibility | Good / partial | Hashes, sidecars, MANIFEST. Unpinned packages; stats-script hash missing (M2, Minor 7). |
| Deviation log completeness | Fails as stated | M1. |
| Seed-42 isolation | Good | Excluded in ss:72, ss:109–110, h45:22, cells:1175. Verified. |

## Falsification Test

- **H1.** Falsifiable and correctly coded. Weakness: an external constant from an unverified protocol (Minor 10).
- **H2.** Falsifiable in both directions (beneficial / harmful-not-equivalent). With 3 SBI seeds (df = 2, t₀.₉₅ = 2.92), equivalence at ±1.5 needs a paired-Δ SD below about 0.9 pp when the mean is 0. "Inconclusive" is the most likely outcome, as the log predicts (log:72). The guard against writing "no effect" is in place (ss:329). The margin's justification is the weak point (M3).
- **H3.** Falsifiable. "Refuted" can arise from low power alone. For RES320, a preprocessing confound can produce either sign (M4), so a "confirmed" H3 would not cleanly support "resolution trades OOD for in-domain".
- **H4.** Falsifiable. The test-label EER makes it descriptive, as acknowledged. Teacher provenance and preprocessing are not verified (Minor 2–3).
- **H5.** A threshold on a point mean with no interval. Falsifiable but crude, and the instrument changed after the threshold was set (Minor 8).
- **Held-out.** No falsifiable claim is attached, so the held-out data cannot falsify anything as currently specified. This is the biggest gap between the plan's spirit ("generalisation limits") and its confirmatory machinery (M3).

## Overall recommendation (adversarial)

**Do not launch the one-shot run until M1, M2, M4 and M5 are fixed.** Each fix is a small code or log change, but none can be fixed after the run without breaking the "never edit / write-once" contract. Also pre-register now the held-out analysis rule and the DF40 per-method usage rule (M3, M6). Once those are in, the remaining issues are reporting issues that the paper can handle.
