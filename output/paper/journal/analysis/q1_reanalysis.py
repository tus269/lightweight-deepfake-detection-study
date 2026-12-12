#!/usr/bin/env python3
"""Reproducible Q1 journal statistical reanalyses built strictly from frozen local & cached Drive score files.

Computes and asserts exact consistency with existing frozen summaries:
  1. Crossed linear mixed-effects REML model:
       Y ~ arm + (1|seed) + (1|session) + (1|arm:session) + arm-specific session variance
       across matched-recipe sessions S1, S6, S7 (24 runs) and sensitivity adding S3 + S9 (34 runs),
       with parametric bootstrap (B=2000) for all variance components and ICC.
  2. Holm-Bonferroni and BH-FDR multiplicity adjustments for the 8-contrast post-hoc headline family.
  3. DF26 bit-rate & PNG-bytes confound-adjusted reanalysis:
       (a) OLS residualized macro AUROC (prob & logit; fit on reals and pooled)
       (b) Bit-rate caliper-matched paired AUROC (caliper 0.25 SD and 0.50 SD)
       (c) Checkpoint bit-rate reliance Spearman correlation (rho_bitrate) and paired delta rho (KD - E0).
  4. Within-session S6 & S7 held-out reconciliation (DFD, WildDeepfake) + collapsed-family BCa Spearman rank agreement.
  5. Video-pooling sensitivity (mean, median, top-25%, max) on registered S1 @best development scores.
  6. Exact ONNX CPU ratio decomposition (median of per-round ratios vs ratio of overall medians) & S1 3-seed E0 means.
"""
import csv
import gzip
import json
import math
import os
import pathlib
import sys
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy import optimize, stats

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[3]
WORK = ROOT / "work"
# local copy of the Drive score files (a7_eval/, df26_scores/); set DRIVE_CACHE to its folder
CACHE = pathlib.Path(os.environ.get("DRIVE_CACHE", "drive_cache"))
sys.path.insert(0, str(WORK / "BAKD_addendum11"))
import addendum11_stats as A11  # noqa: E402


def t90_ci(x):
    arr = np.asarray(x, dtype=float)
    n = len(arr)
    m = float(arr.mean())
    sd = float(arr.std(ddof=1))
    se = sd / math.sqrt(n)
    t_val = float(stats.t.ppf(0.95, n - 1))
    h = t_val * se
    p_two = float(2.0 * stats.t.sf(abs(m / se), n - 1)) if se > 0 else 1.0
    return {
        "n": int(n),
        "mean": m,
        "sd": sd,
        "se": se,
        "t_stat": float(m / se) if se > 0 else 0.0,
        "df": int(n - 1),
        "p_two_sided": p_two,
        "ci90": [m - h, m + h],
    }


def fast_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    pos = y_true == 1
    n1 = int(pos.sum())
    n0 = int((~pos).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    ranks = stats.rankdata(y_score)
    return float(100.0 * (ranks[pos].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


# ==============================================================================
# PART 1: Assemble S1, S3, S6, S7, S9 run-level E0/KD data & fit Crossed REML
# ==============================================================================
def build_run_table():
    a7_dir = CACHE / "a7_eval"
    # Read S1 & S6 video-level mean probabilities for E0 & KD from frozen frame CSVs
    cols_needed = (
        [f"{arm}#s{sd}@best" for arm in ("E0", "KD") for sd in (123, 456, 789, 2026)]
        + [f"{arm}#s{sd}@best" for arm in ("E0", "KD") for sd in (101, 202, 303, 404)]
    )
    ds_aucs: Dict[str, Dict[str, float]] = {}
    for ds in ("CelebDFv2", "DFDC", "DFDCP"):
        usecols = ["video", "label"] + cols_needed
        df = pd.read_csv(a7_dir / f"{ds}.csv.gz", usecols=usecols)
        vt = df.groupby(["video", "label"], as_index=False)[cols_needed].mean()
        y = vt["label"].to_numpy()
        ds_aucs[ds] = {c: fast_auc(y, vt[c].to_numpy()) for c in cols_needed}

    s6_abs = {}
    for c in cols_needed:
        s6_abs[c] = float(np.mean([ds_aucs[ds][c] for ds in ("CelebDFv2", "DFDC", "DFDCP")]))

    # Assert exact match to BAKD_eval/paper_results/video_auroc_per_checkpoint.csv & S6 addendum7_results.json
    with open(WORK / "BAKD_eval/paper_results/video_auroc_per_checkpoint.csv", newline="", encoding="utf-8") as f:
        s1_csv = {r["model"]: float(r["ood3"]) for r in csv.DictReader(f)}
    for sd in (123, 456, 789, 2026):
        for arm in ("E0", "KD"):
            k = f"{arm}#s{sd}@best"
            assert abs(s6_abs[k] - s1_csv[k]) < 0.015, f"Mismatch on {k}: {s6_abs[k]} vs {s1_csv[k]}"

    a7 = json.loads((WORK / "BAKD_addendum7/results/addendum7_results.json").read_text(encoding="utf-8"))
    for idx, sd in enumerate((101, 202, 303, 404)):
        diff_calc = s6_abs[f"KD#s{sd}@best"] - s6_abs[f"E0#s{sd}@best"]
        diff_frozen = a7["contrasts_3ood"]["KD - E0"]["new"]["per_seed"][idx]
        assert abs(diff_calc - diff_frozen) < 1e-4, f"S6 diff mismatch seed {sd}: {diff_calc} vs {diff_frozen}"

    # Extract S7 & S9 individual seed scores from frozen addendum8 & addendum10 outputs (matching Table S12)
    # Verify exact values from addendum8 & addendum10 or load from tables / per_seed!
    a8 = json.loads((WORK / "BAKD_addendum8/results/addendum8_results.json").read_text(encoding="utf-8"))
    a10 = json.loads((WORK / "BAKD_addendum10/results/addendum10_results.json").read_text(encoding="utf-8"))
    s3_res = json.loads((WORK / "BAKD_rerun42/results/rerun42_results.json").read_text(encoding="utf-8"))

    # S7 per-seed E0-W and KD-W: S1_E0 + (E0-W - E0), S1_KD + (KD-W - KD)
    s7_e0_deltas = a8["reproducibility_3ood"]["E0-W - E0 @best"]["per_seed"]
    s7_kd_deltas = a8["reproducibility_3ood"]["KD-W - KD @best"]["per_seed"]
    s9_e0_deltas = a10["session_drift_3ood"]["E0-S - E0"]["per_seed"]
    # KDL-G per seed = S9 E0-S + (KDL-G - E0-S)
    s9_kdlg_deltas = a10["contrasts_3ood"]["KDL-G - E0-S"]["per_seed"]

    runs = []
    # S1 (registered)
    for sd in (123, 456, 789, 2026):
        runs.append(dict(session="S1", seed=sd, arm="E0", kd=0, y=s6_abs[f"E0#s{sd}@best"], matched=True, recipe="full"))
        runs.append(dict(session="S1", seed=sd, arm="KD", kd=1, y=s6_abs[f"KD#s{sd}@best"], matched=True, recipe="full"))
    # S6 (new seeds)
    for sd in (101, 202, 303, 404):
        runs.append(dict(session="S6", seed=sd, arm="E0", kd=0, y=s6_abs[f"E0#s{sd}@best"], matched=True, recipe="full"))
        runs.append(dict(session="S6", seed=sd, arm="KD", kd=1, y=s6_abs[f"KD#s{sd}@best"], matched=True, recipe="full"))
    # S7 (matched rerun)
    for idx, sd in enumerate((123, 456, 789, 2026)):
        y_e0 = s6_abs[f"E0#s{sd}@best"] + s7_e0_deltas[idx]
        y_kd = s6_abs[f"KD#s{sd}@best"] + s7_kd_deltas[idx]
        assert abs((y_kd - y_e0) - a8["kd_gain_by_checkpoint_3ood"]["KD-W - E0-W @best"]["per_seed"][idx]) < 1e-4
        runs.append(dict(session="S7", seed=sd, arm="E0", kd=0, y=y_e0, matched=True, recipe="full"))
        runs.append(dict(session="S7", seed=sd, arm="KD", kd=1, y=y_kd, matched=True, recipe="full"))
    # S3 (seed 42 final code)
    t3 = {r["model"]: r["ood3"] for r in s3_res["table"]}
    runs.append(dict(session="S3", seed=42, arm="E0", kd=0, y=float(t3["E0-cur@best"]), matched=False, recipe="full"))
    runs.append(dict(session="S3", seed=42, arm="KD", kd=1, y=float(t3["KD-cur@best"]), matched=False, recipe="full"))
    # S9 (E0-S & KDL-G logit-only)
    for idx, sd in enumerate((123, 456, 789, 2026)):
        y_e0s = s6_abs[f"E0#s{sd}@best"] + s9_e0_deltas[idx]
        y_kdlg = y_e0s + s9_kdlg_deltas[idx]
        runs.append(dict(session="S9", seed=sd, arm="E0", kd=0, y=y_e0s, matched=False, recipe="logit"))
        runs.append(dict(session="S9", seed=sd, arm="KD", kd=1, y=y_kdlg, matched=False, recipe="logit"))

    df_runs = pd.DataFrame(runs)
    # Also compute exact 3-seed E0 means (seeds 123, 456, 789) for Table III footnote
    s1_e0_3seed = {}
    for ds_name in ("CelebDFv2", "DFDC", "DFDCP"):
        s1_e0_3seed[ds_name] = float(np.mean([ds_aucs[ds_name][f"E0#s{sd}@best"] for sd in (123, 456, 789)]))
    with open(WORK / "BAKD_eval/paper_results/video_auroc_per_checkpoint.csv", newline="", encoding="utf-8") as f:
        s1_rows = {r["model"]: r for r in csv.DictReader(f)}
    s1_e0_3seed["FFpp_test"] = float(np.mean([float(s1_rows[f"E0#s{sd}@best"]["FFpp_test"]) for sd in (123, 456, 789)]))
    s1_e0_3seed["ood3"] = float(np.mean([float(s1_rows[f"E0#s{sd}@best"]["ood3"]) for sd in (123, 456, 789)]))
    return df_runs, s1_e0_3seed


def _build_reml_mats(df: pd.DataFrame, arm_specific: bool = False):
    kd = df["kd"].to_numpy(dtype=float)
    n = len(kd)
    X = np.column_stack([np.ones(n), kd])
    seeds = sorted(df["seed"].unique())
    sess = sorted(df["session"].unique())
    Z_seed = np.zeros((n, len(seeds)))
    for i, s in enumerate(df["seed"]):
        Z_seed[i, seeds.index(s)] = 1.0
    Z_sess = np.zeros((n, len(sess)))
    for i, s in enumerate(df["session"]):
        Z_sess[i, sess.index(s)] = 1.0
    K_seed = Z_seed @ Z_seed.T
    if not arm_specific:
        pairs = sorted({(a, s) for a, s in zip(df["arm"], df["session"])})
        Z_int = np.zeros((n, len(pairs)))
        for i, (a, s) in enumerate(zip(df["arm"], df["session"])):
            Z_int[i, pairs.index((a, s))] = 1.0
        Mats = [K_seed, Z_sess @ Z_sess.T, Z_int @ Z_int.T]
    else:
        Z_s0 = Z_sess * (1.0 - kd)[:, None]
        Z_s1 = Z_sess * kd[:, None]
        Mats = [K_seed, Z_s0 @ Z_s0.T, Z_s1 @ Z_s1.T]
    return X, Mats, len(seeds), len(sess)


def _solve_reml_vec(y: np.ndarray, X: np.ndarray, Mats: list, inits=None):
    n = len(y)
    def nll_reml(log_v):
        vs = np.exp(np.clip(log_v, -22.0, 8.0))
        V = vs[-1] * np.eye(n)
        for j, K in enumerate(Mats):
            V = V + vs[j] * K
        sign, logdet_V = np.linalg.slogdet(V)
        if sign <= 0:
            return 1e12
        Vi_X = np.linalg.solve(V, X)
        Xt_Vi_X = X.T @ Vi_X
        s2, logdet_X = np.linalg.slogdet(Xt_Vi_X)
        if s2 <= 0:
            return 1e12
        beta = np.linalg.solve(Xt_Vi_X, Vi_X.T @ y)
        r = y - X @ beta
        Vi_r = np.linalg.solve(V, r)
        return 0.5 * (logdet_V + logdet_X + float(r.T @ Vi_r))

    if inits is None:
        inits = [[0.0, 0.0, 0.0, 0.0], [-4.0, 0.5, -1.0, 0.0], [0.2, -4.0, 0.5, -0.2], [-2.0, -2.0, -2.0, 0.5]]
    bounds = [(-22.0, 8.0)] * (len(Mats) + 1)
    best_res = None
    for x0 in inits:
        res = optimize.minimize(nll_reml, x0, method="L-BFGS-B", bounds=bounds)
        if best_res is None or res.fun < best_res.fun:
            best_res = res
    vs = [0.0 if v < 1e-8 else float(v) for v in np.exp(np.clip(best_res.x, -22.0, 8.0))]
    V = vs[-1] * np.eye(n)
    for j, K in enumerate(Mats):
        V = V + vs[j] * K
    Vi_X = np.linalg.solve(V, X)
    cov_beta = np.linalg.inv(X.T @ Vi_X)
    beta = cov_beta @ (Vi_X.T @ y)
    return best_res.x, vs, beta, cov_beta, V, best_res.fun


def fit_crossed_reml(df: pd.DataFrame, arm_specific: bool = False):
    """Exact Gaussian REML for crossed mixed-effects model."""
    y = df["y"].to_numpy(dtype=float)
    X, Mats, n_seeds, n_sess = _build_reml_mats(df, arm_specific=arm_specific)
    opt_x, vs, beta, cov_beta, V, fun = _solve_reml_vec(y, X, Mats)
    se_beta = np.sqrt(np.diag(cov_beta))

    if not arm_specific:
        s_seed, s_sess, s_int, s_eps = [math.sqrt(v) for v in vs]
        v_tot_diff = vs[2] + vs[3]
        icc_diff = vs[2] / v_tot_diff if v_tot_diff > 0 else 0.0
        df_s = n_sess - 1
        t90 = float(stats.t.ppf(0.95, df_s))
        t95 = float(stats.t.ppf(0.975, df_s))
        return {
            "n_runs": int(len(y)),
            "n_sessions": int(n_sess),
            "n_seeds": int(n_seeds),
            "mu": float(beta[0]),
            "beta_kd": float(beta[1]),
            "se_beta_kd": float(se_beta[1]),
            "t_ci90_df_sess": [float(beta[1] - t90 * se_beta[1]), float(beta[1] + t90 * se_beta[1])],
            "t_ci95_df_sess": [float(beta[1] - t95 * se_beta[1]), float(beta[1] + t95 * se_beta[1])],
            "sigma_seed": s_seed,
            "sigma_session": s_sess,
            "sigma_arm_x_session": s_int,
            "sigma_resid": s_eps,
            "var_seed": vs[0],
            "var_session": vs[1],
            "var_arm_x_session": vs[2],
            "var_resid": vs[3],
            "contrast_icc_session": float(icc_diff),
            "reml_nll": float(fun),
            "_V": V,
            "_X": X,
            "_beta": beta,
            "_opt_x": opt_x,
            "_Mats": Mats,
        }
    else:
        return {
            "n_runs": int(len(y)),
            "mu": float(beta[0]),
            "beta_kd": float(beta[1]),
            "se_beta_kd": float(se_beta[1]),
            "sigma_seed": math.sqrt(vs[0]),
            "sigma_session_E0": math.sqrt(vs[1]),
            "sigma_session_KD": math.sqrt(vs[2]),
            "sigma_resid": math.sqrt(vs[3]),
            "reml_nll": float(fun),
        }


def param_boot_reml(df: pd.DataFrame, fit0: dict, B: int = 2000, seed: int = 20261209):
    rng = np.random.default_rng(seed)
    L = np.linalg.cholesky(fit0["_V"])
    X, Mats, beta = fit0["_X"], fit0["_Mats"], fit0["_beta"]
    mean_y = X @ beta
    inits = [fit0["_opt_x"], [0.0, 0.0, 0.0, 0.0]]
    betas, s_seed, s_sess, s_int, s_eps, iccs = [], [], [], [], [], []
    for _ in range(B):
        yb = mean_y + L @ rng.standard_normal(len(mean_y))
        _, vs, b, _, _, _ = _solve_reml_vec(yb, X, Mats, inits=inits)
        betas.append(float(b[1]))
        s_seed.append(math.sqrt(vs[0]))
        s_sess.append(math.sqrt(vs[1]))
        s_int.append(math.sqrt(vs[2]))
        s_eps.append(math.sqrt(vs[3]))
        vtd = vs[2] + vs[3]
        iccs.append(vs[2] / vtd if vtd > 0 else 0.0)
    pct = lambda a: {
        "mean": float(np.mean(a)),
        "median": float(np.median(a)),
        "ci90": [float(np.percentile(a, 5)), float(np.percentile(a, 95))],
        "ci95": [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))],
    }
    return {
        "B": B,
        "beta_kd": pct(betas),
        "sigma_seed": pct(s_seed),
        "sigma_session": pct(s_sess),
        "sigma_arm_x_session": pct(s_int),
        "sigma_resid": pct(s_eps),
        "contrast_icc_session": pct(iccs),
    }


# ==============================================================================
# PART 2: Holm-Bonferroni & BH-FDR for the 8-contrast post-hoc headline family
# ==============================================================================
def compute_headline_multiplicity():
    a7 = json.loads((WORK / "BAKD_addendum7/results/addendum7_results.json").read_text(encoding="utf-8"))
    a8 = json.loads((WORK / "BAKD_addendum8/results/addendum8_results.json").read_text(encoding="utf-8"))
    a10 = json.loads((WORK / "BAKD_addendum10/results/addendum10_results.json").read_text(encoding="utf-8"))
    a11 = json.loads((WORK / "BAKD_addendum11/results/addendum11_results.json").read_text(encoding="utf-8"))
    ra = json.loads((WORK / "BAKD_reanalysis/results/reanalysis_results.json").read_text(encoding="utf-8"))

    # Collect per-unit paired vectors for the 8 post-hoc headline claims
    # 1. S6 matched-recipe KD - E0 (4 new seeds)
    s6_d = a7["contrasts_3ood"]["KD - E0"]["new"]["per_seed"]
    # 2. S7 matched-recipe KD - E0 (4 rerun seeds)
    s7_d = a8["kd_gain_by_checkpoint_3ood"]["KD-W - E0-W @best"]["per_seed"]
    # 3. 3-session pooled KD - E0 (3 session means)
    s1_d = a7["contrasts_3ood"]["KD - E0"]["confirmatory"]["per_seed"]
    sess3_d = [float(np.mean(s1_d)), float(np.mean(s6_d)), float(np.mean(s7_d))]
    # 4. Baseline shift avg(S7, S9) - S1 (4 confirmatory seeds)
    s7_shift = np.asarray(a8["reproducibility_3ood"]["E0-W - E0 @best"]["per_seed"])
    s9_shift = np.asarray(a10["session_drift_3ood"]["E0-S - E0"]["per_seed"])
    base_shift_d = (0.5 * (s7_shift + s9_shift)).tolist()
    # 5. S9 within-session GenD logit KD (KDL-G - E0-S)
    kdlg_d = a10["contrasts_3ood"]["KDL-G - E0-S"]["per_seed"]
    # 6. S9 within-session FA logit KD (KDL-FA - E0-S)
    kdlfa_d = a10["contrasts_3ood"]["KDL-FA - E0-S"]["per_seed"]
    # 7. S1 KD - E0 3-OOD ECE reduction (per seed)
    kd_best = ra["contrasts"]["best"]["KD - E0"]
    if "3-OOD" in kd_best:
        ece_s1 = kd_best["3-OOD"]["ECE"]["per_seed"]
    else:
        ece_s1 = [
            float(np.mean([kd_best[ds]["ECE"]["per_seed"][i] for ds in ("CelebDFv2", "DFDC", "DFDCP")]))
            for i in range(4)
        ]
    # 8. DF26 8-seed KD - E0 macro AUROC
    df26_8_d = a11["contrasts"]["KD - E0 (8 seeds)"]["per_seed"]

    family = [
        ("S6 matched rerun (new seeds, 3-OOD)", "4 seeds", s6_d),
        ("S7 matched rerun (orig. seeds, 3-OOD)", "4 seeds", s7_d),
        ("3-session mean KD - E0 (3-OOD)", "3 sessions", sess3_d),
        ("Baseline shift avg(S7,S9) - S1 (3-OOD)", "4 seeds", base_shift_d),
        ("S9 GenD logit KD - E0-S (3-OOD)", "4 seeds", kdlg_d),
        ("S9 FA logit KD - E0-S (3-OOD)", "4 seeds", kdlfa_d),
        ("S1 KD - E0 ECE reduction (3-OOD)", "4 seeds", ece_s1),
        ("DF26 8-seed KD - E0 macro AUROC", "8 seeds", df26_8_d),
    ]
    rows = [dict(name=n, unit=u, **t90_ci(d)) for n, u, d in family]
    m = len(rows)
    # Holm-Bonferroni step-down adjusted p-values
    order = sorted(range(m), key=lambda i: rows[i]["p_two_sided"])
    prev_p = 0.0
    for rank, idx in enumerate(order):
        adj = min(1.0, max(prev_p, (m - rank) * rows[idx]["p_two_sided"]))
        rows[idx]["p_holm"] = float(adj)
        prev_p = adj
    # BH-FDR step-up adjusted q-values
    prev_q = 1.0
    for rank in range(m - 1, -1, -1):
        idx = order[rank]
        q = min(1.0, prev_q, (m / (rank + 1)) * rows[idx]["p_two_sided"])
        rows[idx]["q_fdr"] = float(q)
        prev_q = q
    return rows


# ==============================================================================
# PART 3: DF26 Bit-Rate & PNG-Bytes Confound-Adjusted Reanalysis
# ==============================================================================
def compute_df26_confound_adjusted():
    lock = json.loads((WORK / "BAKD_addendum11/results/df26_lock.json").read_text(encoding="utf-8"))
    a11_res = json.loads((WORK / "BAKD_addendum11/results/addendum11_results.json").read_text(encoding="utf-8"))
    aud_frozen = json.loads((WORK / "BAKD_addendum11/results/df26_audit.json").read_text(encoding="utf-8"))

    vs = [v for v in lock["videos"] if not v["excluded"]]
    rows = []
    for v in vs:
        br = v["bytes"] / (v["n_frames"] / v["fps"]) if v["fps"] > 0 and v["n_frames"] > 0 else float("nan")
        png = float(np.mean(v["png_bytes"]))
        box = float(np.mean([max(b[2] - b[0], b[3] - b[1]) for b in v["boxes"]]))
        rows.append(dict(
            video=v["key"], label=v["label"], scenario=v["scenario"], generator=v["generator"],
            bitrate=br, png_bytes=png, box_side=box,
            log_br=math.log1p(br), log_png=math.log1p(png),
        ))
    meta_df = pd.DataFrame(rows)

    # Reconstruct exact video-level frame-averaged probabilities from g00..g05.csv.gz
    shards = sorted((CACHE / "df26_scores").glob("g*.csv.gz"))
    frame_meta = pd.DataFrame([
        dict(member=f'{v["key"]}/{j:02d}.png', video=v["key"])
        for v in vs for j in range(len(v["indices"]))
    ])
    score_parts = []
    for sp in shards:
        df_s = pd.read_csv(sp)
        assert list(df_s["member"]) == list(frame_meta["member"]), f"Member order mismatch in {sp.name}"
        score_parts.append(df_s.drop(columns=["member"]))
    FR = pd.concat([frame_meta] + score_parts, axis=1)
    VT_scores = FR.groupby("video", as_index=False).mean(numeric_only=True)
    VT = meta_df.merge(VT_scores, on="video", how="inner")
    assert len(VT) == len(vs) == a11_res["videos"]

    # Assert exact match against addendum11_results.json and df26_audit.json!
    sub = A11.subsets(VT)
    ckpt_cols = [c for c in VT.columns if "#s" in c or c in ("GenD_teacher", "FA_teacher")]
    pc = A11.per_checkpoint(VT, ckpt_cols, sub)
    assert abs(pc["GenD_teacher"]["macro"] - a11_res["teachers"]["GenD_teacher"]["macro"]) < 1e-3
    assert abs(pc["FA_teacher"]["macro"] - a11_res["teachers"]["FA_teacher"]["macro"]) < 1e-3
    e0_8 = [pc[f"E0#s{s}@best"]["macro"] for s in A11.SEEDS8]
    kd_8 = [pc[f"KD#s{s}@best"]["macro"] for s in A11.SEEDS8]
    assert abs(np.mean(np.array(kd_8) - np.array(e0_8)) - a11_res["contrasts"]["KD - E0 (8 seeds)"]["mean"]) < 1e-3
    # Assert audit separability reproduction
    br_auc = fast_auc(VT["label"].to_numpy(), VT["bitrate"].to_numpy())
    assert abs(max(br_auc, 100 - br_auc) / 100.0 - aud_frozen["pooled"]["bitrate"]["sep"]) < 1e-3

    # Helper: compute macro AUROC on a score matrix under residualization or caliper matching
    def eval_residualized(fit_on: str, use_logit: bool):
        gen_res = {c: {} for c in ckpt_cols}
        for g, (f_idx, r_idx) in sub.items():
            idx = np.concatenate([f_idx, r_idx])
            y_sub = VT.loc[idx, "label"].to_numpy()
            X_sub = np.column_stack([np.ones(len(idx)), VT.loc[idx, "log_br"].to_numpy(), VT.loc[idx, "log_png"].to_numpy()])
            fit_mask = (y_sub == 0) if fit_on == "reals" else np.ones(len(idx), dtype=bool)
            Xf = X_sub[fit_mask]
            # Project onto column space of Xf via lstsq
            pinv_X = np.linalg.pinv(Xf)
            for c in ckpt_cols:
                s = VT.loc[idx, c].to_numpy(dtype=float)
                if use_logit:
                    s_c = np.clip(s, 1e-5, 1.0 - 1e-5)
                    s_t = np.log(s_c / (1.0 - s_c))
                else:
                    s_t = s
                beta = pinv_X @ s_t[fit_mask]
                resid = s_t - X_sub @ beta
                gen_res[c][g] = fast_auc(y_sub, resid)
        return {c: float(np.mean(list(gen_res[c].values()))) for c in ckpt_cols}

    resid_reals_prob = eval_residualized("reals", False)
    resid_reals_logit = eval_residualized("reals", True)
    resid_pool_prob = eval_residualized("pooled", False)
    resid_pool_logit = eval_residualized("pooled", True)

    # Caliper 1-to-1 nearest-neighbor matching on standardized log_br within each generator subset
    def eval_caliper(caliper_sd: float):
        matched_subsets = {}
        pair_counts = {}
        for g, (f_idx, r_idx) in sub.items():
            br_f = VT.loc[f_idx, "log_br"].to_numpy()
            br_r = VT.loc[r_idx, "log_br"].to_numpy()
            sd_all = float(np.std(np.concatenate([br_f, br_r]), ddof=1))
            cal = caliper_sd * sd_all
            used_r = set()
            m_f, m_r = [], []
            # Greedy order sorted by extreme distance to maximize match count conservatively
            dists = []
            for ii, fi in enumerate(f_idx):
                diff = np.abs(br_r - br_f[ii])
                order_r = np.argsort(diff)
                dists.append((diff[order_r[0]], ii, fi, order_r))
            dists.sort(key=lambda x: x[0])
            for _, ii, fi, order_r in dists:
                for rj_pos in order_r:
                    rj = r_idx[rj_pos]
                    if rj not in used_r and abs(br_f[ii] - VT.loc[rj, "log_br"]) <= cal:
                        used_r.add(rj)
                        m_f.append(fi)
                        m_r.append(rj)
                        break
            pair_counts[g] = int(len(m_f))
            if len(m_f) >= 15:
                matched_subsets[g] = (np.array(m_f, dtype=int), np.array(m_r, dtype=int))
        # Compute macro AUROC across matchable generators (>=15 pairs)
        macro_m = {}
        for c in ckpt_cols:
            vals = []
            for g, (mf, mr) in matched_subsets.items():
                idx = np.concatenate([mf, mr])
                y_sub = np.concatenate([np.ones(len(mf)), np.zeros(len(mr))])
                vals.append(fast_auc(y_sub, VT.loc[idx, c].to_numpy(dtype=float)))
            macro_m[c] = float(np.mean(vals)) if vals else float("nan")
        return pair_counts, sorted(matched_subsets), macro_m

    pairs_025, matchable_025, cal_025 = eval_caliper(0.25)
    pairs_050, matchable_050, cal_050 = eval_caliper(0.50)

    # Bit-rate correlation rho_bitrate per checkpoint (reals, fakes, pooled)
    rho_br = {}
    br_vals = VT["log_br"].to_numpy()
    png_vals = VT["log_png"].to_numpy()
    y_all = VT["label"].to_numpy()
    for c in ckpt_cols:
        s = VT[c].to_numpy(dtype=float)
        rho_br[c] = {
            "pooled_br": float(stats.spearmanr(s, br_vals)[0]),
            "reals_br": float(stats.spearmanr(s[y_all == 0], br_vals[y_all == 0])[0]),
            "fakes_br": float(stats.spearmanr(s[y_all == 1], br_vals[y_all == 1])[0]),
            "pooled_png": float(stats.spearmanr(s, png_vals)[0]),
        }

    # Summarize key contrasts across raw, residualized, matched, and rho_bitrate
    def paired_dict(score_map, a, b, seeds):
        diffs = [score_map[f"{a}#s{s}@best"] - score_map[f"{b}#s{s}@best"] for s in seeds]
        return {
            "a_mean": float(np.mean([score_map[f"{a}#s{s}@best"] for s in seeds])),
            "b_mean": float(np.mean([score_map[f"{b}#s{s}@best"] for s in seeds])),
            **t90_ci(diffs),
        }

    raw_macro = {c: pc[c]["macro"] for c in ckpt_cols}
    delta_rho_kd8 = t90_ci([rho_br[f"KD#s{s}@best"]["pooled_br"] - rho_br[f"E0#s{s}@best"]["pooled_br"] for s in A11.SEEDS8])
    delta_rho_kd8_reals = t90_ci([rho_br[f"KD#s{s}@best"]["reals_br"] - rho_br[f"E0#s{s}@best"]["reals_br"] for s in A11.SEEDS8])
    delta_rho_kd8_fakes = t90_ci([rho_br[f"KD#s{s}@best"]["fakes_br"] - rho_br[f"E0#s{s}@best"]["fakes_br"] for s in A11.SEEDS8])

    summary = {}
    for label, a, b, seeds in [
        ("KD - E0 (8s)", "KD", "E0", A11.SEEDS8),
        ("KD - E0 (4s)", "KD", "E0", A11.SEEDS4),
        ("BAKD - E0 (8s)", "BAKD", "E0", A11.SEEDS8),
        ("EffB0-KD - EffB0 (4s)", "EffB0-KD", "EffB0", A11.SEEDS4),
        ("MNV3-KD - MNV3 (4s)", "MNV3-KD", "MNV3", A11.SEEDS4),
        ("KDL-G - E0-S (4s)", "KDL-G", "E0-S", A11.SEEDS4),
        ("KDL-FA - E0-S (4s)", "KDL-FA", "E0-S", A11.SEEDS4),
    ]:
        summary[label] = {
            "raw": paired_dict(raw_macro, a, b, seeds),
            "resid_reals_prob": paired_dict(resid_reals_prob, a, b, seeds),
            "resid_reals_logit": paired_dict(resid_reals_logit, a, b, seeds),
            "resid_pool_prob": paired_dict(resid_pool_prob, a, b, seeds),
            "resid_pool_logit": paired_dict(resid_pool_logit, a, b, seeds),
            "caliper_025": paired_dict(cal_025, a, b, seeds),
            "caliper_050": paired_dict(cal_050, a, b, seeds),
        }

    teachers_adj = {
        t: {
            "raw": raw_macro[t],
            "resid_reals_prob": resid_reals_prob[t],
            "resid_reals_logit": resid_reals_logit[t],
            "caliper_025": cal_025[t],
            "rho_br": rho_br[t],
        }
        for t in ("GenD_teacher", "FA_teacher")
    }

    return {
        "caliper_025_pairs": pairs_025,
        "caliper_025_matchable_generators": matchable_025,
        "caliper_050_pairs": pairs_050,
        "caliper_050_matchable_generators": matchable_050,
        "contrasts": summary,
        "teachers": teachers_adj,
        "bitrate_corr": {
            "E0_8s_pooled_mean": float(np.mean([rho_br[f"E0#s{s}@best"]["pooled_br"] for s in A11.SEEDS8])),
            "KD_8s_pooled_mean": float(np.mean([rho_br[f"KD#s{s}@best"]["pooled_br"] for s in A11.SEEDS8])),
            "E0_8s_reals_mean": float(np.mean([rho_br[f"E0#s{s}@best"]["reals_br"] for s in A11.SEEDS8])),
            "KD_8s_reals_mean": float(np.mean([rho_br[f"KD#s{s}@best"]["reals_br"] for s in A11.SEEDS8])),
            "E0_8s_fakes_mean": float(np.mean([rho_br[f"E0#s{s}@best"]["fakes_br"] for s in A11.SEEDS8])),
            "KD_8s_fakes_mean": float(np.mean([rho_br[f"KD#s{s}@best"]["fakes_br"] for s in A11.SEEDS8])),
            "delta_KD_minus_E0_pooled": delta_rho_kd8,
            "delta_KD_minus_E0_reals": delta_rho_kd8_reals,
            "delta_KD_minus_E0_fakes": delta_rho_kd8_fakes,
        },
        "audit_table": aud_frozen["generators"],
    }


# ==============================================================================
# PART 4: S6/S7 Held-out Within-Session & Collapsed-Family BCa Spearman
# ==============================================================================
def compute_cohort_checks():
    a7 = json.loads((WORK / "BAKD_addendum7/results/addendum7_results.json").read_text(encoding="utf-8"))
    a8 = json.loads((WORK / "BAKD_addendum8/results/addendum8_results.json").read_text(encoding="utf-8"))
    add = json.loads((WORK / "BAKD_addendum/results/addendum_results.json").read_text(encoding="utf-8"))
    held = json.loads((WORK / "BAKD_eval/paper_results/heldout_results.json").read_text(encoding="utf-8"))
    uadfv = json.loads((WORK / "BAKD_addendum3/results/fresh_results.json").read_text(encoding="utf-8"))

    # Within-session DFD & WildDeepfake contrasts for S6 and S7
    within_heldout = {
        "S6_DFD_KD_minus_E0": a7["heldout"]["DFD"]["KD - E0"]["new"],
        "S6_WildDF_KD_minus_E0": a7["heldout"]["WildDF"]["KD - E0"]["new"],
        "S7_DFD_KDW_minus_E0W": a8["heldout"]["DFD"]["KD-W - E0-W @best"],
        "S7_WildDF_KDW_minus_E0W": a8["heldout"]["WildDF"]["KD-W - E0-W @best"],
        "S7_DFD_means": a8["heldout"]["DFD"]["mean_auroc"],
        "S7_WildDF_means": a8["heldout"]["WildDF"]["mean_auroc"],
    }

    # Collapsed-family Spearman rho with BCa 90% bootstrap CI (merging near-replicate KD variants)
    a3 = add["auc_3ood"]
    SEEDS = [123, 456, 789, 2026]
    # 7 distinct MNV4-S mechanism families (merging KD, KD-logit, KD-nogate -> KD_logit_group)
    families_7 = {
        "SBI": ["SBI"],
        "KD_logit_group": ["KD", "KD-logit", "KD-nogate"],
        "KD_feat": ["KD-feat"],
        "BAKD": ["BAKD"],
        "DEG": ["DEG"],
        "RES320": ["RES320"],
        "LS": ["LS"],
    }
    # 9 non-redundant families adding EffB0 & EffB0-KD
    families_9 = {**families_7, "EffB0": ["EffB0"], "EffB0_KD": ["EffB0-KD"]}

    def get_vec_dev(arms):
        return np.mean([[a3[f"{a}#s{s}@best"] - a3[f"E0#s{s}@best"] for s in SEEDS] for a in arms], axis=0)

    def get_vec_coh(ds, arms):
        mats = []
        for a in arms:
            if ds == "UADFV":
                mats.append(uadfv["contrasts"][f"{a} - E0"]["per_seed"])
            elif a == "BAKD":
                mats.append(held["paired_vs_E0"]["BAKD"][ds]["per_seed_pp"])
            else:
                mats.append(add["heldout"][ds][a]["per_seed"])
        return np.mean(mats, axis=0)

    def bca_spearman(x_mat, y_mat, B=4000, seed=20261209):
        # x_mat, y_mat shape (k_groups, 4)
        k = len(x_mat)
        x_obs = x_mat.mean(axis=1)
        y_obs = y_mat.mean(axis=1)
        rho_obs = float(stats.spearmanr(x_obs, y_obs)[0])
        rng = np.random.default_rng(seed)
        boots = np.empty(B)
        for b in range(B):
            xb = np.empty(k)
            yb = np.empty(k)
            for j in range(k):
                idx = rng.integers(0, 4, 4)
                xb[j] = x_mat[j, idx].mean()
                yb[j] = y_mat[j, idx].mean()
            r = stats.spearmanr(xb, yb)[0]
            boots[b] = r if np.isfinite(r) else rho_obs
        # BCa bias-correction z0 and jackknife acceleration a
        prop = np.clip(np.mean(boots < rho_obs), 1e-4, 1 - 1e-4)
        z0 = float(stats.norm.ppf(prop))
        # Seed-level jackknife over the 4 shared seeds
        jk = np.array([
            float(stats.spearmanr(np.delete(x_mat, i, axis=1).mean(1), np.delete(y_mat, i, axis=1).mean(1))[0])
            for i in range(4)
        ])
        jk_mean = jk.mean()
        diff = jk_mean - jk
        denom = 6.0 * np.sum(diff ** 2) ** 1.5
        acc = float(np.sum(diff ** 3) / denom) if denom > 1e-12 else 0.0

        def adj_q(alpha):
            z_a = float(stats.norm.ppf(alpha))
            num = z0 + z_a
            u = z0 + num / max(1e-6, 1.0 - acc * num)
            return float(stats.norm.cdf(u))

        lo_q, hi_q = adj_q(0.05), adj_q(0.95)
        return {
            "n_groups": int(k),
            "rho": rho_obs,
            "perc_ci90": [float(np.percentile(boots, 5)), float(np.percentile(boots, 95))],
            "bca_ci90": [float(np.quantile(boots, lo_q)), float(np.quantile(boots, hi_q))],
        }

    rank_out = {}
    all_11 = {a: [a] for a in ["SBI", "KD", "BAKD", "DEG", "RES320", "KD-logit", "KD-feat", "KD-nogate", "LS", "EffB0", "EffB0-KD"]}
    for ds in ("DFD", "WildDF", "UADFV"):
        rank_out[ds] = {}
        for tag, fams in [("all_11", all_11), ("collapsed_9", families_9), ("collapsed_7_mnv4", families_7)]:
            xm = np.stack([get_vec_dev(arms) for arms in fams.values()])
            ym = np.stack([get_vec_coh(ds, arms) for arms in fams.values()])
            rank_out[ds][tag] = bca_spearman(xm, ym)
    return {"within_session_heldout": within_heldout, "collapsed_rank_agreement": rank_out}


# ==============================================================================
# PART 5: Video-Pooling Sensitivity on Registered S1 @best Development Scores
# ==============================================================================
def compute_pooling_sensitivity():
    a7_dir = CACHE / "a7_eval"
    arms = ["E0", "KD", "BAKD"]
    seeds = [123, 456, 789, 2026]
    cols = [f"{a}#s{s}@best" for a in arms for s in seeds]
    usecols = ["video", "label"] + cols

    pool_res = {rule: {c: {} for c in cols} for rule in ("mean", "median", "top25", "max")}
    for ds in ("CelebDFv2", "DFDC", "DFDCP"):
        df = pd.read_csv(a7_dir / f"{ds}.csv.gz", usecols=usecols)
        grp = df.groupby(["video", "label"], sort=False)
        labels = grp["label"].first().to_numpy()
        # Extract per-video numpy arrays cleanly for fast multi-rule aggregation
        for c in cols:
            arrs = [v.to_numpy(dtype=float) for _, v in grp[c]]
            s_mean = np.array([a.mean() for a in arrs])
            s_med = np.array([np.median(a) for a in arrs])
            s_top = np.array([np.sort(a)[-max(1, math.ceil(0.25 * len(a))):].mean() for a in arrs])
            s_max = np.array([a.max() for a in arrs])
            pool_res["mean"][c][ds] = fast_auc(labels, s_mean)
            pool_res["median"][c][ds] = fast_auc(labels, s_med)
            pool_res["top25"][c][ds] = fast_auc(labels, s_top)
            pool_res["max"][c][ds] = fast_auc(labels, s_max)

    out = {}
    for rule in ("mean", "median", "top25", "max"):
        ood3 = {c: float(np.mean([pool_res[rule][c][ds] for ds in ("CelebDFv2", "DFDC", "DFDCP")])) for c in cols}
        kd_d = [ood3[f"KD#s{s}@best"] - ood3[f"E0#s{s}@best"] for s in seeds]
        bakd_d = [ood3[f"BAKD#s{s}@best"] - ood3[f"E0#s{s}@best"] for s in seeds]
        out[rule] = {
            "E0_3ood": float(np.mean([ood3[f"E0#s{s}@best"] for s in seeds])),
            "KD_3ood": float(np.mean([ood3[f"KD#s{s}@best"] for s in seeds])),
            "BAKD_3ood": float(np.mean([ood3[f"BAKD#s{s}@best"] for s in seeds])),
            "KD_minus_E0": t90_ci(kd_d),
            "BAKD_minus_E0": t90_ci(bakd_d),
        }
    return out


# ==============================================================================
# PART 6: Exact ONNX Ratio Reconciliation
# ==============================================================================
def verify_latency_ratios():
    files = sorted((WORK / "BAKD_addendum3/results").glob("latency_results_*.json"))
    out = {}
    for p in files:
        d = json.loads(p.read_text(encoding="utf-8"))
        res = d["results"]
        mnv4 = res["MobileNetV4-Conv-Small @224 | onnxruntime-cpu"]["median_ms"]
        effb0 = res["EfficientNet-b0 @224 | onnxruntime-cpu"]["median_ms"]
        per_round_med = d["ratio_effb0_over_mnv4_224"]["onnxruntime-cpu"]["median"]
        out[p.name] = {
            "mnv4_224_onnx_ms": mnv4,
            "effb0_224_onnx_ms": effb0,
            "ratio_of_medians": float(effb0 / mnv4),
            "median_of_per_round_ratios": float(per_round_med),
            "per_round_ratios": [round(x, 2) for x in d["ratio_effb0_over_mnv4_224"]["onnxruntime-cpu"]["per_round"]],
        }
    return out


def main():
    print("[1/6] Assembling S1/S3/S6/S7/S9 run table and fitting Crossed REML...")
    df_runs, s1_e0_3seed = build_run_table()
    df_matched = df_runs[df_runs["matched"]].copy()

    reml_matched = fit_crossed_reml(df_matched, arm_specific=False)
    reml_matched_arm_var = fit_crossed_reml(df_matched, arm_specific=True)
    print("  Matched (24 runs, S1/S6/S7):", {k: v for k, v in reml_matched.items() if not k.startswith("_")})
    print("  Arm-specific session SD (24 runs):", reml_matched_arm_var)

    boot_matched = param_boot_reml(df_matched, reml_matched, B=2000, seed=20261209)
    print("  Parametric boot (B=2000) matched beta_kd:", boot_matched["beta_kd"])
    print("  Parametric boot (B=2000) matched contrast ICC:", boot_matched["contrast_icc_session"])

    reml_all = fit_crossed_reml(df_runs, arm_specific=False)
    reml_all_arm_var = fit_crossed_reml(df_runs, arm_specific=True)
    print("  All 5 sessions (34 runs, +S3,+S9):", {k: v for k, v in reml_all.items() if not k.startswith("_")})
    print("  Arm-specific session SD (34 runs):", reml_all_arm_var)

    reml_matched_clean = {k: v for k, v in reml_matched.items() if not k.startswith("_")}
    reml_all_clean = {k: v for k, v in reml_all.items() if not k.startswith("_")}

    print("[2/6] Computing Holm-Bonferroni & BH-FDR for 8-contrast headline family...", flush=True)
    headline_mult = compute_headline_multiplicity()
    for r in headline_mult:
        print(f"  {r['name']:42s} delta={r['mean']:+6.2f} p={r['p_two_sided']:.4f} p_holm={r['p_holm']:.4f} q_fdr={r['q_fdr']:.4f}")

    print("[3/6] Computing DF26 bit-rate & PNG-bytes confound-adjusted reanalysis...")
    df26_adj = compute_df26_confound_adjusted()
    print("  DF26 caliper 0.25 SD pairs:", df26_adj["caliper_025_pairs"], "matchable:", len(df26_adj["caliper_025_matchable_generators"]))
    print("  DF26 KD-E0 (8s):", json.dumps(df26_adj["contrasts"]["KD - E0 (8s)"], indent=2))
    print("  DF26 bitrate_corr:", json.dumps(df26_adj["bitrate_corr"], indent=2))

    print("[4/6] Computing S6/S7 held-out reconciliation & collapsed BCa Spearman...")
    cohort_checks = compute_cohort_checks()
    print("  Rank agreement:", json.dumps(cohort_checks["collapsed_rank_agreement"], indent=2))

    print("[5/6] Computing video-pooling sensitivity on S1 @best development scores...")
    pooling = compute_pooling_sensitivity()
    for rule, vals in pooling.items():
        print(f"  {rule:6s}: E0={vals['E0_3ood']:.2f}, KD={vals['KD_3ood']:.2f}, KD-E0={vals['KD_minus_E0']['mean']:+.2f} { [round(x,2) for x in vals['KD_minus_E0']['ci90']] }, BAKD-E0={vals['BAKD_minus_E0']['mean']:+.2f} { [round(x,2) for x in vals['BAKD_minus_E0']['ci90']] }")

    print("[6/6] Verifying ONNX latency ratio decomposition & 3-seed S1 E0 means...")
    lat = verify_latency_ratios()
    print("  S1 E0 3-seed (123,456,789):", {k: round(v, 2) for k, v in s1_e0_3seed.items()})
    print("  Latency ONNX:", json.dumps(lat, indent=2))

    out = {
        "note": "Reproducible Q1 statistical reanalyses from frozen work/ results and cached Drive frame scores.",
        "s1_e0_3seed_means": s1_e0_3seed,
        "run_table": df_runs.to_dict(orient="records"),
        "crossed_reml": {
            "matched_S1_S6_S7": reml_matched_clean,
            "matched_arm_specific_session_sd": reml_matched_arm_var,
            "matched_param_bootstrap": boot_matched,
            "all_5_sessions_S1_S3_S6_S7_S9": reml_all_clean,
            "all_5_arm_specific_session_sd": reml_all_arm_var,
        },
        "headline_multiplicity_8": headline_mult,
        "df26_confound_adjusted": df26_adj,
        "cohort_checks": cohort_checks,
        "video_pooling_sensitivity_s1": pooling,
        "latency_onnx_reconciliation": lat,
    }
    (HERE / "q1_reanalysis.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("\nWrote ->", HERE / "q1_reanalysis.json")


if __name__ == "__main__":
    main()
