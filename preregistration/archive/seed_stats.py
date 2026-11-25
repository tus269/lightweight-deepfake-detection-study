#!/usr/bin/env python
"""
seed_stats.py -- Task 6 of the pre-registered plan
    input/ideas/lightweight-negative-analysis-plan.md  (status: pre-registered)

Implements H1-H3 tests, confirmatory-seed summaries, seed-42 exploratory table and the
secondary hierarchical bootstrap.  H4/H5 belong to Task 7 (diag_by_seed.json) and are NOT
computed here.

CLI
    python seed_stats.py --pred-dir <dir with *.csv.gz> --out <results dir>
Outputs
    <out>/seed_stats.json, <out>/tables.md

INPUT FORMAT (one gzip CSV per test set: FFpp_test, CelebDFv2, DFDC, DFDCP)
    member (str, frame path; frame index = trailing digits of file stem), video (str),
    label (0 real / 1 fake), then one float column per checkpoint = predicted P(fake).
    Column names: seed 42 -> "<ARM>@best", "<ARM>@final"; other seeds -> "<ARM>#s<SEED>@best".

STATED ASSUMPTIONS (mandatory; see also knowledge/synthesis/seed_stats-assumptions.md)
 A1  Unit of replication for inference = training seed. Per-seed AUROCs are treated as
     i.i.d. draws of the arm's seed distribution; t-based CIs assume approx. normality of
     per-seed values / paired differences (unverifiable at n=3-4; Shapiro-Wilk reported
     for transparency only).
 A2  Pairing by seed: arms trained with the same seed share data order / init RNG, so
     Delta = L - E0 is computed per seed on the INTERSECTION of seeds present for both arms.
 A3  Video score = arithmetic mean of frame P(fake) (same as notebook `video_table`).
     32-frame variant = all frames present (<=32). 8-frame variant = frames sorted by numeric
     frame index, positions round(i*(n-1)/7), i=0..7, Python built-in round() (banker's
     rounding, identical to work/BAKD_pilot/bakd_core.even_frames); all frames if n<=8.
 A4  3-OOD = unweighted mean of the CelebDFv2, DFDC, DFDCP AUROCs of the same (arm, seed);
     defined only when all three are available (no imputation).
 A5  AUROC reported in percent; Deltas in percentage points (pp).
 A6  Primary analysis = video level, "@best" checkpoint, 32 frames (plan Method: "32 frame
     test"; H1 text: 8-frame is "reported alongside").  8-frame and frame-level are secondary.
 A7  Confirmatory seeds are fixed by the Stop Criterion; seed 42 is exploratory and never
     enters a confirmatory test.  If any planned confirmatory seed is missing, the verdict is
     "not yet available" (provisional numbers are still shown); nothing is imputed.
 A8  Hierarchical bootstrap: the test sets are a single fixed sample shared by every arm and
     seed, so per draw ONE class-stratified video resample per test set is applied to all
     (arm, seed) columns (preserves pairing); seeds are resampled with replacement from the
     paired-seed set.  Percentile intervals.  n_boot = 2000, RNG seed = 20261123.
 A10 Provenance: an optional sidecar "<dataset>.meta.json" maps column -> {decode, size, code_sha,
     amp, gpu}.  Within one test set, every column used by a confirmatory comparison (H1-H3)
     must share "decode" and "code_sha" (size may differ: RES320).  Mismatch or a used column
     missing from an existing sidecar -> hard failure, unless --allow-mixed-provenance, in
     which case the affected hypotheses are marked "exploratory".  No sidecar -> provenance
     recorded as "unknown" (no check possible).
 A9  A prediction column containing any NaN on a test set is treated as unavailable for that
     test set (reported, never imputed / never partially used).
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score

# ----------------------------------------------------------------------------- constants
PLAN = "input/ideas/lightweight-negative-analysis-plan.md"
DATASETS = ["FFpp_test", "CelebDFv2", "DFDC", "DFDCP"]
OOD = ["CelebDFv2", "DFDC", "DFDCP"]
ARMS = ["E0", "SBI", "KD", "SBI+KD", "BAKD", "DEG", "RES256", "RES320"]
CONFIRMATORY = {"E0": [123, 456, 789, 2026], "KD": [123, 456, 789, 2026], "BAKD": [123, 456, 789, 2026],
                "SBI": [123, 456, 789], "DEG": [123, 456, 789], "RES320": [123, 456, 789]}
EXPLORATORY_SEED = 42
H1_THRESH = {"CelebDFv2": 82.77, "DFDC": 73.57}       # EfficientNet-b0, Guo 2024 (video AUROC, %)
H2_LEVERS = ["SBI", "KD", "BAKD"]
H2_MARGIN = 1.5                                       # pp
H3_ARMS = ["DEG", "RES320"]
ALPHA = 0.05
VARIANTS = {"video32": "video-level, all frames (<=32)", "video8": "video-level, 8 evenly spaced frames",
            "frame": "frame-level (pooled frames)"}
PRIMARY_VARIANT = "video32"
N_BOOT = 2000
BOOT_SEED = 20261123
COL_RE = re.compile(r"^(?P<arm>[^#@]+)(?:#s(?P<seed>\d+))?@(?P<ck>best|final)$")
NA = "not yet available"


# ----------------------------------------------------------------------------- helpers
def frame_index(member: str) -> int:
    m = re.search(r"(\d+)$", PurePosixPath(str(member).replace("\\", "/")).stem)
    if not m:
        raise ValueError(f"No frame index in member: {member}")
    return int(m[1])


def even_positions(n: int, k: int = 8) -> list[int]:
    """Positions round(i*(n-1)/(k-1)), i=0..k-1 (Python round, as bakd_core.even_frames); all if n<=k."""
    if n <= k:
        return list(range(n))
    return sorted({round(i * (n - 1) / (k - 1)) for i in range(k)})


def parse_col(col: str):
    m = COL_RE.match(col)
    if not m:
        return None
    seed = int(m["seed"]) if m["seed"] else EXPLORATORY_SEED
    if m["seed"] and int(m["seed"]) == EXPLORATORY_SEED:
        return None  # ambiguous naming; seed 42 must use the un-suffixed form
    return m["arm"], seed, m["ck"]


def auc_pct(y, s) -> float | None:
    y = np.asarray(y)
    if len(np.unique(y)) < 2:
        return None
    return float(100.0 * roc_auc_score(y, s))


def fnum(x, nd=2):
    return "n/a" if x is None or (isinstance(x, float) and not math.isfinite(x)) else f"{x:.{nd}f}"


def t_summary(x: np.ndarray, conf_two_sided: float = 0.90) -> dict:
    """mean, sd, se, two-sided CI at conf, one-sided 95% lower/upper bounds (t, df=n-1)."""
    x = np.asarray(x, float)
    n = len(x)
    out = {"n": n, "mean": float(x.mean()) if n else None}
    if n < 2:
        out.update(sd=None, se=None, ci=None, lb95_one_sided=None, ub95_one_sided=None)
        return out
    sd = float(x.std(ddof=1)); se = sd / math.sqrt(n); df = n - 1
    tq = stats.t.ppf(1 - (1 - conf_two_sided) / 2, df)
    t95 = stats.t.ppf(0.95, df)
    out.update(sd=sd, se=se, df=df, ci_level=conf_two_sided,
               ci=[out["mean"] - tq * se, out["mean"] + tq * se],
               lb95_one_sided=out["mean"] - t95 * se, ub95_one_sided=out["mean"] + t95 * se)
    return out


def shapiro(x) -> dict:
    x = np.asarray(x, float)
    if len(x) < 3 or np.ptp(x) == 0:
        return {"n": len(x), "W": None, "p": None, "note": "n<3 or constant; not testable"}
    w, p = stats.shapiro(x)
    return {"n": len(x), "W": float(w), "p": float(p),
            "note": "n<=4: near-zero power; reported for transparency only"}


# ----------------------------------------------------------------------------- loading
def load_predictions(pred_dir: Path):
    """Return inventory, per-dataset video tables and metric dict metrics[variant][(arm,seed,ckpt)][ds]."""
    inventory, vid_data = {}, {}
    metrics = {v: {} for v in VARIANTS}
    for ds in DATASETS:
        path = pred_dir / f"{ds}.csv.gz"
        if not path.exists():
            inventory[ds] = {"status": NA, "file": str(path)}
            continue
        df = pd.read_csv(path)
        missing = [c for c in ("member", "video", "label") if c not in df.columns]
        if missing:
            inventory[ds] = {"status": f"invalid: missing columns {missing}", "file": str(path)}
            continue
        warnings, cols, unparsed = [], {}, []
        for c in df.columns:
            if c in ("member", "video", "label"):
                continue
            p = parse_col(c)
            (cols.__setitem__(c, p) if p else unparsed.append(c))
        if unparsed:
            warnings.append(f"unrecognised columns ignored: {unparsed}")
        df["video"] = df["video"].astype(str)
        df["_fi"] = df["member"].map(frame_index)
        lab_per_vid = df.groupby("video")["label"].nunique()
        if (lab_per_vid > 1).any():
            raise ValueError(f"{ds}: {int((lab_per_vid > 1).sum())} videos have two labels")
        dup = df.duplicated(["video", "_fi"]).sum()
        if dup:
            warnings.append(f"{dup} duplicate (video, frame index) rows")
        df = df.sort_values(["video", "_fi", "member"], kind="mergesort").reset_index(drop=True)
        counts = df.groupby("video", sort=True).size()
        if (counts > 32).any():
            warnings.append(f"{int((counts > 32).sum())} videos have >32 frames (all used, not truncated)")
        # 8-frame mask
        pos_in_vid = df.groupby("video", sort=True).cumcount().to_numpy()
        n_in_vid = df["video"].map(counts).to_numpy()
        keep8 = np.zeros(len(df), bool)
        for n in np.unique(n_in_vid):
            sel = n_in_vid == n
            keep8[sel] = np.isin(pos_in_vid[sel], even_positions(int(n)))
        vlab = df.groupby("video", sort=True)["label"].first()
        good_cols, nan_cols = [], []
        for c in cols:
            (nan_cols if df[c].isna().any() else good_cols).append(c)
        if nan_cols:
            warnings.append(f"columns with NaN treated as unavailable (not imputed): {nan_cols}")
        v32 = df.groupby("video", sort=True)[good_cols].mean() if good_cols else pd.DataFrame(index=vlab.index)
        v8 = df[keep8].groupby("video", sort=True)[good_cols].mean() if good_cols else pd.DataFrame(index=vlab.index)
        for c in good_cols:
            key = cols[c]
            metrics["video32"].setdefault(key, {})[ds] = auc_pct(vlab.values, v32[c].values)
            metrics["video8"].setdefault(key, {})[ds] = auc_pct(vlab.loc[v8.index].values, v8[c].values)
            metrics["frame"].setdefault(key, {})[ds] = auc_pct(df["label"].values, df[c].values)
        meta_path = pred_dir / f"{ds}.meta.json"
        prov = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else None
        vid_data[ds] = {"labels": vlab.values.astype(int), "scores": v32, "colmap": {cols[c]: c for c in good_cols},
                        "provenance": prov}
        inventory[ds] = {"status": "ok", "file": str(path), "n_frames": int(len(df)), "n_videos": int(len(vlab)),
                         "n_real_videos": int((vlab == 0).sum()), "n_fake_videos": int((vlab == 1).sum()),
                         "frames_per_video": {"min": int(counts.min()), "median": float(counts.median()),
                                              "max": int(counts.max())},
                         "videos_le8_frames": int((counts <= 8).sum()),
                         "n_frames_8frame_variant": int(keep8.sum()),
                         "checkpoint_columns": sorted(cols), "warnings": warnings,
                         "provenance_sidecar": str(meta_path) if prov is not None else "unknown (no sidecar)"}
    # 3-OOD
    for v in VARIANTS:
        for key, d in metrics[v].items():
            vals = [d.get(ds) for ds in OOD]
            d["3-OOD"] = float(np.mean(vals)) if all(x is not None for x in vals) else None
    return inventory, vid_data, metrics


def get(metrics, variant, arm, seed, ds, ckpt="best"):
    return metrics[variant].get((arm, seed, ckpt), {}).get(ds)


# ----------------------------------------------------------------------------- summaries
def summarise(metrics, variant):
    out = {}
    for arm in ARMS:
        seeds = CONFIRMATORY.get(arm)
        if seeds is None:
            continue
        out[arm] = {}
        for ds in DATASETS + ["3-OOD"]:
            vals = {s: get(metrics, variant, arm, s, ds) for s in seeds}
            present = {s: x for s, x in vals.items() if x is not None}
            arr = np.array(list(present.values()))
            out[arm][ds] = {"seeds_present": sorted(present), "seeds_planned": seeds,
                            "values": {str(s): x for s, x in present.items()},
                            "mean": float(arr.mean()) if len(arr) else None,
                            "sd": float(arr.std(ddof=1)) if len(arr) > 1 else None, "n": len(arr)}
    return out


def exploratory(metrics, variant):
    out = {}
    for arm in ARMS:
        for ck in ("best", "final"):
            d = metrics[variant].get((arm, EXPLORATORY_SEED, ck))
            if d:
                out[f"{arm}@{ck}"] = {ds: d.get(ds) for ds in DATASETS + ["3-OOD"]}
    # E0 incl. seed 42 -- exploratory sensitivity only; H1 uses the 4 confirmatory seeds (Task 6 "5 seed" = typo)
    e0_5 = {}
    for ds in DATASETS + ["3-OOD"]:
        vals = [get(metrics, variant, "E0", s, ds) for s in [EXPLORATORY_SEED] + CONFIRMATORY["E0"]]
        vals = [x for x in vals if x is not None]
        e0_5[ds] = t_summary(np.array(vals)) if vals else None
    return {"seed": EXPLORATORY_SEED, "label": "exploratory", "runs": out, "E0_all_seeds_incl_42": e0_5}


def paired(metrics, variant, arm, ds, ref="E0"):
    seeds = sorted(set(CONFIRMATORY[arm]) & set(CONFIRMATORY[ref]))
    d = {s: (get(metrics, variant, arm, s, ds), get(metrics, variant, ref, s, ds)) for s in seeds}
    present = {s: a - b for s, (a, b) in d.items() if a is not None and b is not None}
    return seeds, present


# ----------------------------------------------------------------------------- hypotheses
def h1(metrics, variant):
    seeds = CONFIRMATORY["E0"]
    res = {"variant": variant, "description": VARIANTS[variant], "seeds_planned": seeds, "per_dataset": {}}
    complete = True
    for ds, thr in H1_THRESH.items():
        vals = {s: get(metrics, variant, "E0", s, ds) for s in seeds}
        present = {s: x for s, x in vals.items() if x is not None}
        complete &= len(present) == len(seeds)
        ts = t_summary(np.array(list(present.values())))
        ts.update(threshold=thr, seeds_present=sorted(present), values={str(k): v for k, v in present.items()},
                  mean_gt_threshold=None if ts["mean"] is None else ts["mean"] > thr,
                  lb_gt_threshold=None if ts.get("lb95_one_sided") is None else ts["lb95_one_sided"] > thr,
                  shapiro=shapiro(list(present.values())))
        res["per_dataset"][ds] = ts
    pdx = res["per_dataset"]
    if any(p["mean"] is None or p.get("lb95_one_sided") is None for p in pdx.values()):
        verdict, why = NA, "fewer than 2 E0 confirmatory seeds available"
    elif any(not p["mean_gt_threshold"] for p in pdx.values()):
        verdict, why = "refuted", "seed-mean <= threshold on CelebDFv2 or DFDC"
    elif all(p["lb_gt_threshold"] for p in pdx.values()):
        verdict, why = "confirmed", "one-sided 95% lower bound > threshold on both"
    else:
        verdict, why = "inconclusive", "means exceed thresholds but a lower bound does not (write only 'on par')"
    if verdict != NA and not complete:
        res["provisional_verdict"] = verdict
        verdict, why = NA, f"provisional ({why}); not all planned confirmatory seeds present"
    res.update(verdict=verdict, reason=why, complete=complete)
    return res


def h2(metrics, variant):
    res = {"variant": variant, "description": VARIANTS[variant], "margin_pp": H2_MARGIN, "alpha": ALPHA,
           "ci_level": 0.90, "levers": {}}
    for L in H2_LEVERS:
        planned, dl = paired(metrics, variant, L, "3-OOD")
        x = np.array(list(dl.values()))
        ts = t_summary(x, 0.90)
        r = {"seeds_paired_planned": planned, "seeds_present": sorted(dl),
             "delta_per_seed": {str(k): v for k, v in dl.items()}, **ts, "shapiro": shapiro(x)}
        if ts.get("se") is None:
            r.update(verdict=NA, reason="fewer than 2 paired seeds")
        else:
            df, se, m = ts["df"], ts["se"], ts["mean"]
            if se == 0:
                p_lo = 0.0 if m > -H2_MARGIN else 1.0; p_hi = 0.0 if m < H2_MARGIN else 1.0
            else:
                p_lo = float(1 - stats.t.cdf((m + H2_MARGIN) / se, df))   # H0: mu <= -margin
                p_hi = float(stats.t.cdf((m - H2_MARGIN) / se, df))       # H0: mu >= +margin
            lo, hi = ts["ci"]
            if lo > H2_MARGIN:
                v, why = "beneficial", "90% CI lower bound > +1.5 pp: a METHOD result, report as such (H2 refuted for L)"
            elif hi < -H2_MARGIN:
                v, why = "harmful-not-equivalent", "90% CI entirely below -1.5 pp (H2 refuted for L)"
            elif -H2_MARGIN <= lo and hi <= H2_MARGIN:
                v, why = "equivalent", "90% CI within [-1.5, +1.5] (TOST p < 0.05)"
            else:
                v, why = "inconclusive", "90% CI contains -1.5 or +1.5; do not write 'no effect'"
            r.update(tost_p_lower=p_lo, tost_p_upper=p_hi, tost_p=max(p_lo, p_hi),
                     tost_equivalent=max(p_lo, p_hi) < ALPHA, verdict=v, reason=why)
            if (v == "equivalent") != r["tost_equivalent"]:
                r["warning"] = "CI-based and TOST p-based equivalence disagree (boundary case)"
            if len(dl) < len(planned):
                r["provisional_verdict"] = v
                r.update(verdict=NA, reason=f"provisional ({why}); paired seeds {sorted(dl)} of {planned}")
        res["levers"][L] = r
    vs = [res["levers"][L]["verdict"] for L in H2_LEVERS]
    if any(v == NA for v in vs):
        overall = NA
    elif all(v == "equivalent" for v in vs):
        overall = "confirmed"
    elif any(v in ("beneficial", "harmful-not-equivalent") for v in vs):
        overall = "refuted (for " + ", ".join(L for L in H2_LEVERS
                                              if res["levers"][L]["verdict"] in ("beneficial", "harmful-not-equivalent")) + ")"
    else:
        overall = "inconclusive"
    res["overall_verdict"] = overall
    return res


def holm(pvals: dict, alpha=ALPHA):
    order = sorted(pvals, key=pvals.get)
    m, rej, stop, adj, run = len(order), {}, False, {}, 0.0
    for i, k in enumerate(order):
        run = max(run, min(1.0, (m - i) * pvals[k])); adj[k] = run
        if not stop and pvals[k] <= alpha / (m - i):
            rej[k] = True
        else:
            stop = True; rej[k] = False
    return rej, adj


def h3(metrics, variant):
    res = {"variant": variant, "description": VARIANTS[variant], "alpha": ALPHA, "holm_m": len(H3_ARMS), "ood": {}}
    pvals, complete = {}, True
    for A in H3_ARMS:
        planned, dl = paired(metrics, variant, A, "3-OOD")
        x = np.array(list(dl.values()))
        ts = t_summary(x, 0.90)
        r = {"seeds_paired_planned": planned, "seeds_present": sorted(dl),
             "delta_per_seed": {str(k): v for k, v in dl.items()}, **ts, "shapiro": shapiro(x),
             "test": "one-sided t, H1: mean Delta < 0"}
        if ts.get("se") is not None:
            tstat = ts["mean"] / ts["se"] if ts["se"] > 0 else (-np.inf if ts["mean"] < 0 else np.inf)
            r.update(t=float(tstat), p_one_sided=float(stats.t.cdf(tstat, ts["df"])))
            pvals[A] = r["p_one_sided"]
        complete &= len(dl) == len(planned) and len(dl) >= 2
        res["ood"][A] = r
    # FF++ component
    planned, dl = paired(metrics, variant, "RES320", "FFpp_test")
    x = np.array(list(dl.values()))
    ts = t_summary(x, 0.90)
    ff = {"seeds_paired_planned": planned, "seeds_present": sorted(dl), "delta_per_seed": {str(k): v for k, v in dl.items()},
          **ts, "test": "one-sided t, H1: mean Delta(RES320 - E0, FFpp_test) > 0, alpha 0.05, no multiplicity adj."}
    if ts.get("se") is not None:
        tstat = ts["mean"] / ts["se"] if ts["se"] > 0 else (np.inf if ts["mean"] > 0 else -np.inf)
        ff.update(t=float(tstat), p_one_sided=float(1 - stats.t.cdf(tstat, ts["df"])))
        ff["significant"] = ff["p_one_sided"] < ALPHA
    complete &= len(dl) == len(planned) and len(dl) >= 2
    res["ffpp_RES320"] = ff
    if len(pvals) == len(H3_ARMS):
        rej, adj = holm(pvals)
        for A in H3_ARMS:
            res["ood"][A].update(p_holm=adj[A], significant_after_holm=rej[A])
    if len(pvals) < len(H3_ARMS) or "significant" not in ff:
        verdict, why = NA, "missing arm(s) or < 2 paired seeds"
    elif not all(res["ood"][A]["significant_after_holm"] for A in H3_ARMS):
        verdict, why = "refuted", "at least one OOD Delta not significantly negative after Holm"
    elif ff["significant"]:
        verdict, why = "confirmed", "both OOD Deltas significantly < 0 (Holm) and RES320 FF++ Delta significantly > 0"
    else:
        verdict, why = "inconclusive", ("OOD trade-off significant (Holm) but RES320 FF++ gain not significant; "
                                        "falsification wording does not cover this case")
    if verdict != NA and not complete:
        res["provisional_verdict"] = verdict
        verdict, why = NA, f"provisional ({why}); not all planned paired seeds present"
    res.update(verdict=verdict, reason=why)
    return res


# ----------------------------------------------------------------------------- provenance
PROV_KEYS_MUST_MATCH = ("decode", "code_sha")


def used_columns(metrics, hyp):
    """{dataset: set((arm, seed, 'best'))} actually used by a confirmatory hypothesis (video variants)."""
    used = {}

    def add(arm, seed, dss):
        for ds in dss:
            if any(get(metrics, v, arm, seed, ds) is not None for v in ("video32", "video8")):
                used.setdefault(ds, set()).add((arm, seed, "best"))
    if hyp == "H1":
        for s in CONFIRMATORY["E0"]:
            add("E0", s, list(H1_THRESH))
    if hyp == "H2":
        comps = [(L, "3-OOD") for L in H2_LEVERS]
    elif hyp == "H3":
        comps = [(A, "3-OOD") for A in H3_ARMS] + [("RES320", "FFpp_test")]
    else:
        comps = []
    for arm, target in comps:
        dss = OOD if target == "3-OOD" else [target]
        for s in sorted(set(CONFIRMATORY[arm]) & set(CONFIRMATORY["E0"])):
            add(arm, s, dss)
            add("E0", s, dss)
    return used


def provenance_check(vid_data, metrics):
    out = {}
    for hyp in ("H1", "H2", "H3"):
        res = {"status": "ok", "per_dataset": {}, "problems": []}
        for ds, keys in sorted(used_columns(metrics, hyp).items()):
            prov = vid_data[ds]["provenance"]
            if prov is None:
                res["per_dataset"][ds] = "unknown (no sidecar)"
                res["status"] = "unknown"
                continue
            cmap = vid_data[ds]["colmap"]
            vals = {}
            for k in sorted(keys):
                col = cmap[k]
                if col not in prov:
                    res["problems"].append(f"{ds}: column '{col}' missing from {ds}.meta.json")
                    continue
                if is_legacy(prov[col]):
                    res["problems"].append(f"{ds}: confirmatory column '{col}' is legacy/unverified "
                                           f"(legacy_unverified={prov[col].get('legacy_unverified')}, "
                                           f"code_sha={prov[col].get('code_sha')!r})")
                for f in PROV_KEYS_MUST_MATCH:
                    vals.setdefault(f, {}).setdefault(str(prov[col].get(f)), []).append(col)
            for f, groups in vals.items():
                if len(groups) > 1:
                    res["problems"].append(f"{ds}: '{f}' differs across columns used in {hyp}: "
                                           + "; ".join(f"{v!r} <- {c}" for v, c in groups.items()))
            res["per_dataset"][ds] = {f: sorted(g) for f, g in vals.items()}
        if res["problems"]:
            res["status"] = "mixed"
        out[hyp] = res
    # any confirmatory-seed column (used or not by H1-H3) must not be legacy
    other = []
    for ds, vd in vid_data.items():
        prov = vd["provenance"] or {}
        for (arm, seed, ck), col in vd["colmap"].items():
            if seed != EXPLORATORY_SEED and col in prov and is_legacy(prov[col]):
                other.append(f"{ds}: confirmatory-seed column '{col}' is legacy/unverified")
    out["confirmatory_seed_columns"] = {"status": "mixed" if other else "ok", "problems": other}
    return out


def is_legacy(m: dict) -> bool:
    return bool(m.get("legacy_unverified")) or str(m.get("code_sha", "")).startswith("legacy")


def provenance_by_run(vid_data):
    """{arm|seed|ckpt: {dataset: {size, amp, gpu, decode, code_sha} | 'unknown'}} for reporting."""
    rows = {}
    for ds, vd in vid_data.items():
        prov = vd["provenance"] or {}
        for (arm, seed, ck), col in vd["colmap"].items():
            m = prov.get(col)
            rows.setdefault(f"{arm}|{seed}|{ck}", {})[ds] = (
                {**{k: m.get(k) for k in ("size", "amp", "gpu", "decode", "code_sha")},
                 "legacy_unverified": is_legacy(m)} if m else "unknown")
    return rows


# ----------------------------------------------------------------------------- bootstrap
def fast_auc_matrix(y: np.ndarray, S: np.ndarray) -> np.ndarray:
    """AUROC (%) for each column of S (ties -> average rank)."""
    r = stats.rankdata(S, axis=0)
    n1 = int(y.sum()); n0 = len(y) - n1
    return 100.0 * (r[y == 1].sum(0) - n1 * (n1 + 1) / 2) / (n1 * n0)


def hierarchical_bootstrap(vid_data, metrics, n_boot=N_BOOT, seed=BOOT_SEED):
    rng = np.random.default_rng(seed)
    comps = {f"{L}-E0": (L, "3-OOD") for L in H2_LEVERS + H3_ARMS}
    comps["RES320-E0 (FFpp_test)"] = ("RES320", "FFpp_test")
    need_ds = sorted({ds for _, t in comps.values() for ds in (OOD if t == "3-OOD" else [t])})
    if any(ds not in vid_data for ds in need_ds):
        pass  # handled per comparison below
    keys = sorted({(a, s, "best") for a in ["E0"] + H2_LEVERS + H3_ARMS for s in CONFIRMATORY[a]})
    cols = {ds: [k for k in keys if k in vid_data[ds]["colmap"]] for ds in need_ds if ds in vid_data}
    mats = {ds: vid_data[ds]["scores"][[vid_data[ds]["colmap"][k] for k in cols[ds]]].to_numpy()
            for ds in cols if cols[ds]}
    labels = {ds: vid_data[ds]["labels"] for ds in mats}
    strata = {ds: (np.flatnonzero(labels[ds] == 0), np.flatnonzero(labels[ds] == 1)) for ds in mats}
    setup = {}
    for name, (arm, target) in comps.items():
        seeds, dl = paired(metrics, "video32", arm, target)
        dss = OOD if target == "3-OOD" else [target]
        ok = len(dl) >= 2 and all(ds in mats for ds in dss)
        setup[name] = {"arm": arm, "target": target, "seeds": sorted(dl), "datasets": dss, "ok": ok,
                       "point": float(np.mean(list(dl.values()))) if dl else None}
    draws = {n: np.full(n_boot, np.nan) for n in setup}
    for b in range(n_boot):
        auc_b = {}
        for ds, M in mats.items():
            i0, i1 = strata[ds]
            idx = np.concatenate([rng.choice(i0, len(i0)), rng.choice(i1, len(i1))])
            a = fast_auc_matrix(labels[ds][idx], M[idx])
            auc_b[ds] = dict(zip(cols[ds], a))
        for n, st in setup.items():
            if not st["ok"]:
                continue
            ss = rng.choice(st["seeds"], len(st["seeds"]))
            d = [np.mean([auc_b[ds][(st["arm"], s, "best")] - auc_b[ds][("E0", s, "best")] for ds in st["datasets"]])
                 for s in ss]
            draws[n][b] = np.mean(d)
    out = {"n_boot": n_boot, "rng_seed": seed, "variant": "video32",
           "scheme": "per draw: class-stratified video resample per test set (shared by all arms/seeds), "
                     "then seeds resampled with replacement from paired-seed set; percentile CIs", "comparisons": {}}
    for n, st in setup.items():
        if not st["ok"]:
            out["comparisons"][n] = {"status": NA, "seeds_present": st["seeds"]}
            continue
        x = draws[n]
        out["comparisons"][n] = {"point_estimate": st["point"], "seeds": st["seeds"], "boot_mean": float(x.mean()),
                                 "ci90": [float(np.percentile(x, 5)), float(np.percentile(x, 95))],
                                 "ci95": [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))],
                                 "p_boot_le0": float((x <= 0).mean()), "p_boot_ge0": float((x >= 0).mean())}
    return out


# ----------------------------------------------------------------------------- reporting
def md_summary_table(summ, title):
    lines = [f"### {title}", "", "| Arm | seeds | " + " | ".join(DATASETS + ["3-OOD"]) + " |",
             "|---|---|" + "---|" * (len(DATASETS) + 1)]
    for arm, d in summ.items():
        cells = []
        for ds in DATASETS + ["3-OOD"]:
            e = d[ds]
            if e["mean"] is None:
                cells.append(NA)
            else:
                sd = fnum(e["sd"]) if e["sd"] is not None else "n/a"
                flag = "" if e["n"] == len(e["seeds_planned"]) else f" ({e['n']}/{len(e['seeds_planned'])})"
                cells.append(f"{e['mean']:.2f} ± {sd}{flag}")
        n_pres = max(d[ds]["n"] for ds in d)
        lines.append(f"| {arm} | {n_pres}/{len(CONFIRMATORY[arm])} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def md_exploratory(expl, title):
    lines = [f"### {title}", "", "| Checkpoint | " + " | ".join(DATASETS + ["3-OOD"]) + " |",
             "|---|" + "---|" * (len(DATASETS) + 1)]
    if not expl["runs"]:
        lines.append(f"| {NA} |" + " |" * (len(DATASETS) + 1))
    for k, d in expl["runs"].items():
        flag = " (legacy_unverified)" if k in expl.get("legacy_unverified", []) else ""
        lines.append(f"| {k}{flag} | " + " | ".join(fnum(d.get(ds)) if d.get(ds) is not None else NA
                                              for ds in DATASETS + ["3-OOD"]) + " |")
    return "\n".join(lines) + "\n"


def write_tables(R, path: Path):
    L = ["# Seed statistics — lightweight-negative-analysis (Task 6)", "",
         f"Generated {R['meta']['generated_utc']} from `{R['meta']['pred_dir']}`. AUROC in %, Δ in pp. "
         "Confirmatory seeds only unless marked *exploratory*. `(k/n)` = only k of n planned seeds present.", "",
         "## Data inventory", "", "| Test set | status | videos (real/fake) | frames |", "|---|---|---|---|"]
    for ds, inv in R["data_inventory"].items():
        if inv["status"] == "ok":
            L.append(f"| {ds} | ok | {inv['n_videos']} ({inv['n_real_videos']}/{inv['n_fake_videos']}) | {inv['n_frames']} |")
        else:
            L.append(f"| {ds} | {inv['status']} | | |")
    L += ["", "## Confirmatory summaries (mean ± sd over seeds, @best)", ""]
    L.append(md_summary_table(R["summary_confirmatory"]["video32"], "Video-level AUROC, 32 frames (PRIMARY)"))
    L.append(md_summary_table(R["summary_confirmatory"]["video8"], "Video-level AUROC, 8 frames"))
    L.append("*8-frame variant*: 8 frames evenly spaced by numeric frame index (positions round(i*(n-1)/7), i=0..7, "
             "Python round) **among the <=32 frames already scored** for the video -- not re-sampled from the full "
             "video; all scored frames if n <= 8.\n")
    L.append(md_summary_table(R["summary_confirmatory"]["frame"],
                              "Frame-level AUROC (separate table; for SFMFNet / DeepfakeBench comparison only)"))
    L += ["## Seed 42 — *exploratory* (hypotheses were formed after seeing it)", ""]
    for v, t in (("video32", "Video-level, 32 frames"), ("video8", "Video-level, 8 frames"), ("frame", "Frame-level")):
        L.append(md_exploratory(R["exploratory_seed42"][v], f"{t} — exploratory"))
    if R["exploratory_seed42"]["video32"].get("legacy_unverified"):
        L.append("`(legacy_unverified)`: sidecar declares this seed-42 column's provenance without verification "
                 "(legacy run); shown here only, never used in confirmatory computations.\n")
    e5 = R["exploratory_seed42"]["video32"]["E0_all_seeds_incl_42"]
    L += ["E0 mean over seed 42 + the 4 confirmatory seeds (*exploratory sensitivity only*; H1 itself uses the 4 "
          "confirmatory seeds, df=3), video32: " +
          ", ".join(f"{ds} {fnum(e5[ds]['mean'])} (n={e5[ds]['n']})" for ds in ["CelebDFv2", "DFDC"] if e5.get(ds)), ""]
    # H1
    L += ["## H1 — E0 baseline vs EfficientNet-b0 (CDF 82.77, DFDC 73.57)", "",
          "| Variant | Dataset | n | mean | sd | one-sided 95% LB | thr | mean>thr | LB>thr |", "|---|---|---|---|---|---|---|---|---|"]
    for v in ("video32", "video8"):
        h = R["H1"][v]
        for ds, p in h["per_dataset"].items():
            L.append(f"| {v}{' (primary)' if v == PRIMARY_VARIANT else ''} | {ds} | {p['n']} | {fnum(p['mean'])} | "
                     f"{fnum(p.get('sd'))} | {fnum(p.get('lb95_one_sided'))} | {p['threshold']} | "
                     f"{p['mean_gt_threshold']} | {p['lb_gt_threshold']} |")
    for v in ("video32", "video8"):
        h = R["H1"][v]
        L.append(f"\n**H1 [{v}{', primary' if v == PRIMARY_VARIANT else ', reported alongside'}]: {h['verdict']}** — "
                 f"{h['reason']}" + (f" (provisional: {h['provisional_verdict']})" if "provisional_verdict" in h else ""))
    # H2
    L += ["", "## H2 — equivalence of SBI / KD / BAKD to E0 on 3-OOD (TOST, margin ±1.5 pp)", "",
          "| Variant | Lever | paired seeds | mean Δ | sd | 90% t-CI | TOST p | boot 90% CI | verdict |",
          "|---|---|---|---|---|---|---|---|---|"]
    for v in ("video32", "video8"):
        for Lv, r in R["H2"][v]["levers"].items():
            ci = f"[{fnum(r['ci'][0])}, {fnum(r['ci'][1])}]" if r.get("ci") else "n/a"
            bc = R["bootstrap"]["comparisons"].get(f"{Lv}-E0", {}) if v == "video32" else {}
            bci = f"[{fnum(bc['ci90'][0])}, {fnum(bc['ci90'][1])}]" if "ci90" in bc else "—"
            L.append(f"| {v} | {Lv} | {len(r['seeds_present'])}/{len(r['seeds_paired_planned'])} | {fnum(r['mean'])} | "
                     f"{fnum(r.get('sd'))} | {ci} | {fnum(r.get('tost_p'), 4)} | {bci} | {r['verdict']} |")
    for v in ("video32", "video8"):
        L.append(f"\n**H2 overall [{v}{', primary' if v == PRIMARY_VARIANT else ''}]: {R['H2'][v]['overall_verdict']}**")
    # H3
    L += ["", "## H3 — detail trade-off (DEG, RES320 < E0 on 3-OOD, Holm; RES320 > E0 on FF++)", "",
          "| Variant | Comparison | paired seeds | mean Δ | sd | t | p (one-sided) | p Holm | boot 90% CI | significant |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for v in ("video32", "video8"):
        h = R["H3"][v]
        for A, r in h["ood"].items():
            bc = R["bootstrap"]["comparisons"].get(f"{A}-E0", {}) if v == "video32" else {}
            bci = f"[{fnum(bc['ci90'][0])}, {fnum(bc['ci90'][1])}]" if "ci90" in bc else "—"
            L.append(f"| {v} | {A} − E0, 3-OOD (<0) | {len(r['seeds_present'])}/{len(r['seeds_paired_planned'])} | "
                     f"{fnum(r['mean'])} | {fnum(r.get('sd'))} | {fnum(r.get('t'))} | {fnum(r.get('p_one_sided'), 4)} | "
                     f"{fnum(r.get('p_holm'), 4)} | {bci} | {r.get('significant_after_holm', 'n/a')} |")
        f = h["ffpp_RES320"]
        bc = R["bootstrap"]["comparisons"].get("RES320-E0 (FFpp_test)", {}) if v == "video32" else {}
        bci = f"[{fnum(bc['ci90'][0])}, {fnum(bc['ci90'][1])}]" if "ci90" in bc else "—"
        L.append(f"| {v} | RES320 − E0, FFpp_test (>0) | {len(f['seeds_present'])}/{len(f['seeds_paired_planned'])} | "
                 f"{fnum(f['mean'])} | {fnum(f.get('sd'))} | {fnum(f.get('t'))} | {fnum(f.get('p_one_sided'), 4)} | — | "
                 f"{bci} | {f.get('significant', 'n/a')} |")
    for v in ("video32", "video8"):
        h = R["H3"][v]
        L.append(f"\n**H3 [{v}{', primary' if v == PRIMARY_VARIANT else ''}]: {h['verdict']}** — {h['reason']}"
                 + (f" (provisional: {h['provisional_verdict']})" if "provisional_verdict" in h else ""))
    L += ["", "## Provenance", "", "| Hypothesis | provenance check | analysis status |", "|---|---|---|"]
    for h in ("H1", "H2", "H3"):
        L.append(f"| {h} | {R['provenance']['check'][h]['status']} | {R[h][PRIMARY_VARIANT]['analysis_status']} |")
    L += ["", "Per run (amp / gpu / size / decode / code_sha; listed per test set when they differ):", "",
          "| Run (arm, seed, ckpt) | status | provenance |", "|---|---|---|"]

    def ptxt(m):
        return "unknown" if m == "unknown" else (f"amp={m['amp']}, gpu={m['gpu']}, size={m['size']}, "
                                                  f"decode={m['decode']}, code={str(m['code_sha'])[:10]}"
                                                  + (", LEGACY_UNVERIFIED" if m.get("legacy_unverified") else ""))
    for k, d in sorted(R["provenance"]["by_run"].items()):
        arm, seed, ck = k.split("|")
        lab = "exploratory" if int(seed) == EXPLORATORY_SEED else "confirmatory"
        uniq = {json.dumps(v, sort_keys=True) for v in d.values()}
        if len(uniq) == 1:
            txt = ptxt(next(iter(d.values())))
            txt = "unknown (no sidecar)" if txt == "unknown" else txt
        else:
            txt = "; ".join(f"{ds}: {ptxt(m)}" for ds, m in d.items())
        L.append(f"| {arm}, {seed}, {ck} | {lab} | {txt} |")
    L += ["", "H4, H5: computed in Task 7 (`diag_by_seed.json`), not here.", "",
          f"Bootstrap: {R['bootstrap']['n_boot']} draws, RNG seed {R['bootstrap']['rng_seed']}; "
          f"{R['bootstrap']['scheme']}. With 3–4 seeds the seed level of the bootstrap is coarse (secondary analysis only).", ""]
    path.write_text("\n".join(L), encoding="utf-8")


def to_jsonable(o):
    if isinstance(o, dict):
        return {str(k): to_jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [to_jsonable(v) for v in o]
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating, float)):
        return None if not math.isfinite(float(o)) else float(o)
    return o


class ProvenanceError(RuntimeError):
    pass


def run(pred_dir: Path, out: Path, n_boot=N_BOOT, allow_mixed=False):
    out.mkdir(parents=True, exist_ok=True)
    inventory, vid_data, metrics = load_predictions(pred_dir)
    prov = provenance_check(vid_data, metrics)
    mixed = [h for h, r in prov.items() if r["status"] == "mixed"]
    if mixed and not allow_mixed:
        msg = "\n".join(p for h in mixed for p in prov[h]["problems"])
        raise ProvenanceError("PROVENANCE MISMATCH in confirmatory comparisons (" + ", ".join(mixed) + "):\n" + msg
                              + "\nRe-score with one decode/code version, or pass --allow-mixed-provenance "
                                "(affected hypotheses are then marked exploratory).")
    per_run = {v: {} for v in VARIANTS}
    for v in VARIANTS:
        for (arm, seed, ck), d in sorted(metrics[v].items(), key=lambda kv: (kv[0][0], kv[0][1], kv[0][2])):
            label = "exploratory" if seed == EXPLORATORY_SEED else (
                "confirmatory" if seed in CONFIRMATORY.get(arm, []) else "unplanned seed (ignored in tests)")
            per_run[v][f"{arm}|{seed}|{ck}"] = {"arm": arm, "seed": seed, "ckpt": ck, "status": label, **d}
    R = {"meta": {"plan": PLAN, "task": "Task 6", "script": "output/data-analysis/seed_stats.py",
                  "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                  "pred_dir": str(pred_dir), "confirmatory_seeds": CONFIRMATORY, "exploratory_seed": EXPLORATORY_SEED,
                  "primary_variant": PRIMARY_VARIANT, "variants": VARIANTS, "units": "AUROC %, Delta pp",
                  "h1_thresholds": H1_THRESH, "h2_margin_pp": H2_MARGIN, "alpha": ALPHA,
                  "versions": {"python": sys.version.split()[0], "numpy": np.__version__,
                               "pandas": pd.__version__, "scipy": __import__("scipy").__version__}},
         "data_inventory": inventory, "per_run": per_run,
         "summary_confirmatory": {v: summarise(metrics, v) for v in VARIANTS},
         "exploratory_seed42": {v: exploratory(metrics, v) for v in VARIANTS},
         "H1": {v: h1(metrics, v) for v in ("video32", "video8")},
         "H2": {v: h2(metrics, v) for v in ("video32", "video8")},
         "H3": {v: h3(metrics, v) for v in ("video32", "video8")},
         "H4": "computed in Task 7 (diag_by_seed.json)", "H5": "computed in Task 7 (diag_by_seed.json)"}
    R["bootstrap"] = hierarchical_bootstrap(vid_data, metrics, n_boot=n_boot)
    by_run = provenance_by_run(vid_data)
    for v in VARIANTS:
        R["exploratory_seed42"][v]["legacy_unverified"] = sorted(
            f"{k.split('|')[0]}@{k.split('|')[2]}" for k, d in by_run.items()
            if int(k.split("|")[1]) == EXPLORATORY_SEED and any(isinstance(m, dict) and m["legacy_unverified"]
                                                                for m in d.values()))
    R["provenance"] = {"check": prov, "allow_mixed_provenance": allow_mixed, "by_run": by_run,
                       "must_match_within_dataset": list(PROV_KEYS_MUST_MATCH)}
    for h in ("H1", "H2", "H3"):
        st = ("exploratory (mixed provenance: " + "; ".join(prov[h]["problems"]) + ")") if h in mixed else "confirmatory"
        if "confirmatory_seed_columns" in mixed and h not in mixed:
            st = "confirmatory (but legacy columns present elsewhere: see provenance.check.confirmatory_seed_columns)"
        for v in R[h]:
            R[h][v]["analysis_status"] = st
    R["verdicts_primary"] = {"H1": R["H1"][PRIMARY_VARIANT]["verdict"], "H2": R["H2"][PRIMARY_VARIANT]["overall_verdict"],
                             "H2_per_lever": {k: v["verdict"] for k, v in R["H2"][PRIMARY_VARIANT]["levers"].items()},
                             "H3": R["H3"][PRIMARY_VARIANT]["verdict"],
                             "analysis_status": {h: R[h][PRIMARY_VARIANT]["analysis_status"] for h in ("H1", "H2", "H3")},
                             "provenance": {h: prov[h]["status"] for h in prov}}
    R = to_jsonable(R)
    (out / "seed_stats.json").write_text(json.dumps(R, indent=1, ensure_ascii=False), encoding="utf-8")
    write_tables(R, out / "tables.md")
    return R


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--pred-dir", required=True, type=Path)
    ap.add_argument("--out", default=Path(__file__).resolve().parent / "results", type=Path)
    ap.add_argument("--n-boot", default=N_BOOT, type=int, help="pre-registered: 2000 (change only for tests)")
    ap.add_argument("--allow-mixed-provenance", action="store_true",
                    help="do not fail on decode/code_sha mismatch; mark affected hypotheses exploratory")
    a = ap.parse_args(argv)
    try:
        R = run(a.pred_dir, a.out, a.n_boot, a.allow_mixed_provenance)
    except ProvenanceError as e:
        sys.exit(str(e))
    print(json.dumps(R["verdicts_primary"], indent=1))
    for ds, inv in R["data_inventory"].items():
        print(f"{ds}: {inv['status']}", *(inv.get("warnings") or []), sep="  ")
    print(f"wrote {a.out / 'seed_stats.json'} and {a.out / 'tables.md'}")


if __name__ == "__main__":
    main()
