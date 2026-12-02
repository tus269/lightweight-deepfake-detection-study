#!/usr/bin/env python3
"""Post-hoc (descriptive) analyses for the journal version of the matched study.

Reads only the frozen result files under work/ (never re-scores a checkpoint) and writes
posthoc.json next to this script. Every quantity here is descriptive and was computed after
the registered analyses; none changes a registered verdict.

Sources
  work/BAKD_eval/paper_results/video_auroc_per_checkpoint.csv   video AUROC, 32 frames, per checkpoint
  work/BAKD_eval/paper_results/heldout_results.json             DFD / WildDF / DF40 (scored once, locked)
  work/BAKD_eval/paper_results/heldout_lock.json                DF40 per-method pipeline flags
  work/BAKD_eval/paper_results/teacher_diagnostic.csv           teacher AUROC per FF++ manipulation
  work/BAKD_eval/paper_results/report.json                      training minutes per run
  work/BAKD_addendum/results/addendum_results.json              Addendum 1 arms (3-OOD, held-out, H4 control)
  work/BAKD_addendum3/results/fresh_results.json                UADFV (Addendum 3b)
Run: python posthoc.py
"""
import csv
import json
import math
from pathlib import Path

import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
PR = ROOT / "work" / "BAKD_eval" / "paper_results"
SEEDS = [123, 456, 789, 2026]
SETS = ["FFpp_test", "CelebDFv2", "DFDC", "DFDCP"]

video = {r["model"]: {k: float(v) for k, v in r.items() if k != "model"}
         for r in csv.DictReader(open(PR / "video_auroc_per_checkpoint.csv"))}
held = json.load(open(PR / "heldout_results.json"))
lock = json.load(open(PR / "heldout_lock.json"))
add = json.load(open(ROOT / "work/BAKD_addendum/results/addendum_results.json"))
uadfv = json.load(open(ROOT / "work/BAKD_addendum3/results/fresh_results.json"))
report = json.load(open(PR / "report.json"))


def tci(x, level=0.90):
    x = np.asarray(x, float)
    n = len(x)
    m = float(x.mean())
    if n < 2:
        return dict(mean=m, ci90=[None, None], sd=None, n=n)
    sd = float(x.std(ddof=1))
    h = stats.t.ppf(0.5 + level / 2, n - 1) * sd / math.sqrt(n)
    return dict(mean=m, ci90=[m - h, m + h], sd=sd, n=n)


def seeds_of(arm, table):
    return [s for s in SEEDS if f"{arm}#s{s}@best" in table]


out = {"note": "post-hoc, descriptive; computed from frozen result files; no checkpoint re-scored"}

# ---------------------------------------------------------------- 1. per-dataset paired deltas (registered seeds)
arms_conf = ["SBI", "KD", "BAKD", "DEG", "RES320"]
per_ds = {}
for arm in arms_conf:
    ss = [s for s in seeds_of(arm, video) if f"E0#s{s}@best" in video]
    per_ds[arm] = {"seeds": ss}
    for ds in SETS + ["ood3"]:
        d = [video[f"{arm}#s{s}@best"][ds] - video[f"E0#s{s}@best"][ds] for s in ss]
        per_ds[arm][ds] = dict(tci(d), per_seed=d)
    dd = [np.mean([video[f"{arm}#s{s}@best"][k] - video[f"E0#s{s}@best"][k] for k in ("DFDC", "DFDCP")]) for s in ss]
    per_ds[arm]["DFDC+DFDCP"] = dict(tci(dd), per_seed=[float(v) for v in dd])
out["per_dataset_delta_vs_E0"] = per_ds
assert abs(per_ds["KD"]["ood3"]["mean"] - 3.4116) < 1e-3, per_ds["KD"]["ood3"]["mean"]
assert abs(per_ds["KD"]["DFDC+DFDCP"]["mean"] - 1.73) < 0.01

# share of the 3-OOD gain that comes from CDF (3-OOD is the unweighted mean of the three sets)
out["cdf_share_of_ood3_gain"] = {
    a: per_ds[a]["CelebDFv2"]["mean"] / 3 / per_ds[a]["ood3"]["mean"] for a in arms_conf if abs(per_ds[a]["ood3"]["mean"]) > 0.3}

# ---------------------------------------------------------------- 2. fraction of the teacher gap closed
teacher = video["GenD_teacher"]
e0 = {ds: np.mean([video[f"E0#s{s}@best"][ds] for s in SEEDS]) for ds in SETS + ["ood3"]}
gap = {}
for arm in arms_conf:
    gap[arm] = {}
    for ds in ["CelebDFv2", "DFDC", "DFDCP", "ood3"]:
        g = teacher[ds] - e0[ds]
        gap[arm][ds] = per_ds[arm][ds]["mean"] / g if g > 0 else None
out["teacher_video"] = {k: teacher[k] for k in SETS + ["ood3"]}
out["e0_video_mean"] = {k: float(v) for k, v in e0.items()}
out["teacher_gap_closed"] = gap

# ---------------------------------------------------------------- 3. seed variability and detectable effect
a3 = add["auc_3ood"]
arms_all = sorted({k.split("#")[0] for k in a3 if "#" in k})
var = {}
for arm in arms_all:
    v = [a3[f"{arm}#s{s}@best"] for s in SEEDS if f"{arm}#s{s}@best" in a3]
    var[arm] = dict(mean=float(np.mean(v)), sd=float(np.std(v, ddof=1)), n=len(v), per_seed=v)
# seed-paired SD of each MobileNetV4 lever against the baseline (four seeds); the earlier version used the
# kd_components contrasts (between distillation variants), which overstated the SD (review 2026-12-02, A-M2)
paired_sd = [[a3[f"{a}#s{s}@best"] - a3[f"E0#s{s}@best"] for s in SEEDS]
             for a in ["SBI", "KD", "BAKD", "DEG", "RES320", "KD-logit", "KD-feat", "KD-nogate", "LS"]]
sds = [float(np.std(p, ddof=1)) for p in paired_sd]
med_sd = float(np.median(sds))
# half-width of a 90% t-interval for a paired difference, n seeds, at the median paired SD
mde = {n: stats.t.ppf(0.95, n - 1) * med_sd / math.sqrt(n) for n in (3, 4, 5, 8, 10)}
# seeds needed for the interval of a +3.41 effect to clear +1.5 with its lower bound, at that SD
out["seed_variability"] = dict(per_arm_3ood=var, paired_sd_median=med_sd, paired_sd_range=[min(sds), max(sds)],
                               ci90_halfwidth_by_n=mde)

# ---------------------------------------------------------------- 4. dev-benchmark gain vs independent-cohort gain (arms)
ctr = ["SBI", "KD", "BAKD", "DEG", "RES320", "KD-logit", "KD-feat", "KD-nogate", "LS", "EffB0", "EffB0-KD"]
dev = {a: float(np.mean([a3[f"{a}#s{s}@best"] - a3[f"E0#s{s}@best"] for s in SEEDS if f"{a}#s{s}@best" in a3]))
       for a in ctr}
cohorts = {}
for ds in ("DFD", "WildDF"):
    cohorts[ds] = {a: add["heldout"][ds][a]["mean"] for a in ctr if a in add["heldout"][ds]}
cohorts["UADFV"] = {a: uadfv["contrasts"][f"{a} - E0"]["mean"] for a in ctr if f"{a} - E0" in uadfv["contrasts"]}
# BAKD held-out deltas come from the locked confirmatory file
for ds in ("DFD", "WildDF"):
    if "BAKD" not in cohorts[ds]:
        cohorts[ds]["BAKD"] = held["paired_vs_E0"]["BAKD"][ds]["delta_pp"]
# consistency check: Addendum-1 KD held-out deltas equal the locked file
for ds in ("DFD", "WildDF"):
    assert abs(cohorts[ds]["KD"] - held["paired_vs_E0"]["KD"][ds]["delta_pp"]) < 1e-3, ds
rank = {}
for ds, c in cohorts.items():
    common = [a for a in ctr if a in c]
    x = [dev[a] for a in common]
    y = [c[a] for a in common]
    rho, p = stats.spearmanr(x, y)
    tau, pt = stats.kendalltau(x, y)
    rank[ds] = dict(n=len(common), spearman=float(rho), spearman_p=float(p), kendall=float(tau), kendall_p=float(pt))
pair = {}
for d1, d2 in (("DFD", "WildDF"), ("DFD", "UADFV"), ("WildDF", "UADFV")):
    common = [a for a in ctr if a in cohorts[d1] and a in cohorts[d2]]
    rho, p = stats.spearmanr([cohorts[d1][a] for a in common], [cohorts[d2][a] for a in common])
    pair[f"{d1}~{d2}"] = dict(n=len(common), spearman=float(rho), spearman_p=float(p))
above = {ds: sorted(a for a, v in c.items() if v > 1.5) for ds, c in cohorts.items()}
below = {ds: sorted(a for a, v in c.items() if v < -1.5) for ds, c in cohorts.items()}
out["dev_vs_cohort"] = dict(dev_delta=dev, cohort_delta=cohorts, rank_agreement=rank, cohort_pairs=pair,
                            above_margin=above, below_margin=below)

# ---------------------------------------------------------------- 5. H4: error-rate reduction vs AUROC gain
h4 = add["h4_control"]
rate = h4["rate_pp"]
pts = [dict(ckpt=k, arm=k.split("#")[0], rate=rate[k], auc=a3[k]) for k in rate if k in a3]
nd = h4["non_distilled_arms"]
x = np.array([p["auc"] for p in pts if p["arm"] in nd + ["E0"]])
y = np.array([p["rate"] for p in pts if p["arm"] in nd + ["E0"]])
fit = stats.linregress(x, y)
out["h4_scatter"] = dict(points=pts, non_distilled=nd, ols_slope=float(fit.slope), ols_intercept=float(fit.intercept),
                         r=float(fit.rvalue), reported_slope=h4["slope_rate_per_auc_point"],
                         kd_predicted=h4["kd_vs_prediction"]["predicted"], kd_observed=h4["kd_vs_prediction"]["observed"])

# ---------------------------------------------------------------- 6. DF40 per method
pm = held["results"]["DF40_per_method"]
flags = {m: bool(v["confound_flag"]) for m, v in lock["sets"]["DF40"]["pipeline_audit_per_method"].items()}
bytes_auc = {m: v["bytes_auc"] for m, v in lock["sets"]["DF40"]["pipeline_audit_per_method"].items()}
df40 = {}
for m, v in pm.items():
    row = dict(flag=flags[m], bytes_auc=bytes_auc[m], teacher=100 * v["GenD_teacher"],
               E0=100 * float(np.mean([v[f"E0#s{s}@best"] for s in SEEDS])))
    for arm in ["KD", "BAKD", "SBI", "DEG", "RES320"]:
        ss = seeds_of(arm, v)
        row[arm] = 100 * float(np.mean([v[f"{arm}#s{s}@best"] for s in ss]))
        row[f"{arm}-E0"] = 100 * float(np.mean([v[f"{arm}#s{s}@best"] - v[f"E0#s{s}@best"] for s in ss]))
    df40[m] = row
ms = sorted(df40)
kd_gain = [df40[m]["KD-E0"] for m in ms]
rho_t, p_t = stats.spearmanr([df40[m]["teacher"] for m in ms], kd_gain)
rho_b, p_b = stats.spearmanr([df40[m]["bytes_auc"] for m in ms], kd_gain)
rho_e, p_e = stats.spearmanr([df40[m]["E0"] for m in ms], kd_gain)
out["df40_per_method"] = dict(
    rows=df40, n_flagged=sum(flags.values()), n_unflagged=len(flags) - sum(flags.values()),
    kd_gain_vs_teacher=dict(spearman=float(rho_t), p=float(p_t)),
    kd_gain_vs_bytes_auc=dict(spearman=float(rho_b), p=float(p_b)),
    kd_gain_vs_E0=dict(spearman=float(rho_e), p=float(p_e)),
    e0_below_chance=sorted(m for m in ms if df40[m]["E0"] < 50),
    kd_positive=sum(df40[m]["KD-E0"] > 0 for m in ms))

# ---------------------------------------------------------------- 7. teacher on FF++ manipulations; training cost
out["teacher_ffpp"] = [r for r in csv.DictReader(open(PR / "teacher_diagnostic.csv"))]
tm = report["efficiency"]["train_min"]
cost = {}
for arm in ["E0", "KD", "BAKD", "SBI", "DEG", "RES320"]:
    v = [tm[f"{arm}#s{s}"] for s in SEEDS if f"{arm}#s{s}" in tm]
    cost[arm] = dict(mean_min=float(np.mean(v)), n=len(v))
out["train_minutes_T4"] = cost
out["teacher_cache_min"] = report["efficiency"]["teacher_cache_min"]

(HERE / "posthoc.json").write_text(json.dumps(out, indent=1))
print(json.dumps({k: out[k] for k in ("cdf_share_of_ood3_gain", "teacher_gap_closed")}, indent=1))
print("rank", json.dumps(rank, indent=1), json.dumps(pair, indent=1))
print("above", above, "below", below)
print("h4 slope", fit.slope, h4["slope_rate_per_auc_point"], "r", fit.rvalue)
print("df40", out["df40_per_method"]["kd_gain_vs_teacher"], out["df40_per_method"]["kd_gain_vs_bytes_auc"],
      out["df40_per_method"]["kd_gain_vs_E0"], out["df40_per_method"]["e0_below_chance"], out["df40_per_method"]["kd_positive"])
print("sd", med_sd, mde)
print("cost", cost)
for a in arms_conf:
    print(a, {ds: round(per_ds[a][ds]["mean"], 2) for ds in SETS + ["DFDC+DFDCP", "ood3"]},
          {ds: [round(c, 2) for c in per_ds[a][ds]["ci90"]] for ds in ["CelebDFv2", "DFDC", "DFDCP", "FFpp_test"]})
