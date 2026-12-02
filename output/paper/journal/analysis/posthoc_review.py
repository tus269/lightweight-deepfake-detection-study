#!/usr/bin/env python3
"""Post-hoc analyses added in response to the 2026-12-02 peer review (descriptive, no verdict changes).

Reads the same frozen result files as posthoc.py plus two small summaries copied by hand from
training histories on Drive (history.csv of each run; Drive file ids listed in HISTORY_SOURCES).
Writes posthoc_review.json next to this script.

  1. lever-versus-baseline seed-paired SDs and the 90% half-widths they imply
  2. rank agreement development gain vs cohort gain: seed bootstrap intervals, leave-one-out range
  3. DF40: distillation versus the teacher-free degradation lever per method; CDF-real sharing
  4. Addendum 2 per benchmark, best-validation and final checkpoints
  5. training-history summary (final training BCE, best/final FF++ validation AUROC)
Run: python posthoc_review.py
"""
import json
import math
from pathlib import Path

import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
PR = ROOT / "work/BAKD_eval/paper_results"
SEEDS = [123, 456, 789, 2026]
add = json.load(open(ROOT / "work/BAKD_addendum/results/addendum_results.json"))
held = json.load(open(PR / "heldout_results.json"))
uadfv = json.load(open(ROOT / "work/BAKD_addendum3/results/fresh_results.json"))
rerun = json.load(open(ROOT / "work/BAKD_rerun42/results/rerun42_results.json"))
P = json.load(open(HERE / "posthoc.json"))
a3 = add["auc_3ood"]
out = {"note": "post-hoc, descriptive, added after the 2026-12-02 review; no checkpoint re-scored"}

# ---------------------------------------------------------------- 1. lever-vs-baseline paired SDs
levers = ["SBI", "KD", "BAKD", "DEG", "RES320", "KD-logit", "KD-feat", "KD-nogate", "LS"]
sd = {}
for a in levers:
    d = [a3[f"{a}#s{s}@best"] - a3[f"E0#s{s}@best"] for s in SEEDS if f"{a}#s{s}@best" in a3]
    sd[a] = float(np.std(d, ddof=1))
med = float(np.median(list(sd.values())))
hw = {n: float(stats.t.ppf(0.95, n - 1) * med / math.sqrt(n)) for n in (3, 4, 5, 8)}
out["paired_sd_vs_E0"] = dict(per_lever=sd, median=med, range=[min(sd.values()), max(sd.values())], halfwidth90=hw)

# ---------------------------------------------------------------- 2. rank agreement with seed bootstrap
ctr = ["SBI", "KD", "BAKD", "DEG", "RES320", "KD-logit", "KD-feat", "KD-nogate", "LS", "EffB0", "EffB0-KD"]
dev_ps = {a: np.array([a3[f"{a}#s{s}@best"] - a3[f"E0#s{s}@best"] for s in SEEDS]) for a in ctr}
coh_ps = {"DFD": {}, "WildDF": {}, "UADFV": {}}
for ds in ("DFD", "WildDF"):
    for a in ctr:
        if a == "BAKD":
            coh_ps[ds][a] = np.array(held["paired_vs_E0"]["BAKD"][ds]["per_seed_pp"])
        else:
            coh_ps[ds][a] = np.array(add["heldout"][ds][a]["per_seed"])
for a in ctr:
    c = uadfv["contrasts"][f"{a} - E0"]
    assert c["seeds"] == SEEDS
    coh_ps["UADFV"][a] = np.array(c["per_seed"])
rng = np.random.default_rng(20261202)
B = 4000
rank = {}
for ds, c in coh_ps.items():
    x = np.array([dev_ps[a].mean() for a in ctr])
    y = np.array([c[a].mean() for a in ctr])
    rho = float(stats.spearmanr(x, y)[0])
    boot = []
    for _ in range(B):
        xb, yb = [], []
        for a in ctr:  # resample seeds within each variant, keeping dev and cohort paired by seed
            i = rng.integers(0, 4, 4)
            xb.append(dev_ps[a][i].mean())
            yb.append(c[a][i].mean())
        boot.append(stats.spearmanr(xb, yb)[0])
    loo = [float(stats.spearmanr(np.delete(x, k), np.delete(y, k))[0]) for k in range(len(ctr))]
    k_deg = ctr.index("DEG")
    rank[ds] = dict(rho=rho, ci90=[float(np.percentile(boot, 5)), float(np.percentile(boot, 95))],
                    loo_range=[min(loo), max(loo)], without_DEG=loo[k_deg])
out["rank_agreement"] = rank

# ---------------------------------------------------------------- 3. DF40: KD vs degradation per method; shared CDF reals
rows = P["df40_per_method"]["rows"]
ms = sorted(rows)
kd = np.array([rows[m]["KD-E0"] for m in ms])
deg = np.array([rows[m]["DEG-E0"] for m in ms])
teach = np.array([rows[m]["teacher"] for m in ms])
base = np.array([rows[m]["E0"] for m in ms])
out["df40_kd_vs_deg"] = dict(
    spearman_kd_deg=float(stats.spearmanr(kd, deg)[0]),
    spearman_deg_base=float(stats.spearmanr(deg, base)[0]),
    spearman_kdminusdeg_teacher=list(map(float, stats.spearmanr(kd - deg, teach))),
    n_kd_above_deg=int((kd > deg).sum()), n=len(ms),
    mean_kd=float(kd.mean()), mean_deg=float(deg.mean()))
# variants with a video-level CDF delta: is the DF40 gain predicted by the CDF gain (same 178 real videos)?
cdf = {a: P["per_dataset_delta_vs_E0"][a]["CelebDFv2"]["mean"] for a in ["SBI", "KD", "BAKD", "DEG", "RES320"]}
cdf["EffB0"] = add["effb0"]["CelebDFv2"]["mean"]
cdf["EffB0-KD"] = cdf["EffB0"] + add["second_backbone"]["EffB0-KD - EffB0 (CelebDFv2)"]["mean"]
df40 = {a: (held["paired_vs_E0"]["BAKD"]["DF40_method_mean"]["delta_pp"] if a == "BAKD"
            else add["heldout"]["DF40"][a]["mean"]) for a in cdf}
va = sorted(cdf)
out["cdf_vs_df40_gain"] = dict(variants=va, cdf=[cdf[a] for a in va], df40=[df40[a] for a in va],
                               spearman=float(stats.spearmanr([cdf[a] for a in va], [df40[a] for a in va])[0]),
                               pearson=float(stats.pearsonr([cdf[a] for a in va], [df40[a] for a in va])[0]))

# ---------------------------------------------------------------- 4. Addendum 2 per benchmark
t = {r["model"]: r for r in rerun["table"]}
a2 = {}
for ck in ("best", "final"):
    for arm in ("E0", "KD"):
        old, cur = t[f"{arm}-old@{ck}"], t[f"{arm}-cur@{ck}"]
        a2[f"{arm}@{ck}"] = {k: dict(old=old[k], cur=cur[k], diff=cur[k] - old[k])
                             for k in ("FFpp_test", "CelebDFv2", "DFDC", "DFDCP", "ood3")}
    a2[f"KD-E0@{ck}"] = dict(old=t[f"KD-old@{ck}"]["ood3"] - t[f"E0-old@{ck}"]["ood3"],
                             cur=t[f"KD-cur@{ck}"]["ood3"] - t[f"E0-cur@{ck}"]["ood3"])
out["addendum2_per_benchmark"] = a2

# ---------------------------------------------------------------- 5. training histories (values read from Drive history.csv)
HISTORY_SOURCES = {  # Drive file ids of the history files the values below were read from
    "E0#s123": "1IXNWePvElvceaJvhIb6V7V_C8aFFSOQ_", "E0#s456": "1I2bIBQ9BUaxfkTfwY6htZ7kge9PsyB0G",
    "E0#s789": "1SmH5Tj_EUvRFCGD1ZNOk0fMeGPuIAlQw", "E0#s2026": "1IftVzfCmbHmV6B8i6mrM5A6k0_TFfbcf",
    "KD#s123": "11AAu-ABdRncwIJLDXKf8VKbxLKJYiF1E", "KD#s456": "1iD8oPEGFZil6ZRKTaXFH0JZiP3Fc1zIy",
    "KD#s789": "1elKcV-TNzEk4CbvorpBYgKmcH3QfbDMq", "KD#s2026": "1YP45aA82BhmOMfbNWpk3-U5VRKmXDDNI",
    "E0-old#s42": "1Qq6kEhet0T_msU82oI61jC2mru55wBtB", "E0-cur#s42": "1m373MwDujaXrzThWsWyihR_4gtlGcVWX"}
final_bce = {"E0#s123": 0.036136, "E0#s456": 0.036614, "E0#s789": 0.035033, "E0#s2026": 0.036752,
             "KD#s123": 0.051551, "KD#s456": 0.054451, "KD#s789": 0.051147, "KD#s2026": 0.053929,
             "E0-old#s42": 0.033267, "E0-cur#s42": 0.035668}
final_val = {"E0#s123": 0.97816, "E0#s456": 0.98084, "E0#s789": 0.98162, "E0#s2026": 0.97941,
             "KD#s123": 0.97932, "KD#s456": 0.97983, "KD#s789": 0.97865, "KD#s2026": 0.97656,
             "E0-old#s42": 0.98506, "E0-cur#s42": 0.98000}
best = {"E0-old#s42": dict(epoch=13, val=0.98517), "E0-cur#s42": dict(epoch=10, val=0.98114)}
e0b = [final_bce[f"E0#s{s}"] for s in SEEDS]
kdb = [final_bce[f"KD#s{s}"] for s in SEEDS]
out["training_history"] = dict(sources=HISTORY_SOURCES, final_bce=final_bce, final_val_ff_auc=final_val, seed42_best=best,
                               e0_final_bce_mean=float(np.mean(e0b)), kd_final_bce_mean=float(np.mean(kdb)),
                               e0_final_val_mean=float(np.mean([final_val[f"E0#s{s}"] for s in SEEDS])),
                               kd_final_val_mean=float(np.mean([final_val[f"KD#s{s}"] for s in SEEDS])))

(HERE / "posthoc_review.json").write_text(json.dumps(out, indent=1))
print(json.dumps({k: out[k] for k in ("paired_sd_vs_E0", "rank_agreement", "df40_kd_vs_deg", "cdf_vs_df40_gain")}, indent=1))
for k, v in a2.items():
    print(k, {kk: (round(vv["diff"], 2) if isinstance(vv, dict) else round(vv, 2)) for kk, vv in v.items()})
print(out["training_history"]["e0_final_bce_mean"], out["training_history"]["kd_final_bce_mean"],
      out["training_history"]["e0_final_val_mean"], out["training_history"]["kd_final_val_mean"])
