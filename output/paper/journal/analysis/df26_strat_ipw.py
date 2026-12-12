"""Post-hoc (review response, Q5): two more DF26 bit-rate adjustments.

(a) Stratification: within each generator subset, videos are split into bit-rate
    quintiles (pooled real+fake, log bit rate); AUROC is computed in every stratum
    with at least 5 real and 5 fake videos and averaged with stratum-size weights.
(b) Inverse-propensity weighting: within each generator subset, a logistic model
    P(fake | log bit rate, log PNG size) gives weights 1/p (fake) and 1/(1-p) (real),
    with p clipped to [0.05, 0.95]; weighted AUROC.
Macro = mean over generator subsets. Contrasts are seed-paired with 90% t-intervals,
for the same arm pairs as q1_reanalysis.py. Data loading reuses q1_reanalysis.py.
"""
import json, math, pathlib, sys
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import q1_reanalysis as Q  # noqa: E402
A11 = Q.A11

lock = json.loads((Q.WORK / "BAKD_addendum11/results/df26_lock.json").read_text(encoding="utf-8"))
vs = [v for v in lock["videos"] if not v["excluded"]]
rows = []
for v in vs:
    br = v["bytes"] / (v["n_frames"] / v["fps"]) if v["fps"] > 0 and v["n_frames"] > 0 else float("nan")
    rows.append(dict(video=v["key"], label=v["label"], scenario=v["scenario"], generator=v["generator"],
                     log_br=math.log1p(br), log_png=math.log1p(float(np.mean(v["png_bytes"])))))
meta = pd.DataFrame(rows)
fm = pd.DataFrame([dict(member=f'{v["key"]}/{j:02d}.png', video=v["key"]) for v in vs for j in range(len(v["indices"]))])
parts = []
for sp in sorted((Q.CACHE / "df26_scores").glob("g*.csv.gz")):
    d = pd.read_csv(sp)
    assert list(d["member"]) == list(fm["member"])
    parts.append(d.drop(columns=["member"]))
FR = pd.concat([fm] + parts, axis=1)
VT = meta.merge(FR.groupby("video", as_index=False).mean(numeric_only=True), on="video")
sub = A11.subsets(VT)
cols = [c for c in VT.columns if "#s" in c or c in ("GenD_teacher", "FA_teacher")]
raw = A11.per_checkpoint(VT, cols, sub)

strat = {c: [] for c in cols}
ipw = {c: [] for c in cols}
n_strata = {}
clip_share = {}
n_real = {}
for g, (fi, ri) in sub.items():
    idx = np.concatenate([fi, ri])
    y = VT.loc[idx, "label"].to_numpy()
    lb = VT.loc[idx, "log_br"].to_numpy()
    q = pd.qcut(lb, 5, labels=False, duplicates="drop")
    ok = [k for k in np.unique(q) if (y[q == k] == 1).sum() >= 5 and (y[q == k] == 0).sum() >= 5]
    n_strata[g] = len(ok)
    X = VT.loc[idx, ["log_br", "log_png"]].to_numpy()
    X = (X - X.mean(0)) / X.std(0)
    p_raw = LogisticRegression(C=1e6, max_iter=1000).fit(X, y).predict_proba(X)[:, 1]
    clip_share[g] = round(float(np.mean((p_raw < 0.05) | (p_raw > 0.95))), 3)
    n_real[g] = int(len(ri))
    p = np.clip(p_raw, 0.05, 0.95)
    w = np.where(y == 1, 1 / p, 1 / (1 - p))
    for c in cols:
        s = VT.loc[idx, c].to_numpy(float)
        if ok:
            aucs = [roc_auc_score(y[q == k], s[q == k]) * 100 for k in ok]
            sizes = [(q == k).sum() for k in ok]
            strat[c].append(float(np.average(aucs, weights=sizes)))
        ipw[c].append(roc_auc_score(y, s, sample_weight=w) * 100)
strat = {c: float(np.mean(v)) for c, v in strat.items() if v}
ipw = {c: float(np.mean(v)) for c, v in ipw.items()}

PAIRS = [("KD - E0 (8s)", "KD", "E0", A11.SEEDS8), ("KD - E0 (4s)", "KD", "E0", A11.SEEDS4),
         ("BAKD - E0 (8s)", "BAKD", "E0", A11.SEEDS8), ("EffB0-KD - EffB0 (4s)", "EffB0-KD", "EffB0", A11.SEEDS4),
         ("MNV3-KD - MNV3 (4s)", "MNV3-KD", "MNV3", A11.SEEDS4), ("KDL-G - E0-S (4s)", "KDL-G", "E0-S", A11.SEEDS4),
         ("KDL-FA - E0-S (4s)", "KDL-FA", "E0-S", A11.SEEDS4)]
out = {"note": "post hoc; review Q5", "strata_per_generator": n_strata, "ipw_clipped_share": clip_share, "n_real_per_subset": n_real, "contrasts": {}}
rawm = {c: raw[c]["macro"] for c in cols}
for lab, a, b, seeds in PAIRS:
    out["contrasts"][lab] = {}
    for name, m in [("raw", rawm), ("stratified_q5", strat), ("ipw", ipw)]:
        out["contrasts"][lab][name] = Q.t90_ci([m[f"{a}#s{s}@best"] - m[f"{b}#s{s}@best"] for s in seeds])
json.dump(out, open(HERE / "df26_strat_ipw.json", "w"), indent=1)
for lab, d in out["contrasts"].items():
    print(lab, {k: (round(v["mean"], 2), round(v["lo"], 2), round(v["hi"], 2)) if "lo" in v else v for k, v in d.items()})
print(n_strata)
