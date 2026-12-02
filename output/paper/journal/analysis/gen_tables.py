#!/usr/bin/env python3
"""Appendix tables of the journal version, written as LaTeX into ../tables/ from the frozen result files.

Run after posthoc.py:  python gen_tables.py"""
import csv
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
OUT = HERE.parent / "tables"
OUT.mkdir(exist_ok=True)
PR = ROOT / "work/BAKD_eval/paper_results"
P = json.load(open(HERE / "posthoc.json"))
add = json.load(open(ROOT / "work/BAKD_addendum/results/addendum_results.json"))
held = json.load(open(PR / "heldout_results.json"))
uadfv = json.load(open(ROOT / "work/BAKD_addendum3/results/fresh_results.json"))
rerun = ROOT / "work/BAKD_rerun42/results/rerun42_tables.md"
SEEDS = [123, 456, 789, 2026]
NAME = {"E0": "Baseline", "SBI": "+ SBI", "KD": "KD (gated)", "BAKD": "BAKD", "DEG": "+ Degradation",
        "RES320": "+ 320 px", "KD-logit": "KD logit-only", "KD-feat": "KD feature-only", "KD-nogate": "KD ungated",
        "LS": "Label smoothing", "EffB0": "EffNet-B0", "EffB0-KD": "EffNet-B0 + KD"}
ORDER = ["E0", "SBI", "KD", "BAKD", "DEG", "RES320", "KD-logit", "KD-feat", "KD-nogate", "LS", "EffB0", "EffB0-KD"]


def write(name, body):
    (OUT / f"{name}.tex").write_text(body, encoding="utf-8")
    print("wrote", name)


# ---------------------------------------------------------------- per-seed 3-OOD
a3 = add["auc_3ood"]
rows = []
for arm in ORDER:
    cells = []
    for s in SEEDS:
        k = f"{arm}#s{s}@best"
        cells.append(f"{a3[k]:.2f}" if k in a3 else "---")
    v = [a3[f"{arm}#s{s}@best"] for s in SEEDS if f"{arm}#s{s}@best" in a3]
    post = "$^{\\dagger}$" if arm in ("SBI", "DEG", "RES320") else ""
    rows.append(f"{NAME[arm]} & " + " & ".join(cells[:3]) + f" & {cells[3]}{post} & {np.mean(v):.2f} & {np.std(v, ddof=1):.2f} \\\\")
write("app_seeds", "\n".join([
    r"\begin{table}[t]", r"\centering",
    r"\caption{3-OOD video AUROC (\%) of every variant per seed, with mean and standard deviation. $^{\dagger}$Seed 2026 is post-hoc (Addendum 1) for SBI, Degradation, and 320 px. Seed 42 under the final code (Addendum 2): baseline 74.85, KD 78.46.}",
    r"\label{tab:app-seeds}", r"\footnotesize", r"\setlength{\tabcolsep}{3pt}",
    r"\begin{tabular}{@{}lrrrrrr@{}}", r"\toprule",
    r"Variant & 123 & 456 & 789 & 2026 & Mean & SD \\", r"\midrule", *rows,
    r"\midrule", f"\\textit{{GenD teacher}} & \\multicolumn{{4}}{{c}}{{\\textit{{{a3['GenD_teacher']:.2f}}}}} & & \\\\",
    r"\bottomrule", r"\end{tabular}", r"\end{table}"]))

# ---------------------------------------------------------------- absolute cohort AUROC
pac = held["per_arm_confirmatory"]
e0 = {ds: 100 * pac["E0"][ds]["mean"] for ds in ("DFD", "WildDF", "DF40_method_mean", "DF40_method_mean_unflagged")}
rows = []
for arm in ORDER:
    if arm == "E0":
        vals = [e0["DFD"], e0["WildDF"], e0["DF40_method_mean"], e0["DF40_method_mean_unflagged"]]
    elif arm in add["heldout"]["DFD"]:
        vals = [e0["DFD"] + add["heldout"]["DFD"][arm]["mean"], e0["WildDF"] + add["heldout"]["WildDF"][arm]["mean"],
                e0["DF40_method_mean"] + add["heldout"]["DF40"][arm]["mean"], None]
        if arm == "KD":
            vals[3] = 100 * pac["KD"]["DF40_method_mean_unflagged"]["mean"]
    else:  # BAKD: locked confirmatory file
        vals = [100 * pac[arm][ds]["mean"] for ds in ("DFD", "WildDF", "DF40_method_mean", "DF40_method_mean_unflagged")]
    u = uadfv["mean_auc"][arm]
    rows.append(f"{NAME[arm]} & " + " & ".join("---" if v is None else f"{v:.2f}" for v in vals) + f" & {u:.2f} \\\\")
t = {ds: 100 * held["results"][ds]["GenD_teacher"] for ds in ("DFD", "WildDF", "DF40_method_mean", "DF40_method_mean_unflagged")}
write("app_cohorts", "\n".join([
    r"\begin{table}[t]", r"\centering",
    r"\caption{Video AUROC (\%) on the independent cohorts, mean over four seeds (BAKD and the locked arms: confirmatory seeds; SBI, Degradation, 320 px include the post-hoc seed). DF40: unweighted mean over its 20 methods, and over the six methods not flagged by the file-size audit (reported for baseline, KD, and BAKD, which have four confirmatory seeds).}",
    r"\label{tab:app-cohorts}", r"\footnotesize", r"\setlength{\tabcolsep}{3pt}",
    r"\begin{tabular}{@{}lrrrrr@{}}", r"\toprule",
    r"Variant & DFD & WildDF & DF40 & DF40 unfl. & UADFV \\", r"\midrule", *rows, r"\midrule",
    f"\\textit{{GenD teacher}} & \\textit{{{t['DFD']:.2f}}} & \\textit{{{t['WildDF']:.2f}}} & \\textit{{{t['DF40_method_mean']:.2f}}} & \\textit{{{t['DF40_method_mean_unflagged']:.2f}}} & \\textit{{{uadfv['teacher_auc']:.2f}}} \\\\",
    r"\bottomrule", r"\end{tabular}", r"\end{table}"]))

# ---------------------------------------------------------------- DF40 per method
d = P["df40_per_method"]["rows"]
ms = sorted(d, key=lambda m: d[m]["E0"])
rows = [f"{m.replace('_', r'\_')}{'' if d[m]['flag'] else '$^{*}$'} & {d[m]['bytes_auc']:.2f} & {d[m]['teacher']:.1f} & {d[m]['E0']:.1f} & "
        + " & ".join(f"{d[m][a + '-E0']:+.1f}" for a in ("KD", "BAKD", "SBI", "DEG", "RES320")) + r" \\" for m in ms]
write("app_df40", "\n".join([
    r"\begin{table}[t]", r"\centering",
    r"\caption{DF40 per forgery method (video AUROC, \%). Size: AUROC of mean frame file size alone (the audit flags methods with $\max(\mathrm{AUC},1-\mathrm{AUC})\ge0.75$; $^{*}$not flagged). Teacher and baseline AUROC; seed-paired differences of each lever to the baseline (points; registered seeds).}",
    r"\label{tab:app-df40}", r"\footnotesize", r"\setlength{\tabcolsep}{2.2pt}",
    r"\begin{tabular}{@{}lrrrrrrrr@{}}", r"\toprule",
    r"Method & Size & Teach. & Base & KD & BAKD & SBI & Deg. & 320 \\", r"\midrule", *rows,
    r"\bottomrule", r"\end{tabular}", r"\end{table}"]))

# ---------------------------------------------------------------- teacher on FF++ manipulations
tf = {(r["split"], r["fake_group"]): float(r["teacher_auc_vs_real"]) for r in P["teacher_ffpp"]}
groups = ["Deepfakes", "Face2Face", "FaceSwap", "NeuralTextures", "FF_all", "SBI"]
lab = {"FF_all": "All FF++ fakes", "SBI": "Our SBI blends"}
rows = [f"{lab.get(g, g)} & {tf[('train', g)]:.3f} & {tf[('val', g)]:.3f} \\\\" for g in groups]
write("app_teacher", "\n".join([
    r"\begin{table}[t]", r"\centering",
    r"\caption{Teacher frame-level AUROC, real FF++ frames against each fake group, on the training and validation splits.}",
    r"\label{tab:app-teacher}", r"\footnotesize",
    r"\begin{tabular}{@{}lrr@{}}", r"\toprule", r"Fake group & Train & Validation \\", r"\midrule", *rows,
    r"\bottomrule", r"\end{tabular}", r"\end{table}"]))

# ---------------------------------------------------------------- Addendum 2 per benchmark (post-hoc view)
R = json.load(open(HERE / "posthoc_review.json"))["addendum2_per_benchmark"]
cols = ["FFpp_test", "CelebDFv2", "DFDC", "DFDCP", "ood3"]
rows = []
for ck, lab in (("best", "Best-validation"), ("final", "Final epoch")):
    rows.append(r"\multicolumn{6}{@{}l}{\textit{" + lab + r" checkpoint}} \\")
    for arm, name in (("E0", "Baseline"), ("KD", "KD")):
        r = R[f"{arm}@{ck}"]
        rows.append(f"{name}, earlier code & " + " & ".join(f"{r[c]['old']:.2f}" for c in cols) + r" \\")
        rows.append(f"{name}, final code & " + " & ".join(f"{r[c]['cur']:.2f}" for c in cols) + r" \\")
        rows.append(r"\quad change & " + " & ".join(f"{r[c]['diff']:+.2f}" for c in cols) + r" \\")
write("app_rerun42", "\n".join([
    r"\begin{table}[t]", r"\centering",
    r"\caption{Addendum 2 per benchmark: seed 42 trained with the earlier and with the final training code (video AUROC, \%). The registered rule used the best-validation checkpoint; the final-epoch rows are a post-hoc view. KD's best-validation checkpoint is its final epoch under both codes.}",
    r"\label{tab:app-rerun42}", r"\footnotesize", r"\setlength{\tabcolsep}{2.6pt}",
    r"\begin{tabular}{@{}lrrrrr@{}}", r"\toprule", r"Seed 42 & FF++ & CDF & DFDC & DFDCP & 3-OOD \\", r"\midrule", *rows,
    r"\bottomrule", r"\end{tabular}", r"\end{table}"]))

# ---------------------------------------------------------------- per-benchmark deltas incl. EfficientNet-B0
eb = add["effb0"]; sb = add["second_backbone"]
names = [("SBI", "+ SBI"), ("KD", "KD"), ("BAKD", "BAKD"), ("DEG", "+ Degradation"), ("RES320", "+ 320 px")]
rows = []
for a, nm in names:
    d = P["per_dataset_delta_vs_E0"][a]
    rows.append(f"{nm} & " + " & ".join(f"${d[k]['mean']:+.2f}$" for k in ("CelebDFv2", "DFDC", "DFDCP", "ood3")) + r" \\")
rows.append(r"\midrule")
rows.append("EffNet-B0 & " + " & ".join(f"${eb[k]['mean']:+.2f}$" for k in ("CelebDFv2", "DFDC", "DFDCP", "3-OOD")) + r" \\")
rows.append(r"EffNet-B0 + KD vs.\ EffNet-B0 & " + " & ".join(
    f"${sb['EffB0-KD - EffB0 (' + k + ')']['mean']:+.2f}$" for k in ("CelebDFv2", "DFDC", "DFDCP", "3-OOD")) + r" \\")
write("app_perbench", "\n".join([
    r"\begin{table}[t]", r"\centering",
    r"\caption{Seed-paired video-AUROC differences per development benchmark (points). Upper block: registered levers against the MobileNetV4 baseline (registered seeds). Lower block (post-hoc, four seeds): EfficientNet-B0 against the MobileNetV4 baseline, and distillation within EfficientNet-B0. Per-benchmark scores of the other Addendum 1 arms were not exported from the run and are not reported.}",
    r"\label{tab:app-perbench}", r"\footnotesize", r"\setlength{\tabcolsep}{3pt}",
    r"\begin{tabular}{@{}lrrrr@{}}", r"\toprule", r"Variant & CDF & DFDC & DFDCP & 3-OOD \\", r"\midrule", *rows,
    r"\bottomrule", r"\end{tabular}", r"\end{table}"]))
