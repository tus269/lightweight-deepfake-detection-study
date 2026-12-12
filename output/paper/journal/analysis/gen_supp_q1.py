#!/usr/bin/env python3
"""Generate Supplementary Tables S15-S18 (.tex) from q1_reanalysis.json for supplement_short.qmd."""
import json
import pathlib

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
TAB = ROOT / "tables"
TAB.mkdir(exist_ok=True)
Q = json.loads((HERE / "q1_reanalysis.json").read_text(encoding="utf-8"))


def fmt_ci(lo, hi, p=2):
    return rf"\ci{{{lo:.{p}f}}}{{{hi:.{p}f}}}"


# ------------------------------------------------------------------------------
# Table S15: Crossed REML Mixed-Effects & Parametric Bootstrap Variance Model
# ------------------------------------------------------------------------------
rm = Q["crossed_reml"]["matched_S1_S6_S7"]
ra = Q["crossed_reml"]["all_5_sessions_S1_S3_S6_S7_S9"]
am = Q["crossed_reml"]["matched_arm_specific_session_sd"]
aa = Q["crossed_reml"]["all_5_arm_specific_session_sd"]
bm = Q["crossed_reml"]["matched_param_bootstrap"]

s15 = [
    r"\begin{table*}[t]",
    r"\centering",
    r"\caption{Crossed linear mixed-effects REML models on MNV4-S 3-OOD video AUROC (\%). Left/middle: fixed KD effect ($\hat{\beta}_{\mathrm{KD}}$), $\mathrm{df}_{\mathrm{sess}}$ $t$-intervals, and variance components (SDs in AUROC points). Right: arm-specific session-SD REML fits showing session drift concentrates on E0. Matched spans S1, S6, S7 (24 runs, 8 seeds); All-5 adds S3 and S9 logit-only (34 runs). Bootstrap: parametric $B=2{,}000$ draws from the fitted covariance matrix.}",
    r"\label{tab:supp-mixed}",
    r"\scriptsize",
    r"\setlength{\tabcolsep}{3.0pt}",
    r"\begin{tabular}{@{}l r r c cccc@{}}",
    r"\toprule",
    r"Model scope & Runs/Sess. & $\hat{\beta}_{\mathrm{KD}}$ (SE) & 90\% / 95\% $t$-CI & $\hat{\sigma}_{\mathrm{seed}}$ & $\hat{\sigma}_{\mathrm{sess}}$ & $\hat{\sigma}_{\mathrm{arm}\times\mathrm{sess}}$ & $\hat{\sigma}_{\varepsilon}$ \\",
    r"\midrule",
    rf"Matched REML (S1, S6, S7) & 24 / 3 & $+{rm['beta_kd']:.2f}$ ({rm['se_beta_kd']:.2f}) & {fmt_ci(*rm['t_ci90_df_sess'])} / {fmt_ci(*rm['t_ci95_df_sess'])} & {rm['sigma_seed']:.2f} & {rm['sigma_session']:.2f} & {rm['sigma_arm_x_session']:.2f} & {rm['sigma_resid']:.2f} \\",
    rf"\quad Param.\ boot.\ 90\% CI ($B=2{{,}}000$) & --- & --- & $\mathrm{{ICC}}={rm['contrast_icc_session']:.2f}$ {fmt_ci(*bm['contrast_icc_session']['ci90'])} & {fmt_ci(*bm['sigma_seed']['ci90'])} & {fmt_ci(*bm['sigma_session']['ci90'])} & {fmt_ci(*bm['sigma_arm_x_session']['ci90'])} & {fmt_ci(*bm['sigma_resid']['ci90'])} \\",
    rf"All-5 REML (+S3, +S9 logit) & 34 / 5 & $+{ra['beta_kd']:.2f}$ ({ra['se_beta_kd']:.2f}) & {fmt_ci(*ra['t_ci90_df_sess'])} / {fmt_ci(*ra['t_ci95_df_sess'])} & {ra['sigma_seed']:.2f} & {ra['sigma_session']:.2f} & {ra['sigma_arm_x_session']:.2f} & {ra['sigma_resid']:.2f} \\",
    r"\midrule",
    r"Arm-specific session-SD REML & Runs / NLL & $\hat{\beta}_{\mathrm{KD}}$ (SE) & NLL (symm. $\to$ arm-spec.) & $\hat{\sigma}_{\mathrm{seed}}$ & $\hat{\sigma}_{\mathrm{sess,E0}}$ & $\hat{\sigma}_{\mathrm{sess,KD}}$ & $\hat{\sigma}_{\varepsilon}$ \\",
    r"\midrule",
    rf"Matched (S1, S6, S7) & 24 / {am['reml_nll']:.2f} & $+{am['beta_kd']:.2f}$ ({am['se_beta_kd']:.2f}) & {rm['reml_nll']:.2f} $\to$ {am['reml_nll']:.2f} & {am['sigma_seed']:.2f} & \textbf{{{am['sigma_session_E0']:.2f}}} & {am['sigma_session_KD']:.3f} & {am['sigma_resid']:.2f} \\",
    rf"All-5 (+S3, +S9 logit) & 34 / {aa['reml_nll']:.2f} & $+{aa['beta_kd']:.2f}$ ({aa['se_beta_kd']:.2f}) & {ra['reml_nll']:.2f} $\to$ {aa['reml_nll']:.2f} & {aa['sigma_seed']:.2f} & \textbf{{{aa['sigma_session_E0']:.2f}}} & {aa['sigma_session_KD']:.2f} & {aa['sigma_resid']:.2f} \\",
    r"\bottomrule",
    r"\end{tabular}",
    r"\end{table*}",
]
(TAB / "supp_mixed.tex").write_text("\n".join(s15) + "\n", encoding="utf-8")

# ------------------------------------------------------------------------------
# Table S16: Holm-Bonferroni Headline Family & Protocol Deviations
# ------------------------------------------------------------------------------
s16 = [
    r"\begin{table*}[t]",
    r"\centering",
    r"\caption{Post-hoc headline multiplicity control (Holm--Bonferroni and Benjamini--Hochberg FDR across 8 primary post-hoc contrasts) and protocol deviations from the initial registration. All $p$-values are two-sided paired $t$-tests.}",
    r"\label{tab:supp-holm}",
    r"\footnotesize",
    r"\setlength{\tabcolsep}{4.0pt}",
    r"\begin{tabular}{@{}l c r c r r r@{}}",
    r"\toprule",
    r"Post-hoc headline contrast & Unit & Mean & 90\% $t$-CI & Unadj.\ $p$ & $p_{\mathrm{Holm}}$ & $q_{\mathrm{FDR}}$ \\",
    r"\midrule",
]
for r in Q["headline_multiplicity_8"]:
    name = r["name"].replace("KD - E0", "KD $-$ E0").replace("avg(S7,S9) - S1", "avg(S7,S9) $-$ S1").replace("E0-S", "E0-S")
    ph = f"\\textbf{{{r['p_holm']:.4f}}}" if r["p_holm"] < 0.05 else f"{r['p_holm']:.4f}"
    s16.append(
        rf"{name} & {r['unit']} & ${r['mean']:+.2f}$ & {fmt_ci(*r['ci90'])} & {r['p_two_sided']:.4f} & {ph} & {r['q_fdr']:.4f} \\"
    )
s16 += [
    r"\bottomrule",
    r"\end{tabular}",
    r"\par\vspace{3pt}\begin{minipage}{0.94\textwidth}\raggedright\scriptsize",
    r"\textit{Summary of declared protocol deviations relative to the pre-S1 analysis plan:} (1) Pilot-informed margin: the $\pm1.5$-point TOST margin and hyperparameters were chosen after inspecting seed-42 pilot runs on the 3-OOD sets. (2) Seed 2026 of SBI, DEG, and RES320 was added post hoc in S2 (cross-session relative to S1). (3) Registration and addenda locks were time-stamped by SHA-256 commits in a private repository rather than an external registry. (4) S2, S4, S5, and S8 lacked same-session E0 baselines and use S1 E0 as comparator. (5) Negative DF26 point estimates are reported as an exploratory deviation from Addendum 11's one-directional rule.",
    r"\end{minipage}",
    r"\end{table*}",
]
(TAB / "supp_holm.tex").write_text("\n".join(s16) + "\n", encoding="utf-8")

# ------------------------------------------------------------------------------
# Table S17: DF26 Confound-Adjusted Reanalysis & Full 10-Generator Audit Matrix
# ------------------------------------------------------------------------------
dc = Q["df26_confound_adjusted"]
kd8 = dc["contrasts"]["KD - E0 (8s)"]
bak8 = dc["contrasts"]["BAKD - E0 (8s)"]
ef = dc["contrasts"]["EffB0-KD - EffB0 (4s)"]
mn = dc["contrasts"]["MNV3-KD - MNV3 (4s)"]
s9g = dc["contrasts"]["KDL-G - E0-S (4s)"]
s9f = dc["contrasts"]["KDL-FA - E0-S (4s)"]
brc = dc["bitrate_corr"]

s17 = [
    r"\begin{table*}[t]",
    r"\centering",
    r"\caption{DF26 bit-rate and PNG-bytes confound-adjusted reanalysis (upper) and full 10-generator pre-scoring confound audit separability (lower). Residualized regressions adjust each checkpoint's video scores for $\log(1+\mathrm{bitrate})$ and $\log(1+\mathrm{PNG\text{-}bytes})$ within each generator subset. Caliper matching pairs fakes and scenario-matched reals 1:1 on standardized $\log(1+\mathrm{bitrate})$ within $\le 0.25$ SD (all 10 generators matchable with 27--169 pairs each). Bold marks audit separabilities $\ge 0.75$.}",
    r"\label{tab:supp-df26adj}",
    r"\scriptsize",
    r"\setlength{\tabcolsep}{3.4pt}",
    r"\begin{tabular}{@{}l rc rc rc rc@{}}",
    r"\toprule",
    r"Contrast / adjustment & \multicolumn{2}{c}{Raw macro AUROC} & \multicolumn{2}{c}{Real-OLS resid.\ (logit)} & \multicolumn{2}{c}{Pooled-OLS resid.\ (prob.)} & \multicolumn{2}{c}{Caliper 0.25 SD} \\",
    r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}",
    r" & mean & 90\% CI & mean & 90\% CI & mean & 90\% CI & mean & 90\% CI \\",
    r"\midrule",
]
for lbl, obj in [
    ("KD $-$ E0 (8s)", kd8),
    ("BAKD $-$ E0 (8s)", bak8),
    ("KDL-G $-$ E0-S (4s)", s9g),
    ("KDL-FA $-$ E0-S (4s)", s9f),
    ("EffB0+KD $-$ EffB0 (4s)", ef),
    ("MNV3+KD $-$ MNV3 (4s)", mn),
]:
    r0, r1, r2, r3 = obj["raw"], obj["resid_reals_logit"], obj["resid_pool_prob"], obj["caliper_025"]
    s17.append(
        rf"{lbl} & ${r0['mean']:+.2f}$ & {fmt_ci(*r0['ci90'])} & ${r1['mean']:+.2f}$ & {fmt_ci(*r1['ci90'])} & ${r2['mean']:+.2f}$ & {fmt_ci(*r2['ci90'])} & ${r3['mean']:+.2f}$ & {fmt_ci(*r3['ci90'])} \\"
    )
s17 += [
    r"\midrule",
    rf"\multicolumn{{9}}{{@{{}}p{{0.96\textwidth}}@{{}}}}{{\textit{{Bit-rate correlation ($\rho_{{\mathrm{{Spearman}}}}$ vs.\ $\log\mathrm{{bitrate}}$):}} 8s E0 pooled ${brc['E0_8s_pooled_mean']:+.3f}$ vs.\ KD ${brc['KD_8s_pooled_mean']:+.3f}$ ($\Delta={brc['delta_KD_minus_E0_pooled']['mean']:+.3f}$, 90\% CI {fmt_ci(*brc['delta_KD_minus_E0_pooled']['ci90'], p=3)}, $p={brc['delta_KD_minus_E0_pooled']['p_two_sided']:.3f}$); on fakes E0 ${brc['E0_8s_fakes_mean']:+.3f}$ vs.\ KD ${brc['KD_8s_fakes_mean']:+.3f}$ ($\Delta={brc['delta_KD_minus_E0_fakes']['mean']:+.3f}$, $p={brc['delta_KD_minus_E0_fakes']['p_two_sided']:.3f}$).}} \\",
    r"\midrule",
    r"Generator subset & PNG sep. & Bit-rate sep. & Box-side sep. & Pairs (0.25 SD) & \multicolumn{4}{l}{Audit trigger(s) ($\ge 0.75$)} \\",
    r"\midrule",
]
pairs = dc["caliper_025_pairs"]
for g, v in dc["audit_table"].items():
    p_sep, b_sep, x_sep = v["png_bytes"]["sep"], v["bitrate"]["sep"], v["box_side"]["sep"]
    trigs = []
    if p_sep >= 0.75:
        trigs.append("PNG bytes")
    if b_sep >= 0.75:
        trigs.append("bit rate")
    if x_sep >= 0.75:
        trigs.append("box side")
    ps = f"\\textbf{{{p_sep:.3f}}}" if p_sep >= 0.75 else f"{p_sep:.3f}"
    bs = f"\\textbf{{{b_sep:.3f}}}" if b_sep >= 0.75 else f"{b_sep:.3f}"
    xs = f"\\textbf{{{x_sep:.3f}}}" if x_sep >= 0.75 else f"{x_sep:.3f}"
    g_clean = g.replace("_", r"\_")
    s17.append(rf"{g_clean} & {ps} & {bs} & {xs} & {pairs[g]} & \multicolumn{{4}}{{l}}{{{', '.join(trigs)}}} \\")
s17 += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
(TAB / "supp_df26_adj.tex").write_text("\n".join(s17) + "\n", encoding="utf-8")

# ------------------------------------------------------------------------------
# Table S18: Video-Pooling Sensitivity & Collapsed-Family BCa Rank Agreement
# ------------------------------------------------------------------------------
ps = Q["video_pooling_sensitivity_s1"]
ra_c = Q["cohort_checks"]["collapsed_rank_agreement"]

s18 = [
    r"\begin{table}[t]",
    r"\centering",
    r"\caption{Upper: video-pooling sensitivity on S1 @best checkpoints (3-OOD video AUROC \%, 4 seeds). Lower: Spearman rank agreement ($\rho$) between development and 2019--2020 cohort gains with percentile and BCa 90\% seed-bootstrap CIs ($B=4{,}000$), comparing all 11 variants against 9 non-redundant families (merging KD, KD logit-only, and KD ungated) and 7 MNV4-S families.}",
    r"\label{tab:supp-pooling}",
    r"\scriptsize",
    r"\setlength{\tabcolsep}{3.0pt}",
    r"\begin{tabular}{@{}l rr rc rc@{}}",
    r"\toprule",
    r"Pooling rule & E0 & KD & \multicolumn{2}{c}{KD $-$ E0 (90\% CI)} & \multicolumn{2}{c}{BAKD $-$ E0 (90\% CI)} \\",
    r"\midrule",
]
for rk, rl in [("mean", "Mean (primary)"), ("median", "Median"), ("top25", "Top-25\\% (8 fr.)"), ("max", "Max frame")]:
    v = ps[rk]
    s18.append(
        rf"{rl} & {v['E0_3ood']:.2f} & {v['KD_3ood']:.2f} & ${v['KD_minus_E0']['mean']:+.2f}$ & {fmt_ci(*v['KD_minus_E0']['ci90'])} & ${v['BAKD_minus_E0']['mean']:+.2f}$ & {fmt_ci(*v['BAKD_minus_E0']['ci90'])} \\"
    )
s18 += [
    r"\midrule",
    r"Cohort / grouping & Variants & $\rho$ & \multicolumn{2}{c}{Perc.\ 90\% CI} & \multicolumn{2}{c}{BCa 90\% CI} \\",
    r"\midrule",
]
for ds, dlabel in [("DFD", "DFD"), ("WildDF", "WildDeepfake"), ("UADFV", "UADFV")]:
    for fk, fl in [("all_11", "all 11"), ("collapsed_9", "9 families"), ("collapsed_7_mnv4", "7 MNV4-S")]:
        z = ra_c[ds][fk]
        s18.append(
            rf"{dlabel} ({fl}) & {z['n_groups']} & ${z['rho']:+.2f}$ & \multicolumn{{2}}{{c}}{{{fmt_ci(*z['perc_ci90'])}}} & \multicolumn{{2}}{{c}}{{{fmt_ci(*z['bca_ci90'])}}} \\"
        )
s18 += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
(TAB / "supp_pooling.tex").write_text("\n".join(s18) + "\n", encoding="utf-8")

print("Wrote S15-S18 tables to", TAB)
