#!/usr/bin/env python3
"""Figures for the journal version, drawn from posthoc.json and the frozen result files.

Writes into ../figures/: fig_timeline, fig_perdataset, fig_seeds, fig_cohorts, fig_h4, fig_df40 (.pdf/.png).
Run after posthoc.py:  python gen_figs.py"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "figures"
OUT.mkdir(exist_ok=True)
P = json.load(open(HERE / "posthoc.json"))

INK, SLATE, MUTED, GRID = "#1E293B", "#475569", "#94A3B8", "#E2E8F0"
OURS, BASE, EFF, WARM, BLUE = "#0F766E", "#64748B", "#A23B72", "#C2410C", "#2563EB"
plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"], "font.size": 7.0,
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": MUTED, "axes.linewidth": 0.7,
    "xtick.color": SLATE, "ytick.color": SLATE, "axes.labelcolor": INK, "pdf.fonttype": 42, "savefig.dpi": 300,
})
LABEL = {"E0": "Baseline", "SBI": "+ SBI", "KD": "KD (gated)", "BAKD": "BAKD", "DEG": "+ Degradation",
         "RES320": "+ 320 px", "KD-logit": "KD logit-only", "KD-feat": "KD feature-only", "KD-nogate": "KD ungated",
         "LS": "Label smoothing", "EffB0": "EffNet-B0", "EffB0-KD": "EffNet-B0 + KD"}
DS = {"FFpp_test": "FF++ (in-domain)", "CelebDFv2": "Celeb-DF v2", "DFDC": "DFDC", "DFDCP": "DFDC Preview",
      "ood3": "3-OOD mean"}


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{name}.{ext}", pad_inches=0.02)
    plt.close(fig)
    print("wrote", name)


def band(ax, horizontal=False):
    if horizontal:
        ax.axhspan(-1.5, 1.5, color="#F1F5F9", zorder=0)
        ax.axhline(0, color=MUTED, lw=0.6, zorder=1)
    else:
        ax.axvspan(-1.5, 1.5, color="#F1F5F9", zorder=0)
        ax.axvline(0, color=MUTED, lw=0.6, zorder=1)


# ------------------------------------------------------------------ timeline of the study
def timeline():
    fig, ax = plt.subplots(figsize=(7.16, 1.35))
    fig.subplots_adjust(left=0.005, right=0.995, top=0.99, bottom=0.01)
    ax.set_xlim(-0.5, 100.5)
    ax.set_ylim(-0.6, 19.5)
    ax.axis("off")
    phases = [
        (0, 17.5, "Exploratory", "#E2E8F0", ["Pilot, seed 42", "6 arms + SBI+KD", "Diagnostics D1–D5", "DEG screen"]),
        (19.5, 17.5, "Registration", "#CCFBF1", ["H1–H5, decision rules", "4 seeds fixed", "±1.5-point margin", "hash-locked"]),
        (39, 22, "Confirmatory run", "#99F6E4", ["6 arms × 3–4 seeds", "FF++ / CDF / DFDC / DFDCP", "H4, H5 diagnostics", "DFD, WildDF, DF40"]),
        (63, 13, "Addendum 1", "#FDE68A", ["KD ablations", "label smoothing", "EffNet-B0 ± KD", "4th seed"]),
        (78, 10.5, "Addendum 2", "#FDE68A", ["seed 42 under", "final code"]),
        (90, 10, "Addendum 3", "#FDE68A", ["UADFV", "latency"]),
    ]
    for x, w, title, col, lines in phases:
        ax.add_patch(FancyBboxPatch((x, 2), w, 17, boxstyle="round,pad=0,rounding_size=1.2", fc=col, ec="none"))
        ax.text(x + w / 2, 16.6, title, ha="center", va="center", fontsize=6.8, fontweight="bold", color=INK)
        for i, ln in enumerate(lines):
            ax.text(x + w / 2, 12.6 - 3.0 * i, ln, ha="center", va="center", fontsize=5.9, color=SLATE)
    for x in (18.5, 38.0, 62.0, 77.0, 89.0):
        ax.annotate("", xy=(x + 0.9, 10.5), xytext=(x - 0.7, 10.5),
                    arrowprops=dict(arrowstyle="-|>", color=SLATE, lw=0.8, mutation_scale=6))
    ax.text(50, 0.4, "verdicts use only this run", fontsize=5.8, color=OURS, ha="center", style="italic")
    ax.text(81.5, 0.4, "post-hoc and descriptive", fontsize=5.8, color=WARM, ha="center", style="italic")
    save(fig, "fig_timeline")


# ------------------------------------------------------------------ per-dataset paired deltas
def perdataset():
    pdd = P["per_dataset_delta_vs_E0"]
    arms = ["KD", "BAKD", "SBI", "RES320", "DEG"]
    cols = ["FFpp_test", "CelebDFv2", "DFDC", "DFDCP", "ood3"]
    fig, axes = plt.subplots(1, len(cols), figsize=(7.16, 1.75), sharey=True)
    fig.subplots_adjust(left=0.10, right=0.99, top=0.86, bottom=0.2, wspace=0.12)
    y = np.arange(len(arms))[::-1]
    for ax, ds in zip(axes, cols):
        band(ax)
        for yi, a in zip(y, arms):
            r = pdd[a][ds]
            c = OURS if a == "KD" else BASE
            ax.plot(r["ci90"], [yi, yi], color=c, lw=1.1, solid_capstyle="round")
            ax.scatter(r["per_seed"], [yi + 0.22] * len(r["per_seed"]), s=5, color=c, alpha=0.45, lw=0)
            ax.scatter(r["mean"], yi, s=16, color=c, zorder=3, edgecolor="white", lw=0.4)
        ax.set_title(DS[ds], fontsize=7, color=INK, pad=3)
        ax.grid(axis="x", color=GRID, lw=0.4)
        ax.set_xlim(-8, 10.5) if ds != "FFpp_test" else ax.set_xlim(-2.5, 2.5)
        ax.tick_params(length=2, pad=1.5)
    axes[0].set_yticks(y, [LABEL[a] for a in arms])
    fig.supxlabel("Δ video AUROC vs. baseline (points), seed-paired; dots = seeds", fontsize=6.8, y=0.02, color=INK)
    save(fig, "fig_perdataset")


# ------------------------------------------------------------------ per-seed 3-OOD
def seeds():
    v = P["seed_variability"]["per_arm_3ood"]
    order = ["E0", "SBI", "DEG", "RES320", "LS", "KD-feat", "BAKD", "KD-logit", "KD", "KD-nogate", "EffB0", "EffB0-KD"]
    fig, ax = plt.subplots(figsize=(3.5, 2.35))
    fig.subplots_adjust(left=0.29, right=0.97, top=0.97, bottom=0.16)
    e0 = v["E0"]["mean"]
    ax.axvspan(e0 - 1.5, e0 + 1.5, color="#F1F5F9", zorder=0)
    ax.axvline(e0, color=MUTED, lw=0.6)
    for i, a in enumerate(order[::-1]):
        r = v[a]
        c = OURS if a.startswith("KD") or a == "BAKD" else (EFF if a.startswith("EffB0") else BASE)
        ax.scatter(r["per_seed"], [i] * r["n"], s=9, color=c, alpha=0.55, lw=0)
        ax.plot([r["mean"]] * 2, [i - 0.3, i + 0.3], color=c, lw=1.6)
    ax.set_yticks(range(len(order)), [LABEL[a] for a in order[::-1]])
    ax.set_xlabel("3-OOD video AUROC (%), each dot one seed; bar = mean")
    ax.grid(axis="x", color=GRID, lw=0.4)
    ax.tick_params(length=2, pad=1.5)
    save(fig, "fig_seeds")


# ------------------------------------------------------------------ dev gain vs cohort gain
def cohorts():
    d = P["dev_vs_cohort"]
    dev = d["dev_delta"]
    sets = [("DFD", "DFD"), ("WildDF", "WildDeepfake"), ("UADFV", "UADFV (98 videos)")]
    fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.15))
    fig.subplots_adjust(left=0.07, right=0.99, top=0.9, bottom=0.18, wspace=0.28)
    short = {"SBI": "SBI", "KD": "KD", "BAKD": "BAKD", "DEG": "Deg", "RES320": "320", "KD-logit": "logit",
             "KD-feat": "feat", "KD-nogate": "ungated", "LS": "LS", "EffB0": "B0", "EffB0-KD": "B0+KD"}
    for ax, (k, title) in zip(axes, sets):
        c = d["cohort_delta"][k]
        ax.axhspan(-1.5, 1.5, color="#F1F5F9", zorder=0)
        ax.axhline(0, color=MUTED, lw=0.6)
        ax.set_xlim(-0.8, 4.9)
        ax.axvline(0, color=MUTED, lw=0.6)
        for a, yv in c.items():
            col = OURS if a.startswith("KD") or a == "BAKD" else (EFF if a.startswith("EffB0") else BASE)
            ax.scatter(dev[a], yv, s=16, color=col, edgecolor="white", lw=0.4, zorder=3)
            off = {"EffB0": (3, -7), "KD": (3, -7), "KD-feat": (-3, -7), "KD-logit": (3, -7), "BAKD": (-3, 4)}.get(a, (3, 2))
            ax.annotate(short[a], (dev[a], yv), xytext=off, textcoords="offset points", fontsize=5.5, color=SLATE,
                        ha="right" if off[0] < 0 else "left")
        r = d["rank_agreement"][k]
        ax.set_title(f"{title}: Spearman ρ = {r['spearman']:.2f}", fontsize=7, color=INK, pad=3)
        ax.set_xlabel("Δ 3-OOD vs. baseline (points)")
        ax.grid(color=GRID, lw=0.4)
        ax.tick_params(length=2, pad=1.5)
    axes[0].set_ylabel("Δ on cohort (points)")
    save(fig, "fig_cohorts")


# ------------------------------------------------------------------ H4 scatter
def h4():
    h = P["h4_scatter"]
    fig, ax = plt.subplots(figsize=(3.5, 2.2))
    fig.subplots_adjust(left=0.15, right=0.97, top=0.97, bottom=0.17)
    groups = {"non-distilled": [], "distilled": []}
    for p in h["points"]:
        groups["non-distilled" if (p["arm"] in h["non_distilled"] or p["arm"] == "E0") else "distilled"].append(p)
    x = np.linspace(74, 80.5, 10)
    ax.plot(x, h["ols_intercept"] + h["ols_slope"] * x, color=MUTED, lw=0.9, ls="--", zorder=1)
    for g, col, mk in (("non-distilled", BASE, "o"), ("distilled", OURS, "^")):
        pts = groups[g]
        ax.scatter([p["auc"] for p in pts], [p["rate"] for p in pts], s=14, color=col, marker=mk, alpha=0.8,
                   edgecolor="white", lw=0.3, label=g, zorder=3)
    for p in h["points"]:
        if p["arm"] in ("E0", "KD", "EffB0") and p["ckpt"].endswith("s123@best"):
            ax.annotate(LABEL[p["arm"]], (p["auc"], p["rate"]), xytext=(3, 3), textcoords="offset points",
                        fontsize=5.6, color=SLATE)
    ax.set_xlabel("3-OOD video AUROC (%)")
    ax.set_ylabel("student-wrong / teacher-right (%)")
    ax.legend(frameon=False, fontsize=6, loc="upper right")
    ax.grid(color=GRID, lw=0.4)
    ax.tick_params(length=2, pad=1.5)
    save(fig, "fig_h4")


# ------------------------------------------------------------------ DF40 per method
def df40():
    d = P["df40_per_method"]
    rows = d["rows"]
    ms = sorted(rows, key=lambda m: rows[m]["E0"])
    arms = ["KD", "BAKD", "SBI", "RES320", "DEG"]
    fig = plt.figure(figsize=(7.16, 2.45))
    ax = fig.add_axes([0.105, 0.30, 0.58, 0.62])
    ax2 = fig.add_axes([0.825, 0.30, 0.165, 0.62])
    M = np.array([[rows[m][f"{a}-E0"] for m in ms] for a in arms])
    lim = np.nanmax(np.abs(M))
    im = ax.imshow(M, cmap="BrBG", vmin=-lim, vmax=lim, aspect="auto")
    ax.set_yticks(range(len(arms)), [LABEL[a] for a in arms])
    ax.set_xticks(range(len(ms)), [m + ("" if rows[m]["flag"] else "*") for m in ms], rotation=60, ha="right",
                  fontsize=5.8)
    for j, m in enumerate(ms):
        ax.text(j, -0.85, f"{rows[m]['E0']:.0f}", ha="center", va="center", fontsize=5.2,
                color=WARM if rows[m]["E0"] < 50 else SLATE)
    ax.text(-0.7, -0.85, "baseline AUROC", ha="right", va="center", fontsize=5.6, color=SLATE)
    ax.set_ylim(len(arms) - 0.5, -1.3)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0, pad=1.5)
    cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.01)
    cb.set_label("Δ vs. baseline (points)", fontsize=6)
    cb.ax.tick_params(labelsize=5.5, length=1.5)
    for m in ms:
        col = OURS if not rows[m]["flag"] else MUTED
        ax2.scatter(rows[m]["E0"], rows[m]["KD-E0"], s=12, color=col, edgecolor="white", lw=0.3, zorder=3)
    ax2.axhline(0, color=MUTED, lw=0.6)
    ax2.axvline(50, color=MUTED, lw=0.6, ls=":")
    ax2.set_xlabel("baseline AUROC (%)", fontsize=6.2)
    ax2.set_ylabel("KD − baseline (points)", fontsize=6.2, labelpad=1)
    r = d["kd_gain_vs_E0"]["spearman"]
    ax2.set_title(f"ρ = {r:.2f}", fontsize=6.5, color=INK, pad=2)
    ax2.grid(color=GRID, lw=0.4)
    ax2.tick_params(length=2, pad=1.5, labelsize=5.8)
    save(fig, "fig_df40")


for f in (timeline, perdataset, seeds, cohorts, h4, df40):
    f()
