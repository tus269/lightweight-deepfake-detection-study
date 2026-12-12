#!/usr/bin/env python3
"""Forest plot of every estimate of the distillation gain on MNV4-S (3-OOD) and of the baseline shifts
between seeds and sessions. Reads the frozen result files of Addenda 7 to 10. Writes ../figures/fig_replication.

Run:  python gen_fig_replication.py"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats
from matplotlib.transforms import blended_transform_factory as blend

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
OUT = HERE.parent / "figures"
W = ROOT / "work"


def load(n):
    return json.load(open(W / f"BAKD_addendum{n}" / "results" / f"addendum{n}_results.json"))


A7, A8, A9, A10 = load(7), load(8), load(9), load(10)

INK, SLATE, MUTED, GRID = "#1E293B", "#475569", "#94A3B8", "#E2E8F0"
OURS, BASE, BAND = "#0F766E", "#64748B", "#EEF2F6"
plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"], "font.size": 7.0,
    "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
    "axes.edgecolor": MUTED, "axes.linewidth": 0.7, "xtick.color": SLATE, "ytick.color": INK,
    "axes.labelcolor": INK, "pdf.fonttype": 42, "savefig.dpi": 300, "axes.unicode_minus": True,
})

from figstyle import *  # noqa: E402,F401,F403  shared journal style (overrides the local palette)


def t90(x):
    x = np.asarray(x, float)
    h = stats.t.ppf(0.95, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return x.mean(), x.mean() - h, x.mean() + h


Q1R = json.load(open(HERE / "q1_reanalysis.json"))
REML_M = Q1R["crossed_reml"]["matched_S1_S6_S7"]

c7 = A7["contrasts_3ood"]["KD - E0"]
s1_d = list(c7["confirmatory"]["per_seed"])
s6_d = list(c7["new"]["per_seed"])
s7_d = list(A8["kd_gain_by_checkpoint_3ood"]["KD-W - E0-W @best"]["per_seed"])
gains = [  # label, per-seed differences or tuple(m, lo, hi), marker style
    ("S1, confirmatory (registered)", s1_d, "o"),
    ("S1, final epoch", A9["final_epoch_3ood"]["KD - E0"]["per_seed"], "o"),
    ("S6, new seeds (101–404)", s6_d, "o"),
    ("S1 + S6, eight seeds", c7["all"]["per_seed"], "o"),
    ("S7, matched-recipe rerun", s7_d, "o"),
    ("Pooled S1, S6, S7 (12 pairs)", s1_d + s6_d + s7_d, "s"),
    ("Pooled S1, S6, S7 (3 sessions)", [float(np.mean(s1_d)), float(np.mean(s6_d)), float(np.mean(s7_d))], "D"),
    ("Crossed REML (S1, S6, S7)", (REML_M["beta_kd"], REML_M["t_ci90_df_sess"][0], REML_M["t_ci90_df_sess"][1]), "D"),
    ("S7, EMA of best epochs", A8["kd_gain_by_checkpoint_3ood"]["KD-W - E0-W @emabest"]["per_seed"], "o"),
    ("S7, SWA weights", A8["kd_gain_by_checkpoint_3ood"]["KD-W - E0-W @swa"]["per_seed"], "o"),
    ("S8, SRM stem: KD − SRM", A9["contrasts_3ood"]["SRM-KD - SRM"]["per_seed"], "o"),
    ("S9, logit-only, GenD", A10["contrasts_3ood"]["KDL-G - E0-S"]["per_seed"], "o"),
    ("S9, logit-only, FA", A10["contrasts_3ood"]["KDL-FA - E0-S"]["per_seed"], "o"),
]
shifts = [
    ("Baseline, S6 − S1 (unpaired)", None, "D"),
    ("Baseline, S7 − S1", A8["reproducibility_3ood"]["E0-W - E0 @best"]["per_seed"], "o"),
    ("Baseline, S9 − S1", A10["session_drift_3ood"]["E0-S - E0"]["per_seed"], "o"),
    ("KD, S7 − S1", A8["reproducibility_3ood"]["KD-W - KD @best"]["per_seed"], "o"),
]
m7 = A7["mean_3ood_auroc"]["E0"]

fig = plt.figure(figsize=(3.55, 4.05))
gs = fig.add_gridspec(2, 1, height_ratios=[len(gains) + 1.0, len(shifts) + 0.9], hspace=0.33)
rng = np.random.default_rng(3)
XL = (-2.6, 6.2)


def panel(ax, rows, title, colour, divs=()):
    n = len(rows)
    ax.axvspan(-1.5, 1.5, color=BAND, zorder=0, lw=0)
    ax.axvline(0, color=MUTED, lw=0.6, zorder=1)
    ax.axvline(1.5, color=MUTED, lw=0.45, ls=(0, (2, 2)), zorder=1)
    for i, (lab, d, mk) in enumerate(rows):
        y = n - 1 - i
        if d is None:
            v = m7["new"] - m7["confirmatory"]
            ax.plot(v, y, marker=mk, ms=3.8, mfc="white", mec=colour, mew=0.95, zorder=4)
            txt = f"{v:+.2f} (means)"
        elif isinstance(d, tuple):
            m, lo, hi = d
            strong = lo > 1.5
            ax.plot([lo, hi], [y, y], color=colour, lw=1.35, solid_capstyle="round", zorder=3)
            ax.plot(m, y, marker=mk, ms=4.1, color=colour if strong else "white", mec=colour, mew=0.95, zorder=4)
            txt = f"{m:+.2f} [{lo:.2f}, {hi:.2f}]"
        else:
            m, lo, hi = t90(d)
            ax.scatter(np.asarray(d), y + rng.uniform(-0.14, 0.14, len(d)), s=5.2, color=colour, alpha=0.35,
                       lw=0, zorder=2)
            strong = lo > 1.5
            ax.plot([lo, hi], [y, y], color=colour, lw=1.35 if mk != "o" else 1.2, solid_capstyle="round", zorder=3)
            ax.plot(m, y, marker=mk, ms=4.2 if mk == "o" else 4.0, color=colour if strong else "white",
                    mec=colour, mew=0.95, zorder=4)
            txt = f"{m:+.2f} [{lo:.2f}, {hi:.2f}]"
        ax.text(1.02, y, txt.replace("-", "−"), transform=ax.get_yaxis_transform(), va="center", ha="left",
                fontsize=6.05, color=INK, fontweight="bold" if mk in ("s", "D") and d is not None else "normal")
        if i in divs:
            ax.axhline(y - 0.5, color=GRID, lw=0.75, ls="--", zorder=1)
    ax.set_yticks(range(n))
    ax.set_yticklabels([r[0] for r in rows][::-1], fontsize=6.15)
    ax.tick_params(axis="y", length=0, pad=2)
    ax.tick_params(axis="x", length=2, pad=1.5, labelsize=6.2)
    ax.set_ylim(-0.6, n - 0.3)
    ax.set_xlim(*XL)
    ax.grid(axis="x", color=GRID, lw=0.4)
    ax.set_axisbelow(True)
    # Place title cleanly ABOVE the axes box so it never touches the gray +-1.5 band
    ax.text(0.012, n - 0.05, title, transform=blend(fig.transFigure, ax.transData),
            fontsize=6.8, color=INK, fontweight="bold", ha="left", va="bottom", zorder=6)
    ax.set_xticks([-2, 0, 2, 4, 6])


ax1 = fig.add_subplot(gs[0])
panel(ax1, gains, "(a) Distillation gain on MNV4-S", OURS, divs=(0, 7))
ax1.text(1.5, len(gains) - 0.05, "+1.5", fontsize=5.8, color=SLATE, ha="center", va="bottom", zorder=6)
ax2 = fig.add_subplot(gs[1])
panel(ax2, shifts, "(b) Cross-session baseline and KD shifts", BASE)
ax2.set_xlabel("Δ 3-OOD video AUROC (points)", fontsize=6.6)
for a, rows_ref in ((ax1, gains), (ax2, shifts)):
    a.text(1.02, len(rows_ref) - 0.05, "mean [90% CI]", transform=a.get_yaxis_transform(), fontsize=5.9, color=SLATE, va="bottom")
fig.subplots_adjust(left=0.42, right=0.73, top=0.945, bottom=0.085)
for ext in ("pdf", "png"):
    fig.savefig(OUT / f"fig_replication.{ext}", pad_inches=0.02)
for lab, d, _ in gains + shifts:
    if isinstance(d, tuple):
        print(f"{lab:42s} {d[0]:+.2f} [{d[1]:.2f}, {d[2]:.2f}]")
    elif d is not None:
        print(f"{lab:42s} {t90(d)[0]:+.2f} [{t90(d)[1]:.2f}, {t90(d)[2]:.2f}]")
