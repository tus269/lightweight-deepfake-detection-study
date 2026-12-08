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


def t90(x):
    x = np.asarray(x, float)
    h = stats.t.ppf(0.95, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return x.mean(), x.mean() - h, x.mean() + h


c7 = A7["contrasts_3ood"]["KD - E0"]
paper = c7["confirmatory"]["per_seed"]
gains = [  # label, per-seed differences, same-session baseline?
    ("Paper run (registered)", paper),
    ("With seed 42 retrained (Add. 2)", paper + [3.62]),
    ("Final epoch (Add. 4)", A9["final_epoch_3ood"]["KD - E0"]["per_seed"]),
    ("New seeds (Add. 7)", c7["new"]["per_seed"]),
    ("All eight seeds (Add. 7)", c7["all"]["per_seed"]),
    ("Same-code rerun (Add. 8)", A8["kd_gain_by_checkpoint_3ood"]["KD-W - E0-W @best"]["per_seed"]),
    ("Rerun, EMA of best epochs", A8["kd_gain_by_checkpoint_3ood"]["KD-W - E0-W @emabest"]["per_seed"]),
    ("Rerun, SWA weights", A8["kd_gain_by_checkpoint_3ood"]["KD-W - E0-W @swa"]["per_seed"]),
    ("SRM stem, KD − SRM (Add. 9)", A9["contrasts_3ood"]["SRM-KD - SRM"]["per_seed"]),
    ("Logit-only, GenD (Add. 10)", A10["contrasts_3ood"]["KDL-G - E0-S"]["per_seed"]),
    ("Logit-only, FA (Add. 10)", A10["contrasts_3ood"]["KDL-FA - E0-S"]["per_seed"]),
]
shifts = [
    ("Baseline, new − paper seeds", None),  # unpaired: shown as difference of means only
    ("Baseline, rerun − paper (Add. 8)", A8["reproducibility_3ood"]["E0-W - E0 @best"]["per_seed"]),
    ("Baseline, Add. 10 − paper", A10["session_drift_3ood"]["E0-S - E0"]["per_seed"]),
    ("SRM stem − baseline (Add. 9)", A9["contrasts_3ood"]["SRM - E0"]["per_seed"]),
    ("KD, rerun − paper (Add. 8)", A8["reproducibility_3ood"]["KD-W - KD @best"]["per_seed"]),
]
m7 = A7["mean_3ood_auroc"]["E0"]

fig = plt.figure(figsize=(3.5, 3.55))
gs = fig.add_gridspec(2, 1, height_ratios=[len(gains) + 0.6, len(shifts) + 0.6], hspace=0.18)
rng = np.random.default_rng(3)
XL = (-2.6, 6.2)


def panel(ax, rows, title, colour):
    n = len(rows)
    ax.axvspan(-1.5, 1.5, color=BAND, zorder=0, lw=0)
    ax.axvline(0, color=MUTED, lw=0.6, zorder=1)
    ax.axvline(1.5, color=MUTED, lw=0.4, ls=(0, (2, 2)), zorder=1)
    for i, (lab, d) in enumerate(rows):
        y = n - 1 - i
        if d is None:
            v = m7["new"] - m7["confirmatory"]
            ax.plot(v, y, marker="D", ms=3.6, mfc="white", mec=colour, mew=0.9, zorder=4)
            txt = f"{v:+.2f} (means)"
        else:
            m, lo, hi = t90(d)
            ax.scatter(np.asarray(d), y + rng.uniform(-0.16, 0.16, len(d)), s=5, color=colour, alpha=0.35,
                       lw=0, zorder=2)
            strong = lo > 1.5
            ax.plot([lo, hi], [y, y], color=colour, lw=1.3, solid_capstyle="round", zorder=3)
            ax.plot(m, y, marker="o", ms=4.2, color=colour if strong else "white", mec=colour, mew=0.9, zorder=4)
            txt = f"{m:+.2f} [{lo:.2f}, {hi:.2f}]"
        ax.text(1.02, y, txt.replace("-", "−"), transform=ax.get_yaxis_transform(), va="center", ha="left",
                fontsize=6.2, color=INK)
    ax.set_yticks(range(n))
    ax.set_yticklabels([r[0] for r in rows][::-1], fontsize=6.4)
    ax.tick_params(axis="y", length=0, pad=2)
    ax.tick_params(axis="x", length=2, pad=1.5, labelsize=6.4)
    ax.set_ylim(-0.6, n + 0.35)
    ax.set_xlim(*XL)
    ax.grid(axis="x", color=GRID, lw=0.4)
    ax.set_axisbelow(True)
    ax.text(0.012, n - 0.25, title, transform=blend(fig.transFigure, ax.transData), fontsize=6.8, color=INK, fontweight="bold", ha="left", va="bottom")
    ax.set_xticks([-2, 0, 2, 4, 6])


ax1 = fig.add_subplot(gs[0])
panel(ax1, gains, "(a) Distillation gain on MNV4-S", OURS)
ax1.text(1.5, len(gains) - 0.25, " +1.5", fontsize=6.0, color=SLATE, va="bottom")
ax2 = fig.add_subplot(gs[1])
panel(ax2, shifts, "(b) Shift between seed sets and sessions", BASE)
ax2.set_xlabel("Δ 3-OOD video AUROC (points)", fontsize=6.6)
for a in (ax1, ax2):
    a.text(1.02, len(a.get_yticks()) - 0.25, "mean [90% CI]", transform=a.get_yaxis_transform(), fontsize=6.0, color=SLATE, va="bottom")
fig.subplots_adjust(left=0.40, right=0.735, top=0.985, bottom=0.09)
for ext in ("pdf", "png"):
    fig.savefig(OUT / f"fig_replication.{ext}", pad_inches=0.02)
for lab, d in gains + shifts:
    if d is not None:
        print(f"{lab:42s} {t90(d)[0]:+.2f} [{t90(d)[1]:.2f}, {t90(d)[2]:.2f}]")
