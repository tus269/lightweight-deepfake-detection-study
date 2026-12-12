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
    "axes.unicode_minus": True, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
})
BAND = "#EEF2F6"
KD_SET = {"KD", "BAKD", "KD-logit", "KD-feat", "KD-nogate"}


from figstyle import *  # noqa: E402,F401,F403  shared journal style (overrides the local palette)

def role(a):
    """Colour vocabulary shared by all figures: blue = distillation, reddish purple = EfficientNet-B0, grey = rest (figstyle.py)."""
    return OURS if a in KD_SET else (EFF if a.startswith("EffB0") else BASE)


def num(x, fmt="{:.2f}"):
    return fmt.format(x).replace("-", "−")


def place_labels(ax, pts, labels, colors, fs=6, pad=2.5):
    """Greedy placement: for each point try a ring of offsets and keep the first label box that overlaps
    no marker or earlier label and stays inside the axes."""
    fig = ax.figure
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    disp = [ax.transData.transform(p) for p in pts]
    abb = ax.get_window_extent(r)
    k = fig.dpi / 72.0
    taken = [(x - 3 * k, y - 3 * k, x + 3 * k, y + 3 * k) for x, y in disp]
    cands = [(4, 2), (4, -8), (-4, 2), (-4, -8), (0, 5), (0, -11), (8, -3), (-8, -3),
             (10, 8), (-10, 8), (10, -15), (-10, -15), (0, 12), (0, -18)]
    crowd = [sum(np.hypot(x - u, y - v) < 25 * k for u, v in disp) for x, y in disp]
    for i in sorted(range(len(pts)), key=lambda j: -crowd[j]):  # crowded points choose first
        (x, y), lab, col = disp[i], labels[i], colors[i]
        tt = ax.text(0, 0, lab, fontsize=fs)
        bb = tt.get_window_extent(r)
        w, h = bb.width, bb.height
        tt.remove()
        choice = None
        for dx, dy in cands:
            x0 = x - w / 2 if dx == 0 else (x + dx * k if dx > 0 else x + dx * k - w)
            y0 = y + dy * k
            box = (x0 - pad, y0 - pad, x0 + w + pad, y0 + h + pad)
            inside = box[0] >= abb.x0 and box[2] <= abb.x1 and box[1] >= abb.y0 and box[3] <= abb.y1
            clash = any(not (box[2] < b[0] or box[0] > b[2] or box[3] < b[1] or box[1] > b[3])
                        for j, b in enumerate(taken) if j != i)
            if inside and not clash:
                choice = (dx, dy, box)
                break
        if choice is None:
            choice = (4, 2, (x, y, x + w, y + h))
        dx, dy, box = choice
        ha = "left" if dx > 0 else ("right" if dx < 0 else "center")
        far = abs(dx) >= 8 or abs(dy) >= 11
        ax.annotate(lab, pts[i], xytext=(dx, dy), textcoords="offset points", fontsize=fs, color=col,
                    ha=ha, va="bottom",
                    arrowprops=dict(arrowstyle="-", lw=0.35, color=col, shrinkA=0, shrinkB=2.5) if far else None)
        taken.append(box)


def margin_label(ax, x, y, ha="left", va="bottom"):
    ax.text(x, y, "±1.5 margin", fontsize=6, color=MUTED, ha=ha, va=va)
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
        ax.axhspan(-1.5, 1.5, color=BAND, zorder=0)
        ax.axhline(0, color=MUTED, lw=0.6, zorder=1)
    else:
        ax.axvspan(-1.5, 1.5, color=BAND, zorder=0)
        ax.axvline(0, color=MUTED, lw=0.6, zorder=1)


# ------------------------------------------------------------------ timeline of the study
def timeline():
    fig, ax = plt.subplots(figsize=(7.16, 1.35))
    fig.subplots_adjust(left=0.005, right=0.995, top=0.99, bottom=0.01)
    ax.set_xlim(-0.5, 100.5)
    ax.set_ylim(-0.6, 19.5)
    ax.axis("off")
    X = [0, 16.0, 32.0, 51.6, 68.0, 84.4]
    Wd = [14.8, 14.8, 18.4, 15.2, 15.2, 15.6]
    phases = [
        ("Exploratory", "#F1F5F9", "#CBD5E1", ["Pilot, seed 42", "6 arms + SBI+KD", "Diagnostics D1–D5", "DEG screen"]),
        ("Registration", "#E6F7F5", "#5EEAD4", ["H1–H5, decision rules", "4 seeds fixed", "±1.5-point margin", "hash-locked"]),
        ("Confirmatory (S1)", "#CCFBF1", "#0F766E", ["6 arms × 3–4 seeds", "FF++ / CDF / DFDC / DFDCP", "H4, H5 diagnostics", "DFD, WildDF, DF40"]),
        ("Addenda 1–3", "#FEF9E7", "#D97706", ["KD ablations, LS", "EffNet-B0 ± KD", "seed 42 retrained", "UADFV, latency"]),
        ("Addenda 4–6", "#FEF9E7", "#D97706", ["final epoch,", "thresholds, calibration", "KD logit-only, ungated", "MobileNetV3-L ± KD"]),
        ("Addenda 7–11", "#FEF9E7", "#D97706", ["4 new seeds (S6)", "matched rerun (S7)", "SRM stem; 2nd teacher", "DF26 (2026 video)"]),
    ]
    for x, w, (title, col, ec, lines) in zip(X, Wd, phases):
        ax.add_patch(FancyBboxPatch((x, 2), w, 17, boxstyle="round,pad=0,rounding_size=1.2", fc=col, ec=ec, lw=0.75))
        ax.text(x + w / 2, 16.6, title, ha="center", va="center", fontsize=6.9, fontweight="bold", color=INK)
        for i, ln in enumerate(lines):
            ax.text(x + w / 2, 12.6 - 3.0 * i, ln, ha="center", va="center", fontsize=6.1, color="#334155")
    for x0, w in zip(X[:-1], Wd[:-1]):
        x = x0 + w + 0.6
        ax.annotate("", xy=(x + 0.7, 10.5), xytext=(x - 0.5, 10.5),
                    arrowprops=dict(arrowstyle="-|>", color=SLATE, lw=0.8, mutation_scale=6))
    ax.text(X[2] + Wd[2] / 2, 0.4, "verdicts use only this run", fontsize=6, color=OURS, ha="center", style="italic")
    ax.text((X[3] + X[5] + Wd[5]) / 2, 0.4, "each registered before its runs; post-hoc and descriptive",
            fontsize=6, color=WARM, ha="center", style="italic")
    save(fig, "fig_timeline")


# ------------------------------------------------------------------ per-dataset paired deltas
def perdataset():
    pdd = P["per_dataset_delta_vs_E0"]
    arms = ["KD", "BAKD", "SBI", "RES320", "DEG"]
    cols = ["FFpp_test", "CelebDFv2", "DFDC", "DFDCP", "ood3"]
    fig, axes = plt.subplots(1, len(cols), figsize=(7.16, 1.82), sharey=True)
    fig.subplots_adjust(left=0.10, right=0.99, top=0.80, bottom=0.20, wspace=0.12)
    y = np.arange(len(arms))[::-1]
    for ax, ds in zip(axes, cols):
        band(ax)
        for yi, a in zip(y, arms):
            r = pdd[a][ds]
            c = role(a)
            ax.plot(r["ci90"], [yi, yi], color=c, lw=1.3 if a == "KD" else 1.0, solid_capstyle="round")
            ax.scatter(r["per_seed"], [yi + 0.26] * len(r["per_seed"]), s=5, color=c, alpha=0.4, lw=0)
            ax.scatter(r["mean"], yi, s=18 if a == "KD" else 13, color=c, zorder=3, edgecolor="white", lw=0.5)
            # Put label left of CI when mean < 0 and right CI bound sits near 0 to avoid overlapping the 0 spine
            if r["mean"] < 0 and ds != "FFpp_test" and abs(r["ci90"][1]) < 1.8:
                ax.annotate(num(r["mean"], "{:+.1f}"), (r["ci90"][0], yi), xytext=(-2.5, 0), textcoords="offset points",
                            fontsize=6, color=c, va="center", ha="right")
            else:
                ax.annotate(num(r["mean"], "{:+.1f}"), (r["ci90"][1], yi), xytext=(2.5, 0), textcoords="offset points",
                            fontsize=6, color=c, va="center", ha="left")
        ax.set_title(DS[ds], fontsize=7, color=INK, pad=3)
        ax.grid(axis="x", color=GRID, lw=0.4)
        ax.set_xlim(-10.5, 13.8) if ds != "FFpp_test" else ax.set_xlim(-2.5, 3.2)
        ax.set_ylim(-0.85, len(arms) - 0.45)
        if ds == "CelebDFv2":
            margin_label(ax, 1.8, -0.55, ha="left", va="center")
        ax.tick_params(length=2, pad=1.5)
    axes[0].set_yticks(y, [LABEL[a] for a in arms])
    from matplotlib.lines import Line2D
    handles = [
        Line2D([0], [0], marker="o", color=OURS, lw=1.2, ms=4.2, mfc=OURS, mec="white", label="Distillation arms (KD, BAKD)"),
        Line2D([0], [0], marker="o", color=BASE, lw=1.0, ms=3.8, mfc=BASE, mec="white", label="Teacher-free arms"),
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.54, 0.995), ncol=2,
               frameon=False, fontsize=6.2, handletextpad=0.4, columnspacing=1.4)
    fig.supxlabel("Δ video AUROC vs. baseline (points), seed-paired; dots = seeds", fontsize=6.8, y=0.02, color=INK)
    save(fig, "fig_perdataset")


# ------------------------------------------------------------------ per-seed 3-OOD
def seeds():
    v = P["seed_variability"]["per_arm_3ood"]
    order = ["E0", "SBI", "DEG", "RES320", "LS", "KD-feat", "BAKD", "KD-logit", "KD", "KD-nogate", "EffB0", "EffB0-KD"]
    fig, ax = plt.subplots(figsize=(3.5, 2.35))
    fig.subplots_adjust(left=0.29, right=0.97, top=0.97, bottom=0.16)
    e0 = v["E0"]["mean"]
    ax.axvspan(e0 - 1.5, e0 + 1.5, color=BAND, zorder=0)
    ax.axvline(e0, color=MUTED, lw=0.6)
    for i, a in enumerate(order[::-1]):
        r = v[a]
        c = role(a)
        ax.scatter(r["per_seed"], [i] * r["n"], s=9, color=c, alpha=0.5, lw=0)
        ax.plot([r["mean"]] * 2, [i - 0.32, i + 0.32], color=c, lw=1.8, solid_capstyle="butt")
    ax.set_yticks(range(len(order)), [LABEL[a] for a in order[::-1]])
    for lab, a in zip(ax.get_yticklabels(), order[::-1]):
        lab.set_color(INK if a == "E0" else role(a))
    ax.set_ylim(-0.6, len(order) + 0.15)
    margin_label(ax, e0, len(order) - 0.45, ha="center", va="bottom")
    ax.set_xlabel("3-OOD video AUROC (%); dot = seed, bar = mean")
    ax.grid(axis="x", color=GRID, lw=0.4)
    ax.tick_params(length=2, pad=1.5)
    save(fig, "fig_seeds")


# ------------------------------------------------------------------ dev gain vs cohort gain
def cohorts():
    d = P["dev_vs_cohort"]
    dev = d["dev_delta"]
    sets = [("DFD", "DFD"), ("WildDF", "WildDeepfake"), ("UADFV", "UADFV (98 videos)")]
    fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.25))
    fig.subplots_adjust(left=0.07, right=0.99, top=0.81, bottom=0.18, wspace=0.28)
    short = {"SBI": "SBI", "KD": "KD", "BAKD": "BAKD", "DEG": "Deg", "RES320": "320", "KD-logit": "logit",
             "KD-feat": "feat", "KD-nogate": "ungated", "LS": "LS", "EffB0": "B0", "EffB0-KD": "B0+KD"}
    for ax, (k, title) in zip(axes, sets):
        c = d["cohort_delta"][k]
        ax.axhspan(-1.5, 1.5, color=BAND, zorder=0)
        ax.axhline(0, color=MUTED, lw=0.6)
        ax.set_xlim(-0.8, 5.0)
        ax.axvline(0, color=MUTED, lw=0.6)
        ys = list(c.values())
        lo, hi = min(ys + [-1.5]), max(ys + [1.5])
        ax.set_ylim(lo - 0.14 * (hi - lo), hi + 0.18 * (hi - lo))
        names = list(c)
        for a in names:
            is_b0 = (k == "DFD" and a == "EffB0")
            is_kd = (k == "DFD" and a == "KD")
            ax.scatter(dev[a], c[a], s=22 if is_kd else (15 if is_b0 else 17),
                       color=role(a), edgecolor="white", lw=0.5, zorder=4 if is_b0 else 3)
        if k == "DFD":
            margin_label(ax, 4.9, -1.38, ha="right", va="bottom")
        r = d["rank_agreement"][k]
        ax.set_title(f"{title}   Spearman ρ = {num(r['spearman'])}", fontsize=7, color=INK, pad=3)
        ax.set_xlabel("Δ 3-OOD vs. baseline (points)")
        # Explicit non-overlapping offsets for the tight clusters in DFD and UADFV
        manual = {}
        if k == "DFD":
            manual = {
                "KD": (-15, 12, "right"),
                "BAKD": (-9, -6, "right"),
                "EffB0": (6, -13, "left"),
                "EffB0-KD": (5, 5, "left"),
                "KD-logit": (0, -17, "center"),
                "KD-nogate": (5, -2, "left"),
            }
        elif k == "UADFV":
            manual = {
                "KD-nogate": (6, 9, "left"),
                "KD-logit": (-2, 10, "center"),
                "BAKD": (-8, 5, "right"),
                "SBI": (-6, 3, "right"),
                "EffB0-KD": (5, -10, "left"),
                "KD": (5, -3, "left"),
            }
        auto_idx = [i for i, a in enumerate(names) if a not in manual]
        if auto_idx:
            place_labels(ax, [(dev[names[i]], c[names[i]]) for i in auto_idx],
                         [short[names[i]] for i in auto_idx], [role(names[i]) for i in auto_idx])
        for a, (dx, dy, ha) in manual.items():
            far = abs(dx) >= 7 or abs(dy) >= 8
            ax.annotate(short[a], (dev[a], c[a]), xytext=(dx, dy), textcoords="offset points",
                        fontsize=6, color=role(a), ha=ha, va="center",
                        arrowprops=dict(arrowstyle="-", lw=0.35, color=role(a), shrinkA=0, shrinkB=2.5) if far else None)
        ax.grid(color=GRID, lw=0.4)
        ax.tick_params(length=2, pad=1.5)
    axes[0].set_ylabel("Δ on cohort (points)")
    from matplotlib.lines import Line2D
    handles = [
        Line2D([0], [0], marker="o", ls="none", ms=4.5, mfc=OURS, mec="white", label="MNV4-S KD"),
        Line2D([0], [0], marker="o", ls="none", ms=4.5, mfc=BASE, mec="white", label="MNV4-S teacher-free"),
        Line2D([0], [0], marker="o", ls="none", ms=4.5, mfc=EFF, mec="white", label="EfficientNet-B0"),
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.53, 0.99), ncol=3,
               frameon=False, fontsize=6.2, handletextpad=0.3, columnspacing=1.2)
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
                        fontsize=6, color=SLATE)
    ax.set_xlabel("3-OOD video AUROC (%)")
    ax.set_ylabel("student-wrong / teacher-right (%)")
    ax.legend(frameon=False, fontsize=6, loc="upper right", handletextpad=0.2)
    ax.text(0.03, 0.04, f"non-distilled fit: r = {num(h['r'])}", transform=ax.transAxes, fontsize=6, color=SLATE)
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
    lim = 20.0  # colour range capped so mid-sized differences stay visible; cells beyond it are labelled
    im = ax.imshow(M, cmap="BrBG", vmin=-lim, vmax=lim, aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            if abs(M[i, j]) >= 15:
                ax.text(j, i, f"{M[i, j]:.0f}", ha="center", va="center", fontsize=6, color="white")
    ax.set_yticks(range(len(arms)), [LABEL[a] for a in arms])
    ax.set_xticks(range(len(ms)), [m + ("" if rows[m]["flag"] else "*") for m in ms], rotation=60, ha="right",
                  fontsize=6)
    for j, m in enumerate(ms):
        ax.text(j, -0.85, f"{rows[m]['E0']:.0f}", ha="center", va="center", fontsize=6,
                color=WARM if rows[m]["E0"] < 50 else SLATE)
    ax.text(-0.7, -0.85, "baseline AUROC", ha="right", va="center", fontsize=6, color=SLATE)
    ax.set_ylim(len(arms) - 0.5, -1.3)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0, pad=1.5)
    cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.01, extend="both")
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
    ax2.set_title(f"Spearman ρ = {num(r)}", fontsize=6.5, color=INK, pad=2)
    ax2.text(0.97, 0.96, "not flagged", transform=ax2.transAxes, ha="right", va="top", fontsize=6, color=OURS)
    ax2.text(0.97, 0.88, "flagged", transform=ax2.transAxes, ha="right", va="top", fontsize=6, color=MUTED)
    ax2.grid(color=GRID, lw=0.4)
    ax2.tick_params(length=2, pad=1.5, labelsize=5.8)
    save(fig, "fig_df40")


def df40_small():
    """Column-width DF40 panel for the short paper: gain over the baseline per method against baseline AUROC,
    for distillation and for the teacher-free degradation lever. The full per-method heatmap goes to the supplement."""
    d = P["df40_per_method"]
    rows = d["rows"]
    fig, ax = plt.subplots(figsize=(3.5, 1.92))
    fig.subplots_adjust(left=0.14, right=0.98, top=0.96, bottom=0.20)
    ax.axhline(0, color=MUTED, lw=0.6)
    ax.axvline(50, color=MUTED, lw=0.6, ls=":")
    for m in rows:
        ax.scatter(rows[m]["E0"], rows[m]["DEG-E0"], s=14, marker="x", color=MUTED, lw=0.8, zorder=2)
        ax.scatter(rows[m]["E0"], rows[m]["KD-E0"], s=17, color=OURS if not rows[m]["flag"] else "white",
                   edgecolor=OURS, lw=0.75, zorder=3)
    from matplotlib.lines import Line2D
    r = d["kd_gain_vs_E0"]["spearman"]
    handles = [
        Line2D([0], [0], marker="o", ls="none", ms=4.2, mfc=OURS, mec=OURS, label="KD (audit-clean)"),
        Line2D([0], [0], marker="o", ls="none", ms=4.2, mfc="white", mec=OURS, mew=0.8, label="KD (audit-flagged)"),
        Line2D([0], [0], marker="x", ls="none", ms=4.2, color=MUTED, mew=0.8, label="Degradation (teacher-free)"),
    ]
    leg = ax.legend(handles=handles, loc="upper right", frameon=True, facecolor="white", framealpha=0.9,
                    edgecolor="none", fontsize=5.8, handletextpad=0.3, borderpad=0.25, labelspacing=0.25)
    leg.set_zorder(5)
    ax.text(0.97, 0.72, f"KD vs. E0: ρ = {num(r)}", transform=ax.transAxes, ha="right", va="top",
            fontsize=6.0, color=OURS, bbox=dict(fc="white", ec="none", alpha=0.85, pad=0.8))
    ax.set_ylim(-5.5, 33.5)
    ax.set_xlabel("Baseline AUROC on DF40 method (%)")
    ax.set_ylabel("Gain over baseline (points)")
    ax.grid(color=GRID, lw=0.4)
    ax.tick_params(length=2, pad=1.5)
    save(fig, "fig_df40_small")


for f in (timeline, perdataset, seeds, cohorts, h4, df40, df40_small):
    f()
