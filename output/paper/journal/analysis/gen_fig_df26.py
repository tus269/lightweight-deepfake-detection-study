#!/usr/bin/env python3
"""DF26 dual-panel figure following the Quiet Evidence / Calibrated Instrumentation system:
  (a) Per-generator video AUROC heatmap across 10 DF26 generators (sorted by E0 AUROC)
      with bit-rate confound separability annotated above every column.
  (b) Seed-paired DF26 macro AUROC differences vs. E0 (4-seed circles and 8-seed squares),
      revealing both the distillation drop (KD, BAKD) and the MobileNetV3-Large / EffNet-B0 gains.

Reads frozen work/BAKD_addendum11/results/addendum11_results.json and df26_audit.json.
Writes ../figures/fig_df26.{pdf,png}.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
OUT = HERE.parent / "figures"
OUT.mkdir(exist_ok=True)

A11 = json.loads((ROOT / "work/BAKD_addendum11/results/addendum11_results.json").read_text(encoding="utf-8"))
AUD = json.loads((ROOT / "work/BAKD_addendum11/results/df26_audit.json").read_text(encoding="utf-8"))

INK, SLATE, MUTED, GRID = "#1E293B", "#475569", "#94A3B8", "#E2E8F0"
OURS, BASE, EFF, MNV3_C, WARM, BAND = "#0F766E", "#64748B", "#A23B72", "#3730A3", "#C2410C", "#EEF2F6"

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"], "font.size": 6.8,
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": MUTED, "axes.linewidth": 0.7,
    "xtick.color": SLATE, "ytick.color": INK, "axes.labelcolor": INK,
    "pdf.fonttype": 42, "savefig.dpi": 300, "axes.unicode_minus": True,
})

from figstyle import *  # noqa: E402,F401,F403  shared journal style (overrides the local palette)


def t90(x):
    x = np.asarray(x, float)
    h = stats.t.ppf(0.95, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return float(x.mean()), float(x.mean() - h), float(x.mean() + h)


def fmt_minus(s):
    return s.replace("-", "−")


# --- Panel (a): per-generator AUROC matrix
gen_labels = {
    "Grok_Imagine": "Grok Imagine",
    "HunyuanVideo_1.5_14b_i2v": "Hunyuan 1.5 i2v",
    "Wan_2.2_14b_t2v": "Wan 2.2 t2v",
    "Veo_3.1": "Veo 3.1",
    "Wan_2.6": "Wan 2.6",
    "Wan_2.2_14b_i2v": "Wan 2.2 i2v",
    "HunyuanVideo_1.5_14b_t2v": "Hunyuan 1.5 t2v",
    "Kling_3.0": "Kling 3.0",
    "LTX_2.3_distilled_t2v": "LTX 2.3 t2v",
    "LTX_2.3_distilled_i2v": "LTX 2.3 i2v",
}
e0_pg = A11["arm_mean"]["E0"]["per_generator"]
gens = sorted(e0_pg.keys(), key=lambda g: e0_pg[g])

# Bit-rate separability from df26_audit.json
aud_gens = AUD["generators"]
br_sep = [aud_gens[g]["bitrate"]["sep"] for g in gens]

row_specs = [
    ("GenD teacher", A11["teachers"]["GenD_teacher"]["per_generator"]),
    ("FA teacher", A11["teachers"]["FA_teacher"]["per_generator"]),
    ("MNV3-Large (4s)", A11["arm_mean"]["MNV3"]["per_generator"]),
    ("EffNet-B0 (4s)", A11["arm_mean"]["EffB0"]["per_generator"]),
    ("MNV4-S E0 (8s)", A11["arm_mean"]["E0"]["per_generator"]),
    ("MNV4-S + KD (8s)", A11["arm_mean"]["KD"]["per_generator"]),
]
M = np.array([[src[g] for g in gens] for _, src in row_specs])

# --- Panel (b): seed-paired DF26 macro contrasts vs E0
pc = A11["per_checkpoint"]
s4 = [123, 456, 789, 2026]
s8 = [123, 456, 789, 2026, 101, 202, 303, 404]
e0_4 = np.array([pc[f"E0#s{s}@best"]["macro"] for s in s4])
e0_8 = np.array([pc[f"E0#s{s}@best"]["macro"] for s in s8])


def diffs(arm, seeds, ref):
    return np.array([pc[f"{arm}#s{s}@best"]["macro"] for s in seeds]) - ref


forest_rows = [
    ("MNV3-Large (4s)", diffs("MNV3", s4, e0_4), MNV3_C, "o"),
    ("MNV3-Large + KD (4s)", diffs("MNV3-KD", s4, e0_4), MNV3_C, "o"),
    ("EffNet-B0 (4s)", diffs("EffB0", s4, e0_4), EFF, "D"),
    ("EffNet-B0 + KD (4s)", diffs("EffB0-KD", s4, e0_4), EFF, "D"),
    ("+ 320 px (4s)", diffs("RES320", s4, e0_4), BASE, "o"),
    ("+ SBI (8s)", diffs("SBI", s8, e0_8), BASE, "s"),
    ("Label smoothing (4s)", diffs("LS", s4, e0_4), BASE, "o"),
    ("KD logit-only (4s)", diffs("KD-logit", s4, e0_4), OURS, "o"),
    ("BAKD (8s)", diffs("BAKD", s8, e0_8), OURS, "s"),
    ("KD gated (8s)", diffs("KD", s8, e0_8), OURS, "s"),
    ("KD gated (4s)", diffs("KD", s4, e0_4), OURS, "o"),
    ("+ Degradation (4s)", diffs("DEG", s4, e0_4), BASE, "o"),
]

fig = plt.figure(figsize=(7.16, 2.90))
ax1 = fig.add_axes([0.125, 0.30, 0.365, 0.54])
ax2 = fig.add_axes([0.665, 0.16, 0.195, 0.69])

# Draw Panel (a)
im = ax1.imshow(M, cmap="RdBu", vmin=15, vmax=85, aspect="auto")
for i in range(M.shape[0]):
    for j in range(M.shape[1]):
        val = M[i, j]
        txt_col = "white" if (val < 29 or val > 71) else INK
        ax1.text(j, i, f"{val:.0f}", ha="center", va="center", fontsize=5.8, color=txt_col,
                 fontweight="bold" if (val < 31 or val > 75) else "normal")

# Horizontal divider between teachers and students
ax1.axhline(1.5, color="white", lw=1.4, zorder=4)
ax1.set_yticks(range(len(row_specs)), [r[0] for r in row_specs], fontsize=6.15)
ax1.set_xticks(range(len(gens)), [gen_labels[g] for g in gens], rotation=48, ha="right", fontsize=5.9)
for j, (sep, g) in enumerate(zip(br_sep, gens)):
    png_sep = aud_gens[g]["png_bytes"]["sep"]
    tag = f"{sep:.2f}*" if (sep < 0.75 and png_sep >= 0.75) else f"{sep:.2f}"
    ax1.text(j, -0.78, tag, ha="center", va="center", fontsize=5.55,
             color=WARM if sep >= 0.75 else SLATE)
ax1.text(-0.62, -0.78, "bit-rate sep.", ha="right", va="center", fontsize=5.55, color=WARM, style="italic")
ax1.set_ylim(len(row_specs) - 0.5, -1.2)
for s in ax1.spines.values():
    s.set_visible(False)
ax1.tick_params(length=0, pad=2)
fig.text(0.015, 0.945, "(a) Per-generator video AUROC (%) on DF26", fontsize=6.9, fontweight="bold", color=INK, ha="left", va="top")
fig.text(0.015, 0.892, "Red: bit-rate sep. ≥ 0.75; *Veo 3.1 (0.88) & Wan 2.6 (0.78) flagged by PNG bytes",
         fontsize=5.5, color=SLATE, ha="left", va="top")

cax = fig.add_axes([0.125, 0.06, 0.365, 0.033])
cb = fig.colorbar(im, cax=cax, orientation="horizontal", extend="both")
cb.set_ticks([20, 35, 50, 65, 80])
cb.set_ticklabels(["20 (inv.)", "35", "50 (chance)", "65", "80"])
cb.ax.tick_params(labelsize=5.6, length=1.8, pad=1.5)
cb.outline.set_linewidth(0.5)
cb.outline.set_edgecolor(MUTED)

# Draw Panel (b)
ax2.axvspan(-1.5, 1.5, color=BAND, zorder=0, lw=0)
ax2.axvline(0, color=MUTED, lw=0.65, zorder=1)
ax2.spines["left"].set_visible(False)
rng = np.random.default_rng(7)
n_f = len(forest_rows)
for i, (lab, d, col, mk) in enumerate(forest_rows):
    y = n_f - 1 - i
    m, lo, hi = t90(d)
    outside = (lo > 1.5) or (hi < -1.5)
    ax2.scatter(d, y + rng.uniform(-0.15, 0.15, len(d)), s=4.5, color=col, alpha=0.32, lw=0, zorder=2)
    ax2.plot([lo, hi], [y, y], color=col, lw=1.2, solid_capstyle="round", zorder=3)
    ax2.plot(m, y, marker=mk, ms=3.9, color=col if outside else "white", mec=col, mew=0.9, zorder=4)
    ax2.text(1.03, y, fmt_minus(f"{m:+.1f} [{lo:.1f}, {hi:.1f}]"),
             transform=ax2.get_yaxis_transform(), ha="left", va="center", fontsize=5.8,
             color=INK, fontweight="bold" if outside else "normal")
    if i == 3:
        ax2.axhline(y - 0.5, color=GRID, lw=0.75, ls="--", zorder=1)

ax2.set_yticks(range(n_f), [r[0] for r in forest_rows][::-1], fontsize=6.0)
ax2.tick_params(axis="y", length=0, pad=2)
ax2.tick_params(axis="x", length=2, pad=1.5, labelsize=6.0)
ax2.set_xlim(-15.5, 18.5)
ax2.set_xticks([-10, -5, 0, 5, 10, 15])
ax2.set_ylim(-0.65, n_f + 0.15)
ax2.grid(axis="x", color=GRID, lw=0.4)
ax2.set_axisbelow(True)
ax2.set_xlabel("Δ macro AUROC vs. E0 (pts)", fontsize=6.4)
ax2.text(0.0, n_f - 0.15, "±1.5", ha="center", va="bottom", fontsize=5.5, color=SLATE,
         bbox=dict(fc="white", ec="none", pad=0.5), zorder=5)
ax2.text(1.03, n_f - 0.15, "mean [90% CI]", transform=ax2.get_yaxis_transform(),
         ha="left", va="bottom", fontsize=5.8, color=SLATE)
fig.text(0.525, 0.945, "(b) Seed-paired Δ vs. E0 (90% CI; 4s = 4 seeds, 8s = 8 seeds)", fontsize=6.9, fontweight="bold", color=INK, ha="left", va="top")

for ext in ("pdf", "png"):
    fig.savefig(OUT / f"fig_df26.{ext}", pad_inches=0.02)
plt.close(fig)
print("wrote fig_df26.pdf / .png")
for lab, d, _, _ in forest_rows:
    m, lo, hi = t90(d)
    print(f"  {lab:24s}: {m:+.2f} [{lo:.2f}, {hi:.2f}]")
