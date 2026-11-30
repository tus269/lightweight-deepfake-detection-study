#!/usr/bin/env python3
"""Fig. 1 of the ICIP manuscript: structure of the gated distillation (full KD).
Drawn at print size (7.0 x 2.3 in, full text width) so font sizes are the printed sizes.
Every label is taken from the 'Training and distillation' subsection of icip/main.qmd.
Run: python gen_fig_icip_method.py   (writes fig_icip_method.pdf / .png next to this file)"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

HERE = Path(__file__).resolve().parent
# Okabe-Ito, colour-blind safe; solid outline = deployed, dashed = training only (readable in greyscale)
INK, GREY = "#1F2328", "#5F6B73"
DATA, TEACH, STUD, LOSS = "#0072B2", "#CC79A7", "#009E73", "#E69F00"
FILL = {DATA: "#E6F1F8", TEACH: "#F8EAF2", STUD: "#E3F3EE", LOSS: "#FDF3E1"}
FS, FS_S = 8.0, 7.0

plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
                     "mathtext.fontset": "stix", "pdf.fonttype": 42, "savefig.dpi": 300})


def box(ax, x, y, w, h, col, lines, dashed=False, title=None):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.06", fc=FILL[col], ec=col,
                                lw=1.1, ls=(0, (3.5, 2)) if dashed else "-"))
    n = len(lines) + (1 if title else 0)
    top = y + h / 2 + (n - 1) * 0.085
    if title:
        ax.text(x + w / 2, top, title, ha="center", va="center", fontsize=FS, weight="bold", color=INK)
        top -= 0.17
    for i, t in enumerate(lines):
        ax.text(x + w / 2, top - i * 0.17, t, ha="center", va="center", fontsize=FS_S, color=INK)


def arrow(ax, p, q, col=GREY, rad=0.0):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=8, lw=1.0, color=col, shrinkA=0, shrinkB=0,
                                 connectionstyle=f"arc3,rad={rad}"))


fig = plt.figure(figsize=(7.0, 2.3))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, 7.0)
ax.set_ylim(0, 2.3)
ax.axis("off")

# input
box(ax, 0.05, 0.85, 0.95, 0.62, DATA, ["FF++ c23 frame $x$", "256 px face crop", "label $y$"])

# teacher path (offline, run once on un-augmented frames)
box(ax, 1.30, 1.55, 1.45, 0.62, TEACH, ["CLIP ViT-L/14, frozen", "(GenD checkpoint)"], dashed=True, title="Teacher")
box(ax, 3.00, 1.55, 1.25, 0.62, TEACH, ["logit $z_t$", "CLS feature $f_t$ (1024-d)"], dashed=True, title="Cache")
arrow(ax, (1.00, 1.36), (1.30, 1.80), TEACH, rad=-0.25)
ax.text(1.42, 1.42, "un-augmented, once", fontsize=FS_S, color=TEACH, ha="left", va="center", style="italic")
arrow(ax, (2.75, 1.86), (3.00, 1.86), TEACH)

# student path (every training step)
box(ax, 1.30, 0.13, 0.90, 0.62, STUD, ["affine crop,", "flip, JPEG"], title="Augment")
box(ax, 2.40, 0.13, 1.15, 0.62, STUD, ["MobileNetV4-Conv-S", "2.49 M, 0.18 GMAC"], title="Student")
arrow(ax, (1.00, 0.96), (1.30, 0.45), STUD, rad=0.25)
arrow(ax, (2.20, 0.44), (2.40, 0.44), STUD)
box(ax, 3.75, 0.56, 0.62, 0.30, STUD, [r"head $\to z_s$"])
box(ax, 3.75, 0.11, 0.62, 0.38, STUD, [r"proj. $P$", r"1280$\to$1024"], dashed=True)
arrow(ax, (3.55, 0.62), (3.75, 0.71), STUD)
arrow(ax, (3.55, 0.30), (3.75, 0.30), STUD)
ax.text(3.65, 0.22, r"$f_s$", fontsize=FS_S, color=STUD, ha="center", va="top")

# loss panel
LX, LW = 4.62, 2.33
ax.add_patch(FancyBboxPatch((LX, 0.08), LW, 2.14, boxstyle="round,pad=0.02,rounding_size=0.06",
                            fc=FILL[LOSS], ec=LOSS, lw=1.1))
ax.text(LX + LW / 2, 2.08, "Training loss (batch mean)", ha="center", va="center", fontsize=FS, weight="bold", color=INK)
rows = [(1.78, r"$\mathcal{L}_{\mathrm{BCE}}(z_s,\,y)$", "class-weighted BCE"),
        (1.36, r"$+\,\alpha T^2\,g\;\mathrm{KL}\!\left(\mathrm{Ber}(\sigma(z_t/T))\,\Vert\,\mathrm{Ber}(\sigma(z_s/T))\right)$",
         "logit term"),
        (0.94, r"$+\,\beta\,g\,\left[\,1-\cos(Pf_s,\,f_t)\,\right]$", "feature term")]
for yy, formula, note in rows:
    ax.text(LX + 0.08, yy, formula, ha="left", va="center", fontsize=FS, color=INK)
    ax.text(LX + LW - 0.07, yy - 0.17, note, ha="right", va="center", fontsize=FS_S - 0.5, color=GREY, style="italic")
ax.plot([LX + 0.08, LX + LW - 0.08], [0.62, 0.62], color=LOSS, lw=0.7)
ax.text(LX + 0.08, 0.45, r"gate $g=\mathbb{1}\,[\,p_t(y\mid x)\geq 0.7\,]$", ha="left", va="center", fontsize=FS, color=INK)
ax.text(LX + 0.08, 0.20, r"$T{=}2,\ \alpha{=}1,\ \beta{=}0.5$;  logit-only: $\beta{=}0$, ungated: $g{=}1$",
        ha="left", va="center", fontsize=FS_S, color=GREY)

# inputs into the loss (teacher purple, student green), routed without crossings
arrow(ax, (4.25, 1.86), (LX, 1.62), TEACH)
ax.text(4.43, 1.86, r"$z_t,\,f_t$", fontsize=FS_S, color=TEACH, ha="center", va="bottom")
arrow(ax, (4.37, 0.71), (LX, 1.50), STUD)
ax.text(4.40, 1.05, r"$z_s$", fontsize=FS_S, color=STUD, ha="right", va="center")
arrow(ax, (4.37, 0.30), (LX, 0.86), STUD)
ax.text(4.47, 0.66, r"$Pf_s$", fontsize=FS_S, color=STUD, ha="center", va="center")

# outline legend
ax.add_patch(FancyBboxPatch((0.08, 0.30), 0.22, 0.12, boxstyle="round,pad=0.01,rounding_size=0.03", fc="white", ec=GREY, lw=1.0))
ax.text(0.36, 0.36, "deployed", fontsize=FS_S, color=INK, va="center")
ax.add_patch(FancyBboxPatch((0.08, 0.10), 0.22, 0.12, boxstyle="round,pad=0.01,rounding_size=0.03", fc="white", ec=GREY,
                            lw=1.0, ls=(0, (3.5, 2))))
ax.text(0.36, 0.16, "training only", fontsize=FS_S, color=INK, va="center")

for ext in ("pdf", "png"):
    fig.savefig(HERE/f"fig_icip_method.{ext}", bbox_inches="tight", pad_inches=0.02)
plt.close(fig)
print("wrote fig_icip_method.pdf / .png")
