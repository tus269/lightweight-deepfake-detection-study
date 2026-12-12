#!/usr/bin/env python3
"""Fig. 1: gated distillation from a frozen CLIP ViT-L/14 teacher (GenD) into MobileNetV4-Conv-Small.

Plain block diagram in the shared journal style (figstyle.py): square boxes, black arrows, grey = frozen teacher,
blue = trained student, dashed = used in training only. Student stages follow timm `mobilenetv4_conv_small`
(stem, 2 conv stages, 2 x 6 UIB blocks, 1x1 conv to 960, global pool, 1x1 head conv to 1280).
Run: python gen_fig_icip_method.py   (writes fig_icip_method.pdf / .png next to this file)"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Rectangle

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "journal" / "analysis"))
from figstyle import BASE, INK, MUTED, OURS, SLATE  # noqa: E402  (also applies the rcParams)

# Real FF++ c23 face crop (256 px), copied from Drive datasets/FF/real/000/000.png
FACE = plt.imread(HERE / "assets" / "ffpp_real_000_000.png")
FS, FS_S = 7.0, 6.2

fig = plt.figure(figsize=(7.0, 2.25))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, 10.0)
ax.set_ylim(0, 3.2)
ax.axis("off")


def box(x, y, w, h, lines, ec=INK, dashed=False, lw=0.7):
    ax.add_patch(Rectangle((x, y), w, h, fc="white", ec=ec, lw=lw, ls=(0, (3, 2)) if dashed else "-", zorder=2))
    n = len(lines)
    for k, (s, size, col) in enumerate(lines):
        ax.text(x + w / 2, y + h / 2 + (n - 1) * 0.085 - k * 0.17, s, fontsize=size, color=col,
                ha="center", va="center", zorder=3)
    return x, y, w, h


def arrow(p, q, dashed=False, col=INK, rad=0.0):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=7, lw=0.7, color=col, shrinkA=0, shrinkB=0,
                                 connectionstyle=f"arc3,rad={rad}", ls=(0, (3, 2)) if dashed else "-", zorder=4))


def path(pts, dashed=False, col=INK):
    xs, ys = zip(*pts)
    ax.plot(xs[:-1], ys[:-1], color=col, lw=0.7, ls=(0, (3, 2)) if dashed else "-", zorder=4)
    arrow(pts[-2], pts[-1], dashed, col)


# ---- input
FX, FY, FSZ = 0.12, 1.10, 0.80
ax.imshow(FACE, extent=(FX, FX + FSZ, FY, FY + FSZ), zorder=2, interpolation="lanczos")
ax.add_patch(Rectangle((FX, FY), FSZ, FSZ, fc="none", ec=INK, lw=0.5, zorder=3))
ax.text(FX + FSZ / 2, FY + FSZ + 0.12, "Input frame $x$", fontsize=FS, ha="center", va="bottom")
ax.text(FX + FSZ / 2, FY - 0.08, "FF++ c23 face", fontsize=FS_S, color=SLATE, ha="center", va="top")
ax.text(FX + FSZ / 2, FY - 0.25, r"label $y\in\{0,1\}$", fontsize=FS_S, color=SLATE, ha="center", va="top")

# ---- teacher lane (frozen, run once on un-augmented frames)
TY, TH = 2.15, 0.55
ax.text(1.25, 3.08, "Teacher: GenD, CLIP ViT-L/14 (frozen; run once on un-augmented frames)",
        fontsize=FS, color=BASE, ha="left", va="center")
t1 = box(1.25, TY, 1.55, TH, [("ViT-L/14 encoder", FS, INK), ("24 blocks, 224 px", FS_S, SLATE)], ec=BASE)
t2 = box(3.10, TY, 1.05, TH, [("CLS token", FS, INK), ("L2 norm", FS_S, SLATE)], ec=BASE)
t3 = box(4.45, TY, 0.85, TH, [("Linear", FS, INK), ("2 classes", FS_S, SLATE)], ec=BASE)
t4 = box(5.60, TY, 1.15, TH, [("Cache", FS, INK), (r"$z_t$, $f_t\in\mathbb{R}^{1024}$", FS_S, SLATE)], ec=BASE)
for a, b in ((t1, t2), (t2, t3), (t3, t4)):
    arrow((a[0] + a[2], TY + TH / 2), (b[0], TY + TH / 2))
path([(FX + FSZ, FY + FSZ * 0.75), (1.05, FY + FSZ * 0.75), (1.05, TY + TH / 2), (t1[0], TY + TH / 2)])
# feature skips the linear layer: from CLS/L2 norm straight to the cache
path([(t2[0] + t2[2] / 2, TY + TH), (t2[0] + t2[2] / 2, TY + TH + 0.13), (t4[0] + 0.25, TY + TH + 0.13),
      (t4[0] + 0.25, TY + TH)])
ax.text((t2[0] + t4[0]) / 2 + 0.6, TY + TH + 0.17, "$f_t$", fontsize=FS_S, ha="center", va="bottom")

# ---- student lane (trained)
SY, SH = 0.55, 0.62
ax.text(1.25, 0.18, "Student: MobileNetV4-Conv-Small (2.49 M parameters, 0.185 GMAC; trained)",
        fontsize=FS, color=OURS, ha="left", va="center")
s1 = box(1.25, SY, 1.10, SH, [("Augment", FS, INK), ("crop, flip, JPEG", FS_S, SLATE)], ec=OURS)
s2 = box(2.65, SY, 1.70, SH, [("Backbone", FS, INK), ("stem, 2 conv stages,", FS_S, SLATE),
                              ("2×6 UIB, 1×1 conv (960)", FS_S, SLATE)], ec=OURS)
s3 = box(4.65, SY, 1.05, SH, [("Global pool", FS, INK), ("1×1 conv (1280)", FS_S, SLATE)], ec=OURS)
s4 = box(5.98, SY + 0.30, 0.95, 0.40, [("Head", FS, INK)], ec=OURS)
s5 = box(5.98, SY - 0.22, 0.95, 0.40, [(r"$P$: 1280→1024", FS_S, INK)], ec=OURS, dashed=True)
path([(FX + FSZ, FY + FSZ * 0.25), (1.05, FY + FSZ * 0.25), (1.05, SY + SH / 2), (s1[0], SY + SH / 2)])
arrow((s1[0] + s1[2], SY + SH / 2), (s2[0], SY + SH / 2))
arrow((s2[0] + s2[2], SY + SH / 2), (s3[0], SY + SH / 2))
path([(s3[0] + s3[2], SY + SH / 2), (5.85, SY + SH / 2), (5.85, SY + 0.50), (s4[0], SY + 0.50)])
path([(5.85, SY + SH / 2), (5.85, SY - 0.02), (s5[0], SY - 0.02)], dashed=True)
ax.text(5.80, SY + SH / 2 + 0.05, "$f_s$", fontsize=FS_S, ha="right", va="bottom")

# ---- objective
OX, OY, OW, OH = 7.15, 0.40, 2.78, 2.42
ax.add_patch(Rectangle((OX, OY), OW, OH, fc="white", ec=INK, lw=0.7, zorder=1))
ax.text(OX + 0.10, OY + OH - 0.15, "Training objective", fontsize=FS, ha="left", va="center")
ex = OX + 0.12
ax.text(ex, 2.30, r"$\mathcal{L}=\mathcal{L}_{\mathrm{BCE}}(z_s,y)$", fontsize=7.4, ha="left", va="center")
ax.text(ex, 1.92, r"$+\,\alpha T^{2} g\,\mathrm{KL}\left(\mathrm{Ber}(p_t)\,\|\,\mathrm{Ber}(p_s)\right)$",
        fontsize=7.4, ha="left", va="center")
ax.text(ex, 1.54, r"$+\,\beta\, g\,[\,1-\cos(Pf_s,f_t)\,]$", fontsize=7.4, ha="left", va="center")
ax.plot([ex, OX + OW - 0.12], [1.30, 1.30], color=MUTED, lw=0.4)
ax.text(ex, 1.10, r"Gate $g=\mathbf{1}[\,p_t(y\mid x)\geq 0.7\,]$", fontsize=FS, ha="left", va="center")
ax.text(ex, 0.90, "distil only where the teacher is confidently right", fontsize=FS_S, color=SLATE,
        ha="left", va="center")
ax.text(ex, 0.66, r"$p=\sigma(z/T)$, $T=2$, $\alpha=1$, $\beta=0.5$", fontsize=FS_S, ha="left", va="center")
ax.text(ex, 0.49, "Deployed: backbone, pool and head only", fontsize=FS_S, color=SLATE, ha="left", va="center")

# inputs to the objective
arrow((t4[0] + t4[2], TY + TH / 2), (OX, TY + TH / 2))
ax.text((t4[0] + t4[2] + OX) / 2, TY + TH / 2 + 0.05, "$z_t, f_t$", fontsize=FS_S, ha="center", va="bottom")
arrow((s4[0] + s4[2], SY + 0.50), (OX, SY + 0.50))
ax.text((s4[0] + s4[2] + OX) / 2, SY + 0.55, "$z_s$", fontsize=FS_S, ha="center", va="bottom")
arrow((s5[0] + s5[2], SY - 0.02), (OX, SY - 0.02), dashed=True)
ax.text((s5[0] + s5[2] + OX) / 2, SY + 0.03, "$Pf_s$", fontsize=FS_S, ha="center", va="bottom")

for ext in ("pdf", "png"):
    fig.savefig(HERE / f"fig_icip_method.{ext}", pad_inches=0.0)
print("wrote fig_icip_method.pdf / .png")
