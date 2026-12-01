#!/usr/bin/env python3
"""Fig. 1 of the ICIP manuscript: gated distillation from a frozen CLIP ViT-L/14 teacher
into MobileNetV4-Conv-Small.

Visual language follows common A* method figures (tinted grouped panels with titles,
frozen / trainable markers, stylised input glyphs, the objective at the output); every
shape is drawn here, no image from another paper is used. Student stages follow
timm `mobilenetv4_conv_small` (stem, 2 conv stages, 2 x 6 UIB blocks, 1x1 conv to 960,
global pool, 1x1 head conv to 1280).
Run: python gen_fig_icip_method.py   (writes fig_icip_method.pdf / .png next to this file)"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Arc, Ellipse, FancyArrowPatch, FancyBboxPatch, PathPatch, Polygon, Rectangle
from matplotlib.path import Path as MPath

HERE = Path(__file__).resolve().parent

INK, SLATE, MUTED, HAIR = "#1E293B", "#475569", "#64748B", "#CBD5E1"
T_C, T_BG, T_BD = "#A23B72", "#FBF1F6", "#E7BCD3"   # teacher (frozen)
S_C, S_BG, S_BD = "#0F766E", "#EEF8F6", "#A7DCD3"   # student (trained)
L_C, L_BG, L_BD = "#B45309", "#FFF8EB", "#F3CF94"   # objective
D_C = "#1D4ED8"                                      # data
ICE, FIRE = "#2B8CC4", "#E8590C"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans"],
    "mathtext.fontset": "custom",
    "mathtext.rm": "Arial", "mathtext.it": "Arial:italic", "mathtext.bf": "Arial:bold",
    "mathtext.cal": "DejaVu Sans:italic",
    "pdf.fonttype": 42,
    "savefig.dpi": 300,
})
FS, FS_S, FS_T = 7.0, 6.3, 6.6  # body, small, panel title


def rbox(ax, x, y, w, h, fc="white", ec=HAIR, lw=0.8, rad=0.04, dashed=False, z=2):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={rad}",
                                fc=fc, ec=ec, lw=lw, ls=(0, (3, 1.6)) if dashed else "-", zorder=z))


def label(ax, x, y, s, size=FS, color=INK, w="normal", ha="center", va="center", z=6, **kw):
    ax.text(x, y, s, fontsize=size, color=color, fontweight=w, ha=ha, va=va, zorder=z, **kw)


def arrow(ax, p, q, col=SLATE, lw=0.9, rad=0.0, dashed=False, z=5):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=6.5, lw=lw, color=col,
                                 shrinkA=0, shrinkB=0, connectionstyle=f"arc3,rad={rad}",
                                 ls=(0, (2.6, 1.4)) if dashed else "-", zorder=z))


def poly_arrow(ax, pts, col=SLATE, lw=0.9, dashed=False, z=5):
    ls = (0, (2.6, 1.4)) if dashed else "-"
    xs, ys = zip(*pts)
    ax.plot(xs[:-1], ys[:-1], color=col, lw=lw, ls=ls, solid_joinstyle="round", zorder=z)
    arrow(ax, pts[-2], pts[-1], col=col, lw=lw, dashed=dashed, z=z)


def snowflake(ax, cx, cy, r=0.055, col=ICE, lw=0.75, z=7):
    for k in range(3):
        a = np.pi / 2 + k * np.pi / 3
        dx, dy = r * np.cos(a), r * np.sin(a)
        ax.plot([cx - dx, cx + dx], [cy - dy, cy + dy], color=col, lw=lw, solid_capstyle="round", zorder=z)
        for sgn in (1, -1):
            bx, by = cx + sgn * 0.6 * dx, cy + sgn * 0.6 * dy
            for t in (a + 0.75, a - 0.75):
                ex, ey = 0.38 * r * np.cos(t), 0.38 * r * np.sin(t)
                ax.plot([bx, bx + sgn * ex], [by, by + sgn * ey], color=col, lw=lw * 0.8,
                        solid_capstyle="round", zorder=z)


def flame(ax, cx, cy, s=0.06, z=7):
    def shape(sc, fc):
        v = [(0, -1), (0.62, -0.62), (0.55, 0.15), (0.12, 0.55), (0.05, 1.0),
             (-0.30, 0.55), (-0.60, 0.15), (-0.62, -0.62), (0, -1)]
        codes = [MPath.MOVETO] + [MPath.CURVE4] * 3 + [MPath.CURVE3] * 2 + [MPath.CURVE4] * 3
        v = [(cx + sc * s * a, cy + sc * s * b) for a, b in v]
        ax.add_patch(PathPatch(MPath(v, codes), fc=fc, ec="none", zorder=z))
    shape(1.0, FIRE)
    v = [(cx, cy - 0.85 * s), (cx + 0.34 * s, cy - 0.5 * s), (cx + 0.18 * s, cy + 0.05 * s),
         (cx, cy + 0.30 * s), (cx - 0.20 * s, cy + 0.02 * s), (cx - 0.34 * s, cy - 0.5 * s), (cx, cy - 0.85 * s)]
    ax.add_patch(Polygon(v, closed=True, fc="#FFC94D", ec="none", zorder=z + 1, joinstyle="round"))


def face(ax, x, y, s, grid=0, z=4):
    """Stylised face crop glyph (no real image)."""
    rbox(ax, x, y, s, s, fc="#F1F5F9", ec="#94A3B8", lw=0.7, rad=0.02 * s / 0.5, z=z)
    cx, cy = x + s / 2, y + s * 0.47
    ax.add_patch(Ellipse((cx, cy + s * 0.07), s * 0.68, s * 0.80, fc="#6B4F3A", ec="none", zorder=z + 1))
    ax.add_patch(Rectangle((x + s * 0.12, y + s * 0.02), s * 0.76, s * 0.30, fc="#F1F5F9", ec="none", zorder=z + 1))
    ax.add_patch(Ellipse((cx, cy - s * 0.02), s * 0.56, s * 0.70, fc="#FBE3D0", ec="#9A6B4F", lw=0.6, zorder=z + 2))
    for ex in (-0.12, 0.12):
        ax.add_patch(Ellipse((cx + ex * s, cy + 0.06 * s), 0.07 * s, 0.045 * s, fc="#334155", ec="none", zorder=z + 2))
    ax.plot([cx, cx - 0.03 * s, cx + 0.01 * s], [cy + 0.02 * s, cy - 0.09 * s, cy - 0.10 * s],
            color="#9A6B4F", lw=0.5, zorder=z + 2)
    ax.add_patch(Arc((cx, cy - 0.16 * s), 0.18 * s, 0.08 * s, theta1=200, theta2=340,
                     color="#B4534A", lw=0.8, zorder=z + 2))
    if grid:
        for k in range(1, grid):
            t = k / grid
            ax.plot([x + t * s] * 2, [y, y + s], color="white", lw=0.35, alpha=0.95, zorder=z + 3)
            ax.plot([x, x + s], [y + t * s] * 2, color="white", lw=0.35, alpha=0.95, zorder=z + 3)


def cylinder(ax, x, y, w, h, fc, ec, z=4):
    e = 0.16 * w
    ax.add_patch(Rectangle((x, y + e / 2), w, h - e, fc=fc, ec="none", zorder=z))
    ax.plot([x, x], [y + e / 2, y + h - e / 2], color=ec, lw=0.8, zorder=z + 1)
    ax.plot([x + w, x + w], [y + e / 2, y + h - e / 2], color=ec, lw=0.8, zorder=z + 1)
    ax.add_patch(Ellipse((x + w / 2, y + e / 2), w, e, fc=fc, ec=ec, lw=0.8, zorder=z))
    ax.add_patch(Rectangle((x + 0.01, y + e / 2), w - 0.02, 0.01, fc=fc, ec="none", zorder=z + 1))
    ax.add_patch(Ellipse((x + w / 2, y + h - e / 2), w, e, fc="white", ec=ec, lw=0.8, zorder=z + 2))
    for k in (0.38, 0.66):
        ax.add_patch(Arc((x + w / 2, y + e / 2 + k * (h - e)), w, e, theta1=180, theta2=360,
                         color=ec, lw=0.5, zorder=z + 1))


def slab(ax, x, y, w, h, d, fc, ec, z=4):
    """Feature map drawn as an oblique slab: front face w x h, depth d."""
    dx, dy = d * 0.55, d * 0.45
    ax.add_patch(Polygon([(x, y + h), (x + dx, y + h + dy), (x + w + dx, y + h + dy), (x + w, y + h)],
                         fc="white", ec=ec, lw=0.6, zorder=z))
    ax.add_patch(Polygon([(x + w, y), (x + w + dx, y + dy), (x + w + dx, y + h + dy), (x + w, y + h)],
                         fc=ec, ec=ec, lw=0.6, alpha=0.55, zorder=z))
    ax.add_patch(Rectangle((x, y), w, h, fc=fc, ec=ec, lw=0.6, zorder=z + 1))


W, H = 7.0, 2.42
fig = plt.figure(figsize=(W, H))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W)
ax.set_ylim(0, H)
ax.axis("off")

# ---------------------------------------------------------------- input + legend (left column)
FX, FY, FSZ = 0.20, 1.02, 0.52
label(ax, FX + FSZ / 2, FY + FSZ + 0.10, "Input frame $x$", w="bold")
face(ax, FX, FY, FSZ)
label(ax, FX + FSZ / 2, FY - 0.09, "FF++ c23 face", size=FS_S, color=SLATE)
label(ax, FX + FSZ / 2, FY - 0.21, "label $y\\in\\{0,1\\}$", size=FS_S, color=SLATE)

LGX, LGY = 0.08, 0.10
rbox(ax, LGX - 0.03, LGY - 0.06, 0.88, 0.66, fc="white", ec=HAIR, lw=0.6, rad=0.03, z=1)
rows = [("frozen", "ice"), ("trained", "fire"), ("deployed", "solid"), ("training only", "dash")]
for i, (txt, kind) in enumerate(rows):
    yy = LGY + 0.48 - i * 0.135
    if kind == "ice":
        snowflake(ax, LGX + 0.08, yy, r=0.045)
    elif kind == "fire":
        flame(ax, LGX + 0.08, yy, s=0.05)
    else:
        rbox(ax, LGX + 0.01, yy - 0.04, 0.14, 0.08, fc="white", ec=S_C if kind == "solid" else T_C,
             lw=0.8, rad=0.015, dashed=(kind == "dash"), z=3)
    label(ax, LGX + 0.22, yy, txt, size=FS_S, color=SLATE, ha="left")

# ---------------------------------------------------------------- teacher panel (top)
PX0, PX1 = 1.02, 4.37
TY0, TY1 = 1.30, 2.36
rbox(ax, PX0, TY0, PX1 - PX0, TY1 - TY0, fc=T_BG, ec=T_BD, lw=0.8, rad=0.05, dashed=True, z=1)
label(ax, PX0 + 0.10, TY1 - 0.10, "Teacher: GenD CLIP ViT-L/14  (offline, run once, un-augmented)",
      size=FS_T, color=T_C, w="bold", ha="left")
snowflake(ax, PX1 - 0.12, TY1 - 0.10, r=0.05)
tc = 1.73  # row centre

GS = 0.40
face(ax, 1.14, tc - GS / 2, GS, grid=16)
label(ax, 1.14 + GS / 2, tc - GS / 2 - 0.08, "16×16 patches", size=5.9, color=SLATE)
arrow(ax, (1.58, tc), (1.70, tc), col=T_C)

# token sequence: [CLS] + 256 patch tokens
tk, gap = 0.058, 0.018
for k in range(6):
    x0 = 1.73 + k * (tk + gap)
    if k == 4:
        label(ax, x0 + tk / 2, tc, "…", size=FS, color=SLATE)
        continue
    rbox(ax, x0, tc - 0.16, tk, 0.32, fc=T_C if k == 0 else "white", ec=T_C, lw=0.6, rad=0.012, z=4)
label(ax, 1.73 + tk / 2, tc + 0.235, "CLS", size=5.9, color=T_C, w="bold")
label(ax, 1.95, tc - 0.235, "1 + 256 tokens", size=5.9, color=SLATE)
arrow(ax, (2.20, tc), (2.32, tc), col=T_C)

# stacked transformer blocks
for k in (2, 1, 0):
    rbox(ax, 2.34 + 0.035 * k, tc - 0.20 + 0.035 * k, 0.58, 0.36, fc="white", ec=T_C, lw=0.7, rad=0.03, z=4 - k)
label(ax, 2.63, tc + 0.03, "Transformer", size=FS)
label(ax, 2.63, tc - 0.10, "block  ×24", size=FS)
snowflake(ax, 2.98, tc + 0.21, r=0.04)

arrow(ax, (3.00, tc - 0.02), (3.10, tc - 0.02), col=T_C)
rbox(ax, 3.11, tc - 0.15, 0.34, 0.26, fc="white", ec=T_C, lw=0.7, rad=0.03, z=4)
label(ax, 3.28, tc - 0.02, "L2 norm", size=FS_S)
arrow(ax, (3.45, tc - 0.02), (3.54, tc - 0.02), col=T_C)
rbox(ax, 3.55, tc - 0.15, 0.34, 0.26, fc="white", ec=T_C, lw=0.7, rad=0.03, z=4)
label(ax, 3.72, tc - 0.02, "Linear", size=FS_S)

# cache
cylinder(ax, 4.02, tc - 0.23, 0.26, 0.44, fc="#F6DDE9", ec=T_C)
label(ax, 4.15, tc - 0.33, "cache", size=5.9, color=T_C, w="bold")
arrow(ax, (3.89, tc - 0.02), (4.02, tc - 0.02), col=T_C)
label(ax, 3.955, tc + 0.06, "$z_t$", size=FS_S, color=T_C)
poly_arrow(ax, [(3.50, tc - 0.02), (3.50, tc + 0.24), (4.15, tc + 0.24), (4.15, tc + 0.20)], col=T_C)
label(ax, 3.66, tc + 0.31, "$f_t\\in\\mathbb{R}^{1024}$", size=FS_S, color=T_C)

# ---------------------------------------------------------------- student panel (bottom)
SY0, SY1 = 0.06, 1.18
rbox(ax, PX0, SY0, PX1 - PX0, SY1 - SY0, fc=S_BG, ec=S_BD, lw=0.8, rad=0.05, z=1)
label(ax, PX0 + 0.10, SY1 - 0.10, "Student: MobileNetV4-Conv-Small  (2.49 M params, 0.18 GMAC)",
      size=FS_T, color=S_C, w="bold", ha="left")
flame(ax, PX1 - 0.12, SY1 - 0.10, s=0.055)
sc = 0.56

rbox(ax, 1.12, sc - 0.20, 0.50, 0.40, fc="white", ec=S_C, lw=0.7, rad=0.03, z=4)
label(ax, 1.37, sc + 0.08, "Augment", size=FS, w="bold")
label(ax, 1.37, sc - 0.05, "affine, flip,", size=5.9, color=SLATE)
label(ax, 1.37, sc - 0.14, "JPEG", size=5.9, color=SLATE)
arrow(ax, (1.62, sc), (1.73, sc), col=S_C)

# feature pyramid: stem+2 conv stages, UIB x6, UIB x6, 1x1 conv
stages = [  # x, h, d, top label, bottom label
    (1.76, 0.50, 0.06, "Conv", "stem + 2"),
    (2.04, 0.40, 0.10, "UIB", "×6"),
    (2.33, 0.30, 0.14, "UIB", "×6"),
    (2.63, 0.22, 0.20, "1×1", "960"),
]
for i, (x0, h, d, t1, t2) in enumerate(stages):
    slab(ax, x0, sc - h / 2 - 0.03, 0.13, h, d, fc="#D7F0EB", ec=S_C)
    label(ax, x0 + 0.065, sc + 0.30, t1, size=5.9, color=S_C, w="bold")
    label(ax, x0 + 0.065, sc - 0.36, t2, size=5.9, color=SLATE)
    if i < len(stages) - 1:
        arrow(ax, (x0 + 0.13 + d * 0.55 + 0.005, sc - 0.03), (stages[i + 1][0] - 0.005, sc - 0.03), col=S_C, lw=0.7)

arrow(ax, (2.90, sc - 0.03), (3.00, sc - 0.03), col=S_C)
rbox(ax, 3.00, sc - 0.18, 0.38, 0.30, fc="white", ec=S_C, lw=0.7, rad=0.03, z=4)
label(ax, 3.19, sc + 0.02, "pool +", size=5.8)
label(ax, 3.19, sc - 0.09, "1×1 conv", size=5.8)
label(ax, 3.46, sc + 0.05, "$f_s$", size=FS_S, color=S_C)

# split into deployed head and training-only projection
HX = 3.64
rbox(ax, HX, sc + 0.12, 0.54, 0.24, fc="white", ec=S_C, lw=0.8, rad=0.03, z=4)
label(ax, HX + 0.27, sc + 0.24, "head", size=FS_S)
rbox(ax, HX, sc - 0.44, 0.54, 0.24, fc="white", ec=T_C, lw=0.8, rad=0.03, dashed=True, z=4)
label(ax, HX + 0.27, sc - 0.32, "$P$: 1280→1024", size=5.4)
poly_arrow(ax, [(3.38, sc - 0.03), (3.54, sc - 0.03), (3.54, sc + 0.24), (HX, sc + 0.24)], col=S_C)
poly_arrow(ax, [(3.54, sc - 0.03), (3.54, sc - 0.32), (HX, sc - 0.32)], col=T_C, dashed=True)

# ---------------------------------------------------------------- objective panel (right)
LX0, LX1, LY0, LY1 = 4.66, 6.96, 0.06, 2.36
rbox(ax, LX0, LY0, LX1 - LX0, LY1 - LY0, fc=L_BG, ec=L_BD, lw=0.8, rad=0.05, z=1)
label(ax, LX0 + 0.12, LY1 - 0.12, "Gated distillation objective", size=FS_T + 0.4, color=L_C, w="bold", ha="left")

ex = LX0 + 0.12
terms = [  # y, formula, tag, colour
    (1.88, r"$ℒ=\;ℒ_{\mathrm{BCE}}(z_s,\,y)$", "class-weighted BCE", S_C),
    (1.50, r"$+\;\alpha T^{2}\,g\;\mathrm{KL}\!\left(\mathrm{Ber}(p_t)\,\Vert\,\mathrm{Ber}(p_s)\right)$",
     "logit term", T_C),
    (1.12, r"$+\;\beta\,g\,\left[\,1-\cos(Pf_s,\,f_t)\,\right]$", "feature term", T_C),
]
for yy, fml, tag, col in terms:
    ax.plot([ex, ex], [yy - 0.09, yy + 0.09], color=col, lw=2.0, solid_capstyle="round", zorder=5)
    label(ax, ex + 0.07, yy + 0.02, fml, size=7.4, ha="left")
    label(ax, LX1 - 0.10, yy - 0.15, tag, size=5.9, color=MUTED, ha="right", style="italic")

rbox(ax, ex - 0.02, 0.44, LX1 - LX0 - 0.22, 0.38, fc="white", ec=L_BD, lw=0.7, rad=0.03, z=3)
label(ax, ex + 0.06, 0.70, r"gate  $g=\mathbb{1}\,[\,p_t(y\mid x)\geq 0.7\,]$", size=FS, ha="left")
label(ax, ex + 0.06, 0.54, "distil only where the teacher is confidently right", size=5.8, color=SLATE, ha="left")
label(ax, ex, 0.27, r"$p=\sigma(z/T)$,  $T{=}2$,  $\alpha{=}1$,  $\beta{=}0.5$", size=FS_S, color=INK, ha="left")
label(ax, ex, 0.13, "batch mean; only student + head deployed", size=5.8, color=MUTED, ha="left")

# ---------------------------------------------------------------- data flow between panels
arrow(ax, (FX + FSZ, FY + FSZ * 0.75), (1.12, tc + 0.02), col=D_C, rad=-0.25)
arrow(ax, (FX + FSZ, FY + FSZ * 0.25), (1.12, sc + 0.05), col=D_C, rad=0.25)

# cache -> objective: z_t to the logit term, f_t to the feature term
XT, XZ, XP = 4.58, 4.44, 4.51
poly_arrow(ax, [(4.28, tc - 0.02), (XT, tc - 0.02), (XT, 1.50), (ex - 0.03, 1.50)], col=T_C)
poly_arrow(ax, [(XT, 1.50), (XT, 1.16), (ex - 0.03, 1.16)], col=T_C)
ax.add_patch(Ellipse((XT, 1.50), 0.035, 0.035, fc=T_C, ec="none", zorder=6))
# head -> objective (z_s), drawn with a white halo where it crosses the teacher line
zs = [(HX + 0.54, sc + 0.24), (XZ, sc + 0.24), (XZ, 1.88), (ex - 0.03, 1.88)]
ax.plot([XZ, XZ], [tc - 0.07, tc + 0.03], color="white", lw=3.2, zorder=5.5)
poly_arrow(ax, zs, col=S_C, z=6)
label(ax, 4.31, sc + 0.32, "$z_s$", size=FS_S, color=S_C)
# P -> objective (P f_s)
poly_arrow(ax, [(HX + 0.54, sc - 0.32), (XP, sc - 0.32), (XP, 1.06), (ex - 0.03, 1.06)], col=T_C, dashed=True)
label(ax, 4.31, sc - 0.24, "$Pf_s$", size=FS_S, color=T_C)

for ext in ("pdf", "png"):
    fig.savefig(HERE / f"fig_icip_method.{ext}", pad_inches=0.0)
plt.close(fig)
print("wrote fig_icip_method.pdf / .png")
