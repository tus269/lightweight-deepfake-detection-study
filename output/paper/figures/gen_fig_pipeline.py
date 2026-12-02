#!/usr/bin/env python3
"""Fig. 1: experimental design (data, one lever per arm, student with the frozen teacher, evaluation).

Overview-figure style: names, glyphs and colour inside the figure; parameters go in the caption.
Teal marks distillation (teacher, KD, BAKD), rust only the confound warning, slate everything else.
Snowflake = frozen, flame = trained, as in the method figure. Run:  python gen_fig_pipeline.py
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, PathPatch, Polygon, Rectangle
from matplotlib.path import Path as MPath

HERE = Path(__file__).resolve().parent
FACE = plt.imread(HERE / "assets" / "ffpp_real_000_000.png")

INK, SLATE, MUTED, RULE = "#1E293B", "#475569", "#94A3B8", "#CBD5E1"
TEAL, TEAL_TINT, TEAL_MID = "#0F766E", "#EEF6F5", "#99C9C3"
PANEL, RUST = "#F8FAFC", "#B45309"
ICE, FIRE = "#3B9AE1", "#F2763A"

W, H = 100.0, 25.0
plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
    "mathtext.fontset": "custom", "mathtext.it": "Arial:italic", "mathtext.rm": "Arial",
    "pdf.fonttype": 42, "savefig.dpi": 300,
})


def rbox(ax, x, y, w, h, fc="white", ec=RULE, lw=0.6, r=0.9, dashed=False, z=2):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec,
                                lw=lw, linestyle=(0, (3, 2)) if dashed else "-", zorder=z))


def txt(ax, x, y, s, size=6.4, color=INK, weight="normal", ha="left", style="normal", z=6):
    ax.text(x, y, s, fontsize=size, color=color, fontweight=weight, ha=ha, va="center", fontstyle=style, zorder=z)


def arrow(ax, p, q, color=MUTED, dashed=False, lw=0.75, z=3):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>,head_length=2.8,head_width=1.6", mutation_scale=1,
                                 lw=lw, color=color, shrinkA=0, shrinkB=0, zorder=z,
                                 linestyle=(0, (2.6, 1.8)) if dashed else "-"))


def snowflake(ax, cx, cy, r=1.0, col=ICE, lw=0.7, z=7):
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


def flame(ax, cx, cy, s=1.0, z=7):
    v = [(0, -1), (0.62, -0.62), (0.55, 0.15), (0.12, 0.55), (0.05, 1.0),
         (-0.30, 0.55), (-0.60, 0.15), (-0.62, -0.62), (0, -1)]
    codes = [MPath.MOVETO] + [MPath.CURVE4] * 3 + [MPath.CURVE3] * 2 + [MPath.CURVE4] * 3
    ax.add_patch(PathPatch(MPath([(cx + s * a, cy + s * b) for a, b in v], codes), fc=FIRE, ec="none", zorder=z))
    inner = [(cx, cy - 0.85 * s), (cx + 0.34 * s, cy - 0.5 * s), (cx + 0.18 * s, cy + 0.05 * s),
             (cx, cy + 0.30 * s), (cx - 0.20 * s, cy + 0.02 * s), (cx - 0.34 * s, cy - 0.5 * s)]
    ax.add_patch(Polygon(inner, closed=True, fc="#FFC94D", ec="none", zorder=z + 1))


def photo(ax, x, y, s, z=4, alpha=1.0):
    clip = FancyBboxPatch((x, y), s, s, boxstyle="round,pad=0,rounding_size=0.6", fc="none", ec="none")
    ax.add_patch(clip)
    im = ax.imshow(FACE, extent=(x, x + s, y, y + s), zorder=z, alpha=alpha, interpolation="lanczos")
    im.set_clip_path(clip)
    ax.add_patch(FancyBboxPatch((x, y), s, s, boxstyle="round,pad=0,rounding_size=0.6", fc="none",
                                ec="white", lw=1.0, zorder=z + 0.1))


def chip(ax, x, y, label, color=SLATE, face="white", w=None, size=5.9, h=2.6, dashed=False):
    w = w or 2.0 + 0.74 * len(label)
    rbox(ax, x, y - h / 2, w, h, fc=face, ec=color, lw=0.6, r=h / 2, dashed=dashed, z=4)
    txt(ax, x + w / 2, y, label, size, color, ha="center", weight="bold")
    return x + w


def main():
    fig = plt.figure(figsize=(7.1, 7.1 * H / W))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.set_aspect("equal")
    ax.axis("off")
    cy = 12.0                                  # main flow height

    # 1  data: a small stack of FF++ face crops ---------------------------------------
    s = 9.0
    for k, a in ((2, 0.35), (1, 0.6), (0, 1.0)):
        photo(ax, 1.2 + 1.3 * k, cy - 2.6 + 1.3 * k, s, z=4 - k, alpha=a)
    txt(ax, 7.5, 5.6, "FF++ c23", 6.8, weight="bold", ha="center")
    txt(ax, 7.5, 3.4, "real + 4 forgeries", 5.6, MUTED, ha="center")

    # 2  levers: one per arm ---------------------------------------------------------------
    x2, w2 = 19.2, 22.0
    txt(ax, x2, 23.4, "one lever per arm", 5.8, SLATE, style="italic")
    levers = [("SBI", "blended fakes", False), ("DEG", "degradation", False), ("RES320", "larger input", False),
              ("KD", "distillation", True), ("BAKD", "SBI + KD", True)]
    rh, gap, top = 3.2, 0.95, 21.2
    for i, (name, desc, distil) in enumerate(levers):
        y = top - i * (rh + gap) - rh
        col = TEAL if distil else SLATE
        rbox(ax, x2, y, w2, rh, fc=TEAL_TINT if distil else "white", ec=TEAL if distil else RULE,
             lw=0.7 if distil else 0.6, r=rh / 2, z=2)
        txt(ax, x2 + 1.8, y + rh / 2, name, 6.4, col, weight="bold")
        txt(ax, x2 + w2 - 1.6, y + rh / 2, desc, 5.8, TEAL if distil else MUTED, ha="right")
    bot = top - 5 * rh - 4 * gap
    arrow(ax, (14.4, cy), (x2 - 0.4, cy))
    bx = x2 + w2 + 1.4
    ax.plot([bx - 0.7, bx, bx, bx - 0.7], [bot + rh / 2, bot + rh / 2, top - rh / 2, top - rh / 2],
            color=MUTED, lw=0.6, zorder=3)

    # 3  teacher (frozen) and student (trained) ----------------------------------------------
    x3, w3 = 47.4, 23.0
    ty, th = 15.6, 7.6
    rbox(ax, x3, ty, w3, th, fc=TEAL_TINT, ec=TEAL, lw=0.7, dashed=True)
    for k in range(4):                         # transformer glyph: a stack of blocks
        ax.add_patch(Rectangle((x3 + 1.6 + 0.75 * k, ty + 1.6), 0.5, th - 3.2, fc=TEAL_MID if k else TEAL,
                               ec="none", zorder=4))
    txt(ax, x3 + 6.0, ty + th / 2 + 1.3, "GenD teacher", 6.8, TEAL, weight="bold")
    txt(ax, x3 + 6.0, ty + th / 2 - 1.3, "CLIP ViT-L/14", 5.8, SLATE)
    snowflake(ax, x3 + w3 - 2.2, ty + th - 2.0, r=1.05)

    sy, sh = 1.4, 7.6
    rbox(ax, x3, sy, w3, sh, fc="white", ec=SLATE, lw=0.8)
    for k, hh in enumerate((4.2, 3.4, 2.6, 1.8)):   # convolutional glyph: shrinking blocks
        ax.add_patch(Rectangle((x3 + 1.6 + 0.95 * k, sy + sh / 2 - hh / 2), 0.7, hh, fc=MUTED if k else SLATE,
                               ec="none", zorder=4))
    txt(ax, x3 + 6.0, sy + sh / 2 + 1.3, "MobileNetV4-S", 6.8, INK, weight="bold")
    txt(ax, x3 + 6.0, sy + sh / 2 - 1.3, "2.49 M params", 5.8, SLATE)
    flame(ax, x3 + w3 - 2.2, sy + sh - 2.0, s=1.0)

    mx = x3 + w3 / 2
    arrow(ax, (mx, ty), (mx, sy + sh), color=TEAL, dashed=True)
    txt(ax, mx + 1.0, (ty + sy + sh) / 2, r"cached $z_t$, $f_t$", 5.7, TEAL, style="italic")
    arrow(ax, (bx, sy + sh / 2), (x3, sy + sh / 2))

    # 4  evaluation -----------------------------------------------------------------------
    x4 = 75.6
    arrow(ax, (x3 + w3, sy + sh / 2), (x4 - 0.4, sy + sh / 2))
    rbox(ax, x4, 1.4, W - x4 - 0.6, 21.8, fc=PANEL, ec=RULE)
    ix = x4 + 1.4
    txt(ax, ix, 20.4, "Development", 6.4, weight="bold")
    e = chip(ax, ix, 17.0, "CDF")
    e = chip(ax, e + 0.7, 17.0, "DFDC")
    chip(ax, e + 0.7, 17.0, "DFDCP")
    txt(ax, ix, 13.9, "3-OOD mean, 3–4 seeds", 5.6, MUTED)
    ax.plot([ix, W - 2.0], [11.6, 11.6], color=RULE, lw=0.5)
    txt(ax, ix, 9.4, "Held-out, locked", 6.4, weight="bold")
    e = chip(ax, ix, 6.0, "DFD")
    e = chip(ax, e + 0.7, 6.0, "WildDF")
    chip(ax, e + 0.7, 6.0, "DF40", color=RUST, dashed=True)
    txt(ax, ix, 3.0, "scored once", 5.6, MUTED)

    fig.savefig(HERE / "fig_pipeline.pdf")
    fig.savefig(HERE / "fig_pipeline.png")
    print("wrote fig_pipeline.pdf / .png")


if __name__ == "__main__":
    main()
