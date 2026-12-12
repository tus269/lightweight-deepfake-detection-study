#!/usr/bin/env python3
"""Qualitative activation-map comparison (Baseline E0 vs. KD gated) across FF++,
Celeb-DF v2, and WildDeepfake, re-typeset in the Quiet Evidence visual system.

Preserves all 18 experimental face-crop and activation-overlay tiles pixel-for-pixel
from ../figures/assets/qualitative_source.jpg while replacing raster serif text and
legacy labels ('Supervised E0', 'Full KD', 'Celeb-DFv2') with sharp vector typography
matching the rest of the journal figures.

Writes ../figures/fig_qualitative.{pdf,png}.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch
from PIL import Image

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "figures"
SRC = OUT / "assets" / "qualitative_source.jpg"

INK, SLATE, MUTED, HAIR = "#1E293B", "#475569", "#64748B", "#CBD5E1"
OURS, WARM = "#0F766E", "#C2410C"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans"],
    "mathtext.fontset": "custom",
    "mathtext.rm": "Arial",
    "mathtext.it": "Arial:italic",
    "mathtext.bf": "Arial:bold",
    "pdf.fonttype": 42,
    "savefig.dpi": 300,
})

from figstyle import *  # noqa: E402,F401,F403  shared journal style (overrides the local palette)

im = np.asarray(Image.open(SRC))

# Exact pixel boxes (1 px inset to drop JPEG white-edge ringing)
ROW_Y = [(61, 158), (183, 280), (305, 401)]
COL_X = [(166, 262), (307, 403), (448, 545), (600, 697), (759, 856), (901, 998)]

# Exact probability readouts from the source figure (unchanged)
PROBS = {
    1: [("0.001", INK, "normal"), ("0.999", INK, "normal"), ("0.110", WARM, "bold"),
        ("0.903", INK, "normal"), ("0.014", INK, "normal"), ("0.217", WARM, "bold")],
    2: [("0.175", INK, "normal"), ("0.982", INK, "normal"), ("0.934", OURS, "bold"),
        ("0.918", INK, "normal"), ("0.118", INK, "normal"), ("0.088", WARM, "bold")],
}

SUBLABELS = ["Real", "Deepfakes", "Face2Face", "Fake", "Real", "Fake"]
GROUPS = [
    ("FF++ (in-domain)", 0, 2),
    ("Celeb-DF v2 (dev.)", 3, 3),
    ("WildDeepfake (indep.)", 4, 5),
]
ROW_LABELS = [
    ("Input crop", INK),
    ("Baseline (E0)", SLATE),
    ("KD (gated)", OURS),
]

W, H = 7.16, 3.48
fig = plt.figure(figsize=(W, H))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W)
ax.set_ylim(0, H)
ax.axis("off")

S = 0.80
GAP_IN = 0.14
GAP_GRP = 0.34
X0 = 1.00
xs = [
    X0,
    X0 + (S + GAP_IN),
    X0 + 2 * (S + GAP_IN),
    X0 + 2 * (S + GAP_IN) + S + GAP_GRP,
    X0 + 2 * (S + GAP_IN) + 2 * S + 2 * GAP_GRP,
    X0 + 2 * (S + GAP_IN) + 3 * S + 2 * GAP_GRP + GAP_IN,
]
ys = [2.28, 1.32, 0.36]

# Dataset group headers + hairline rules
for title, c0, c1 in GROUPS:
    gx0, gx1 = xs[c0], xs[c1] + S
    ax.text((gx0 + gx1) / 2, 3.35, title, ha="center", va="center", fontsize=7.2, fontweight="bold", color=INK)
    ax.plot([gx0, gx1], [3.25, 3.25], color=MUTED, lw=0.7)

# Column sublabels
for c, sub in enumerate(SUBLABELS):
    ax.text(xs[c] + S / 2, 3.15, sub, ha="center", va="center", fontsize=6.6, color=SLATE)

# Draw 18 lossless cropped tiles + row labels + probabilities
for r in range(3):
    y0, y1 = ROW_Y[r]
    rlab, rcol = ROW_LABELS[r]
    ax.text(X0 - 0.14, ys[r] + S / 2, rlab, ha="right", va="center", fontsize=7.1, fontweight="bold", color=rcol)
    for c in range(6):
        x0, x1 = COL_X[c]
        tile = im[y0:y1, x0:x1]
        tx, ty = xs[c], ys[r]
        clip = FancyBboxPatch((tx, ty), S, S, boxstyle="square,pad=0",
                              fc="none", ec=HAIR, lw=0.65, zorder=4)
        ax.add_patch(clip)
        im_artist = ax.imshow(tile, extent=(tx, tx + S, ty, ty + S), interpolation="lanczos", zorder=2, aspect="auto")
        im_artist.set_clip_path(clip)
        if r in PROBS:
            p_txt, p_col, p_w = PROBS[r][c]
            ax.text(tx + S / 2, ty - 0.095, p_txt, ha="center", va="center",
                    fontsize=6.7, color=p_col, fontweight=p_w)

# Footer: clean left legend + right vector inferno colorbar
ax.text(X0, 0.095, "Values below maps: $p(\\mathrm{fake})$  (red: missed fake; blue: recovered by KD)",
        ha="left", va="center", fontsize=6.3, color=SLATE)

cb_x0 = xs[4] + 0.14
cb_w = (xs[5] + S) - cb_x0 - 0.12
cb_y, cb_h = 0.060, 0.072
ax.text(cb_x0 - 0.15, cb_y + cb_h / 2, "Within-map intensity", ha="right", va="center", fontsize=6.3, color=SLATE)
ax.text(cb_x0 - 0.04, cb_y + cb_h / 2, "0", ha="right", va="center", fontsize=6.3, color=INK)
grad = np.linspace(0, 1, 256).reshape(1, -1)
ax.imshow(grad, cmap="inferno", extent=(cb_x0, cb_x0 + cb_w, cb_y, cb_y + cb_h), aspect="auto", zorder=3)
ax.add_patch(FancyBboxPatch((cb_x0, cb_y), cb_w, cb_h, boxstyle="square,pad=0", fc="none", ec=MUTED, lw=0.5, zorder=4))
ax.text(cb_x0 + cb_w + 0.04, cb_y + cb_h / 2, "1", ha="left", va="center", fontsize=6.3, color=INK)

for ext in ("pdf", "png"):
    fig.savefig(OUT / f"fig_qualitative.{ext}", pad_inches=0.02)
plt.close(fig)
print(f"wrote fig_qualitative.pdf / .png (right edge = {xs[-1] + S:.3f} in / {W:.2f} in)")
