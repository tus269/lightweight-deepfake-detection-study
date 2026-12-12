"""Shared figure style for the IEEE Access version (imported by every figure script).

One typeface (Times, as the body text), black axes and text, no fills except the ±1.5 margin band, and a small
Okabe–Ito palette that stays distinct for common colour-vision deficiencies and in greyscale print:
  OURS (blue)           distillation into MobileNetV4-S
  BASE (grey)           MobileNetV4-S without a teacher, baselines
  EFF (reddish purple)  EfficientNet-B0 rows
  MNV3_C (bluish green) MobileNetV3-Large rows
  WARM (vermillion)     warnings only: confound flags, missed fakes
Importing the module applies the rcParams; the colour names override the scripts' local definitions.
"""
import matplotlib.pyplot as plt

INK = "#000000"        # text, axes
SLATE = "#404040"      # secondary text
MUTED = "#808080"      # reference lines, minor labels
GRID = "#E5E5E5"
HAIR = "#BFBFBF"
BAND = "#EDEDED"       # ±1.5 margin band
OURS = "#0072B2"
BASE = "#6E6E6E"
EFF = "#CC79A7"
MNV3_C = "#009E73"
WARM = "#D55E00"
BLUE = OURS
OTHER = "#A6A6A6"      # literature methods (Pareto plot)

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 7.5,
    "axes.titlesize": 7.5, "axes.titleweight": "normal", "axes.labelsize": 7.5,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7, "legend.frameon": False,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": INK, "axes.linewidth": 0.6, "axes.labelcolor": INK,
    "xtick.color": INK, "ytick.color": INK, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "axes.grid": False, "lines.linewidth": 1.0, "lines.markersize": 4,
    "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 300, "axes.unicode_minus": True,
})
