"""Figure 2 of the ICIP manuscript: A*-style two-panel forest plot with 90% t-intervals (four seeds).
(a) Development benchmarks (3-OOD): KD variants and EffB0 + KD vs. own backbone baseline,
    with direct numeric annotations and highlight band on primary confirmatory KD.
(b) Independent cohorts (DFD, WildDeepfake, UADFV) vs. MobileNetV4 E0, with zebra row grouping
    and distinct color+marker encodings.
Sources: work/BAKD_addendum/results/addendum_results.json and work/BAKD_addendum3/results/fresh_results.json.
Run: python gen_fig_icip.py   (writes fig_icip_effects.pdf / .png next to this file)"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator

HERE = Path(__file__).resolve().parent


def find(*rels):
    """First existing file among the working-layout and release-layout locations, searched upwards from this script."""
    for up in HERE.parents:
        for rel in rels:
            if (up / rel).is_file():
                return up / rel
    raise FileNotFoundError(rels)


add_p = find("work/BAKD_addendum/results/addendum_results.json", "results/addendum/addendum_results.json")
fresh_p = find("work/BAKD_addendum3/results/fresh_results.json", "results/addendum3/fresh_results.json")
add = json.loads(add_p.read_text(encoding="utf-8"))
fresh = json.loads(fresh_p.read_text(encoding="utf-8"))
held_p = find("work/BAKD_eval/paper_results/heldout_results.json", "results/paper_run/heldout_results.json")
held = json.loads(held_p.read_text(encoding="utf-8"))["paired_vs_E0"]


def held_row(arm, cohort):
    """Confirmatory held-out contrast (paper run) in the addendum format."""
    r = held[arm][cohort]
    return {"mean": r["delta_pp"], "ci90": r["ci90"], "n": r["n_seeds"]}


def cohort_row(arm, cohort):
    return add["heldout"][cohort][arm] if arm in add["heldout"][cohort] else held_row(arm, cohort)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "mathtext.fontset": "stixsans",
    "font.size": 7.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#94A3B8",
    "axes.linewidth": 0.8,
    "pdf.fonttype": 42,
    "savefig.dpi": 300,
})

INK = "#0F172A"
SLATE = "#334155"
MUTED = "#64748B"
BAND = "#F1F5F9"
BAND_EDGE = "#CBD5E1"
GRID = "#E2E8F0"

BLUE = "#2563EB"    # DFD / Primary KD
ORANGE = "#EA580C"  # WildDeepfake
GREEN = "#059669"   # UADFV


def draw(ax, y, r, color, mark, ms=4.8):
    assert r["n"] == 4 if "n" in r else len(r["seeds"]) == 4
    m, (lo, hi) = r["mean"], r["ci90"]
    ax.errorbar(
        m, y, xerr=[[m - lo], [hi - m]],
        fmt=mark, color=color, markersize=ms,
        markeredgecolor="white", markeredgewidth=0.65,
        elinewidth=1.35, capsize=2.2, capthick=1.1, zorder=4
    )
    return m, lo, hi


fig, (left, right) = plt.subplots(1, 2, figsize=(7.02, 2.55))
fig.subplots_adjust(left=0.175, right=0.985, top=0.89, bottom=0.21, wspace=0.48)

# --- Panel (a): Development 3-OOD ---
kd = add["kd_components"]
rows = [
    ("KD (gated)", kd["KD - E0"]),
    ("Logit-only KD", kd["KD-logit - E0"]),
    ("Feature-only KD", kd["KD-feat - E0"]),
    ("Ungated KD", kd["KD-nogate - E0"]),
    ("Label smoothing", kd["LS - E0"]),
    ("EffNet-B0 + KD", add["second_backbone"]["EffB0-KD - EffB0 (3-OOD)"]),
]

# Subtle highlight on primary row (KD full) and divider before second backbone
left.axhspan(-0.42, 0.42, color="#EFF6FF", zorder=0)
left.axhline(4.5, color="#CBD5E1", lw=0.75, ls=":", zorder=1)

for y, (name, r) in enumerate(rows):
    is_primary = (y == 0)
    is_eff = (y == len(rows) - 1)
    col = BLUE if is_primary else (MUTED if is_eff else SLATE)
    mk = "o" if is_primary else ("D" if is_eff else "s")
    m, lo, hi = draw(left, y, r, col, mk, ms=5.0 if is_primary else 4.3)
    left.text(hi + 0.16, y, f"{m:+.2f}", va="center", ha="left",
              fontsize=6.6, fontweight="bold" if is_primary else "normal",
              color=BLUE if is_primary else SLATE, zorder=5)

left.set_yticks(range(len(rows)), [n for n, _ in rows])
for tick_lbl in left.get_yticklabels():
    if tick_lbl.get_text() == "KD (gated)":
        tick_lbl.set_fontweight("bold")
        tick_lbl.set_color(BLUE)
left.set_ylim(len(rows) - 0.30, -0.88)
left.set_xlim(-2.05, 6.05)
left.set_title("(a) Development 3-OOD (vs. own-backbone baseline)", loc="left", pad=6, fontsize=8.0, fontweight="bold", color=INK)
left.set_xlabel("AUROC difference (points, 90% $t$-CI)", labelpad=3, color=INK)
left.text(0.0, -0.60, "±1.5 pp equivalence", fontsize=6.1, color=MUTED, ha="center", va="center",
          bbox=dict(boxstyle="round,pad=0.12", fc="white", ec=BAND_EDGE, lw=0.6, alpha=0.95), zorder=5)

# --- Panel (b): Independent cohorts ---
arms = ["KD", "KD-nogate", "SBI", "BAKD", "EffB0", "RES320", "DEG"]
NAMES = {"KD": "KD (gated)", "KD-nogate": "Ungated KD", "SBI": "+ SBI", "BAKD": "BAKD", "EffB0": "EffNet-B0",
         "RES320": "+ 320 px input", "DEG": "+ Degradation"}
for y, arm in enumerate(arms):
    if y % 2 == 1:
        right.axhspan(y - 0.44, y + 0.44, color="#F8FAFC", zorder=0)
    draw(right, y - 0.23, cohort_row(arm, "DFD"), BLUE, "o", ms=4.5)
    draw(right, y, cohort_row(arm, "WildDF"), ORANGE, "s", ms=4.3)
    draw(right, y + 0.23, fresh["contrasts"][f"{arm} - E0"], GREEN, "^", ms=4.7)

right.set_yticks(range(len(arms)), [NAMES[a] for a in arms])
right.set_ylim(len(arms) - 0.36, -0.72)
right.set_xlim(-9.6, 11.8)
right.set_title("(b) Independent cohorts (vs. MobileNetV4-S baseline)", loc="left", pad=6, fontsize=8.0, fontweight="bold", color=INK)
right.set_xlabel("AUROC difference (points, 90% $t$-CI)", labelpad=3, color=INK)

for lab, col, mk in (("DFD", BLUE, "o"), ("WildDeepfake", ORANGE, "s"), ("UADFV (post-hoc)", GREEN, "^")):
    right.plot([], [], mk, color=col, markeredgecolor="white", markeredgewidth=0.6, markersize=5.0, label=lab)
right.legend(loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=3, frameon=False,
             borderaxespad=0, handletextpad=0.35, columnspacing=1.2, fontsize=7.2)

for ax in (left, right):
    ax.axvspan(-1.5, 1.5, color=BAND, alpha=0.85, zorder=1)
    ax.axvline(-1.5, color=BAND_EDGE, linewidth=0.65, linestyle="--", zorder=2)
    ax.axvline(1.5, color=BAND_EDGE, linewidth=0.65, linestyle="--", zorder=2)
    ax.axvline(0, color=INK, linewidth=0.85, zorder=2)
    ax.xaxis.set_major_locator(MultipleLocator(2))
    ax.tick_params(axis="both", length=2.5, pad=2.5, colors=SLATE)
    ax.grid(axis="x", color=GRID, linewidth=0.45, zorder=0)

for ext in ("pdf", "png"):
    fig.savefig(HERE / f"fig_icip_effects.{ext}", bbox_inches="tight", pad_inches=0.03)
plt.close(fig)
print("wrote A*-style fig_icip_effects.pdf / .png from", add_p.name, "and", fresh_p.name)