"""Figure 1 of the ICIP manuscript: seed-paired AUROC differences with 90 % t-intervals (four seeds).
(a) development benchmarks (3-OOD): KD variants and EfficientNet-b0 + KD, each against its own backbone baseline;
(b) three cohorts not used for development (DFD, WildDeepfake, UADFV) against MobileNetV4 E0.
Sources: work/BAKD_addendum/results/addendum_results.json and work/BAKD_addendum3/results/fresh_results.json
(in the release layout: results/addendum/ and results/addendum3/).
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
            if (up/rel).is_file():
                return up/rel
    raise FileNotFoundError(rels)


add_p = find('work/BAKD_addendum/results/addendum_results.json', 'results/addendum/addendum_results.json')
fresh_p = find('work/BAKD_addendum3/results/fresh_results.json', 'results/addendum3/fresh_results.json')
add = json.loads(add_p.read_text(encoding='utf-8'))
fresh = json.loads(fresh_p.read_text(encoding='utf-8'))

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
    "pdf.fonttype": 42, "savefig.dpi": 300,
})
BLUE, ORANGE, GREEN, GRAY = "#0072B2", "#D55E00", "#009E73", "#51555A"


def draw(ax, y, r, color, mark):
    assert r["n"] == 4 if "n" in r else len(r["seeds"]) == 4
    m, (lo, hi) = r["mean"], r["ci90"]
    ax.errorbar(m, y, xerr=[[m - lo], [hi - m]], fmt=mark, color=color, markersize=4, elinewidth=1.2, capsize=2, zorder=3)


fig, (left, right) = plt.subplots(1, 2, figsize=(7.02, 2.45))
fig.subplots_adjust(left=.165, right=.985, top=.875, bottom=.225, wspace=.60)

kd = add["kd_components"]
rows = [("KD", kd["KD - E0"]), ("KD-logit", kd["KD-logit - E0"]), ("KD-feat", kd["KD-feat - E0"]),
        ("KD-nogate", kd["KD-nogate - E0"]), ("Label smoothing", kd["LS - E0"]),
        ("EffB0 + KD", add["second_backbone"]["EffB0-KD - EffB0 (3-OOD)"])]
for y, (name, r) in enumerate(rows):
    draw(left, y, r, BLUE if y == 0 else GRAY, "o" if y == 0 else "s")
left.set_yticks(range(len(rows)), [n for n, _ in rows])
left.set_ylim(len(rows) - .45, -.55)
left.set_xlim(-2.05, 5.5)
left.set_title("(a) Development benchmarks", loc="left", pad=5)
left.set_xlabel("AUROC change vs. own baseline (points)", labelpad=2)

arms = ["KD", "KD-nogate", "EffB0", "RES320", "DEG"]
for y, arm in enumerate(arms):
    draw(right, y - .24, add["heldout"]["DFD"][arm], BLUE, "o")
    draw(right, y, add["heldout"]["WildDF"][arm], ORANGE, "s")
    draw(right, y + .24, fresh["contrasts"][f"{arm} - E0"], GREEN, "^")
right.set_yticks(range(len(arms)), arms)
right.set_ylim(len(arms) - .4, -.65)
right.set_xlim(-9.6, 12.0)
right.set_title("(b) Cohorts not used for development", loc="left", pad=5)
right.set_xlabel("AUROC change vs. MobileNetV4 E0 (points)", labelpad=2)
for lab, col, mk in (("DFD", BLUE, "o"), ("WildDeepfake", ORANGE, "s"), ("UADFV", GREEN, "^")):
    right.plot([], [], mk, color=col, markersize=4, label=lab)
right.legend(loc="upper center", bbox_to_anchor=(.5, -.30), ncol=3, frameon=False, borderaxespad=0, handletextpad=.25, columnspacing=1.0)

for ax in (left, right):
    ax.axvspan(-1.5, 1.5, color="#ededed", zorder=0)
    ax.axvline(0, color="#383838", linewidth=.7, zorder=2)
    ax.xaxis.set_major_locator(MultipleLocator(2))
    ax.tick_params(axis="both", length=2.5, pad=2)
    ax.grid(axis="x", color="#cccccc", linewidth=.4, zorder=1)

for ext in ("pdf", "png"):
    fig.savefig(HERE/f"fig_icip_effects.{ext}", bbox_inches="tight", pad_inches=.03)
plt.close(fig)
print("wrote fig_icip_effects.pdf / .png from", add_p.name, "and", fresh_p.name)
