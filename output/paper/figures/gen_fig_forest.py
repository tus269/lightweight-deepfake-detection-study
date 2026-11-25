#!/usr/bin/env python3
"""Fig. 2 — seed-paired AUROC difference of every lever vs E0, with 90 % t-intervals, against the ±1.5 margin.

Sources (frozen paper run, work/BAKD_eval on Drive):
  3-OOD per seed  : results/video_auroc_per_checkpoint.csv, column ood3 (best-val, 32 frames)
  DFD / WildDF    : heldout/heldout_results.json -> paired_vs_E0 (same values as Table III of the paper)
Run: python gen_fig_forest.py   (writes fig_forest.pdf / .png next to this file)
"""
from pathlib import Path
import numpy as np
from scipy import stats
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent

# 3-OOD video AUROC (%) per confirmatory seed, copied from video_auroc_per_checkpoint.csv (ood3 column)
OOD3 = {
    'E0':     {123: 75.321, 456: 74.789, 789: 75.482, 2026: 75.877},
    'SBI':    {123: 76.285, 456: 77.451, 789: 77.592},
    'KD':     {123: 78.981, 456: 78.928, 789: 77.732, 2026: 79.475},
    'BAKD':   {123: 76.725, 456: 77.761, 789: 78.823, 2026: 78.168},
    'DEG':    {123: 75.756, 456: 75.426, 789: 74.516},
    'RES320': {123: 76.420, 456: 76.799, 789: 76.879},
}
# Held-out paired differences (points) and 90 % t-intervals, from heldout_results.json (= Table III)
HELDOUT = {
    'DFD':    {'SBI': (1.07, -0.29, 2.44), 'KD': (0.68, -0.28, 1.65), 'BAKD': (0.56, -0.64, 1.75),
               'DEG': (-3.91, -5.32, -2.49), 'RES320': (2.20, 0.68, 3.72)},
    'WildDF': {'SBI': (4.88, -1.03, 10.79), 'KD': (2.85, -0.60, 6.31), 'BAKD': (3.80, -0.26, 7.86),
               'DEG': (5.88, 1.06, 10.69), 'RES320': (5.03, 0.40, 9.65)},
}
ARMS = ['KD', 'BAKD', 'SBI', 'RES320', 'DEG']
MARGIN = 1.5


def paired(arm):
    seeds = [s for s in OOD3[arm] if s in OOD3['E0']]
    d = np.array([OOD3[arm][s] - OOD3['E0'][s] for s in seeds])
    h = stats.t.ppf(0.95, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
    return d.mean(), d.mean() - h, d.mean() + h


def main():
    rows = {'3-OOD (CDF, DFDC, DFDCP)': {a: paired(a) for a in ARMS}, 'DFD (held-out)': HELDOUT['DFD'],
            'WildDeepfake (held-out)': HELDOUT['WildDF']}
    # consistency with the paper (Table I / Results): 3-OOD means rounded to 2 decimals
    for a, m in {'SBI': 1.91, 'KD': 3.41, 'BAKD': 2.50, 'DEG': 0.04, 'RES320': 1.50}.items():
        assert round(rows['3-OOD (CDF, DFDC, DFDCP)'][a][0], 2) == m, (a, rows['3-OOD (CDF, DFDC, DFDCP)'][a])

    plt.rcParams.update({'font.family': 'serif', 'font.serif': ['Times New Roman', 'DejaVu Serif'], 'mathtext.fontset': 'stix',
                         'font.size': 8, 'axes.labelsize': 8, 'legend.fontsize': 7, 'xtick.labelsize': 7,
                         'ytick.labelsize': 8, 'axes.spines.top': False, 'axes.spines.right': False,
                         'savefig.bbox': 'tight', 'savefig.dpi': 300})
    style = {'3-OOD (CDF, DFDC, DFDCP)': ('#0072B2', 'o', 0.22),
             'DFD (held-out)': ('#E69F00', 's', 0.0),
             'WildDeepfake (held-out)': ('#009E73', '^', -0.22)}
    fig, ax = plt.subplots(figsize=(3.4, 2.35))
    ax.axvspan(-MARGIN, MARGIN, color='#ECEFF1', zorder=0, label=r'$\pm$1.5 margin')
    ax.axvline(0, color='#90A4AE', lw=0.8, zorder=1)
    y = np.arange(len(ARMS))[::-1]
    for name, vals in rows.items():
        c, mk, off = style[name]
        for yi, a in zip(y, ARMS):
            m, lo, hi = vals[a]
            ax.plot([lo, hi], [yi + off] * 2, color=c, lw=1.3, zorder=2)
            ax.plot(m, yi + off, marker=mk, color=c, ms=4.2, mec='white', mew=0.5, zorder=3,
                    label=name if a == ARMS[0] else None)
    ax.set_yticks(y)
    ax.set_yticklabels(ARMS)
    ax.set_xlabel('AUROC difference vs. E0 (points), 90 % t-interval')
    ax.set_xlim(-6, 11.5)
    ax.grid(axis='x', alpha=0.15)
    ax.legend(loc='lower center', bbox_to_anchor=(0.45, 1.0), ncol=2, frameon=False, handlelength=1.2,
              columnspacing=0.8, borderaxespad=0.1)
    fig.savefig(HERE/'fig_forest.pdf')
    fig.savefig(HERE/'fig_forest.png')
    print('wrote fig_forest.pdf / .png')


if __name__ == '__main__':
    main()
