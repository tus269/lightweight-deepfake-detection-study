"""Supplementary table of Addendum 4 (final-epoch checkpoints, threshold and calibration metrics).
Input: work/BAKD_reanalysis/results/reanalysis_results.json (downloaded from the Colab run).
Output: tables/supp_addendum4.tex"""
import json
from pathlib import Path

here = Path(__file__).resolve().parent
R = json.loads((here.parents[3]/'work/BAKD_reanalysis/results/reanalysis_results.json').read_text(encoding='utf-8'))
ARMS = ['KD', 'BAKD', 'SBI', 'DEG', 'RES320', 'LS', 'KD-logit', 'KD-feat', 'KD-nogate', 'EffB0', 'EffB0-KD']
LABEL = {'KD': 'KD', 'BAKD': 'BAKD', 'SBI': 'SBI', 'DEG': 'Degradation', 'RES320': '320 px', 'LS': 'Label smoothing',
         'KD-logit': 'KD logit only', 'KD-feat': 'KD feature only', 'KD-nogate': 'KD no gate', 'EffB0': 'EfficientNet-B0',
         'EffB0-KD': 'EfficientNet-B0 + KD'}


def cell(r, bold_if_excl=True):
    s = f'{r["mean"]:+.2f}'.replace('-', '$-$')
    lo, hi = (f'{x:.2f}'.replace('-', '$-$') for x in r['ci90'])
    s = f'{s} \\scriptsize[{lo}, {hi}]'
    return f'\\textbf{{{s}}}' if bold_if_excl and r['excludes_zero'] else s


rows = []
for a in ARMS:
    b, f = (R['contrasts'][ck][f'{a} - E0']['3-OOD'] for ck in ('best', 'final'))
    rows.append(' & '.join([LABEL[a], cell(b['AUROC']), cell(f['AUROC'])] +
                           [cell(b[m]) for m in ('AP', 'EER', 'BalAcc', 'ECE', 'Brier')]) + r' \\')
e0b, e0f = R['arm_means']['best']['E0']['3-OOD'], R['arm_means']['final']['E0']['3-OOD']
base = (f'Baseline (absolute) & {e0b["AUROC"]:.2f} & {e0f["AUROC"]:.2f} & {e0b["AP"]:.2f} & {e0b["EER"]:.2f} & '
        f'{e0b["BalAcc"]:.2f} & {e0b["ECE"]:.2f} & {e0b["Brier"]:.2f} \\\\')
tex = r"""\begin{table*}[t]
\centering
\caption{Addendum 4 (post-hoc): seed-paired differences to the baseline on 3-OOD, four seeds, 90\% t-intervals in brackets; bold intervals exclude zero. AUROC at the best-validation and at the final (epoch 15) checkpoint; the other columns at the best-validation checkpoint. Balanced accuracy at $\tau$, the checkpoint's equal-error threshold on FF++ validation videos. ECE with 15 equal-width bins; Brier score $\times100$. Lower is better for EER, ECE, and Brier.}
\label{tab:addendum4}
\footnotesize
\setlength{\tabcolsep}{3pt}
\resizebox{\textwidth}{!}{%
\begin{tabular}{@{}lccccccc@{}}
\toprule
Variant & AUROC @best & AUROC @final & AP & EER & BalAcc@$\tau$ & ECE & Brier \\
\midrule
""" + base + '\n\\midrule\n' + '\n'.join(rows) + r"""
\bottomrule
\end{tabular}}
\end{table*}
"""
(here.parent/'tables/supp_addendum4.tex').write_text(tex, encoding='utf-8')
print(tex)
