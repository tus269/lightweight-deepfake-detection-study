"""Supplementary Tables S19 (low-FPR operating points) and S20 (DF26 adjustment
specifications), built from lowfpr.json, q1_reanalysis.json and df26_strat_ipw.json."""
import json, pathlib
H = pathlib.Path(__file__).resolve().parent
T = H.parent / 'tables'
low = json.loads((H / 'lowfpr.json').read_text())
q1 = json.loads((H / 'q1_reanalysis.json').read_text())['df26_confound_adjusted']['contrasts']
si = json.loads((H / 'df26_strat_ipw.json').read_text())['contrasts']


def f(x):
    return f'{x:+.2f}'.replace('-', '$-$')


def ci(lo, hi):
    return f'[{lo:.2f}, {hi:.2f}]'.replace('-', '$-$')


# S19
names = [('S1/S2', 'KD', 'Gated KD (S1)'), ('S6', 'KD', 'Gated KD (S6, own E0)'), ('S1/S2', 'BAKD', 'BAKD (S1)'),
         ('S6', 'BAKD', 'BAKD (S6, own E0)'), ('S1/S2', 'KD-logit', 'Logit only (S2)'), ('S1/S2', 'KD-feat', 'Feature only (S2)'),
         ('S1/S2', 'KD-nogate', 'Ungated (S2)'), ('S1/S2', 'LS', 'Label smoothing (S2)'),
         ('S1/S2', 'EffB0', 'EfficientNet-B0 (S2)'), ('S1/S2', 'EffB0-KD', 'EfficientNet-B0 + KD (S2)')]
rows = []
for sess, arm, lab in names:
    cells = []
    for src in (low['sessions'], low['pooled_threshold']):
        for k in ('tpr@0.01', 'tpr@0.05'):
            d = src[sess][k][arm]['delta_vs_E0']
            cells += [f(d[0]), ci(d[1], d[2])]
    rows.append(lab + ' & ' + ' & '.join(cells) + r' \\')
b1, b6 = low['sessions']['S1/S2'], low['sessions']['S6']
p1, p6 = low['pooled_threshold']['S1/S2'], low['pooled_threshold']['S6']
base = r'\textit{Baseline S1 / S6 (absolute)}' + ''.join(
    r' & \multicolumn{2}{c}{\textit{%.2f / %.2f}}' % (a[k]['E0']['mean_tpr'], b[k]['E0']['mean_tpr'])
    for a, b in ((b1, b6), (p1, p6)) for k in ('tpr@0.01', 'tpr@0.05')) + r' \\'
nrf = low['n_real_fake']
s19 = r'''\begin{table*}[ht]
\centering
\caption{Low-FPR operating points on 3-OOD (post hoc; review response). TPR (\%%) at 1\%% and 5\%% FPR. Per-set thresholds: one ROC per development set (CDF, DFDC, DFDCP), TPR averaged over the three; pooled threshold: one ROC over all three sets together. Both set thresholds on the test reals, so they are oracle operating points, not deployable thresholds; video score = mean frame probability; best-validation checkpoints; four seeds. $\Delta$: seed-paired difference to the session baseline (S2 rows: S1 baseline, cross-session; EfficientNet-B0 rows: MNV4-S baseline, cross-architecture), 90\%% $t$-interval. Real videos per set: CDF %d, DFDC %d, DFDCP %d, so the per-set 1\%% point rests on about two real videos for CDF and DFDCP. Script: analysis/lowfpr.py.}
\label{tab:supp-lowfpr}
\footnotesize
\begin{tabular}{@{}lrcrcrcrc@{}}
\toprule
& \multicolumn{4}{c}{\textbf{Per-set thresholds}} & \multicolumn{4}{c}{\textbf{Pooled threshold}} \\
\cmidrule(lr){2-5}\cmidrule(lr){6-9}
& \multicolumn{2}{c}{\textbf{1\%% FPR}} & \multicolumn{2}{c}{\textbf{5\%% FPR}} & \multicolumn{2}{c}{\textbf{1\%% FPR}} & \multicolumn{2}{c}{\textbf{5\%% FPR}} \\
\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}
\textbf{Variant} & $\Delta$ & 90\%% CI & $\Delta$ & 90\%% CI & $\Delta$ & 90\%% CI & $\Delta$ & 90\%% CI \\
\midrule
%s
\midrule
%s
\bottomrule
\end{tabular}
\end{table*}
''' % (nrf['CDF'][0], nrf['DFDC'][0], nrf['DFDCP'][0], base, '\n'.join(rows))
(T / 'supp_lowfpr.tex').write_text(s19, encoding='utf-8')

# S20
specs = [
    ('Raw macro AUROC', 'none', 'raw', q1),
    ('Residualized, reals, probability', r'OLS of $p$ on 1, $\log$ BR, $\log$ PNG, fit on reals', 'resid_reals_prob', q1),
    ('Residualized, reals, logit', r'as above on $\mathrm{logit}(p)$', 'resid_reals_logit', q1),
    ('Residualized, pooled, probability', r'OLS of $p$ fit on all videos', 'resid_pool_prob', q1),
    ('Residualized, pooled, logit', r'as above on $\mathrm{logit}(p)$', 'resid_pool_logit', q1),
    ('Caliper match, 0.25 SD', r'1:1 greedy NN on $\log$ BR, $\ge$15 pairs', 'caliper_025', q1),
    ('Caliper match, 0.50 SD', r'as above, wider caliper', 'caliper_050', q1),
    ('Stratified (new)', r'$\log$ BR quintiles; $\ge$5 per class; size-weighted', 'stratified_q5', si),
    ('IPW (new)', r'logistic $P(\text{fake}\mid\log$ BR, $\log$ PNG$)$; $p\in[0.05,0.95]$', 'ipw', si),
]
rows = []
for lab, form, key, src in specs:
    cells = []
    for c in ('KD - E0 (8s)', 'BAKD - E0 (8s)'):
        d = src[c][key]
        cells += [f(d['mean']), ci(*d['ci90'])]
    rows.append(f'{lab} & {form} & ' + ' & '.join(cells) + r' \\')
s20 = r'''\begin{table*}[ht]
\centering
\caption{DF26 bit-rate adjustment specifications for the eight-seed contrasts (post hoc). Every specification works within each of the 10 generator subsets (that generator's fakes against its real videos) and averages AUROC over subsets. BR: source bit rate (bytes per second); PNG: mean crop PNG size. Residualized scores are the OLS residuals; caliper matching pairs each fake with the nearest unused real within the caliper (subsets with fewer than 15 pairs are dropped). The last two rows were added in response to review and are weak: because bit rate nearly separates the classes, stratification keeps only one or two strata in four subsets (%s), and IPW clips %d--%d\%% of the propensities in eight of the ten subsets, so its weights are far from balancing. Six subsets use the 269 real videos and four use 199 scenario-matched reals. Scripts: analysis/q1\_reanalysis.py, analysis/df26\_strat\_ipw.py.}
\label{tab:supp-df26-specs}
\footnotesize
\begin{tabular}{@{}llrcrc@{}}
\toprule
& & \multicolumn{2}{c}{\textbf{KD $-$ E0}} & \multicolumn{2}{c}{\textbf{BAKD $-$ E0}} \\
\cmidrule(lr){3-4}\cmidrule(lr){5-6}
\textbf{Specification} & \textbf{Model} & $\Delta$ & 90\% CI & $\Delta$ & 90\% CI \\
\midrule
''' + '\n'.join(rows) + r'''
\bottomrule
\end{tabular}
\end{table*}
'''
sij = json.loads((H / 'df26_strat_ipw.json').read_text())
few = ', '.join(sorted(g.replace('_', ' ') for g, n in sij['strata_per_generator'].items() if n <= 2))
cl = sorted(v for v in sij['ipw_clipped_share'].values() if v > 0.3)
s20 = s20.replace('%s', few, 1).replace('%d--%d', '%d--%d' % (round(cl[0] * 100), round(cl[-1] * 100)), 1)
assert len(cl) == 8
s20 = s20.replace(r'\%%', r'\%')
(T / 'supp_df26_specs.tex').write_text(s20, encoding='utf-8')
print(s19); print(s20)
