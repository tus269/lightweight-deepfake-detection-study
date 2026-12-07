"""Addendum 11 statistics (exploratory, post-hoc): existing checkpoints scored on DF26.

Input: a video table VT (one row per video) with columns video, label (1 = fake), scenario, generator ('' for reals)
and one column per checkpoint '<arm>#s<seed>@best' (plus 'GenD_teacher', 'FA_teacher'), holding the mean of the 32
frame probabilities. Everything is in AUROC points. Rules: input/ideas/lightweight-negative-analysis-addendum-11.md
  1. macro AUROC = mean over the generator subsets (each: its fakes against the reals of the scenarios it covers);
     pooled and per-generator AUROC beside it
  2. teachers against the DF26 card (GenD-CLIP 55.6, ForAda 56.4); a gap above 5 points is reported
  3. seed-paired contrasts, 90 % t-interval, +-1.5 reading rule
  4. stratified bootstrap over videos (2000 draws, seed 6211) of the difference of seed-averaged macro AUROCs
  5. chance check: teachers and the E0 mean all within 45-55 -> no transfer reading
  6. Spearman rank agreement of 3-OOD gains and DF26 macro gains over the eleven cohort variants, seed bootstrap
Run as a module from the notebook (exec) or import it in tests; no file I/O here.
"""
import math

import numpy as np
from scipy import stats as st

MARGIN = 1.5
CARD = {'GenD_teacher': 55.6, 'FA_teacher': 56.4}
CARD_GAP = 5.0
CHANCE = (45.0, 55.0)
SEEDS4 = (123, 456, 789, 2026)
SEEDS8 = SEEDS4 + (101, 202, 303, 404)
TEACHERS = ('GenD_teacher', 'FA_teacher')
CONTRASTS = [('KD - E0', 'KD', 'E0', SEEDS4), ('KD - E0 (8 seeds)', 'KD', 'E0', SEEDS8),
             ('BAKD - E0', 'BAKD', 'E0', SEEDS4), ('SBI - E0', 'SBI', 'E0', SEEDS4), ('DEG - E0', 'DEG', 'E0', SEEDS4),
             ('RES320 - E0', 'RES320', 'E0', SEEDS4), ('KD-logit - E0', 'KD-logit', 'E0', SEEDS4),
             ('LS - E0', 'LS', 'E0', SEEDS4), ('EffB0 - E0', 'EffB0', 'E0', SEEDS4),
             ('EffB0-KD - EffB0', 'EffB0-KD', 'EffB0', SEEDS4), ('MNV3-KD - MNV3', 'MNV3-KD', 'MNV3', SEEDS4),
             ('KDL-FA - E0-S', 'KDL-FA', 'E0-S', SEEDS4), ('KDL-G - E0-S', 'KDL-G', 'E0-S', SEEDS4),
             ('KDL-FA - KDL-G', 'KDL-FA', 'KDL-G', SEEDS4)]
READ_RULE = ('KD - E0 (8 seeds)', 'KDL-FA - E0-S')
COHORT = ['SBI', 'KD', 'BAKD', 'DEG', 'RES320', 'KD-logit', 'KD-feat', 'KD-nogate', 'LS', 'EffB0', 'EffB0-KD']
BOOT_SEED, RANK_SEED = 6211, 20261202


def col(arm, seed):
    return f'{arm}#s{seed}@best'


def arm_of(c):
    return c.split('#')[0]


def subsets(VT):
    """generator -> (indices of its fakes, indices of the reals of the scenarios its fakes come from)."""
    y, gen, scn = VT.label.values, VT.generator.values, VT.scenario.values
    out = {}
    for g in sorted(set(gen[y == 1])):
        f = np.flatnonzero((y == 1) & (gen == g))
        r = np.flatnonzero((y == 0) & np.isin(scn, sorted(set(scn[f]))))
        out[g] = (f, r)
    return out


def auc_rows(S, pos, neg):
    """AUROC in points of every row of S (k x n) for the columns pos (positives) against neg (negatives).
    Index arrays may repeat (bootstrap); ties get the average rank, as in sklearn's roc_auc_score."""
    n1, n0 = len(pos), len(neg)
    if n1 == 0 or n0 == 0:
        return np.full(len(S), np.nan)
    r = st.rankdata(np.concatenate([S[:, pos], S[:, neg]], axis=1), axis=1)
    return 100 * (r[:, :n1].sum(1) - n1 * (n1 + 1) / 2) / (n1 * n0)


def per_checkpoint(VT, cols, sub):
    S = VT[cols].to_numpy(dtype=float).T
    y = VT.label.values
    per_gen = {g: auc_rows(S, f, r) for g, (f, r) in sub.items()}
    pooled = auc_rows(S, np.flatnonzero(y == 1), np.flatnonzero(y == 0))
    out = {}
    for k, c in enumerate(cols):
        pg = {g: float(v[k]) for g, v in per_gen.items()}
        out[c] = dict(macro=float(np.mean(list(pg.values()))), pooled=float(pooled[k]), per_generator=pg)
    return out


def reading(lo, hi):
    if lo > MARGIN:
        return 'beneficial'
    if hi < -MARGIN:
        return 'harmful'
    if lo > -MARGIN and hi < MARGIN:
        return 'equivalent'
    return 'inconclusive'


def paired(metric, a, b, seeds):
    """Seed-paired difference a - b of a per-checkpoint metric (dict column -> points)."""
    ss = [s for s in seeds if col(a, s) in metric and col(b, s) in metric]
    if len(ss) < 2:
        return None
    d = np.array([metric[col(a, s)] - metric[col(b, s)] for s in ss])
    m, se = float(d.mean()), float(d.std(ddof=1) / math.sqrt(len(d)))
    h = float(st.t.ppf(0.95, len(d) - 1) * se)
    return dict(seeds=ss, missing_seeds=[s for s in seeds if s not in ss], mean=m, ci90=[m - h, m + h],
                excludes_zero=bool(m - h > 0 or m + h < 0), reading=reading(m - h, m + h), per_seed=[float(x) for x in d])


def boot_macro(VT, a_cols, b_cols, sub, draws=2000, seed=BOOT_SEED):
    """Stratified bootstrap over videos (strata: all reals; the fakes of each generator) of
    mean_seeds(macro AUROC of a) - mean_seeds(macro AUROC of b). Returns the 90 % percentile interval."""
    S = VT[list(a_cols) + list(b_cols)].to_numpy(dtype=float).T
    y = VT.label.values
    reals = np.flatnonzero(y == 0)
    ka = len(a_cols)
    rng = np.random.default_rng(seed)
    out = np.empty(draws)
    for d in range(draws):
        rb = rng.choice(reals, len(reals))
        vals = []
        for g in sorted(sub):
            f, r = sub[g]
            vals.append(auc_rows(S, rng.choice(f, len(f)), rb[np.isin(rb, r)]))
        mac = np.nanmean(np.stack(vals), axis=0)
        out[d] = mac[:ka].mean() - mac[ka:].mean()
    return [float(np.percentile(out, 5)), float(np.percentile(out, 95))]


def rank_agreement(dev, df26, ctr=COHORT, seeds=SEEDS4, B=4000, seed=RANK_SEED):
    """Spearman correlation of 3-OOD gains (dev: column -> 3-OOD points) and DF26 macro gains (df26: column -> points)
    over the variants with every seed in both, with the within-variant seed bootstrap of the paper's cohort analysis."""
    have = lambda m, a: all(col(a, s) in m and col('E0', s) in m for s in seeds)
    arms = [a for a in ctr if have(dev, a) and have(df26, a)]
    if len(arms) < 3:
        return None
    dps = {a: np.array([dev[col(a, s)] - dev[col('E0', s)] for s in seeds]) for a in arms}
    fps = {a: np.array([df26[col(a, s)] - df26[col('E0', s)] for s in seeds]) for a in arms}
    x = np.array([dps[a].mean() for a in arms]); y = np.array([fps[a].mean() for a in arms])
    rho = float(st.spearmanr(x, y)[0])
    rng = np.random.default_rng(seed)
    boot = []
    for _ in range(B):
        xb, yb = [], []
        for a in arms:
            i = rng.integers(0, len(seeds), len(seeds))
            xb.append(dps[a][i].mean()); yb.append(fps[a][i].mean())
        boot.append(st.spearmanr(xb, yb)[0])
    boot = np.asarray(boot, dtype=float)
    loo = [float(st.spearmanr(np.delete(x, k), np.delete(y, k))[0]) for k in range(len(arms))] if len(arms) > 3 else []
    return dict(variants=arms, n=len(arms), rho=rho,
                ci90=[float(np.nanpercentile(boot, 5)), float(np.nanpercentile(boot, 95))],
                loo_range=[min(loo), max(loo)] if loo else None,
                dev_gain={a: float(x[k]) for k, a in enumerate(arms)}, df26_gain={a: float(y[k]) for k, a in enumerate(arms)})


def analyse(VT, flags=None, dev=None, draws=2000):
    """All pre-specified analyses. flags: dict(unreliable=[generators], confounded=[generators], pooled_confounded=bool).
    dev: column -> 3-OOD AUROC points (paper + addendum-1 checkpoints) or None. Returns (results dict, markdown lines)."""
    flags = {**dict(unreliable=[], confounded=[], pooled_confounded=False), **(flags or {})}
    VT = VT.reset_index(drop=True)
    sub = subsets(VT)
    cols = [c for c in VT.columns if '#s' in c or c in TEACHERS]
    pc = per_checkpoint(VT, cols, sub)
    macro = {c: v['macro'] for c, v in pc.items()}
    pooled = {c: v['pooled'] for c, v in pc.items()}
    clean = [g for g in sub if g not in set(flags['unreliable']) | set(flags['confounded'])]
    macro_clean = {c: float(np.mean([v['per_generator'][g] for g in clean])) if clean else float('nan') for c, v in pc.items()}
    arms = sorted({arm_of(c) for c in cols if '#s' in c})
    arm_seeds = {a: sorted(int(c.split('#s')[1].split('@')[0]) for c in cols if arm_of(c) == a and '#s' in c) for a in arms}
    arm_mean = {a: dict(seeds=arm_seeds[a], macro=float(np.mean([macro[col(a, s)] for s in arm_seeds[a]])),
                        pooled=float(np.mean([pooled[col(a, s)] for s in arm_seeds[a]])),
                        per_generator={g: float(np.mean([pc[col(a, s)]['per_generator'][g] for s in arm_seeds[a]])) for g in sub})
                for a in arms}
    teachers = {}
    for t in TEACHERS:
        if t in pc:
            teachers[t] = dict(macro=macro[t], pooled=pooled[t], per_generator=pc[t]['per_generator'], card=CARD[t],
                               card_gap=macro[t] - CARD[t], card_gap_reported=bool(abs(macro[t] - CARD[t]) > CARD_GAP))
    e0_4 = [macro[col('E0', s)] for s in SEEDS4 if col('E0', s) in macro]
    chance_vals = {t: v['macro'] for t, v in teachers.items()}
    if e0_4:
        chance_vals['E0 (mean, 4 seeds)'] = float(np.mean(e0_4))
    at_chance = len(teachers) == len(TEACHERS) and bool(e0_4) and all(CHANCE[0] <= v <= CHANCE[1] for v in chance_vals.values())
    contrasts = {}
    for label, a, b, seeds in CONTRASTS:
        r = paired(macro, a, b, seeds)
        if r is None:
            continue
        r['pooled_mean'] = float(np.mean([pooled[col(a, s)] - pooled[col(b, s)] for s in r['seeds']]))
        r['macro_clean_mean'] = float(np.mean([macro_clean[col(a, s)] - macro_clean[col(b, s)] for s in r['seeds']]))
        r['video_bootstrap_ci90'] = boot_macro(VT, [col(a, s) for s in r['seeds']], [col(b, s) for s in r['seeds']], sub, draws)
        contrasts[label] = r
    readings = {}
    for label in READ_RULE:
        r = contrasts.get(label)
        if r is None:
            readings[label] = 'not available'
        elif at_chance:
            readings[label] = 'no statement (chance level)'
        else:
            readings[label] = 'found' if r['ci90'][0] > 0 and r['video_bootstrap_ci90'][0] > 0 else 'not found'
    rank = rank_agreement(dev, macro) if dev else None
    y = VT.label.values
    R = dict(note='exploratory, post-hoc (addendum 11); video-level AUROC in points on DF26, 32 frames per video',
             videos=int(len(VT)), videos_per_class={int(k): int((y == k).sum()) for k in (0, 1)},
             subsets={g: dict(fakes=int(len(f)), reals=int(len(r))) for g, (f, r) in sub.items()},
             flags=flags, clean_generators=clean, per_checkpoint=pc, macro_clean=macro_clean, arm_mean=arm_mean,
             teachers=teachers, chance=dict(values=chance_vals, band=list(CHANCE), at_chance=at_chance),
             contrasts=contrasts, kd_reading=readings, rank_agreement=rank)
    return R, tables(R)


def tables(R):
    f = lambda x: 'n/a' if x is None or (isinstance(x, float) and math.isnan(x)) else f'{x:.2f}'
    md = ['# Addendum 11 — DF26 (exploratory, post-hoc)', '',
          f'{R["videos"]} videos {R["videos_per_class"]}; video-level AUROC (%); macro = mean over the '
          f'{len(R["subsets"])} generator subsets', '',
          '| subset | fakes | reals | flag |', '|---|---|---|---|']
    for g, v in R['subsets'].items():
        fl = ', '.join(x for x, on in (('unreliable', g in R['flags']['unreliable']), ('confounded', g in R['flags']['confounded'])) if on)
        md.append(f'| {g} | {v["fakes"]} | {v["reals"]} | {fl or "-"} |')
    md += ['', '| arm | seeds | macro | pooled |', '|---|---|---|---|']
    md += [f'| {a} | {len(v["seeds"])} | {f(v["macro"])} | {f(v["pooled"])} |' for a, v in R['arm_mean'].items()]
    md += ['', '| teacher | macro | pooled | card | gap > 5 |', '|---|---|---|---|---|']
    md += [f'| {t} | {f(v["macro"])} | {f(v["pooled"])} | {v["card"]} | {v["card_gap_reported"]} |' for t, v in R['teachers'].items()]
    md += ['', f'chance check (all of {list(R["chance"]["values"])} within {R["chance"]["band"]}): {R["chance"]["at_chance"]}', '',
           '| contrast | n | macro Δ [90 % t-interval] | reading | video bootstrap [90 %] | pooled Δ | macro Δ, clean subsets |',
           '|---|---|---|---|---|---|---|']
    for k, v in R['contrasts'].items():
        md.append(f'| {k} | {len(v["seeds"])} | {v["mean"]:+.2f} [{v["ci90"][0]:.2f}, {v["ci90"][1]:.2f}] | {v["reading"]} | '
                  f'[{v["video_bootstrap_ci90"][0]:.2f}, {v["video_bootstrap_ci90"][1]:.2f}] | {v["pooled_mean"]:+.2f} | {f(v["macro_clean_mean"])} |')
    md += ['', 'Reading rule: ' + '; '.join(f'{k}: {v}' for k, v in R['kd_reading'].items())]
    ra = R['rank_agreement']
    if ra:
        md += ['', f'Rank agreement, 3-OOD gain vs DF26 macro gain over {ra["n"]} variants: Spearman {ra["rho"]:.2f} '
                   f'(seed bootstrap 90 % {ra["ci90"][0]:.2f} to {ra["ci90"][1]:.2f})']
    return md
