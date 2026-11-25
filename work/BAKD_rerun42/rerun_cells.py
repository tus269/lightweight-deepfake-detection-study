# %% md preflight
### 7b. Pre-flight (seconds, BEFORE any training)
Checks the frozen paper-run files this notebook reads (prediction files with the seed-42 and confirmatory columns, the teacher cache) and the two earlier-code seed-42 checkpoints that are re-scored. Stops with `PRE-FLIGHT FAILED` if anything is missing.

# %% code preflight
t_pf = time.time(); problems = []
def need(ok, msg):
    if not ok:
        problems.append(msg)
def old_run(arm):
    """Earlier-code seed-42 run folder of the paper run (read only)."""
    found = sorted((EVAL_WORK/'runs').glob(f'{arm}_s42_*'))
    found = [p for p in found if (p/'best.pt').is_file()]
    return found[0] if len(found) == 1 else None
if not DRY_RUN:
    need(CODE_SIG[:12] == FROZEN_CODE_SIG, f'CODE_SIG {CODE_SIG[:12]} != paper run {FROZEN_CODE_SIG} (data/recipe/teacher differ)')
    need(TRAIN_CODE_SHA == FROZEN_TRAIN_CODE_SHA, 'training code differs from the confirmatory paper run')
    fz = EVAL_WORK/'eval'/FROZEN_CODE_SIG
    for ds in TEST_SETS:
        f = fz/f'{ds}.csv.gz'
        need(f.is_file(), f'frozen predictions missing: {f}')
        if f.is_file():
            head = set(pd.read_csv(f, nrows=2).columns)
            need({'E0@best', 'KD@best', 'E0#s123@best', 'KD#s2026@best'} <= head, f'{ds}: frozen file lacks seed-42 or confirmatory columns')
            need(not {c for c in head if c.split('@')[0] in RERUN_ARMS + OLD_ARMS}, f'{ds}: frozen file already has re-run columns')
    need((EVAL_WORK/'teacher_cache').is_dir() and any((EVAL_WORK/'teacher_cache').glob('*.pt')), 'paper-run teacher cache missing')
for arm in ('E0', 'KD'):
    need(old_run(arm) is not None, f'earlier-code seed-42 run of {arm} not found (exactly one {arm}_s42_* with best.pt expected)')
if problems:
    print('PRE-FLIGHT FAILED:'); [print(' -', p) for p in problems]
    raise SystemExit('fix the items above before training')
print(f'PRE-FLIGHT OK in {time.time() - t_pf:.0f} s: {len(RUNS)} runs to train; old runs: '
      + ', '.join(old_run(a).name for a in ('E0', 'KD')))

# %% md seed_eval
### 8b. Copy the frozen prediction files of the paper run (read only)
New columns are appended to copies in this notebook's own folder; the paper run's files are never written.

# %% code seed_eval
EVAL_DIR = WORK/'eval'/CODE_SIG[:12]; EVAL_DIR.mkdir(parents=True, exist_ok=True)
if not DRY_RUN:
    assert CODE_SIG[:12] == FROZEN_CODE_SIG, f'CODE_SIG {CODE_SIG[:12]} differs from the paper run ({FROZEN_CODE_SIG})'
    src = EVAL_WORK/'eval'/FROZEN_CODE_SIG
    for f in sorted(src.glob('*')):
        if f.suffix in ('.gz', '.json') and not (EVAL_DIR/f.name).is_file():
            copy_atomic(f, EVAL_DIR/f.name); print('copied frozen', f.name)

# %% md rerun_stats
### 10. Addendum 2 analyses (exploratory, rules fixed in `input/ideas/lightweight-negative-analysis-addendum-2.md`)
Video-level AUROC (%), 32 frames. 1) scoring check of the legacy seed-42 columns; 2) code-version effect at seed 42; 3) seed-42 KD gain under the current code; 4) five-seed KD − E0 with the re-trained seed 42. Writes `results_rerun42/rerun42_results.json` and `rerun42_tables.md`. Nothing here changes a pre-registered verdict.

# %% code rerun_stats
from scipy import stats as _st
FRAMES = {ds: pd.read_csv(EVAL_DIR/f'{ds}.csv.gz') for ds in TEST_SETS}
cols = [c for c in FRAMES[TEST_SETS[0]].columns if c not in ('member', 'video', 'label')]
VID = {}
for ds in TEST_SETS:
    v = video_table(FRAMES[ds], cols)
    VID[ds] = {c: 100 * auc(v.label, v[c]) for c in cols if v[c].notna().all()}
def ood3(col):
    vals = [VID[ds].get(col) for ds in OOD]
    return None if any(x is None for x in vals) else float(np.mean(vals))
def row(col):
    return dict(model=col, **{ds: VID[ds].get(col) for ds in TEST_SETS}, ood3=ood3(col))
def diff(a, b):
    return None if ood3(a) is None or ood3(b) is None else ood3(a) - ood3(b)
def ci90(d):
    d = np.asarray(d, float); m = float(d.mean()); se = float(d.std(ddof=1) / np.sqrt(len(d)))
    h = float(_st.t.ppf(0.95, len(d) - 1) * se)
    return dict(mean=m, ci90=[m - h, m + h], n=int(len(d)), per_seed=[float(x) for x in d],
                reading='above margin' if m - h > 1.5 else 'within margin' if (m - h > -1.5 and m + h < 1.5)
                else 'below -margin' if m + h < -1.5 else 'crosses margin')
R = dict(note='exploratory (addendum 2); video-level AUROC in points, 32 frames', table=[], checks={})
want = ['E0@best', 'E0-old@best', 'E0-cur@best', 'KD@best', 'KD-old@best', 'KD-cur@best',
        'E0@final', 'E0-old@final', 'E0-cur@final', 'KD@final', 'KD-old@final', 'KD-cur@final']
conf = [s for s in (123, 456, 789, 2026) if f'E0#s{s}@best' in cols and f'KD#s{s}@best' in cols]
R['table'] = [row(c) for c in want + [f'{a}#s{s}@best' for a in ('E0', 'KD') for s in conf] if c in cols]
# 1. scoring check
for a in ('E0', 'KD'):
    d = diff(f'{a}-old@best', f'{a}@best')
    R['checks'][f'scoring {a}-old - {a} (legacy)'] = dict(diff=d, reproduced=None if d is None else abs(d) < 0.5)
# 2. code-version effect at seed 42
for a in ('E0', 'KD'):
    R['checks'][f'code effect {a}-cur - {a}-old'] = diff(f'{a}-cur@best', f'{a}-old@best')
d_e0 = R['checks']['code effect E0-cur - E0-old']
R['code_effect_reading'] = (None if d_e0 is None else 'code-version effect (earlier code favoured seed-42 E0)' if d_e0 <= -1.5
                            else 'seed effect (seed 42 favourable for E0 under both codes)' if abs(d_e0) < 1.5 else 'unresolved')
# 3. seed-42 KD gain under the current code, next to the confirmatory per-seed gains
R['kd_gain_seed42_current'] = diff('KD-cur@best', 'E0-cur@best')
R['kd_gain_seed42_old'] = diff('KD@best', 'E0@best')
R['kd_gain_confirmatory_per_seed'] = {s: diff(f'KD#s{s}@best', f'E0#s{s}@best') for s in conf}
R['e0_confirmatory_ood3'] = {s: ood3(f'E0#s{s}@best') for s in conf}
# 4. five-seed sensitivity with the re-trained seed 42
gains = [R['kd_gain_confirmatory_per_seed'][s] for s in conf]
if R['kd_gain_seed42_current'] is not None and len(gains) >= 2:
    R['five_seed_kd_minus_e0'] = ci90(gains + [R['kd_gain_seed42_current']])
    R['four_seed_kd_minus_e0'] = ci90(gains)
RES42 = WORK/'results_rerun42'; RES42.mkdir(parents=True, exist_ok=True)
atomic_json(RES42/'rerun42_results.json', R)
T = pd.DataFrame(R['table']).set_index('model').round(2)
try:
    _tbl = T.to_markdown()
except ImportError:                                   # tabulate missing
    _tbl = '```\n' + T.to_string() + '\n```'
md = ['# Addendum 2 — seed 42 with the current code (exploratory)', '', _tbl, '']
md += [f'- {k}: {v if not isinstance(v, float) else round(v, 2)}' for k, v in R['checks'].items()]
md += [f'- code-effect reading: {R["code_effect_reading"]}',
       f'- KD − E0 seed 42: current code {R["kd_gain_seed42_current"]}, earlier code {R["kd_gain_seed42_old"]}',
       f'- confirmatory KD − E0 per seed: {R["kd_gain_confirmatory_per_seed"]}']
if 'five_seed_kd_minus_e0' in R:
    f5 = R['five_seed_kd_minus_e0']
    md += [f'- five-seed KD − E0: {f5["mean"]:+.2f} [{f5["ci90"][0]:.2f}, {f5["ci90"][1]:.2f}] ({f5["reading"]})']
(RES42/'rerun42_tables.md').write_text('\n'.join(md) + '\n', encoding='utf-8')
display(T); print('\n'.join(md[4:]))
print('ADDENDUM 2 COMPLETE' if R['kd_gain_seed42_current'] is not None else 'ADDENDUM 2 INCOMPLETE')
