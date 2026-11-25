# %% md preflight
### 7b. Pre-flight (runs in seconds–minutes, BEFORE any long training)
Everything that would otherwise fail only after hours of training is checked here: the frozen paper files and hashes, the archives the held-out step will read, the pinned EfficientNet-b0 weights, and two real training steps + a save/load round trip for **every** arm. If this cell passes, the remaining risk is a lost Colab session, which the notebook resumes from.

# %% code preflight
t_pf = time.time(); problems = []
def need(ok, msg):
    if not ok:
        problems.append(msg)
# 1. Frozen paper run (read only): signature, predictions, teacher column, held-out lock, frame lists, held-out predictions.
if not DRY_RUN:
    need(CODE_SIG[:12] == FROZEN_CODE_SIG, f'CODE_SIG {CODE_SIG[:12]} != paper run {FROZEN_CODE_SIG} (data/recipe/teacher differ)')
    fz = EVAL_WORK/'eval'/FROZEN_CODE_SIG
    for ds in TEST_SETS:
        f = fz/f'{ds}.csv.gz'
        need(f.is_file() and (fz/f'{ds}.meta.json').is_file(), f'frozen predictions missing: {f}')
        if f.is_file():
            head = pd.read_csv(f, nrows=2)
            need('GenD_teacher' in head.columns and 'KD#s123@best' in head.columns and 'E0#s2026@best' in head.columns,
                 f'{ds}: frozen file lacks teacher/E0/KD columns')
            need(not [c for c in head.columns if c.split('#')[0].split('@')[0] in ADD_ARMS],
                 f'{ds}: frozen file already has addendum columns (wrong folder?)')
need(LOCK_PATH_OK := (EVAL_WORK/'heldout_lock.json').is_file() and file_hash(EVAL_WORK/'heldout_lock.json') == FROZEN_LOCK_SHA,
     'frozen held-out lock missing or changed')
if LOCK_PATH_OK:
    _lock = json.loads((EVAL_WORK/'heldout_lock.json').read_text(encoding='utf-8'))
    archives = set()
    for name, info in _lock['sets'].items():
        rp = EVAL_WORK/info['rows_file']
        need(rp.is_file() and file_hash(rp) == info['sha256'], f'{name}: frozen frame list missing or changed')
        if rp.is_file():
            archives |= {r['archive'] for r in json.loads(rp.read_text(encoding='utf-8'))}
        if not DRY_RUN:
            need((EVAL_WORK/'heldout'/f'{name}.csv.gz').is_file(), f'{name}: frozen held-out predictions missing')
    missing_arc = sorted(a for a in archives if not (ROOT/a.split('::')[0]).is_file())
    need(not missing_arc, f'held-out archives missing on Drive: {missing_arc[:5]}')
    print(f'held-out: {len(archives)} archives referenced, all present' if not missing_arc else '')
# 2. Pinned EfficientNet-b0 weights (download + SHA-256 now, not after 3 hours).
if any(ARMS[a].get('model') == 'efficientnet_b0' for a in ARMS):
    try:
        arch_state('efficientnet_b0')
    except Exception as e:
        need(False, f'EfficientNet-b0 weights: {e}')
# 3. Two real optimisation steps per arm (exact loss/config path of train_arm) + Deploy save/load round trip.
_idx = np.sort(np.r_[np.flatnonzero(TRAIN['kind'] == KIND_REAL)[:8], np.flatnonzero(TRAIN['kind'] == KIND_FF)[:8]])
for arm in ARMS:
    try:
        cfg = dict(ARMS[arm], **{**CFG['loss'], **ARMS[arm].get('loss', {})})
        arch = ARMS[arm].get('model', MODEL_NAME)
        m = Student(123, arch).to(DEVICE).to(memory_format=torch.channels_last)
        opt = torch.optim.AdamW(m.parameters(), lr=CFG['lr'])
        x = gpu_view(jpeg_cpu(TRAIN['x'][_idx], np.random.default_rng(0)), True, torch.Generator(device=DEVICE).manual_seed(0), cfg.get('res', 224))
        y = torch.from_numpy(TRAIN['y'][_idx]).to(DEVICE)
        if cfg.get('ls'):
            y = y * (1 - cfg['ls']) + cfg['ls'] / 2
        kind = torch.from_numpy(TRAIN['kind'][_idx]).to(DEVICE)
        tl, tf = TRAIN['t_logit'][_idx].to(DEVICE), TRAIN['t_feat'][_idx].to(DEVICE)
        for _ in range(2):
            with torch.autocast('cuda', dtype=AMP_DTYPE):
                s_logit, s_proj = m(x)
            loss, parts = bakd_loss(s_logit.float(), s_proj.float(), y, tl, tf, kind, cfg)
            need(torch.isfinite(loss).item(), f'{arm}: loss not finite')
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        need(abs(float(parts['kd']) * cfg['alpha']) > 0 if (cfg['kd'] and cfg['alpha'] > 0) else True, f'{arm}: KD term inactive')
        need(float(parts['feat']) == 0 if cfg['beta'] == 0 or not cfg['kd'] else True, f'{arm}: feature term should be off')
        torch.save(m.net.state_dict(), LOCAL/'pf.pt')
        d = Deploy(torch.load(LOCAL/'pf.pt', map_location='cpu', weights_only=True), arch).to(DEVICE).eval()
        p = predict(d, TRAIN['x'][_idx[:4]], cfg.get('res', 224))
        need(np.isfinite(p).all() and p.shape == (4,), f'{arm}: Deploy round trip failed')
        print(f'  {arm:10s} arch={arch:38s} loss={float(loss):.3f} kd={float(parts["kd"]):.3f} feat={float(parts["feat"]):.3f} gate={float(parts["gate_mean"]):.2f}')
        del m, opt, d; torch.cuda.empty_cache()
    except Exception as e:
        need(False, f'{arm}: {type(e).__name__}: {e}')
# 4. Disk and teacher cache.
print(f'teacher cache: {tcache} | local disk free {free_gb():.0f} GB')
need(DRY_RUN or str(tcache).startswith(str(EVAL_WORK)), 'teacher cache not taken from the paper run (DATA_SIG differs?)')
if problems:
    raise RuntimeError('PRE-FLIGHT FAILED — fix before training:\n- ' + '\n- '.join(problems))
print(f'PRE-FLIGHT OK in {time.time() - t_pf:.0f} s: {len(ARMS)} arms, {len(RUNS)} runs to train')

# %% md seed_eval
### 8b. Re-use the frozen paper predictions
Full mode: the frozen prediction files of the paper run (`work/BAKD_eval/eval/<sig>/`) are copied once into this notebook's own folder; the evaluation cell then only **appends** columns for the new checkpoints, on exactly the same frames. The paper folder is never written.

# %% code seed_eval
EVAL_DIR = WORK/'eval'/CODE_SIG[:12]; EVAL_DIR.mkdir(parents=True, exist_ok=True)
if not DRY_RUN:
    assert CODE_SIG[:12] == FROZEN_CODE_SIG, f'CODE_SIG {CODE_SIG[:12]} differs from the paper run ({FROZEN_CODE_SIG})'
    src = EVAL_WORK/'eval'/FROZEN_CODE_SIG
    for f in sorted(src.glob('*')):
        if f.suffix in ('.gz', '.json') and not (EVAL_DIR/f.name).is_file():
            copy_atomic(f, EVAL_DIR/f.name); print('copied frozen', f.name)

# %% md heldout_add
### 10. Held-out sets for the new checkpoints (exploratory, read-only lock)
The frozen lock of the paper run (`work/BAKD_eval/heldout_lock.json`, SHA checked) and its frame lists are read, never written. Full mode: the paper's held-out prediction files are copied and only the new checkpoints are scored and appended. Dry run: a few videos per set, every dry-run checkpoint + teacher. Resumes per archive.

# %% code heldout_add
# STAGE_HELPERS_INSERTED_BY_BUILDER
LOCK_PATH = EVAL_WORK/'heldout_lock.json'
assert file_hash(LOCK_PATH) == FROZEN_LOCK_SHA, 'frozen held-out lock changed'
LOCK = json.loads(LOCK_PATH.read_text(encoding='utf-8'))
HO_DIR = WORK/'heldout'; (HO_DIR/'parts').mkdir(parents=True, exist_ok=True)
ho_new = {}
for seed, arm in RUNS:
    name = f'{model_name(arm, seed)}@best'
    ho_new[name] = Deploy(torch.load(run_dir(arm, seed)/'best.pt', map_location='cpu', weights_only=True),
                          ARMS[arm].get('model', MODEL_NAME)).to(DEVICE).to(memory_format=torch.channels_last).eval()
    MODEL_SIZE[name] = ARMS[arm].get('res', 224)
with_teacher = DRY_RUN
new_cols = sorted(ho_new)
if with_teacher and SCORE is None:
    SCORE = load_teacher()
for name, info in LOCK['sets'].items():
    out_csv = HO_DIR/f'{name}.csv.gz'
    if out_csv.is_file() and set(ho_new) <= set(pd.read_csv(out_csv, nrows=0).columns):
        print('SKIP (scored)', name); continue
    rows_path = EVAL_WORK/info['rows_file']
    assert file_hash(rows_path) == info['sha256'], f'{name}: frozen frame list changed'
    rows = json.loads(rows_path.read_text(encoding='utf-8'))
    if DRY_RUN:                                        # a few units per class only (pipeline check)
        keep = set()
        for lab in (0, 1):
            keep |= set(sorted({r['video'] for r in rows if r['label'] == lab})[:3])
        rows = [r for r in rows if r['video'] in keep]
        base = pd.DataFrame(rows)
    else:
        base = pd.read_csv(EVAL_WORK/'heldout'/f'{name}.csv.gz')
        assert list(base.member) == [r['member'] for r in rows], f'{name}: frozen predictions use another frame order'
    cols = sorted(ho_new) + (['GenD_teacher'] if with_teacher else [])
    preds = {c: np.full(len(rows), np.nan, dtype=np.float32) for c in cols}
    sizes = tuple(sorted({MODEL_SIZE[k] for k in ho_new} | {224}))
    by_arc = collections.defaultdict(list)
    for i, r in enumerate(rows):
        by_arc[r['archive']].append(i)
    for arc, idxs in sorted(by_arc.items()):
        part = HO_DIR/'parts'/f"{name}__{arc.replace('::', '__').replace('/', '_')}.npz"
        if part.is_file():
            with np.load(part) as zp:
                if list(zp['cols']) == cols and len(zp['pred']) == len(idxs):
                    for k, c in enumerate(cols):
                        preds[c][idxs] = zp['pred'][:, k]
                    continue
        sub = [rows[i] for i in idxs]
        local_p = stage_any(arc)
        gen = tar_decoded(local_p, sub, sizes) if arc.endswith('.tar.gz') else decoded(local_p, sub, sizes, False)
        buf_i, buf_x = [], []
        def flush():
            if buf_i:
                out = score_batch({s: np.stack([a[s] for a in buf_x]).transpose(0, 3, 1, 2) for s in sizes}, ho_new, with_teacher)
                for c, v in out.items():
                    preds[c][[idxs[j] for j in buf_i]] = v
                buf_i.clear(); buf_x.clear()
        for j, arr, *_ in tqdm(gen, total=len(sub), desc=f'{name} {Path(arc).name}', mininterval=30):
            buf_i.append(j); buf_x.append(arr)
            if len(buf_i) == CFG['eval_batch']:
                flush()
        flush()
        arr_p = np.stack([preds[c][idxs] for c in cols], 1)
        assert np.isfinite(arr_p).all(), f'{name}/{arc}: some frames were not scored'
        np.savez(LOCAL/'ho_part.npz', pred=arr_p, cols=np.array(cols)); copy_atomic(LOCAL/'ho_part.npz', part)
        if local_p != ROOT/arc:
            local_p.unlink(missing_ok=True)
    frame = base.assign(**preds)
    if 'method' not in frame:
        frame['method'] = 'real'
    frame['method'] = frame['method'].fillna('real')
    frame.to_csv(LOCAL/f'ho_{name}.csv.gz', index=False); copy_atomic(LOCAL/f'ho_{name}.csv.gz', out_csv)
    meta = {c: dict(train_provenance(c), decode=DECODE_TAG, size=MODEL_SIZE[c], mode=MODE) for c in new_cols}
    meta['_lock_sha'] = FROZEN_LOCK_SHA
    atomic_json(HO_DIR/f'{name}.meta.json', meta)
    print('held-out scored:', name, len(rows), 'frames')
ho_new.clear(); gc.collect(); torch.cuda.empty_cache()

# %% md cost
### 10b. Inference cost of both backbones (addendum analysis 8)
Parameters, GMACs (FlopCounterMode) and batch-1 latency on the GPU (fp16) and CPU (fp32, one thread) at 224 px, measured on the trained best-val checkpoints of seed 123 — the same procedure as the paper run.

# %% code cost
from torch.utils.flop_counter import FlopCounterMode
def gmacs(model, size=224):
    with FlopCounterMode(display=False) as fc:
        model(torch.randn(1, 3, size, size))
    return fc.get_total_flops() / 2 / 1e9

def latency(model, device, reps, size=224):
    x = torch.randn(1, 3, size, size, device=device)
    with torch.inference_mode(), torch.autocast(device, dtype=AMP_DTYPE, enabled=device == 'cuda'):
        for _ in range(10):
            model(x)
        if device == 'cuda':
            torch.cuda.synchronize()
        t = time.perf_counter()
        for _ in range(reps):
            model(x)
        if device == 'cuda':
            torch.cuda.synchronize()
    return (time.perf_counter() - t) / reps * 1000

COST = {}
_cost_seed = min(s for s, _ in RUNS)
for arm, arch in (('LS', MODEL_NAME), ('EffB0', 'efficientnet_b0')):    # LS shares MobileNetV4's architecture
    if (run_dir(arm, _cost_seed)/'best.pt').is_file():
        m = Deploy(torch.load(run_dir(arm, _cost_seed)/'best.pt', map_location='cpu', weights_only=True), arch).eval()
        threads = torch.get_num_threads(); torch.set_num_threads(1)
        cpu_ms = latency(m, 'cpu', 30); torch.set_num_threads(threads)
        COST[arch] = dict(infer_params_M=sum(p.numel() for p in m.parameters()) / 1e6, gmacs_224=gmacs(m),
                          latency_cpu1t_ms_bs1=cpu_ms,
                          latency_gpu_ms_bs1=latency(m.to(DEVICE).to(memory_format=torch.channels_last), 'cuda', 200),
                          cpu=next((l.split(':', 1)[1].strip() for l in open('/proc/cpuinfo') if l.startswith('model name')), 'unknown'),
                          gpu=ENV['gpu'])
        del m; torch.cuda.empty_cache()
print(json.dumps(COST, indent=1))

# %% md stats_add
### 11. Addendum statistics (exploratory, pre-specified in `lightweight-negative-analysis-addendum-1.md`)
Runs the embedded `addendum_stats.py` (tested on synthetic data) on `eval/<sig>/` and `heldout/`; writes `results_addendum/addendum_results.json` and `addendum_tables.md`. None of this changes a pre-registered verdict.

# %% code stats_add
import subprocess
RES_ADD = WORK/'results_addendum'; RES_ADD.mkdir(parents=True, exist_ok=True)
(LOCAL/'addendum_stats.py').write_text(ADDENDUM_STATS, encoding='utf-8')
r = subprocess.run([sys.executable, str(LOCAL/'addendum_stats.py'), '--pred-dir', str(EVAL_DIR),
                    '--heldout-dir', str(HO_DIR), '--out', str(RES_ADD)], capture_output=True, text=True)
print(r.stdout[-8000:]); print(r.stderr[-3000:])
if r.returncode != 0:
    raise RuntimeError('addendum_stats.py failed — see stderr above')
atomic_json(RES_ADD/'provenance.json', dict(train_code_sha=TRAIN_CODE_SHA, addendum_stats_sha=hashlib.sha256(ADDENDUM_STATS.encode()).hexdigest(),
                                            frozen_lock_sha=FROZEN_LOCK_SHA, code_sig=CODE_SIG, env=ENV, mode=MODE,
                                            runs=[model_name(a, s) for s, a in RUNS],
                                            cost=COST, training_order=[model_name(a, s) for s, a in RUNS],
                                            train_min={model_name(a, s): json.loads((run_dir(a, s)/'completed.json').read_text()).get('train_min')
                                                       for s, a in RUNS}))
print('ADDENDUM COMPLETE ->', RES_ADD)
