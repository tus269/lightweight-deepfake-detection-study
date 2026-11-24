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
                                            infer_params_M={arch: sum(p.numel() for p in timm.create_model(arch, num_classes=1).parameters()) / 1e6
                                                            for arch in (MODEL_NAME, 'efficientnet_b0')},
                                            train_min={model_name(a, s): json.loads((run_dir(a, s)/'completed.json').read_text()).get('train_min')
                                                       for s, a in RUNS}))
print('ADDENDUM COMPLETE ->', RES_ADD)
