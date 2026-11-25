"""Build the addendum-2 notebooks: seed 42 retrained with the confirmatory code (E0-cur, KD-cur), plus the earlier-code
seed-42 checkpoints re-scored with the current evaluation code (E0-old, KD-old).
  MobileNetV4_rerun42_dryrun.ipynb — tiny data, 2 epochs, folder work/BAKD_rerun42_dryrun
  MobileNetV4_rerun42.ipynb        — the two runs, folder work/BAKD_rerun42 (reads work/BAKD_eval read-only)
Sources: ../BAKD_eval/notebook_cells.py (core/data/student cells UNCHANGED -> same TRAIN_CODE_SHA as the paper run),
rerun_cells.py, ../BAKD_pilot/bakd_core.py.  Plan: input/ideas/lightweight-negative-analysis-addendum-2.md
"""
import ast, hashlib
from pathlib import Path
import nbformat as nb

here = Path(__file__).resolve().parent
ev = here.parent/'BAKD_eval'
core = (here.parent/'BAKD_pilot/bakd_core.py').read_text(encoding='utf-8')
core = core[core.index('import math'):]
src = (ev/'notebook_cells.py').read_text(encoding='utf-8')
KEEP = ['setup', 'utils', 'core', 'data', 'mlflow', 'teacher', 'student', 'debug', 'run', 'eval']
FROZEN = dict(lock='5809dd74d1b485b8ac8994838eddc932b523823d69166843e410cc43446efd6b', code_sig='68cc3de2c292',
              train_code_sha='a8a43503f700ca32ce804651b9166df3e993e689a65ed879300bc6a2526b97ee')


def rep(body, old, new, cell):
    assert body.count(old) == 1, (cell, body.count(old), old[:80])
    return body.replace(old, new, 1)


def patch(name, body):
    if name == 'setup':
        body = rep(body, "DRY_RUN = MODE == 'dryrun'", "DRY_RUN = MODE == 'rerun42_dryrun'", name)
        body = rep(body, "WORK = ROOT / ('work/BAKD_dryrun' if DRY_RUN else 'work/BAKD_eval')   # every output of this notebook",
                   "WORK = ROOT / ('work/BAKD_rerun42_dryrun' if DRY_RUN else 'work/BAKD_rerun42')   # every output of this notebook\n"
                   "EVAL_WORK = ROOT / 'work/BAKD_eval'          # frozen paper run: read only\n"
                   f"FROZEN_LOCK_SHA = {FROZEN['lock']!r}\nFROZEN_CODE_SIG = {FROZEN['code_sig']!r}\n"
                   f"FROZEN_TRAIN_CODE_SHA = {FROZEN['train_code_sha']!r}", name)
        body = rep(body, "LOCAL = Path('/content/bakd_dryrun' if DRY_RUN else '/content/bakd_eval')",
                   "LOCAL = Path('/content/bakd_rerun42_dryrun' if DRY_RUN else '/content/bakd_rerun42')", name)
        i, j = body.index('RUN_PLAN = {'), body.index('RUNS = [(s, a) for s in SESSION_SEEDS')
        body = body[:i] + (
            "# Addendum 2 (exploratory, pre-specified 2026-11-26): seed 42 retrained with the confirmatory code.\n"
            "RERUN_ARMS = ['E0-cur', 'KD-cur']      # = E0 / KD with new names (no clash with the legacy seed-42 columns)\n"
            "OLD_ARMS = ['E0-old', 'KD-old']        # earlier-code seed-42 checkpoints, re-scored only\n"
            "RUN_PLAN = {42: list(RERUN_ARMS)}\n"
            "SESSION_SEEDS = [42]\n") + body[j:]
        body = rep(body, "TEACHER_ON_TEST = True           # needed for H4 (student-wrong / teacher-right rate); each test set is scored once",
                   "TEACHER_ON_TEST = False          # addendum 2: the teacher columns are already in the frozen prediction files", name)
        body = rep(body, "RUN_DEBUG_CHECKS = True", "RUN_DEBUG_CHECKS = DRY_RUN       # full checks ran in the paper run", name)
        body = rep(body, "ARMS = {k: ARMS[k] for k in ARMS_TO_RUN}",
                   "ARMS['E0-cur'] = dict(ARMS['E0']); ARMS['KD-cur'] = dict(ARMS['KD'])\n"
                   "ARMS = {k: ARMS[k] for k in ARMS_TO_RUN}\n"
                   "ARMS['E0-old'] = dict(ARMS_BASE['E0']); ARMS['KD-old'] = dict(ARMS_BASE['KD'])   # scoring only", name)
    elif name == 'mlflow':
        body = rep(body, "EXPERIMENT = 'BAKD-eval'", "EXPERIMENT = 'BAKD-rerun42'", name)
    elif name == 'teacher':
        body = rep(body, "tcache = WORK/'teacher_cache'/f'{digest([TCFG, DATA_SIG, \"gpu-preproc-v1\"])[:16]}.pt'",
                   "_tname = f'{digest([TCFG, DATA_SIG, \"gpu-preproc-v1\"])[:16]}.pt'\n"
                   "tcache = next((p for p in (EVAL_WORK/'teacher_cache'/_tname, WORK/'teacher_cache'/_tname) if p.is_file()),\n"
                   "              WORK/'teacher_cache'/_tname)   # re-use the paper run's cache (read only) when the data match", name)
    elif name == 'run':
        body = rep(body, "T4_MIN = {'E0': 18,", "T4_MIN = {'E0-cur': 18, 'KD-cur': 20, 'E0': 18,", name)
        body = rep(body, "assert DRY_RUN or not len(todo[todo.seed == 42]), f'seed-42 runs missing: {list(todo[todo.seed == 42].arm)} — check WORK/runs'\n",
                   "# Addendum 2 trains seed 42 on purpose (new arm names, own folder); the paper run's seed-42 runs stay untouched.\n", name)
        body = rep(body, "TRAINED = [train_arm(arm, seed) for seed, arm in RUNS]\n",
                   "for _s, _a in RUNS:            # a session that died in epoch 1 can leave an MLflow run id the synced DB never got\n"
                   "    _f = run_dir(_a, _s)/'mlflow_run.json'\n"
                   "    if _f.is_file() and not (run_dir(_a, _s)/'completed.json').is_file():\n"
                   "        try:\n"
                   "            mlflow.get_run(json.loads(_f.read_text())['run_id'])\n"
                   "        except Exception:\n"
                   "            _f.unlink(); print('removed stale MLflow run id of', model_name(_a, _s), '(training resumes from last.pt)')\n"
                   "TRAINED = [train_arm(arm, seed) for seed, arm in RUNS]\n", name)
    elif name == 'eval':
        body = rep(body, "EVAL_DIR = WORK/'eval'/CODE_SIG[:12]; EVAL_DIR.mkdir(parents=True, exist_ok=True)\n", "", name)
        body = rep(body, "if TEACHER_ON_TEST and SCORE is None:",
                   "for arm in ('E0', 'KD'):         # earlier-code seed-42 checkpoints of the paper run, re-scored read-only\n"
                   "    for which in ('best', 'final'):\n"
                   "        col = f'{arm}-old@{which}'\n"
                   "        if all(col in h for h in _have):\n"
                   "            continue\n"
                   "        ALL_MODELS[col] = Deploy(torch.load(old_run(arm)/f'{which}.pt', map_location='cpu', weights_only=True)\n"
                   "                                 ).to(DEVICE).to(memory_format=torch.channels_last).eval()\n"
                   "if TEACHER_ON_TEST and SCORE is None:", name)
    return body


def cells_from(text):
    return [(h.split()[0], h.split()[1], b.strip()) for h, _, b in (x.partition('\n') for x in text.split('# %% ')[1:])]


add = cells_from((here/'rerun_cells.py').read_text(encoding='utf-8'))


def build(mode, filename, title):
    intro = ('This notebook runs addendum 2 (`input/ideas/lightweight-negative-analysis-addendum-2.md`, frozen before any run): '
             'E0 and KD retrained on seed 42 with the **unchanged confirmatory training code**, and the earlier-code seed-42 '
             'checkpoints re-scored. It reads the frozen paper run (`work/BAKD_eval`) only, writes to its own folder, and '
             'cannot change any pre-registered verdict. Use a T4 GPU and **Run all**; every stage resumes after a lost session.')
    cells = [nb.v4.new_markdown_cell(f'# {title}\n\n{intro}')]
    cells[0].id = 'bakd-r42-00-title'
    order = []
    for kind, name, body in cells_from(src):
        if name not in KEEP:
            continue
        if (kind, name) == ('md', 'run'):
            order += [x for x in add if x[1] == 'preflight']
        order.append((kind, name, body))
        if (kind, name) == ('code', 'run'):
            order += [x for x in add if x[1] == 'seed_eval']
    order += [x for x in add if x[1] == 'rerun_stats']
    for kind, name, body in order:
        body = body.replace('# CORE_INSERTED_BY_BUILDER', core.strip())
        body = body.replace('# STATS_SCRIPTS_INSERTED_BY_BUILDER', 'STATS_SCRIPTS = {}   # not used by addendum 2')
        if kind == 'code':
            body = patch(name, body)
            if name == 'setup':
                body = rep(body, "MODE = 'full'", f"MODE = {mode!r}", name)
        cell = nb.v4.new_markdown_cell(body) if kind == 'md' else nb.v4.new_code_cell(body)
        cell.id = f'bakd-r42-{len(cells):02d}-{name}'
        if kind == 'code':
            ast.parse('\n'.join('' if l.lstrip().startswith('%') else l for l in body.splitlines()), cell.id)
        cells.append(cell)
    train_src = '\n--cell--\n'.join(c.source for c in cells if c.cell_type == 'code'
                                     and c.id.split('-', 3)[-1] in ('core', 'data', 'student'))
    sha = hashlib.sha256(train_src.encode('utf-8')).hexdigest()
    assert sha == FROZEN['train_code_sha'], f'training code differs from the paper run: {sha[:16]}'
    setup = next(c for c in cells if c.id.endswith('-setup') and c.cell_type == 'code')
    setup.source += f"\nTRAIN_CODE_SHA = {sha!r}   # inserted by build_rerun42.py (identical to the paper run)\n"
    notebook = nb.v4.new_notebook(cells=cells, metadata={
        'accelerator': 'GPU', 'colab': {'gpuType': 'T4', 'provenance': []},
        'kernelspec': {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'}})
    nb.validate(notebook)
    nb.write(notebook, here/filename)
    print(f'{filename}: {len(cells)} cells, MODE={mode}, TRAIN_CODE_SHA {sha[:16]}')
    return sha


if __name__ == '__main__':
    build('rerun42_dryrun', 'MobileNetV4_rerun42_dryrun.ipynb',
          'DRY RUN of addendum 2 (tiny data, 2 epochs) — numbers are NOT results')
    build('rerun42', 'MobileNetV4_rerun42.ipynb', 'Addendum 2 — seed 42 retrained with the confirmatory code (E0, KD)')
