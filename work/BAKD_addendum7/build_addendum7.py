"""Build the addendum-7 notebooks: four new seeds (101, 202, 303, 404) of E0, KD, BAKD and SBI (eight seeds per arm).
  MobileNetV4_addendum7_dryrun.ipynb — tiny data, 2 seeds, 2 epochs, folder work/BAKD_addendum7_dryrun
  MobileNetV4_addendum7.ipynb        — the runs, folder work/BAKD_addendum7
Reuses the addendum-1 builder (../BAKD_addendum/build_addendum.py): the same patches of the frozen paper-run source,
then the addendum-7 patches below (every patch asserted). Reads work/BAKD_eval, work/BAKD_addendum and
work/BAKD_reanalysis read only. No new weights or data.
Plan: input/ideas/lightweight-negative-analysis-addendum-7.md
"""
import ast, hashlib, importlib.util
from pathlib import Path
import nbformat as nb

here = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('build_addendum', here.parent/'BAKD_addendum/build_addendum.py')
ba = importlib.util.module_from_spec(spec); spec.loader.exec_module(ba)
rep = ba.rep
stats7 = (here/'addendum7_stats.py').read_text(encoding='utf-8')
ARMS7 = ['E0', 'KD', 'BAKD', 'SBI']
NEW_SEEDS = (101, 202, 303, 404)
OLD_SEEDS = (123, 456, 789, 2026)


def patch7(name, body):
    if name == 'setup':
        body = rep(body, "WORK = ROOT / ('work/BAKD_addendum_dryrun' if DRY_RUN else 'work/BAKD_addendum')",
                   "WORK = ROOT / ('work/BAKD_addendum7_dryrun' if DRY_RUN else 'work/BAKD_addendum7')", name)
        body = rep(body, "EVAL_WORK = ROOT / 'work/BAKD_eval'          # frozen paper run: read only\n",
                   "EVAL_WORK = ROOT / 'work/BAKD_eval'          # frozen paper run: read only\n"
                   "ADD_WORK = ROOT / 'work/BAKD_addendum'       # addendum 1 (paper + addendum-1 columns): read only\n", name)
        body = rep(body, "LOCAL = Path('/content/bakd_addendum_dryrun' if DRY_RUN else '/content/bakd_addendum')",
                   "LOCAL = Path('/content/bakd_addendum7_dryrun' if DRY_RUN else '/content/bakd_addendum7')", name)
        body = rep(body, "DRY_RUN = MODE == 'addendum_dryrun'", "DRY_RUN = MODE == 'addendum7_dryrun'", name)
        body = rep(body, "ADD_ARMS = ['KD-logit', 'KD-feat', 'KD-nogate', 'LS', 'EffB0', 'EffB0-KD']\n"
                         "RUN_PLAN = {s: list(ADD_ARMS) for s in (123, 456, 789, 2026)}\n"
                         "RUN_PLAN[2026] += ['SBI', 'DEG', 'RES320']          # fourth seed for the 3-seed arms\n"
                         "SESSION_SEEDS = [123, 456, 789, 2026]\n",
                   "# Addendum 7 (exploratory, pre-specified 2026-12-06): four new seeds of the registered recipes.\n"
                   f"ADD_ARMS = {ARMS7!r}\n"
                   f"NEW_SEEDS = {list(NEW_SEEDS)!r}            # never used before; the confirmatory seeds are read only\n"
                   "RUN_PLAN = {s: list(ADD_ARMS) for s in NEW_SEEDS}\n"
                   "SESSION_SEEDS = list(NEW_SEEDS)\n", name)
        body = rep(body, "    RUN_PLAN = {123: ['E0', 'KD', *ADD_ARMS, 'SBI'], 456: ['E0', 'KD', *ADD_ARMS, 'SBI']}\n"
                         "    SESSION_SEEDS = [123, 456]\n",
                   "    RUN_PLAN = {101: list(ADD_ARMS), 202: list(ADD_ARMS)}\n"
                   "    SESSION_SEEDS = [101, 202]\n", name)
        body = rep(body, "assert sorted(SESSION_SEEDS) == sorted(RUN_PLAN) and 42 not in RUN_PLAN\n",
                   "assert sorted(SESSION_SEEDS) == sorted(RUN_PLAN) and not set(RUN_PLAN) & {42, 123, 456, 789, 2026}\n", name)
        body = rep(body, "PRIORITY = ['E0', 'KD', 'LS', 'EffB0', 'EffB0-KD', 'KD-logit', 'KD-feat', 'SBI', 'DEG', 'RES320', 'KD-nogate']\n",
                   "PRIORITY = ['E0', 'KD', 'BAKD', 'SBI']      # addendum 7: the primary contrast KD - E0 completes first\n", name)
    elif name == 'mlflow':
        body = rep(body, "EXPERIMENT = 'BAKD-addendum'", "EXPERIMENT = 'BAKD-addendum7'", name)
    elif name == 'eval':
        # the new runs are also scored at their final epoch (addendum 4 scored every confirmatory run at both checkpoints)
        body = rep(body, "    for which in (('best', 'final') if seed == 42 else ('best',)):",
                   "    for which in (('best', 'final') if seed == 42 or arm in ADD_ARMS else ('best',)):", name)
    elif name == 'preflight':
        # the frozen files legitimately hold E0/KD/BAKD/SBI columns: what must be absent are the new seeds
        body = rep(body, "            need(not [c for c in head.columns if c.split('#')[0].split('@')[0] in ADD_ARMS],\n"
                         "                 f'{ds}: frozen file already has addendum columns (wrong folder?)')\n",
                   "            need(not [c for c in head.columns if '#s' in c and int(c.split('#s')[1].split('@')[0]) in RUN_PLAN],\n"
                   "                 f'{ds}: frozen file already has columns of the new seeds (wrong folder?)')\n", name)
        body = rep(body, "# 2. Pinned EfficientNet-b0 weights",
                   "# 1b. Addendum-1 predictions (read only): they hold the confirmatory E0, KD, BAKD and SBI columns.\n"
                   "if not DRY_RUN:\n"
                   "    for ds in TEST_SETS:\n"
                   "        f = ADD_WORK/'eval'/FROZEN_CODE_SIG/f'{ds}.csv.gz'\n"
                   "        need(f.is_file(), f'addendum-1 predictions missing: {f}')\n"
                   "        if f.is_file():\n"
                   "            head = pd.read_csv(f, nrows=0).columns\n"
                   f"            need(all(f'{{a}}#s{{s}}@best' in head for a in ADD_ARMS for s in {OLD_SEEDS!r}),\n"
                   "                 f'{ds}: addendum-1 file lacks confirmatory E0/KD/BAKD/SBI columns')\n"
                   "            need(not [c for c in head if '#s' in c and int(c.split('#s')[1].split('@')[0]) in RUN_PLAN],\n"
                   "                 f'{ds}: already holds columns of the new seeds')\n"
                   "    for name in json.loads((EVAL_WORK/'heldout_lock.json').read_text(encoding='utf-8'))['sets']:\n"
                   "        need((ADD_WORK/'heldout'/f'{name}.csv.gz').is_file(), f'addendum-1 held-out predictions missing: {name}')\n"
                   "    for ds in ('CelebDFv2', 'DFDC', 'DFDCP'):\n"
                   "        f = ROOT/'work/BAKD_reanalysis'/f'{ds}_final.csv.gz'\n"
                   "        need(f.is_file(), f'addendum-4 final-epoch file missing: {f}')\n"
                   "        if f.is_file():\n"
                   "            head = pd.read_csv(f, nrows=0).columns\n"
                   f"            need(all(f'{{a}}#s{{s}}@final' in head for a in ADD_ARMS for s in {OLD_SEEDS!r}),\n"
                   "                 f'{ds}: addendum-4 file lacks confirmatory @final columns')\n"
                   "# 2. Pinned EfficientNet-b0 weights", name)
    elif name == 'seed_eval':
        body = rep(body, "    src = EVAL_WORK/'eval'/FROZEN_CODE_SIG\n", "    src = ADD_WORK/'eval'/FROZEN_CODE_SIG          # paper + addendum-1 columns\n", name)
    elif name == 'heldout_add':
        body = rep(body, "        base = pd.read_csv(EVAL_WORK/'heldout'/f'{name}.csv.gz')\n",
                   "        base = pd.read_csv(ADD_WORK/'heldout'/f'{name}.csv.gz')     # paper + addendum-1 columns\n", name)
    elif name == 'stats_add':
        body = rep(body, "(LOCAL/'addendum_stats.py').write_text(ADDENDUM_STATS, encoding='utf-8')",
                   "(LOCAL/'addendum_stats.py').write_text(ADDENDUM7_STATS, encoding='utf-8')", name)
        body = rep(body, "addendum_stats_sha=hashlib.sha256(ADDENDUM_STATS.encode()).hexdigest()",
                   "addendum7_stats_sha=hashlib.sha256(ADDENDUM7_STATS.encode()).hexdigest()", name)
        body = rep(body, "RES_ADD = WORK/'results_addendum'", "RES_ADD = WORK/'results_addendum7'", name)
        # dry-run frames differ from the addendum-4 frames, so the final-epoch comparison runs in full mode only
        body = rep(body, "'--heldout-dir', str(HO_DIR), '--out', str(RES_ADD)]",
                   "'--heldout-dir', str(HO_DIR), *([] if DRY_RUN else ['--final-dir', str(ROOT/'work/BAKD_reanalysis')]),\n"
                   "                    '--out', str(RES_ADD)]", name)
        body = rep(body, "                                            cost=COST, training_order=",
                   "                                            training_order=", name)
        body = rep(body, "print('ADDENDUM COMPLETE ->', RES_ADD)", "print('ADDENDUM 7 COMPLETE ->', RES_ADD)", name)
    return body


def build(mode, filename, title):
    intro = ('This notebook runs the **exploratory** addendum 7 (`input/ideas/lightweight-negative-analysis-addendum-7.md`, '
             'committed before any run): four new seeds (101, 202, 303, 404) of the registered E0, KD, BAKD and SBI recipes, '
             'so that each arm has eight seeds. It reads `work/BAKD_eval`, `work/BAKD_addendum` and `work/BAKD_reanalysis` '
             'read-only and writes only to its own folder; no registered verdict can change. '
             'Use a T4 GPU and **Run all**; every stage resumes after a lost session.')
    cells = [nb.v4.new_markdown_cell(f'# {title}\n\n{intro}')]
    cells[0].id = 'bakd-a7-00-title'
    order = []
    for kind, name, body in ba.cells_from(ba.src):
        if name not in ba.KEEP:
            continue
        if (kind, name) == ('md', 'run'):
            order += [x for x in ba.add if x[1] == 'preflight']
        order.append((kind, name, body))
        if (kind, name) == ('code', 'run'):
            order += [x for x in ba.add if x[1] == 'seed_eval']
    order += [x for x in ba.add if x[1] not in ('seed_eval', 'preflight', 'cost')]   # no cost: same backbone as the paper
    for kind, name, body in order:
        body = body.replace('# CORE_INSERTED_BY_BUILDER', ba.core.strip())
        body = body.replace('# STATS_SCRIPTS_INSERTED_BY_BUILDER', 'STATS_SCRIPTS = {}   # not used by the addendum')
        body = body.replace('# STAGE_HELPERS_INSERTED_BY_BUILDER',
                            ba.helpers + f'\nADDENDUM_STATS = None\nADDENDUM7_STATS = {stats7!r}\n')
        if kind == 'code':
            body = patch7(name, ba.patch(name, body))
            if name == 'setup':
                body = rep(body, "MODE = 'full'", f"MODE = {mode!r}", name)
        cell = nb.v4.new_markdown_cell(body) if kind == 'md' else nb.v4.new_code_cell(body)
        cell.id = f'bakd-a7-{len(cells):02d}-{name}'
        if kind == 'code':
            ast.parse('\n'.join('' if l.lstrip().startswith('%') else l for l in body.splitlines()), cell.id)
        cells.append(cell)
    train_src = '\n--cell--\n'.join(c.source for c in cells if c.cell_type == 'code'
                                     and c.id.split('-', 3)[-1] in ('core', 'data', 'student'))
    sha = hashlib.sha256(train_src.encode('utf-8')).hexdigest()
    setup = next(c for c in cells if c.id.endswith('-setup') and c.cell_type == 'code')
    setup.source += f"\nTRAIN_CODE_SHA = {sha!r}   # inserted by build_addendum7.py\n"
    notebook = nb.v4.new_notebook(cells=cells, metadata={
        'accelerator': 'GPU', 'colab': {'gpuType': 'T4', 'provenance': []},
        'kernelspec': {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'}})
    nb.validate(notebook)
    nb.write(notebook, here/filename)
    print(f'{filename}: {len(cells)} cells, MODE={mode}, TRAIN_CODE_SHA {sha[:16]}')
    return sha


if __name__ == '__main__':
    s1 = build('addendum7_dryrun', 'MobileNetV4_addendum7_dryrun.ipynb',
               'DRY RUN of addendum 7 (tiny data, 2 seeds, 2 epochs) — numbers are NOT results')
    s2 = build('addendum7', 'MobileNetV4_addendum7.ipynb', 'Addendum 7 — four more seeds for E0, KD, BAKD and SBI (exploratory)')
    assert s1 == s2
