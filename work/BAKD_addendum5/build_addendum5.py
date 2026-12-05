"""Build the addendum-5 notebooks: one new arm, KD-logit-nogate (logit distillation only, no gate), four seeds.
  MobileNetV4_addendum5_dryrun.ipynb — tiny data, 2 seeds, 2 epochs, folder work/BAKD_addendum5_dryrun
  MobileNetV4_addendum5.ipynb        — the runs, folder work/BAKD_addendum5
Reuses the addendum-1 builder (../BAKD_addendum/build_addendum.py): the same patches of the frozen paper-run source,
then the addendum-5 patches below (every patch asserted). Reads work/BAKD_eval and work/BAKD_addendum read only.
Plan: input/ideas/lightweight-negative-analysis-addendum-5.md
"""
import ast, hashlib, importlib.util, sys
from pathlib import Path
import nbformat as nb

here = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('build_addendum', here.parent/'BAKD_addendum/build_addendum.py')
ba = importlib.util.module_from_spec(spec); spec.loader.exec_module(ba)
rep = ba.rep
stats5 = (here/'addendum5_stats.py').read_text(encoding='utf-8')
NEW_ARM = 'KD-logit-nogate'


def patch5(name, body):
    if name == 'setup':
        body = rep(body, "WORK = ROOT / ('work/BAKD_addendum_dryrun' if DRY_RUN else 'work/BAKD_addendum')",
                   "WORK = ROOT / ('work/BAKD_addendum5_dryrun' if DRY_RUN else 'work/BAKD_addendum5')", name)
        body = rep(body, "EVAL_WORK = ROOT / 'work/BAKD_eval'          # frozen paper run: read only\n",
                   "EVAL_WORK = ROOT / 'work/BAKD_eval'          # frozen paper run: read only\n"
                   "ADD_WORK = ROOT / 'work/BAKD_addendum'       # addendum 1 (paper + addendum-1 columns): read only\n", name)
        body = rep(body, "LOCAL = Path('/content/bakd_addendum_dryrun' if DRY_RUN else '/content/bakd_addendum')",
                   "LOCAL = Path('/content/bakd_addendum5_dryrun' if DRY_RUN else '/content/bakd_addendum5')", name)
        body = rep(body, "DRY_RUN = MODE == 'addendum_dryrun'", "DRY_RUN = MODE == 'addendum5_dryrun'", name)
        body = rep(body, "ADD_ARMS = ['KD-logit', 'KD-feat', 'KD-nogate', 'LS', 'EffB0', 'EffB0-KD']\n"
                         "RUN_PLAN = {s: list(ADD_ARMS) for s in (123, 456, 789, 2026)}\n"
                         "RUN_PLAN[2026] += ['SBI', 'DEG', 'RES320']          # fourth seed for the 3-seed arms\n",
                   "# Addendum 5 (exploratory, pre-specified 2026-12-05): logit-only distillation without the gate.\n"
                   f"ADD_ARMS = [{NEW_ARM!r}]\n"
                   "RUN_PLAN = {s: list(ADD_ARMS) for s in (123, 456, 789, 2026)}\n", name)
        body = rep(body, "    RUN_PLAN = {123: ['E0', 'KD', *ADD_ARMS, 'SBI'], 456: ['E0', 'KD', *ADD_ARMS, 'SBI']}\n",
                   "    RUN_PLAN = {123: ['E0', 'KD', *ADD_ARMS], 456: ['E0', 'KD', *ADD_ARMS]}\n", name)
        body = rep(body, "PRIORITY = ['E0', 'KD',", f"PRIORITY = [{NEW_ARM!r}, 'E0', 'KD',", name)
        body = rep(body, "ARMS['KD-nogate'] = dict(sbi=False, kd=True, gate='uniform')\n",
                   "ARMS['KD-nogate'] = dict(sbi=False, kd=True, gate='uniform')\n"
                   f"ARMS[{NEW_ARM!r}] = dict(sbi=False, kd=True, gate='uniform', loss=dict(beta=0.0))   # addendum 5\n", name)
    elif name == 'mlflow':
        body = rep(body, "EXPERIMENT = 'BAKD-addendum'", "EXPERIMENT = 'BAKD-addendum5'", name)
    elif name == 'run':
        body = rep(body, "T4_MIN = {'KD-logit': 23,", f"T4_MIN = {{{NEW_ARM!r}: 23, 'KD-logit': 23,", name)
    elif name == 'eval':
        # the new arm is also scored at its final epoch (addendum 4 scored every other run at both checkpoints)
        body = rep(body, "    for which in (('best', 'final') if seed == 42 else ('best',)):",
                   "    for which in (('best', 'final') if seed == 42 or arm == ADD_ARMS[0] else ('best',)):", name)
    elif name == 'preflight':
        body = rep(body, "# 2. Pinned EfficientNet-b0 weights",
                   "# 1b. Addendum-1 predictions (read only): they hold the KD-logit and KD-nogate columns compared with here.\n"
                   "if not DRY_RUN:\n"
                   "    for ds in TEST_SETS:\n"
                   "        f = ADD_WORK/'eval'/FROZEN_CODE_SIG/f'{ds}.csv.gz'\n"
                   "        need(f.is_file(), f'addendum-1 predictions missing: {f}')\n"
                   "        if f.is_file():\n"
                   "            head = pd.read_csv(f, nrows=0).columns\n"
                   "            need(all(f'{a}#s{s}@best' in head for a in ('E0', 'KD', 'KD-logit', 'KD-nogate') for s in (123, 456, 789, 2026)),\n"
                   "                 f'{ds}: addendum-1 file lacks E0/KD/KD-logit/KD-nogate columns')\n"
                   "            need(not any(c.startswith(ADD_ARMS[0] + '#') for c in head), f'{ds}: already holds {ADD_ARMS[0]} columns')\n"
                   "    for name in json.loads((EVAL_WORK/'heldout_lock.json').read_text(encoding='utf-8'))['sets']:\n"
                   "        need((ADD_WORK/'heldout'/f'{name}.csv.gz').is_file(), f'addendum-1 held-out predictions missing: {name}')\n"
                   "# 2. Pinned EfficientNet-b0 weights", name)
    elif name == 'seed_eval':
        body = rep(body, "    src = EVAL_WORK/'eval'/FROZEN_CODE_SIG\n", "    src = ADD_WORK/'eval'/FROZEN_CODE_SIG          # paper + addendum-1 columns\n", name)
    elif name == 'heldout_add':
        body = rep(body, "        base = pd.read_csv(EVAL_WORK/'heldout'/f'{name}.csv.gz')\n",
                   "        base = pd.read_csv(ADD_WORK/'heldout'/f'{name}.csv.gz')     # paper + addendum-1 columns\n", name)
    elif name == 'stats_add':
        body = rep(body, "(LOCAL/'addendum_stats.py').write_text(ADDENDUM_STATS, encoding='utf-8')",
                   "(LOCAL/'addendum_stats.py').write_text(ADDENDUM5_STATS, encoding='utf-8')", name)
        body = rep(body, "addendum_stats_sha=hashlib.sha256(ADDENDUM_STATS.encode()).hexdigest()",
                   "addendum5_stats_sha=hashlib.sha256(ADDENDUM5_STATS.encode()).hexdigest()", name)
        body = rep(body, "RES_ADD = WORK/'results_addendum'", "RES_ADD = WORK/'results_addendum5'", name)
        body = rep(body, "'--heldout-dir', str(HO_DIR), '--out', str(RES_ADD)]",
                   "'--heldout-dir', str(HO_DIR), '--final-dir', str(ROOT/'work/BAKD_reanalysis'), '--out', str(RES_ADD)]", name)
        body = rep(body, "print('ADDENDUM COMPLETE ->', RES_ADD)", "print('ADDENDUM 5 COMPLETE ->', RES_ADD)", name)
    elif name == 'cost':
        body = rep(body, "for arm, arch in (('LS', MODEL_NAME), ('EffB0', 'efficientnet_b0')):",
                   "for arm, arch in ():                       # addendum 5: no new backbone, nothing to measure", name)
    return body


def build(mode, filename, title):
    intro = ('This notebook runs the **exploratory** addendum 5 (`input/ideas/lightweight-negative-analysis-addendum-5.md`, '
             'committed before any run): one new arm, logit-only distillation without the gate, on seeds 123, 456, 789 and 2026. '
             'It reads `work/BAKD_eval` and `work/BAKD_addendum` read-only and writes only to its own folder; no registered '
             'verdict can change. Use a T4 GPU and **Run all**; every stage resumes after a lost session.')
    cells = [nb.v4.new_markdown_cell(f'# {title}\n\n{intro}')]
    cells[0].id = 'bakd-a5-00-title'
    order = []
    for kind, name, body in ba.cells_from(ba.src):
        if name not in ba.KEEP:
            continue
        if (kind, name) == ('md', 'run'):
            order += [x for x in ba.add if x[1] == 'preflight']
        order.append((kind, name, body))
        if (kind, name) == ('code', 'run'):
            order += [x for x in ba.add if x[1] == 'seed_eval']
    order += [x for x in ba.add if x[1] not in ('seed_eval', 'preflight')]
    for kind, name, body in order:
        body = body.replace('# CORE_INSERTED_BY_BUILDER', ba.core.strip())
        body = body.replace('# STATS_SCRIPTS_INSERTED_BY_BUILDER', 'STATS_SCRIPTS = {}   # not used by the addendum')
        body = body.replace('# STAGE_HELPERS_INSERTED_BY_BUILDER',
                            ba.helpers + f'\nADDENDUM_STATS = None\nADDENDUM5_STATS = {stats5!r}\n')
        if kind == 'code':
            body = patch5(name, ba.patch(name, body))
            if name == 'setup':
                body = rep(body, "MODE = 'full'", f"MODE = {mode!r}", name)
        cell = nb.v4.new_markdown_cell(body) if kind == 'md' else nb.v4.new_code_cell(body)
        cell.id = f'bakd-a5-{len(cells):02d}-{name}'
        if kind == 'code':
            ast.parse('\n'.join('' if l.lstrip().startswith('%') else l for l in body.splitlines()), cell.id)
        cells.append(cell)
    train_src = '\n--cell--\n'.join(c.source for c in cells if c.cell_type == 'code'
                                     and c.id.split('-', 3)[-1] in ('core', 'data', 'student'))
    sha = hashlib.sha256(train_src.encode('utf-8')).hexdigest()
    setup = next(c for c in cells if c.id.endswith('-setup') and c.cell_type == 'code')
    setup.source += f"\nTRAIN_CODE_SHA = {sha!r}   # inserted by build_addendum5.py\n"
    notebook = nb.v4.new_notebook(cells=cells, metadata={
        'accelerator': 'GPU', 'colab': {'gpuType': 'T4', 'provenance': []},
        'kernelspec': {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'}})
    nb.validate(notebook)
    nb.write(notebook, here/filename)
    print(f'{filename}: {len(cells)} cells, MODE={mode}, TRAIN_CODE_SHA {sha[:16]}')
    return sha


if __name__ == '__main__':
    s1 = build('addendum5_dryrun', 'MobileNetV4_addendum5_dryrun.ipynb',
               'DRY RUN of addendum 5 (tiny data, 2 seeds, 2 epochs) — numbers are NOT results')
    s2 = build('addendum5', 'MobileNetV4_addendum5.ipynb', 'Addendum 5 — logit-only distillation without the gate (exploratory)')
    assert s1 == s2
