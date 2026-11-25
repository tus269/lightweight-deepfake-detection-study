"""Build two notebooks from one source:
  MobileNetV4_paper_dryrun.ipynb — full pipeline on tiny data (2 seeds, 2 epochs), separate Drive folder work/BAKD_dryrun
  MobileNetV4_paper_final.ipynb  — the one-shot confirmatory run for the paper (work/BAKD_eval)
Sources: paper_intro.md, ../BAKD_pilot/bakd_core.py, notebook_cells.py, ../../output/data-analysis/{seed_stats,h4h5_stats}.py
"""
import ast, hashlib
from pathlib import Path
import nbformat as nb

here = Path(__file__).resolve().parent
core = (here.parent/'BAKD_pilot/bakd_core.py').read_text(encoding='utf-8')
core = core[core.index('import math'):]
stats_dir = here.parent.parent/'output/data-analysis'
scripts = {n: (stats_dir/n).read_text(encoding='utf-8') for n in ('seed_stats.py', 'h4h5_stats.py')}
blocks = [b.partition('\n') for b in (here/'notebook_cells.py').read_text(encoding='utf-8').split('# %% ')[1:]]


def build(mode, filename, title):
    cells = [nb.v4.new_markdown_cell(f'# {title}\n\n' + (here/'paper_intro.md').read_text(encoding='utf-8').split('\n', 1)[1])]
    cells[0].id = 'bakd-eval-00-title'
    for head, _, body in blocks:
        kind, name = head.split()
        body = body.strip().replace('# CORE_INSERTED_BY_BUILDER', core.strip())
        body = body.replace('# STATS_SCRIPTS_INSERTED_BY_BUILDER', f'STATS_SCRIPTS = {scripts!r}')
        if kind == 'code' and name == 'setup':
            assert "MODE = 'full'" in body
            body = body.replace("MODE = 'full'", f"MODE = {mode!r}", 1)
        cell = nb.v4.new_markdown_cell(body) if kind == 'md' else nb.v4.new_code_cell(body)
        cell.id = f'bakd-eval-{len(cells):02d}-{name}'
        if kind == 'code':
            ast.parse('\n'.join('' if l.lstrip().startswith('%') else l for l in body.splitlines()), cell.id)
        cells.append(cell)
    # Every name a cell uses from the builder must be defined in an EARLIER cell (the tests inject globals and cannot see this).
    order = [c.id.split('-', 3)[-1] for c in cells if c.cell_type == 'code']
    first_def = next(i for i, c in enumerate(c for c in cells if c.cell_type == 'code') if 'STATS_SCRIPTS = ' in c.source)
    for name in ('STATS_SCRIPTS', 'STATS_SHA', 'TRAIN_CODE_SHA'):
        users = [i for i, c in enumerate(c for c in cells if c.cell_type == 'code') if name in c.source]
        assert first_def <= min(users) or name == 'TRAIN_CODE_SHA', (name, order[min(users)])
    # Hash of the training-relevant code (core + data + student) — identical in both notebooks; excludes setup/report/inventory.
    train_src = '\n--cell--\n'.join(c.source for c in cells if c.cell_type == 'code'
                                     and c.id.split('-', 3)[-1] in ('core', 'data', 'student'))
    sha = hashlib.sha256(train_src.encode('utf-8')).hexdigest()
    setup = next(c for c in cells if c.id.endswith('-setup') and c.cell_type == 'code')
    setup.source += f"\nTRAIN_CODE_SHA = {sha!r}   # inserted by build_notebook.py\n"
    notebook = nb.v4.new_notebook(cells=cells, metadata={
        'accelerator': 'GPU', 'colab': {'gpuType': 'T4', 'provenance': []},
        'kernelspec': {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'}})
    nb.validate(notebook)
    nb.write(notebook, here/filename)
    print(f'{filename}: {len(cells)} cells, MODE={mode}, TRAIN_CODE_SHA {sha[:16]}')
    return sha


s1 = build('dryrun', 'MobileNetV4_paper_dryrun.ipynb',
           'DRY RUN of the paper pipeline (tiny data, 2 seeds, 2 epochs) — numbers are NOT results')
s2 = build('full', 'MobileNetV4_paper_final.ipynb',
           'Ultra-light deepfake detection with MobileNetV4-S: pre-registered confirmatory run')
assert s1 == s2
