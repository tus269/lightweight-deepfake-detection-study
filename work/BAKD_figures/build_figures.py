"""Build MobileNetV4_figures.ipynb (eval only, exploratory figures) from figures_cells.py, inserting the exact
teacher loader, TCFG pin and frame selector of the frozen paper source so that no logic is re-typed."""
import ast, re
from pathlib import Path
import nbformat as nb

here = Path(__file__).resolve().parent
src = (here.parent/'BAKD_eval/notebook_cells.py').read_text(encoding='utf-8')
core = (here.parent/'BAKD_pilot/bakd_core.py').read_text(encoding='utf-8')


def func_src(text, name):
    m = re.search(rf'^def {re.escape(name)}\(.*?(?=^\S)', text, re.S | re.M)
    assert m, name
    return m.group(0).rstrip() + '\n\n'


tcfg = re.search(r'^TCFG = dict\(.*?\)\n', src, re.S | re.M).group(0)
funcs = (tcfg + '\n' + func_src(src, 'file_hash') + func_src(core, 'frame_index') + func_src(core, 'even_frames')
         + 'import re\nfrom pathlib import PurePosixPath\n\n' + func_src(src, 'load_teacher'))

cells = [nb.v4.new_markdown_cell('# Exploratory figures for the paper (eval only)\n\n'
                                 'Reads `work/BAKD_eval` read-only, writes `work/BAKD_figures`. Not part of the '
                                 'pre-registered analysis; every figure built from it is labelled exploratory.')]
cells[0].id = 'fig-00-title'
for block in (here/'figures_cells.py').read_text(encoding='utf-8').split('# %% ')[1:]:
    head, _, body = block.partition('\n')
    kind, name = head.split()
    body = body.strip().replace('# FUNCS_INSERTED_BY_BUILDER', funcs.strip())
    cell = nb.v4.new_markdown_cell(body) if kind == 'md' else nb.v4.new_code_cell(body)
    cell.id = f'fig-{len(cells):02d}-{name}'
    if kind == 'code':
        ast.parse('\n'.join('' if l.lstrip().startswith('%') else l for l in body.splitlines()), cell.id)
    cells.append(cell)
notebook = nb.v4.new_notebook(cells=cells, metadata={
    'accelerator': 'GPU', 'colab': {'gpuType': 'T4', 'provenance': []},
    'kernelspec': {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'}})
nb.validate(notebook)
nb.write(notebook, here/'MobileNetV4_figures.ipynb')
print('MobileNetV4_figures.ipynb:', len(cells), 'cells')
