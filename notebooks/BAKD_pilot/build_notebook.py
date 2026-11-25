"""Assemble MobileNetV4_BAKD_pilot.ipynb from protocol.md, bakd_core.py and notebook_cells.py."""
import ast
from pathlib import Path
import nbformat as nb

here = Path(__file__).resolve().parent
core = (here/'bakd_core.py').read_text(encoding='utf-8')
core = core[core.index('import math'):]          # drop the file header comment
cells = [nb.v4.new_markdown_cell(
    '# BAKD pilot — MobileNetV4-Conv-Small + SBI + GenD-CLIP KD (kiểm thử nhanh, chưa phải chạy đầy đủ)\n\n'
    + (here/'protocol.md').read_text(encoding='utf-8').split('\n', 1)[1])]
for block in (here/'notebook_cells.py').read_text(encoding='utf-8').split('# %% ')[1:]:
    head, _, body = block.partition('\n')
    kind, name = head.split()
    body = body.strip().replace('# CORE_INSERTED_BY_BUILDER', core.strip())
    cell = nb.v4.new_markdown_cell(body) if kind == 'md' else nb.v4.new_code_cell(body)
    cell.id = f'bakd-{len(cells):02d}-{name}'
    if kind == 'code':  # syntax check (IPython magics stripped)
        ast.parse('\n'.join('' if l.lstrip().startswith('%') else l for l in body.splitlines()), cell.id)
    cells.append(cell)
cells[0].id = 'bakd-00-title'
notebook = nb.v4.new_notebook(cells=cells, metadata={
    'accelerator': 'GPU', 'colab': {'gpuType': 'T4', 'provenance': []},
    'kernelspec': {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'}})
nb.validate(notebook)
nb.write(notebook, here/'MobileNetV4_BAKD_pilot.ipynb')
print('Validated notebook:', len(cells), 'cells')
