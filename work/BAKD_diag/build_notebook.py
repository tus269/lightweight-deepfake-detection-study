"""Assemble MobileNetV4_BAKD_diag.ipynb: setup/data/teacher/student definitions from BAKD_eval + diag_cells.py."""
import ast
from pathlib import Path
import nbformat as nb

here = Path(__file__).resolve().parent
core = (here.parent/'BAKD_pilot/bakd_core.py').read_text(encoding='utf-8')
core = core[core.index('import math'):].strip()
evc = {}
for block in (here.parent/'BAKD_eval/notebook_cells.py').read_text(encoding='utf-8').split('# %% ')[1:]:
    head, _, body = block.partition('\n')
    evc[tuple(head.split())] = body.strip()

def upto(text, marker):
    return text[:text.index(marker)].rstrip()

reused = [
    ('md', 'setup', '### 1. Môi trường và cấu hình (giữ **nguyên** như lần chạy `BAKD_eval`)\n'
                    'Không sửa `CFG`, `ARMS_TO_RUN`, `SMOKE`: chữ ký dùng để tìm checkpoint phụ thuộc vào chúng.'),
    ('code', 'setup', evc[('code', 'setup')]),
    ('code', 'utils', '\n'.join(l for l in evc[('code', 'utils')].split('\n') if 'STATS_' not in l)),   # stats scripts not needed here
    ('md', 'core', '### 2. Lõi phương pháp và định nghĩa dùng lại từ `BAKD_eval` (không chạy train)'),
    ('code', 'core', core),
    ('code', 'data_defs', upto(evc[('code', 'data')], 't0 = time.time()')),
    ('code', 'teacher_defs', upto(evc[('code', 'teacher')], 'tcache =')),
    ('code', 'student_defs', evc[('code', 'student')]),
]
diag = []
for block in (here/'diag_cells.py').read_text(encoding='utf-8').split('# %% ')[1:]:
    head, _, body = block.partition('\n')
    kind, name = head.split()
    diag.append((kind, name, body.strip()))
protocol = (here/'protocol.md').read_text(encoding='utf-8').split('\n', 1)[1]

def build(title, keep, filename, prefix):
    cells = [nb.v4.new_markdown_cell(f'# {title}\n\n' + protocol)]
    cells[0].id = f'{prefix}-00-title'
    for kind, name, body in reused + [d for d in diag if keep(d[1])]:
        cells.append((nb.v4.new_markdown_cell if kind == 'md' else nb.v4.new_code_cell)(body))
        cells[-1].id = f'{prefix}-{len(cells):02d}-{name}'
    for c in cells:
        if c.cell_type == 'code':
            ast.parse('\n'.join('' if l.lstrip().startswith('%') else l for l in c.source.splitlines()), c.id)
    notebook = nb.v4.new_notebook(cells=cells, metadata={
        'accelerator': 'GPU', 'colab': {'gpuType': 'T4', 'provenance': []},
        'kernelspec': {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'}})
    nb.validate(notebook)
    nb.write(notebook, here/filename)
    print('Validated', filename, len(cells), 'cells')

build('BAKD — chẩn đoán D1–D5 (không train, dùng lại kết quả eval seed 42)', lambda n: True,
      'MobileNetV4_BAKD_diag.ipynb', 'diag')
# D1–D4 đã chạy xong: notebook riêng chỉ chạy D5 (~15–20 phút T4).
build('BAKD — D5: kiểm tra trước cho KD "teacher nhìn cùng ảnh" (không train)', lambda n: n in ('diag_setup', 'd5'),
      'MobileNetV4_BAKD_d5.ipynb', 'd5')
