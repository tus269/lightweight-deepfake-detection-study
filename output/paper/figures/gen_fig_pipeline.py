#!/usr/bin/env python3
"""Fig. 1 — experimental pipeline: data, levers, student with the frozen teacher, evaluation.
Drawn with matplotlib (vector PDF, exact labels). Every label is taken from the Method section of main.qmd.
Run: python gen_fig_pipeline.py   (writes fig_pipeline.pdf / .png next to this file)
"""
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

HERE = Path(__file__).resolve().parent
INK, GREY = '#263238', '#607D8B'
FILL = dict(data='#E3F2FD', lever='#FFF3E0', student='#E8F5E9', teacher='#F3E5F5', eval='#ECEFF1')
EDGE = dict(data='#0072B2', lever='#E69F00', student='#009E73', teacher='#8E44AD', eval='#546E7A')


def box(ax, x, y, w, h, kind, title, lines=(), title_size=7.2, size=6.1):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.008,rounding_size=0.02',
                                fc=FILL[kind], ec=EDGE[kind], lw=0.9))
    ax.text(x + w / 2, y + h - 0.025, title, ha='center', va='top', fontsize=title_size, weight='bold', color=INK)
    for i, t in enumerate(lines):
        ax.text(x + w / 2, y + h - 0.075 - i * 0.036, t, ha='center', va='top', fontsize=size, color=INK)


def tag(ax, x, y, w, h, name, desc):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.004,rounding_size=0.015',
                                fc='white', ec=EDGE['lever'], lw=0.7))
    ax.text(x + 0.012, y + h / 2, name, ha='left', va='center', fontsize=6.3, weight='bold', color=INK)
    ax.text(x + 0.105, y + h / 2, desc, ha='left', va='center', fontsize=5.6, color=INK)


def arrow(ax, p, q, dashed=False, color=GREY, text=None, toff=(0, 0.03)):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle='-|>', mutation_scale=7, lw=0.9, color=color,
                                 linestyle=(0, (3, 2)) if dashed else '-', shrinkA=1, shrinkB=1))
    if text:
        ax.text((p[0] + q[0]) / 2 + toff[0], (p[1] + q[1]) / 2 + toff[1], text, ha='center', va='bottom',
                fontsize=5.6, color=color, style='italic')


def main():
    plt.rcParams.update({'font.family': 'serif', 'font.serif': ['Times New Roman', 'DejaVu Serif'], 'mathtext.fontset': 'stix',
                         'savefig.bbox': 'tight', 'savefig.dpi': 300})
    fig = plt.figure(figsize=(7.1, 2.05))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 2.06); ax.set_ylim(0, 0.62); ax.axis('off')

    # 1. Training data
    box(ax, 0.01, 0.15, 0.33, 0.25, 'data', 'Training data',
        ['FF++ c23, official split', 'real + DF, F2F, FS, NT', '8 frames / video', '256 px face crops + landmarks'])
    # 2. Levers (one per arm; E0 uses none)
    ax.add_patch(FancyBboxPatch((0.40, 0.085), 0.56, 0.495, boxstyle='round,pad=0.008,rounding_size=0.02',
                                fc=FILL['lever'], ec=EDGE['lever'], lw=0.9))
    ax.text(0.68, 0.565, 'Levers (one per arm; E0 = none)', ha='center', va='top', fontsize=7.2, weight='bold', color=INK)
    tags = [('SBI', 'self-blended fakes, bank of 4 per real frame'),
            ('DEG', 'p = 0.5: down/up-scale, blur, JPEG 20–60'),
            ('RES320', 'input 256 → 320 px (no new image detail)'),
            ('KD', r'logit + CLS distillation, gate $p_t \geq 0.7$'),
            ('BAKD', 'SBI + KD, gate × 0.25 on SBI samples')]
    for i, (n, d) in enumerate(tags):
        tag(ax, 0.415, 0.455 - i * 0.088, 0.53, 0.07, n, d)
    # 3. Student with shared recipe
    box(ax, 1.02, 0.08, 0.43, 0.25, 'student', 'Student: MobileNetV4-Conv-Small',
        ['2.49 M params, 0.18 GMACs @ 224 px', 'ImageNet init, zero-init head',
         '15 ep, AdamW, crop + flip + JPEG', 'class-weighted BCE; best-val ckpt'], title_size=6.9)
    # Teacher (frozen) above the student
    box(ax, 1.02, 0.43, 0.43, 0.15, 'teacher', 'Teacher: GenD (CLIP ViT-L/14)',
        ['frozen, pinned; run once on clean frames', r'→ cached logit $z_t$ and CLS feature $f_t$'], title_size=6.9)
    # 4. Evaluation
    box(ax, 1.51, 0.08, 0.54, 0.45, 'eval', 'Evaluation (32 frames / video, mean prob.)',
        ['Confirmatory, seeds 123, 456, 789, 2026:', 'Celeb-DFv2, DFDC, DFDC Preview (3-OOD)',
         'H1–H5, paired by seed, 90 % t-intervals', '',
         'Held-out, hash-locked before training,', 'scored once: DFD, WildDeepfake, DF40*', '',
         'Seed 42: exploratory only', '* pipeline-confounded, secondary'], title_size=6.9)

    arrow(ax, (0.34, 0.275), (0.40, 0.275))
    arrow(ax, (0.96, 0.205), (1.02, 0.205))
    arrow(ax, (1.235, 0.43), (1.235, 0.335), dashed=True, color=EDGE['teacher'])
    ax.text(1.245, 0.382, 'KD / BAKD only', ha='left', va='center', fontsize=5.6, color=EDGE['teacher'], style='italic')
    arrow(ax, (1.45, 0.205), (1.51, 0.205))
    fig.savefig(HERE/'fig_pipeline.pdf')
    fig.savefig(HERE/'fig_pipeline.png')
    print('wrote fig_pipeline.pdf / .png')


if __name__ == '__main__':
    main()
