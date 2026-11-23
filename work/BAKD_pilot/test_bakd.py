"""CPU unit tests for bakd_core.py (run: python test_bakd.py)."""
import random
import numpy as np
import torch
from bakd_core import *


def face(size=256):
    img = np.full((size, size, 3), 90, np.uint8)
    yy, xx = np.mgrid[:size, :size]
    img[((yy - 128) / 80) ** 2 + ((xx - 128) / 60) ** 2 < 1] = (200, 160, 140)
    t = np.linspace(0, 2 * np.pi, 81, endpoint=False)
    lm = np.c_[128 + 60 * np.cos(t), 128 + 80 * np.sin(t)]
    return img, lm


def test_hull():
    h = convex_hull([[0, 0], [2, 0], [1, 1], [2, 2], [0, 2]])
    assert len(h) == 4 and [1, 1] not in h.tolist()


def test_sbi():
    img, lm = face()
    a = self_blend(img, lm, np.random.default_rng(0))
    b = self_blend(img, lm, np.random.default_rng(0))
    assert np.array_equal(a[0], b[0]), 'SBI must be deterministic per RNG'
    out, m = a
    assert out.shape == img.shape and out.dtype == np.uint8 and 0 <= m.min() and m.max() <= 1
    inside, outside = m[128, 128], m[5, 5]
    assert inside > 0.2 and outside < 1e-3, (inside, outside)
    assert np.array_equal(out[:3, :3], img[:3, :3]), 'background must be untouched'
    diffs = [np.abs(self_blend(img, lm, np.random.default_rng(s))[0].astype(int) - img).mean() for s in range(8)]
    assert max(diffs) > 0.5, diffs
    try:
        check_landmarks(np.zeros((5, 2)), 256, 256); raise AssertionError
    except ValueError:
        pass


def test_gate_and_loss():
    t = torch.tensor([3.0, -3.0, 0.2, 3.0, -3.0])
    y = torch.tensor([1.0, 0.0, 1.0, 1.0, 1.0])
    kind = torch.tensor([KIND_FF, KIND_REAL, KIND_FF, KIND_SBI, KIND_SBI])
    c = kd_gate(t, y, kind, 'c', 0.7, 0.25)
    assert c.tolist() == [1, 1, 0, 1, 0]
    cw = kd_gate(t, y, kind, 'cw', 0.7, 0.25)
    assert torch.allclose(cw, torch.tensor([1, 1, 0, 0.25, 0]))
    assert kd_gate(t, y, kind, 'none', .7, .25).sum() == 0
    s = torch.zeros(5, requires_grad=True)
    assert torch.allclose(bernoulli_kl(t, t, 2.0), torch.zeros(5), atol=1e-6)
    assert (bernoulli_kl(t, s.detach(), 2.0) >= -1e-7).all()
    cfg = dict(kd=True, gate='cw', T=2.0, alpha=1.0, beta=0.5, tau=0.7, lam_sbi=0.25)
    proj = torch.randn(5, 8, requires_grad=True); tf = torch.randn(5, 8)
    loss, parts = bakd_loss(s, proj, y, t, tf, kind, cfg)
    loss.backward()
    assert torch.isfinite(loss) and s.grad[2] != 0  # BCE still trains ungated samples
    assert torch.all(proj.grad[2] == 0) and torch.all(proj.grad[4] == 0), 'gated-out samples get no feature KD'
    l0, p0 = bakd_loss(s, proj, y, t, tf, kind, dict(cfg, kd=False, gate='none'))
    assert float(p0['kd']) == 0 and torch.isclose(l0, p0['bce'])


def test_selection_and_schedule():
    rows = [dict(member=f'a/{v}/{i:03d}.png', video=f'm{v % 2}/{v}', label=v % 2, method=f'm{v % 2}')
            for v in range(10) for i in range(20)]
    sel = even_frames(rows, 4)
    assert len(sel) == 40 and [frame_index(r['member']) for r in sel[:4]] == [0, 6, 13, 19]
    p1 = pick_videos(rows, {'m0': 2, 'm1': None}, random.Random(1))
    p2 = pick_videos(rows, {'m0': 2, 'm1': None}, random.Random(1))
    assert p1 == p2 and len({r['video'] for r in p1}) == 7
    assert lr_at(0, 100, 10, 1.0) == 0.1 and abs(lr_at(99, 100, 10, 1.0)) < 1e-3
    y = np.array([0, 0, 1, 1]); a = np.array([.1, .4, .35, .8]); b = np.array([.1, .2, .7, .8])
    d, lo, hi, pr = paired_bootstrap(y, a, b, draws=200)
    assert abs(d - 25.0) < 1e-6 and lo <= d <= hi
    m, mlo, mhi, _ = paired_bootstrap_mean([(y, a, b), (y, a, a)], draws=200)
    assert abs(m - 12.5) < 1e-6 and mlo <= m <= mhi
    assert eer(y, b) == 0.0 and abs(ap(y, b) - 1.0) < 1e-9
    assert eer(y, 1 - b) > 0.5


if __name__ == '__main__':
    for name, fn in list(globals().items()):
        if name.startswith('test_'):
            fn(); print('PASS', name)
