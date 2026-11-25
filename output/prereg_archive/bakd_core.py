# BAKD pilot — pure functions (no Drive / GPU dependency), unit-tested by test_bakd.py
# and inserted verbatim into the notebook by build_notebook.py.
import math, re
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFilter, ImageEnhance
from pathlib import PurePosixPath
from sklearn.metrics import roc_auc_score

KIND_REAL, KIND_FF, KIND_SBI = 0, 1, 2


# ---------- frame selection ----------
def frame_index(member):
    m = re.search(r'(\d+)$', PurePosixPath(member).stem)
    if not m:
        raise ValueError('No frame index: ' + member)
    return int(m[1])


def even_frames(rows, k):
    """k frames evenly spaced by numeric frame index for every video (deterministic)."""
    by = {}
    for r in rows:
        by.setdefault(r['video'], []).append(r)
    out = []
    for v in sorted(by):
        g = sorted(by[v], key=lambda r: frame_index(r['member']))
        n = len(g)
        idx = [0] if (k == 1 or n == 1) else sorted({round(i * (n - 1) / (min(k, n) - 1)) for i in range(min(k, n))})
        out.extend(g[i] for i in idx)
    return out


def pick_videos(rows, per_group, rng, group_key='method'):
    """Deterministic stratified video subset: `per_group` = {group: n or None(all)}."""
    vids = {}
    for r in rows:
        vids.setdefault(r[group_key], set()).add(r['video'])
    keep = set()
    for g, n in per_group.items():
        pool = sorted(vids.get(g, ()))
        if not pool:
            raise ValueError(f'No videos for group {g}')
        keep |= set(pool if n is None or n >= len(pool) else rng.sample(pool, n))
    return [r for r in rows if r['video'] in keep]


# ---------- Self-Blended Images (re-implementation, Shiohara & Yamasaki CVPR'22 idea) ----------
def convex_hull(points):
    pts = sorted(set(map(tuple, np.round(np.asarray(points, dtype=np.float64), 3).tolist())))
    if len(pts) < 3:
        raise ValueError('Need >=3 distinct landmark points')

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    lower, upper = [], []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    return np.asarray(lower[:-1] + upper[:-1])


def check_landmarks(points, w, h):
    p = np.asarray(points, dtype=np.float64)
    if p.shape not in ((68, 2), (81, 2)) or not np.isfinite(p).all():
        raise ValueError(f'Landmarks must be 68x2/81x2 finite, got {p.shape}')
    if (p[:, 0] < -1).any() or (p[:, 1] < -1).any() or (p[:, 0] > w + 1).any() or (p[:, 1] > h + 1).any():
        raise ValueError('Landmarks outside image')
    return np.clip(p, 0, [w - 1, h - 1])


def blend_mask(landmarks, w, h, rng):
    """Soft face mask: convex hull (+random anisotropic scale) -> random erode/dilate -> Gaussian blur."""
    hull = convex_hull(landmarks)
    c = hull.mean(0)
    hull = c + (hull - c) * rng.uniform(0.9, 1.05, size=2)
    m = Image.new('L', (w, h), 0)
    ImageDraw.Draw(m).polygon([tuple(map(float, p)) for p in hull], fill=255)
    k = int(rng.choice([0, 3, 5, 7]))
    if k:
        m = m.filter(ImageFilter.MaxFilter(k) if rng.random() < 0.5 else ImageFilter.MinFilter(k))
    m = m.filter(ImageFilter.GaussianBlur(rng.uniform(2.0, 8.0) * w / 256))
    a = np.asarray(m, dtype=np.float32) / 255.0
    if a.max() <= 0:
        raise ValueError('Empty blend mask')
    a = a / a.max()
    ratio = float(rng.choice([0.25, 0.5, 0.75, 1.0, 1.0, 1.0]))
    return a * ratio


def source_transform(img, rng, color=True, freq=True, geom=True):
    """SBI 'source-target augmentation': colour + frequency + small geometric mismatch on the source copy.
    Toggles only skip *applying* a component; every random draw still happens in the same order, so the
    default call reproduces earlier outputs exactly and ablated variants share the same draws."""
    w, h = img.size
    x = img
    b, c, col = rng.uniform(0.9, 1.1), rng.uniform(0.9, 1.1), rng.uniform(0.85, 1.15)
    shift = rng.uniform(-20, 20, size=3)
    if color:
        x = ImageEnhance.Brightness(x).enhance(b)
        x = ImageEnhance.Contrast(x).enhance(c)
        x = ImageEnhance.Color(x).enhance(col)
        arr = np.asarray(x, dtype=np.float32) + shift
        x = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    if rng.random() < 0.5:  # frequency: down/up-sample
        s = rng.uniform(0.5, 0.9)
        if freq:
            x = x.resize((max(8, int(w * s)), max(8, int(h * s))), Image.BILINEAR).resize((w, h), Image.BILINEAR)
    else:
        pct = int(rng.uniform(50, 150))
        if freq:
            x = x.filter(ImageFilter.UnsharpMask(radius=1, percent=pct))
    s = rng.uniform(0.95, 1.05)
    tx, ty = rng.uniform(-0.03, 0.03, size=2) * [w, h]
    cx, cy = w / 2, h / 2
    if geom:
        # inverse affine for PIL: output(x,y) <- input(a x + b y + c, d x + e y + f)
        x = x.transform((w, h), Image.AFFINE, (1 / s, 0, cx - (cx + tx) / s, 0, 1 / s, cy - (cy + ty) / s),
                        resample=Image.BILINEAR)
    return x


def self_blend(img_u8, landmarks, rng, color=True, freq=True, geom=True, blend=True):
    """Returns (blended uint8 HxWx3, mask float32 HxW). Target = original real frame.
    blend=False replaces the whole frame by the transformed source (no blending boundary) — a control
    for whether a detector reacts to the blend boundary or to the source-transform artefacts."""
    h, w = img_u8.shape[:2]
    lm = check_landmarks(landmarks, w, h)
    tgt = Image.fromarray(img_u8)
    src = np.asarray(source_transform(tgt, rng, color, freq, geom), dtype=np.float32)
    a = blend_mask(lm, w, h, rng)[..., None]
    if not blend:
        a = np.ones_like(a)
    out = a * src + (1 - a) * img_u8.astype(np.float32)
    return np.clip(np.rint(out), 0, 255).astype(np.uint8), a[..., 0]


# ---------- BAKD gate and loss ----------
def bernoulli_kl(t_logit, s_logit, T):
    """KL(Bern(sigmoid(t/T)) || Bern(sigmoid(s/T))) per sample."""
    t, s = t_logit / T, s_logit / T
    pt = torch.sigmoid(t)
    return pt * (F.logsigmoid(t) - F.logsigmoid(s)) + (1 - pt) * (F.logsigmoid(-t) - F.logsigmoid(-s))


def kd_gate(t_logit, y, kind, mode, tau, lam_sbi):
    """g = c*w. c: teacher correct & confident (p_t(y|x) >= tau). w: lam_sbi on SBI samples, 1 otherwise."""
    p_fake = torch.sigmoid(t_logit)
    p_true = torch.where(y > 0.5, p_fake, 1 - p_fake)
    c = (p_true >= tau).to(t_logit.dtype)
    w = torch.where(kind == KIND_SBI, torch.full_like(t_logit, lam_sbi), torch.ones_like(t_logit))
    if mode == 'none':
        return torch.zeros_like(t_logit)
    if mode == 'uniform':
        return torch.ones_like(t_logit)
    if mode == 'c':
        return c
    if mode == 'w':
        return w
    if mode == 'cw':
        return c * w
    raise ValueError(mode)


def bakd_loss(s_logit, s_proj, y, t_logit, t_feat, kind, cfg, pos_weight=None):
    """L = BCE + alpha*mean(g*T^2*KL) + beta*mean(g*(1-cos(P(f_s), f_t))). Means over the whole batch,
    so the gate scales (not renormalises) the distillation signal."""
    bce = F.binary_cross_entropy_with_logits(s_logit, y, pos_weight=pos_weight)
    zero = s_logit.new_zeros(())
    if cfg['gate'] == 'none' or not cfg['kd']:
        return bce, dict(bce=bce.detach(), kd=zero, feat=zero, gate_mean=zero)
    g = kd_gate(t_logit, y, kind, cfg['gate'], cfg['tau'], cfg['lam_sbi'])
    kd = (g * cfg['T'] ** 2 * bernoulli_kl(t_logit, s_logit, cfg['T'])).mean()
    feat = (g * (1 - F.cosine_similarity(s_proj.float(), t_feat.float(), dim=1))).mean() if cfg['beta'] > 0 else zero
    total = bce + cfg['alpha'] * kd + cfg['beta'] * feat
    return total, dict(bce=bce.detach(), kd=kd.detach(), feat=feat.detach(), gate_mean=g.mean().detach())


# ---------- schedule ----------
def lr_at(step, total, warmup, peak, final_frac=0.0):
    if step < warmup:
        return peak * (step + 1) / warmup
    p = (step - warmup) / max(1, total - warmup)
    return peak * (final_frac + (1 - final_frac) * 0.5 * (1 + math.cos(math.pi * min(1.0, p))))


# ---------- metrics ----------
def video_table(frame_df, score_cols):
    v = frame_df.groupby(['video', 'label'], as_index=False)[score_cols].mean()
    if v.video.nunique() != len(v):
        raise ValueError('A video has two labels')
    return v


def auc(y, s):
    y = np.asarray(y)
    return float('nan') if len(np.unique(y)) < 2 else float(roc_auc_score(y, s))


def eer(y, s):
    from sklearn.metrics import roc_curve
    fpr, tpr, _ = roc_curve(y, s)
    i = int(np.nanargmin(np.abs(fpr - (1 - tpr))))
    return float((fpr[i] + 1 - tpr[i]) / 2)


def ap(y, s):
    from sklearn.metrics import average_precision_score
    return float(average_precision_score(y, s))


def paired_bootstrap_mean(tables, draws=1000, seed=6207):
    """Mean over datasets of [AUROC(b) - AUROC(a)] (pp); each dataset resampled independently
    (class-stratified, by video). tables: list of (y, a, b) arrays."""
    rng = np.random.default_rng(seed)
    prepared = [(np.asarray(y), np.asarray(a), np.asarray(b)) for y, a, b in tables]
    point = float(np.mean([100 * (roc_auc_score(y, b) - roc_auc_score(y, a)) for y, a, b in prepared]))
    idx = [(np.flatnonzero(y == 1), np.flatnonzero(y == 0)) for y, _, _ in prepared]
    d = []
    for _ in range(draws):
        per = []
        for (y, a, b), (pos, neg) in zip(prepared, idx):
            i = np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])
            per.append(100 * (roc_auc_score(y[i], b[i]) - roc_auc_score(y[i], a[i])))
        d.append(np.mean(per))
    lo, hi = np.quantile(d, [0.025, 0.975])
    return point, float(lo), float(hi), float(np.mean(np.asarray(d) > 0))


def paired_bootstrap(y, a, b, draws=1000, seed=6207):
    """Class-stratified video bootstrap of AUROC(b) - AUROC(a), in percentage points."""
    y, a, b = map(np.asarray, (y, a, b))
    rng = np.random.default_rng(seed)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    d = []
    for _ in range(draws):
        i = np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])
        d.append(100 * (roc_auc_score(y[i], b[i]) - roc_auc_score(y[i], a[i])))
    lo, hi = np.quantile(d, [0.025, 0.975])
    return float(100 * (roc_auc_score(y, b) - roc_auc_score(y, a))), float(lo), float(hi), float(np.mean(np.asarray(d) > 0))
