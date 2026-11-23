# %% md diag_setup
### 3. Nạp đúng những gì lần chạy eval đã tạo
`CFG`, `ARMS` ở ô 1 phải **giữ nguyên** như lần chạy `BAKD_eval` (không đổi gì): chữ ký `DATA_SIG`/`CODE_SIG` tính lại từ manifest và cấu hình để tìm đúng checkpoint `best.pt` của 5 nhánh và cache teacher trên Drive. Notebook này **không train**. Ảnh đọc thẳng từ ZIP trên Drive (không chép 22 GB).

# %% code diag_setup
DIAG = ROOT/'work/BAKD_diag'; DIAG.mkdir(parents=True, exist_ok=True)
DCFG = dict(train_subset=(120, 30), d1_seed=11, d1_jpeg_q=75,
            d4_caps={'CelebDFv2': None, 'DFDC': (400, 400), 'DFDCP': None}, d4_frames=8, d4_seed=5,
            # quy tắc quyết định, định trước (xem protocol)
            o1_sbi_min=0.85, o1_global_max=0.65, o1_global_artefact=0.80, softening_rule=0.5, teachable_rule=0.02)
RUN_D4 = True
MODEL_ARMS = ['E0', 'SBI', 'KD', 'SBI+KD', 'BAKD']
assert not SMOKE and list(ARMS_BASE) == MODEL_ARMS, 'Giữ nguyên SMOKE=False và cấu hình như lần chạy eval'

SEL = select_rows()
DATA_SIG = digest([IDENTITIES, CFG['bank_seed'], CFG['sbi_bank'], CFG['train_size'], SMOKE,
                   [r['member'] for r in SEL['train']], [r['member'] for r in SEL['val']]])
CODE_SIG = digest([CFG, list(ARMS_BASE.items()), TCFG, MODEL_NAME, DATA_SIG])

def run_dir(arm):
    return WORK/'runs'/f'{arm}_s{CFG["seed"]}_{digest([CODE_SIG, arm])[:10]}'

tcache = WORK/'teacher_cache'/f'{digest([TCFG, DATA_SIG, "gpu-preproc-v1"])[:16]}.pt'
need = [tcache, *[run_dir(a)/'best.pt' for a in MODEL_ARMS]]
miss = [str(p) for p in need if not p.is_file()]
if miss:
    raise FileNotFoundError('Không tìm thấy kết quả eval khớp chữ ký (CFG/ARMS đã đổi?):\n' + '\n'.join(miss))
T_OUT = torch.load(tcache, weights_only=True)
N_REAL_TR = sum(r['label'] == 0 for r in SEL['train'])
assert len(T_OUT['train'][0]) == len(SEL['train']) + CFG['sbi_bank'] * N_REAL_TR, 'Cache teacher không khớp thứ tự train'
assert len(T_OUT['val'][0]) == len(SEL['val']) + sum(r['label'] == 0 for r in SEL['val'])
print('Eval artefacts OK | CODE_SIG', CODE_SIG[:12], '| runs:', [run_dir(a).name for a in MODEL_ARMS])

MODELS = {a: Deploy(torch.load(run_dir(a)/'best.pt', map_location='cpu', weights_only=True))
          .to(DEVICE).to(memory_format=torch.channels_last).eval() for a in MODEL_ARMS}
SCORE = load_teacher()

@torch.inference_mode()
def logits_of(model, x_nhwc):
    out = []
    for i in range(0, len(x_nhwc), CFG['eval_batch']):
        xb = np.ascontiguousarray(x_nhwc[i:i + CFG['eval_batch']].transpose(0, 3, 1, 2))
        with torch.autocast('cuda', dtype=AMP_DTYPE):
            out.append(model(gpu_view(xb, False)).float().cpu())
    z = torch.cat(out).numpy()
    assert np.isfinite(z).all()
    return z

def teacher_logits(x_nhwc):
    return torch.cat([SCORE(np.ascontiguousarray(x_nhwc[i:i + CFG['teacher_batch']].transpose(0, 3, 1, 2)))[0]
                      for i in range(0, len(x_nhwc), CFG['teacher_batch'])]).numpy()

def all_logits(x_nhwc):
    out = {a: logits_of(m, x_nhwc) for a, m in MODELS.items()}
    out['GenD'] = teacher_logits(x_nhwc)
    return out

def read_rows(dataset, rows, size, need_lm):
    x = np.zeros((len(rows), size, size, 3), np.uint8); lms = {}
    for i, arr, lm in tqdm(decoded(ARCHIVES['FFpp' if dataset.startswith('FFpp') else dataset], rows, size, need_lm),
                           total=len(rows), desc=f'read {dataset}', mininterval=10):
        x[i] = arr
        if lm is not None:
            lms[i] = lm
    return x, lms

def bank_sbi(img, lm, member, b):
    """Tái tạo đúng ảnh SBI của bank trong eval (cùng seed và thứ tự rút ngẫu nhiên)."""
    rng = np.random.default_rng(int(digest([CFG['bank_seed'], member, b])[:15], 16))
    return self_blend(img, lm, rng)[0]

def jpeg_np(x_nhwc, q):
    out = np.empty_like(x_nhwc)
    for i, im in enumerate(x_nhwc):
        b = io.BytesIO(); Image.fromarray(im).save(b, format='JPEG', quality=q); b.seek(0)
        out[i] = np.asarray(Image.open(b).convert('RGB'))
    return out

sig = lambda z: 1 / (1 + np.exp(-np.clip(z, -30, 30)))
RESULTS = {}

# %% md d1
### D1 — O1 có đứng không: student phát hiện SBI nhờ *viền blending* hay nhờ *artefact của biến đổi nguồn*?
Mọi biến thể dùng **cùng các giá trị ngẫu nhiên** cho mỗi frame thật của FF++ val, chỉ bật/tắt thành phần. `Global_*` thay **toàn ảnh** bằng ảnh nguồn đã biến đổi, không có viền blending. Mỗi biến thể chấm hai lần: nguyên bản và **cả thật lẫn giả cùng nén JPEG Q75** (loại bỏ chênh lệch nén giữa hai lớp). Metric: AUROC video (8 frame) thật vs biến thể.

# %% code d1
VAL_ROWS = SEL['val']
VAL_X, VAL_LM = read_rows('FFpp_val', VAL_ROWS, CFG['train_size'], True)
REAL_V = [i for i, r in enumerate(VAL_ROWS) if r['label'] == 0]

# Kiểm tra tái tạo: SBI val (bank biến thể 0) dựng lại phải cho logit teacher khớp cache của eval.
vsbi = np.stack([bank_sbi(VAL_X[i], VAL_LM[i], VAL_ROWS[i]['member'], 0) for i in REAL_V])
cached = T_OUT['val'][0].numpy()[len(VAL_ROWS):]
probe = teacher_logits(vsbi[:128])
REPRO = dict(teacher_corr=float(np.corrcoef(probe, cached[:128])[0, 1]), teacher_max_abs=float(np.abs(probe - cached[:128]).max()))
print('Tái tạo SBI val so với cache eval:', REPRO)
assert REPRO['teacher_corr'] > 0.999, 'SBI tái tạo không khớp bank của eval — dừng, đừng diễn giải D1–D3'

VARIANTS = {
    'SBI':              dict(),
    'SBI_noColor':      dict(color=False),
    'SBI_colorOnly':    dict(freq=False, geom=False),
    'SBI_geomOnly':     dict(color=False, freq=False),
    'Global_full':      dict(blend=False),
    'Global_colorOnly': dict(blend=False, freq=False, geom=False),
    'Global_noColor':   dict(blend=False, color=False),
}
real_x = VAL_X[REAL_V]; real_vid = [VAL_ROWS[i]['video'] for i in REAL_V]
real_scores = {'raw': all_logits(real_x), 'jpeg75': all_logits(jpeg_np(real_x, DCFG['d1_jpeg_q']))}

def video_auc(real_z, fake_z, real_ids):
    rv = pd.Series(sig(real_z)).groupby(real_ids).mean(); fv = pd.Series(sig(fake_z)).groupby(real_ids).mean()
    return auc(np.r_[np.zeros(len(rv)), np.ones(len(fv))], np.r_[rv.to_numpy(), fv.to_numpy()])

rows = []
for name, kw in VARIANTS.items():
    fake = np.stack([self_blend(VAL_X[i], VAL_LM[i], np.random.default_rng(int(digest([DCFG['d1_seed'], VAL_ROWS[i]['member']])[:15], 16)), **kw)[0]
                     for i in tqdm(REAL_V, desc=name, mininterval=10)])
    for comp, fx in (('raw', fake), ('jpeg75', jpeg_np(fake, DCFG['d1_jpeg_q']))):
        fz = all_logits(fx)
        for m in fz:
            rows.append(dict(variant=name, compression=comp, model=m,
                             video_auc=video_auc(real_scores[comp][m], fz[m], real_vid),
                             frame_auc=auc(np.r_[np.zeros(len(fz[m])), np.ones(len(fz[m]))], np.r_[real_scores[comp][m], fz[m]])))
D1 = pd.DataFrame(rows)
D1_T = D1.pivot_table(index=['variant', 'compression'], columns='model', values='video_auc')[MODEL_ARMS + ['GenD']]
display((D1_T * 100).round(1))
e0 = lambda v, c='jpeg75': float(D1_T.loc[(v, c), 'E0'])
if e0('SBI') >= DCFG['o1_sbi_min'] and e0('Global_full') <= DCFG['o1_global_max']:
    O1 = 'ĐỨNG: E0 nhận ra SBI ngay cả khi nén cân bằng, nhưng không nhận ra biến đổi nguồn khi không có viền blending'
elif e0('Global_full') >= DCFG['o1_global_artefact']:
    O1 = 'BÁC BỎ: E0 phát hiện chính biến đổi nguồn (không cần viền blending) -> SBI hiện tại mang artefact màu/tần số'
else:
    O1 = 'CHƯA KẾT LUẬN: tín hiệu lẫn giữa viền blending và artefact biến đổi nguồn'
RESULTS['D1'] = dict(O1=O1, E0_SBI_jpeg=e0('SBI'), E0_SBI_raw=e0('SBI', 'raw'), E0_Global_full_jpeg=e0('Global_full'),
                     E0_Global_colorOnly_jpeg=e0('Global_colorOnly'), E0_SBI_noColor_jpeg=e0('SBI_noColor'), repro=REPRO)
print('O1 ->', O1)

# %% md d2
### D2 — KD thực sự đẩy student đi đâu?
Trên một tập con train cố định (120 video thật + 30 video/phương pháp, 8 frame, kèm **đúng 4 biến thể SBI** của bank), với logit teacher đã cache và logit student (checkpoint best, view sạch). Với mỗi mẫu: gradient KD theo logit student `T·(σ(s/T) − σ(t/T))` (chỉ khi cổng c = 1) và gradient BCE `σ(s) − y`. **Cùng dấu** = KD đẩy theo nhãn (≈ lặp lại nhãn); **ngược dấu** = KD kéo student khỏi độ tự tin quá mức (làm mềm). Chia theo loại mẫu × bin xác suất student cho nhãn đúng.

# %% code d2
TR = SEL['train']; POS = {r['member']: i for i, r in enumerate(TR)}
RANK = {i: k for k, i in enumerate([i for i, r in enumerate(TR) if r['label'] == 0])}
n_real, n_fake = DCFG['train_subset']
SUB = pick_videos(TR, {'youtube': n_real, **{m: n_fake for m in METHODS}}, random.Random(int(digest(['diag', CFG['seed']])[:15], 16)))
SX, SLM = read_rows('FFpp_train', SUB, CFG['train_size'], True)
xs, idx, kind, meth = [SX], [POS[r['member']] for r in SUB], [KIND_REAL if r['label'] == 0 else KIND_FF for r in SUB], [r['method'] for r in SUB]
for j, r in enumerate(SUB):
    if r['label'] == 0:
        for b in range(CFG['sbi_bank']):
            xs.append(bank_sbi(SX[j], SLM[j], r['member'], b)[None])
            idx.append(len(TR) + RANK[POS[r['member']]] * CFG['sbi_bank'] + b); kind.append(KIND_SBI); meth.append('SBI')
DX = np.concatenate(xs); DIDX = np.asarray(idx); DKIND = np.asarray(kind); DMETH = np.asarray(meth)
DY = (DKIND != KIND_REAL).astype(np.float32)
DT = T_OUT['train'][0].numpy()[DIDX]
chk = teacher_logits(DX[DKIND == KIND_SBI][:128])
REPRO_TR = float(np.corrcoef(chk, DT[DKIND == KIND_SBI][:128])[0, 1])
print('Tái tạo SBI train so với cache eval: corr =', round(REPRO_TR, 5))
assert REPRO_TR > 0.999, 'SBI train tái tạo không khớp bank — dừng'

T_, tau = CFG['loss']['T'], CFG['loss']['tau']
DS = {a: logits_of(m, DX) for a, m in MODELS.items()}
BINS = [0, 0.5, 0.9, 0.99, 1.0001]; BIN_NAMES = ['sai (<.5)', '.5–.9', '.9–.99', '≥.99']
sgnY = 2 * DY - 1
C = (DT * sgnY >= math.log(tau / (1 - tau))).astype(float)
rows = []; SOFT = {}
for a, s in DS.items():
    p_true = np.where(DY > 0.5, sig(s), 1 - sig(s))
    g_kd = T_ * (sig(s / T_) - sig(DT / T_)) * C
    g_bce = sig(s) - DY
    same = np.sign(g_kd) == np.sign(g_bce)
    mass = np.abs(g_kd); tot = mass.sum()
    SOFT[a] = float(mass[~same & (C > 0)].sum() / max(tot, 1e-12))
    b = np.digitize(p_true, BINS) - 1
    for mt in ['youtube', *METHODS, 'SBI']:
        for k, bn in enumerate(BIN_NAMES):
            sel = (DMETH == mt) & (b == k)
            if sel.any():
                rows.append(dict(model=a, kind=mt, p_true_bin=bn, n=int(sel.sum()), gate_c=float(C[sel].mean()),
                                 kd_mass_share=float(mass[sel].sum() / max(tot, 1e-12)),
                                 kd_same_dir_as_label=float(same[sel & (C > 0)].mean()) if (sel & (C > 0)).any() else np.nan))
D2 = pd.DataFrame(rows)
display(D2[D2.model.isin(['KD', 'SBI+KD', 'BAKD'])].pivot_table(index=['kind', 'p_true_bin'], columns='model',
        values='kd_mass_share').mul(100).round(1))
print('Tỉ lệ khối lượng gradient KD theo hướng LÀM MỀM (ngược nhãn), theo checkpoint:', {k: round(v, 3) for k, v in SOFT.items()})
KD_MECH = ('KD chủ yếu LÀM MỀM trên mẫu dễ -> dồn KD vào mẫu khó (HT) đi ngược cơ chế đang có ích'
           if np.mean([SOFT[a] for a in ('KD', 'SBI+KD', 'BAKD')]) > DCFG['softening_rule']
           else 'KD chủ yếu ĐẨY THEO NHÃN -> KD nhị phân phần lớn lặp lại nhãn')
RESULTS['D2'] = dict(softening_share=SOFT, mechanism=KD_MECH)
print('->', KD_MECH)

# %% md d3
### D3 — "Khoảng trống dạy được": teacher đúng & tự tin (c = 1) trong khi student sai
Nếu tỉ lệ này < 2 % thì mọi biến thể cổng KD dựa trên độ khó (HT và họ hàng) không có gì để tập trung vào — dừng hướng đó.

# %% code d3
VS = np.stack([bank_sbi(VAL_X[i], VAL_LM[i], VAL_ROWS[i]['member'], 0) for i in REAL_V])   # = SBI val của eval
VX_ALL = np.concatenate([VAL_X, VS])
VY = np.r_[np.array([r['label'] for r in VAL_ROWS], np.float32), np.ones(len(VS), np.float32)]
VMETH = np.r_[np.array([r['method'] for r in VAL_ROWS]), np.array(['SBI'] * len(VS))]
VT = T_OUT['val'][0].numpy()
rows = []
for split, X_, Y_, M_, T__ in (('train_sub', DX, DY, DMETH, DT), ('val', VX_ALL, VY, VMETH, VT)):
    Cs = (T__ * (2 * Y_ - 1) >= math.log(tau / (1 - tau)))
    for a, m in MODELS.items():
        s = DS[a] if split == 'train_sub' else logits_of(m, X_)
        wrong = np.where(Y_ > 0.5, s < 0, s >= 0)
        for mt in ['ALL', 'youtube', *METHODS, 'SBI']:
            sel = np.ones(len(Y_), bool) if mt == 'ALL' else (M_ == mt)
            rows.append(dict(split=split, model=a, kind=mt, n=int(sel.sum()), student_err=float(wrong[sel].mean()),
                             teachable=float((Cs & wrong)[sel].mean()), teacher_wrong=float((~Cs & wrong)[sel].mean())))
D3 = pd.DataFrame(rows)
display(D3.pivot_table(index=['split', 'kind'], columns='model', values='teachable').mul(100).round(2))
TEACH = float(D3.query("split=='val' and kind=='ALL' and model=='BAKD'").teachable.iloc[0])
RESULTS['D3'] = dict(teachable_val_BAKD=TEACH, teachable_val_E0=float(D3.query("split=='val' and kind=='ALL' and model=='E0'").teachable.iloc[0]),
                     verdict='DỪNG các biến thể cổng theo độ khó' if TEACH < DCFG['teachable_rule'] else 'Còn khoảng trống để cổng theo độ khó khai thác')
print('->', RESULTS['D3'])

# %% md d4
### D4 — Khoảng trống teacher–student trên dữ liệu ngoài miền (cấp video)
Tập con: Celeb-DFv2 đủ 518 video, DFDCP đủ 654, DFDC 800 (phân tầng theo nhãn), 8 frame/video. Ngưỡng mỗi mô hình đặt tại EER **của chính nó trên tập đó** (dùng nhãn — chỉ mô tả, không phải đánh giá). Câu hỏi: student sai ở đâu mà teacher đúng, và phần đó lớn cỡ nào so với khoảng cách tới mức sàn.

# %% code d4
if RUN_D4:
    rows = []
    for ds, cap in DCFG['d4_caps'].items():
        rr = SEL[ds]
        if cap is not None:
            rr = pick_videos([dict(r, _lab=r['label']) for r in rr], {0: cap[0], 1: cap[1]},
                             random.Random(int(digest([DCFG['d4_seed'], ds])[:15], 16)), '_lab')
        rr = even_frames(rr, DCFG['d4_frames'])
        # Đọc ngẫu nhiên hàng nghìn member qua Drive FUSE rất chậm: chép ZIP về /content nếu đủ đĩa
        # (stage_zip tự lùi về đọc Drive khi thiếu chỗ), đọc tuần tự, rồi xoá ngay.
        X4 = np.zeros((len(rr), CFG['test_size'], CFG['test_size'], 3), np.uint8)
        for i, arr, _ in tqdm(decoded(stage_zip(ds), rr, CFG['test_size'], False), total=len(rr), desc=f'read {ds}', mininterval=10):
            X4[i] = arr
        release_zip(ds)
        Z = all_logits(X4); del X4
        vids = pd.DataFrame(rr)[['video', 'label']].assign(**{k: sig(v) for k, v in Z.items()}).groupby(['video', 'label'], as_index=False).mean()
        y = vids.label.to_numpy()
        def correct(col):
            from sklearn.metrics import roc_curve
            fpr, tpr, thr = roc_curve(y, vids[col]); t = thr[int(np.nanargmin(np.abs(fpr - (1 - tpr))))]
            return (vids[col].to_numpy() >= t) == (y == 1)
        tc = correct('GenD')
        for a in MODEL_ARMS:
            sc = correct(a)
            rows.append(dict(dataset=ds, model=a, videos=len(vids), student_auc=auc(y, vids[a]), teacher_auc=auc(y, vids['GenD']),
                             student_wrong_teacher_right=float((~sc & tc).mean()), both_wrong=float((~sc & ~tc).mean()),
                             student_right_teacher_wrong=float((sc & ~tc).mean())))
    D4 = pd.DataFrame(rows)
    display(D4.round(3))
    RESULTS['D4'] = D4.groupby('dataset')[['teacher_auc', 'student_auc', 'student_wrong_teacher_right', 'both_wrong']].mean().round(4).to_dict()

# %% md d5
### D5 — Có gì để chưng cất nếu teacher nhìn *cùng ảnh* với student? (kiểm tra trước cho KD "consistent / function matching")
Không train. Đo mức bất đồng teacher–student `T²·KL_Bern(t‖s)` (đúng tín hiệu KD) khi **cả hai nhìn cùng một ảnh uint8 224 px** trong các điều kiện: FF++ sạch (mốc), augmentation như lúc train, augmentation mạnh (downscale + blur + JPEG Q20–60), mixup bất kỳ và mixup thật×giả (không nhãn), tuỳ chọn FFHQ suy giảm mạnh (mặt thật không nhãn), và mốc tham chiếu ngoài miền (Celeb-DFv2, DFDCP; ảnh sạch). Checkpoint: E0 và KD (teacher cache).

**Quy tắc định trước.** Một điều kiện "có tín hiệu" nếu với E0: KD-signal ≥ 3× mức FF++ sạch **và** ≥ 0,5× mức ngoài miền, và (nếu có nhãn) teacher vẫn đáng tin: AUROC ≥ 0,90. Không điều kiện nào đạt ⇒ bỏ hướng consistent-KD. Có ⇒ điều kiện mạnh nhất gợi ý cách dựng nhánh (a: cùng view; b: + mixup; c: + transfer set).

# %% code d5
D5CFG = dict(subset=(60, 15), frames=4, seed=21, ffhq_n=600, ffhq_center=0.6, ood_ref={'CelebDFv2': 60, 'DFDCP': 60},
             ood_frames=4, rule_ratio_clean=3.0, rule_ratio_ood=0.5, rule_teacher_auc=0.90)
USE_FFHQ = False      # bật nếu đồng ý dùng newResearch/ffhq-dataset (ảnh mặt thật, không nhãn) làm transfer set
D5_MODELS = ['E0', 'KD']
T5 = CFG['loss']['T']
from PIL import ImageFilter
r5 = np.random.default_rng(D5CFG['seed'])
sub5 = even_frames(pick_videos(SEL['train'], {'youtube': D5CFG['subset'][0], **{m: D5CFG['subset'][1] for m in METHODS}},
                               random.Random(D5CFG['seed'])), D5CFG['frames'])
X5, _ = read_rows('FFpp_train', sub5, CFG['train_size'], False)
Y5 = np.array([r['label'] for r in sub5], np.float32)

def pil_jpeg(p, q):
    b = io.BytesIO(); p.save(b, format='JPEG', quality=int(q)); b.seek(0)
    return Image.open(b).convert('RGB')

def view224(im, rng=None, mode='clean'):
    p = Image.fromarray(im)
    if mode == 'clean':
        return np.asarray(p.resize((224, 224), Image.BILINEAR))
    S = im.shape[0]; c = int(round(S * rng.uniform(*CFG['crop_scale']))); x0, y0 = rng.integers(0, S - c + 1, 2)
    p = p.crop((int(x0), int(y0), int(x0) + c, int(y0) + c))
    if rng.random() < 0.5:
        p = p.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    p = p.resize((224, 224), Image.BILINEAR)
    if mode == 'strong':
        f = rng.uniform(0.35, 0.7)
        p = p.resize((int(224 * f), int(224 * f)), Image.BILINEAR).resize((224, 224), Image.BILINEAR)
        p = pil_jpeg(p.filter(ImageFilter.GaussianBlur(rng.uniform(0, 1.2))), rng.integers(20, 61))
    elif rng.random() < CFG['jpeg_p']:
        p = pil_jpeg(p, rng.integers(CFG['jpeg_q'][0], CFG['jpeg_q'][1] + 1))
    return np.asarray(p)

clean5 =np.stack([view224(im) for im in X5])
COND = {'FF_clean': (clean5, Y5),
        'FF_aug_train': (np.stack([view224(im, r5, 'train') for im in X5]), Y5),
        'FF_aug_strong': (np.stack([view224(im, r5, 'strong') for im in X5]), Y5)}
lam = r5.uniform(0, 1, len(X5))[:, None, None, None]
j = r5.permutation(len(X5))
COND['FF_mixup'] = (np.clip(np.rint(lam * clean5 + (1 - lam) * clean5[j]), 0, 255).astype(np.uint8), None)
ri, fi = np.flatnonzero(Y5 == 0), np.flatnonzero(Y5 == 1)
pr, pf = r5.choice(ri, len(X5)), r5.choice(fi, len(X5))
COND['FF_mixup_realfake'] = (np.clip(np.rint(lam * clean5[pr] + (1 - lam) * clean5[pf]), 0, 255).astype(np.uint8), None)
if USE_FFHQ:
    ffdir = ROOT/'ffhq-dataset/images1024x1024'
    files = [f for d in sorted(p for p in ffdir.iterdir() if p.is_dir())[:2] for f in sorted(d.glob('*.png'))][:D5CFG['ffhq_n']]
    ims = []
    for f in tqdm(files, desc='FFHQ', mininterval=10):
        with Image.open(f) as im:
            im = im.convert('RGB'); w, h = im.size; c = int(min(w, h) * D5CFG['ffhq_center'])
            ims.append(np.asarray(im.crop(((w - c) // 2, (h - c) // 2, (w + c) // 2, (h + c) // 2)).resize((256, 256), Image.BILINEAR)))
    COND['FFHQ_strong'] = (np.stack([view224(im, r5, 'strong') for im in ims]), np.zeros(len(ims), np.float32))
for ds, nv in D5CFG['ood_ref'].items():
    rr = even_frames(pick_videos([dict(r, _lab=r['label']) for r in SEL[ds]], {0: nv // 2, 1: nv - nv // 2},
                                 random.Random(int(digest([D5CFG['seed'], ds])[:15], 16)), '_lab'), D5CFG['ood_frames'])
    xo, _ = read_rows(ds, rr, CFG['test_size'], False)
    COND[f'OOD_{ds}'] = (xo, np.array([r['label'] for r in rr], np.float32))

def kd_signal(t, s):
    pt, ps = np.clip(sig(t / T5), 1e-6, 1 - 1e-6), np.clip(sig(s / T5), 1e-6, 1 - 1e-6)
    return T5 ** 2 * (pt * np.log(pt / ps) + (1 - pt) * np.log((1 - pt) / (1 - ps)))

rows = []
for name, (x, y) in COND.items():
    t = teacher_logits(x)
    for a in D5_MODELS:
        s = logits_of(MODELS[a], x)
        both = y is not None and len(np.unique(y)) == 2
        rows.append(dict(condition=name, model=a, n=len(x), kd_signal=float(kd_signal(t, s).mean()),
                         abs_prob_gap=float(np.abs(sig(t) - sig(s)).mean()), sign_disagree=float(np.mean((t > 0) != (s > 0))),
                         teacher_conf=float(np.mean(np.abs(sig(t) - 0.5) * 2)),
                         teacher_auc=auc(y, t) if both else np.nan, student_auc=auc(y, s) if both else np.nan,
                         teacher_fake_rate=float(np.mean(t > 0))))
D5 = pd.DataFrame(rows)
display(D5.round(4))
e0 = D5[D5.model == 'E0'].set_index('condition')
base = e0.loc['FF_clean', 'kd_signal']; ood = e0.loc[[c for c in e0.index if c.startswith('OOD_')], 'kd_signal'].mean()
ok = []
for c in [c for c in e0.index if c not in ('FF_clean', 'FF_aug_train') and not c.startswith('OOD_')]:
    r = e0.loc[c]
    if (r.kd_signal >= D5CFG['rule_ratio_clean'] * base and r.kd_signal >= D5CFG['rule_ratio_ood'] * ood
            and (np.isnan(r.teacher_auc) or r.teacher_auc >= D5CFG['rule_teacher_auc'])):
        ok.append(c)
RESULTS['D5'] = dict(kd_signal_E0=e0.kd_signal.round(5).to_dict(), clean=float(base), ood_ref=float(ood),
                     ratio_vs_clean={c: float(e0.loc[c, 'kd_signal'] / base) for c in e0.index},
                     ratio_vs_ood={c: float(e0.loc[c, 'kd_signal'] / ood) for c in e0.index},
                     conditions_with_signal=ok, use_ffhq=USE_FFHQ,
                     verdict=('CÓ tín hiệu để chưng cất ở: ' + ', '.join(ok)) if ok else
                             'KHÔNG điều kiện nào đạt -> bỏ hướng consistent-KD (teacher nhìn cùng ảnh không mang thêm tín hiệu)')
out5 = DIAG/CODE_SIG[:12]; out5.mkdir(parents=True, exist_ok=True)
D5.to_csv(out5/'d5_disagreement.csv', index=False); atomic_json(out5/'d5.json', dict(result=RESULTS['D5'], cfg=D5CFG, env=ENV))
print(json.dumps(RESULTS['D5'], indent=1, ensure_ascii=False))
print('Đầu ra:', out5)

# %% md summary
### Tổng hợp và lưu
Kết quả lưu ở `newResearch/work/BAKD_diag/<sig>/` và MLflow experiment `BAKD-diag` (đồng bộ về `BAKD_diag/mlflow`).

# %% code summary
out = DIAG/CODE_SIG[:12]; out.mkdir(parents=True, exist_ok=True)
D1.to_csv(out/'d1_sbi_components.csv', index=False); D2.to_csv(out/'d2_kd_direction.csv', index=False)
D3.to_csv(out/'d3_teachable_gap.csv', index=False)
if RUN_D4:
    D4.to_csv(out/'d4_ood_gap.csv', index=False)
if 'D5' in globals():
    D5.to_csv(out/'d5_disagreement.csv', index=False)
atomic_json(out/'diagnosis.json', dict(results=RESULTS, rules=DCFG, code_sig=CODE_SIG, env=ENV))
print(json.dumps(RESULTS, indent=1, ensure_ascii=False, default=str))

MLD = LOCAL/'mlflow_diag'
if (DIAG/'mlflow/mlflow.db').is_file() and not (MLD/'mlflow.db').is_file():
    shutil.copytree(DIAG/'mlflow', MLD, dirs_exist_ok=True)
MLD.mkdir(parents=True, exist_ok=True)
mlflow.set_tracking_uri(f'sqlite:///{MLD/"mlflow.db"}')
if mlflow.get_experiment_by_name('BAKD-diag') is None:
    mlflow.create_experiment('BAKD-diag', artifact_location=(MLD/'mlartifacts').as_uri())
mlflow.set_experiment('BAKD-diag')
with mlflow.start_run(run_name=f'diag-{CODE_SIG[:8]}'):
    mlflow.log_params({k: str(v) for k, v in DCFG.items()})
    mlflow.set_tags(dict(eval_code_sig=CODE_SIG, O1=RESULTS['D1']['O1'][:250], kd=RESULTS['D2']['mechanism'][:250]))
    mlflow.log_metrics({re.sub(r'[^\w\-.:/ ]', '_', f'd1/{k}'): float(v) for k, v in RESULTS['D1'].items() if isinstance(v, float)})
    mlflow.log_metrics({re.sub(r'[^\w\-.:/ ]', '_', f'd2/softening/{k}'): v for k, v in RESULTS['D2']['softening_share'].items()})
    mlflow.log_metrics({'d3/teachable_val_BAKD': RESULTS['D3']['teachable_val_BAKD'], 'd3/teachable_val_E0': RESULTS['D3']['teachable_val_E0']})
    mlflow.log_artifacts(str(out), 'diagnosis')
shutil.copytree(MLD, DIAG/'mlflow', dirs_exist_ok=True)
print('Đầu ra:', out)
