# Dán TOÀN BỘ nội dung này thay cho ô /debug (mục 7) trong phiên Colab đang chạy, rồi chạy lại ô đó.
# Không cần chạy lại các ô trước: SCORE, VAL, TRAIN, proc... vẫn còn trong bộ nhớ.

if RUN_DEBUG_CHECKS:
    import matplotlib.pyplot as plt
    real_i = np.flatnonzero(TRAIN['kind'] == KIND_REAL)[:4]
    sbi_i = [int(np.flatnonzero((TRAIN['meta'].parent.to_numpy() == i) & (TRAIN['kind'] == KIND_SBI))[0]) for i in real_i]
    fig, ax = plt.subplots(3, 4, figsize=(12, 9))
    for j, (r, s) in enumerate(zip(real_i, sbi_i)):
        a, b = TRAIN['x'][r].transpose(1, 2, 0), TRAIN['x'][s].transpose(1, 2, 0)
        ax[0, j].imshow(a); ax[1, j].imshow(b); ax[2, j].imshow(np.abs(a.astype(int) - b.astype(int)).sum(-1), cmap='magma')
        for k in range(3):
            ax[k, j].axis('off')
    ax[0, 0].set_title('real'); ax[1, 0].set_title('SBI'); ax[2, 0].set_title('|real − SBI|')
    plt.tight_layout(); fig.savefig(LOCAL/'sbi_gallery.png', dpi=80); plt.show()

    if SCORE is None:
        SCORE = load_teacher()
    proc = CLIPImageProcessor.from_pretrained(TCFG['clip_id'], revision=TCFG['clip_revision'], cache_dir=LOCAL/'hf')
    # Mẫu phân tầng real / FF / SBI (64 mỗi loại) và so với đúng logit đã cache dùng khi train.
    # (Bản trước lấy 32 frame đầu val = vài video cùng loại -> logit dải hẹp -> Pearson thấp giả tạo.)
    rng_dbg = np.random.default_rng(0)
    pick = np.sort(np.concatenate([rng_dbg.choice(np.flatnonzero(VAL['kind'] == k), min(64, int((VAL['kind'] == k).sum())),
                                                  replace=False) for k in (KIND_REAL, KIND_FF, KIND_SBI)]))
    sample = np.ascontiguousarray(VAL['x'][pick]); ref = []
    for i in range(0, len(sample), 32):
        with torch.inference_mode(), torch.autocast('cuda', dtype=torch.float16):
            pix = proc(images=list(sample[i:i + 32].transpose(0, 2, 3, 1)), return_tensors='pt')['pixel_values'].to(DEVICE)
            r = SCORE.head(F.normalize(SCORE.vision(pixel_values=pix).pooler_output.float(), dim=1)).float()
        ref.append((r[:, 1] - r[:, 0]).cpu().numpy())
    ref = np.concatenate(ref); gpu = VAL['t_logit'].numpy()[pick]; yk = VAL['y'][pick]
    corr = float(np.corrcoef(ref, gpu)[0, 1]); rel = float(np.abs(ref - gpu).mean() / ref.std())
    auc_ref, auc_gpu = auc(yk, ref), auc(yk, gpu)
    tau_logit = math.log(CFG['loss']['tau'] / (1 - CFG['loss']['tau'])); sgn = 2 * yk - 1
    gate_agree = float(np.mean((ref * sgn >= tau_logit) == (gpu * sgn >= tau_logit)))
    print(f'(b) teacher GPU vs CLIPImageProcessor trên {len(pick)} frame phân tầng: corr={corr:.4f}, '
          f'|Δ|/std={rel:.3f}, AUROC {auc_ref:.4f} vs {auc_gpu:.4f}, cổng c(x) trùng {gate_agree:.3f}')
    assert (corr > 0.98 and rel < 0.15 and abs(auc_ref - auc_gpu) < 0.01 and gate_agree > 0.95) or SMOKE, \
        'Tiền xử lý teacher lệch thật: dừng và gửi dòng (b)'

    vf = VAL['kind'] != KIND_SBI
    t_val = auc(VAL['y'][vf], VAL['t_logit'].numpy()[vf])
    print(f'(c) teacher FF++ val frame AUROC = {t_val:.3f}')
    assert t_val > 0.9 or SMOKE, 'Teacher yếu bất thường trên FF++ val'

    model = Student(CFG['seed']).to(DEVICE).to(memory_format=torch.channels_last)
    idx = np.sort(np.r_[np.flatnonzero(TRAIN['kind'] == KIND_REAL)[:16], np.flatnonzero(TRAIN['kind'] == KIND_FF)[:8],
                        np.flatnonzero(TRAIN['kind'] == KIND_SBI)[:8]])
    x = gpu_view(np.ascontiguousarray(TRAIN['x'][idx]), False); y = torch.from_numpy(TRAIN['y'][idx]).to(DEVICE)
    kind = torch.from_numpy(TRAIN['kind'][idx]).to(DEVICE)
    tl, tf = TRAIN['t_logit'][idx].to(DEVICE), TRAIN['t_feat'][idx].to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3); cfg = dict(ARMS.get('BAKD', ARMS[list(ARMS)[-1]]), **CFG['loss'])
    model.train(); first = None
    for it in range(80):
        with torch.autocast('cuda', dtype=AMP_DTYPE):
            s, pj = model(x)
        loss, parts = bakd_loss(s.float(), pj.float(), y, tl, tf, kind, cfg)
        first = float(parts['bce']) if first is None else first
        opt.zero_grad(); loss.backward(); opt.step()
        assert torch.isfinite(loss), f'NaN ở bước {it}'
    g = kd_gate(tl, y, kind, 'cw', cfg['tau'], cfg['lam_sbi'])
    print(f'(d,e) BCE đầu={first:.3f} -> cuối={float(parts["bce"]):.4f} | kd={float(parts["kd"]):.4f} | gate theo loại:',
          {n: round(float(g[kind == k].mean()), 3) for n, k in (('real', 0), ('ff', 1), ('sbi', 2))})
    assert abs(first - math.log(2)) < 0.05, 'BCE bước đầu khác ln2: head không khởi tạo 0?'
    assert float(parts['bce']) < 0.1, 'Không overfit được 32 ảnh: kiểm tra nhãn/augmentation/lr'
    with mlflow.start_run(run_id=PARENT_ID):
        mlflow.log_artifact(str(LOCAL/'sbi_gallery.png'), 'debug')
        mlflow.log_metrics({'debug/teacher_preproc_corr': corr, 'debug/teacher_val_ff_auc': t_val})
    del model, opt; torch.cuda.empty_cache()
if SCORE is not None and not TEACHER_ON_TEST:
    del SCORE; SCORE = None; gc.collect(); torch.cuda.empty_cache()
