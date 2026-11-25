# BAKD pilot — kiểm thử nhanh hiệu quả Blending-Aware Knowledge Distillation

**Mục tiêu.** Kiểm tra *có tín hiệu* hay không (go/no-go) trước khi chạy đầy đủ 2×2 × 3 seed × 40–60 epoch: liệu (i) teacher GenD-CLIP thực sự là "blending searcher" (tiền đề của cổng w(x)), (ii) SBI và KD mỗi thứ có đóng góp trên MobileNetV4-Conv-Small, và (iii) cổng nhận biết blending `g = c·w` không kém KD đồng đều trên mẫu SBI. Đây **không** phải kết quả để báo cáo trong bài.

**Thiết kế (5 nhánh, cùng khởi tạo ImageNet, cùng dữ liệu, cùng số epoch).**

| Nhánh | SBI | KD | Cổng |
|---|---|---|---|
| E0 | – | – | – |
| SBI | ✓ | – | – |
| KD | – | ✓ | c(x) |
| SBI+KD | ✓ | ✓ | c(x) (λ_sbi = 1, KD đồng đều trên SBI) |
| **BAKD** | ✓ | ✓ | c(x)·w(x), λ_sbi = 0.25 |

E0/SBI/KD/SBI+KD là thiết kế giai thừa 2×2; BAKD so với SBI+KD cô lập đúng hiệu ứng của cổng w(x).

**Rút gọn để tiết kiệm thời gian (khác với protocol đầy đủ).** FF++ c23 train: 200 video real + 50 video/phương pháp × 4 phương pháp, 4 frame/video; SBI bank cố định 2 biến thể/frame real (dùng biến thể `epoch mod 2`), không có SBI on-the-fly; 8 epoch, cosine, chọn **epoch cuối** (không chọn checkpoint theo test hay validation). Test: 8 frame/video; FF++ test 200 video, Celeb-DFv2 518 video (đủ), DFDC 800 video (phân tầng theo nhãn, seed dữ liệu cố định), DFDCP 654 video (đủ). Ảnh lưu sẵn 256 px (train/val) và 224 px (test) trong RAM/đĩa cục bộ; augmentation chạy trên GPU (crop-resize + lật qua `affine_grid`), JPEG Q40–100 p = 0.3 trên CPU. Teacher chạy một lần (fp16) rồi cache logit + CLS (L2-normalised); student thấy view đã augment, teacher thấy ảnh sạch — đây là xấp xỉ có chủ đích.

**SBI.** Tái hiện ý tưởng SBI (không phải code chính thức): mặt nạ convex hull landmark 81/68 điểm của DeepfakeBench, co giãn ngẫu nhiên, erode/dilate, Gaussian blur, tỉ lệ blend ∈ {0.25, 0.5, 0.75, 1, 1, 1}; ảnh nguồn được biến đổi màu, tần số (down-up/unsharp) và lệch hình học ±3 %, ±5 % scale.

**Hàm mất mát.** `L = BCE(pos_weight = n_real/n_fake) + α·mean(g·T²·KL_Bern) + β·mean(g·(1 − cos(P(f_s), f_t)))`, α = 1, β = 0.5, T = 2, τ = 0.7. P là Linear(1280→1024) chỉ dùng khi train; số tham số suy luận không đổi. Trung bình chia cho cả batch, nên cổng giảm (không chuẩn hoá lại) tín hiệu chưng cất.

**Quy tắc quyết định của pilot (định trước, ngưỡng thực dụng, không phải kiểm định).**
1. *Sanity*: mọi nhánh có AUROC video FF++ test ≥ 0.80; không có NaN.
2. *Tiền đề teacher*: AUROC teacher (real vs SBI, train bank) ≥ 0.90. Nếu < 0.90, lập luận "blending searcher" không đứng cho GenD-CLIP và cổng w(x) mất cơ sở.
3. *SBI có ích*: SBI − E0 trên Celeb-DFv2 ≥ +2 điểm %.
4. *KD có ích*: KD − E0 trên DFDC ≥ +1 điểm %.
5. *Cổng*: BAKD − (SBI+KD) trên trung bình 3-OOD ≥ 0 (không kém). Dương rõ (CI 95 % bootstrap > 0) ở một tập là tín hiệu mạnh.

GO cho bản chạy đầy đủ nếu 1, 2 đạt và ít nhất 2 trong 3 điều kiện 3–5 đạt. Một seed chỉ cho tín hiệu; CI bootstrap theo video không mô tả biến thiên seed.

**Dữ liệu chỉ lấy từ Drive `newResearch`.** `rgb/{FaceForensics++,Celeb-DF-v2,DFDC,DFDCP}.zip` (ảnh + landmark `.npy`), `work/baseline_JPEGaug_CSS/manifests/*` (manifest và split đã khoá) và `work/baseline_JPEGaug_CSS/initialization/seed_42/imagenet.pt` (khởi tạo ImageNet). Ngoại lệ duy nhất là trọng số teacher GenD-CLIP tải từ Hugging Face, ghim revision và SHA-256, vì Drive không có bản dùng được.

**Sửa đổi v2 (2026-11-21, sau khi xem kết quả v1; ghi rõ là sửa sau dữ liệu).** Pilot v1 (seed 42, T4) không đạt sanity: AUROC video FF++ test 0.59–0.70 ở mọi nhánh, trong khi teacher đạt 0.972 trên cùng video. `history.csv` của E0 cho thấy lỗi huấn luyện chứ không phải tín hiệu về phương pháp: BCE epoch 1 = 3.82 (kỳ vọng ≈ 0.69), grad-norm tối đa ≈ 974, val AUROC FF dao động 0.48–0.66 trong khi train BCE giảm còn 0.31. Nguyên nhân: head 1 lớp mặc định của timm khởi tạo uniform(±1) trên 1280 đặc trưng (logit ban đầu std ≈ 29), cộng lr 5e-4 với warmup 25 bước, và chỉ ~200 bước tối ưu trên 1.600 frame. Kết quả v1 về hiệu ứng từng thành phần **không được dùng** để kết luận. Thay đổi trong v2: head khởi tạo 0; lr 2e-4, warmup 100 bước; toàn bộ ~720 video real FF++ train + 180 video/phương pháp giả, 4 frame/video; 12 epoch; RNG chọn tập con tách theo split (tập test con khác v1). Thêm log BCE/grad-norm ở bước 0 và số bước AMP bị bỏ. Quy tắc quyết định 1–5 giữ nguyên.

**Theo dõi.** MLflow (SQLite cục bộ, đồng bộ về `newResearch/work/BAKD_pilot/mlflow` sau mỗi nhánh): một parent run cho pilot, mỗi nhánh × seed là một nested run với params, metric theo epoch (loss từng phần, tỉ lệ cổng, lr, grad-norm, ảnh/giây, thời gian epoch, AUROC validation) và artifact (dự đoán, lịch sử, checkpoint cuối).
