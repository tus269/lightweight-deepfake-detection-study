# BAKD — notebook kiểm định hiệu quả (giao thức chuẩn, 1 seed, tiết kiệm GPU)

**Mục tiêu.** Đo hiệu quả của BAKD (Blending-Aware Knowledge Distillation) trên MobileNetV4-Conv-Small theo giao thức train/test chuẩn FF++ c23 → Celeb-DFv2 / DFDC / DFDCP, đủ để quyết định có đầu tư chạy 3–5 seed cho bài báo hay không. Bản này thay pilot rút gọn; kết quả pilot v1 không được dùng (lỗi khởi tạo head, xem `BAKD_pilot/protocol.md`).

**Thiết kế (5 nhánh, cùng khởi tạo ImageNet, cùng dữ liệu, cùng lịch huấn luyện).**

| Nhánh | SBI | KD | Cổng |
|---|---|---|---|
| E0 | – | – | – |
| SBI | ✓ | – | – |
| KD | – | ✓ | c(x) |
| SBI+KD | ✓ | ✓ | c(x), λ_sbi = 1 (KD đồng đều trên SBI) |
| **BAKD** | ✓ | ✓ | c(x)·w(x), λ_sbi = 0.25 |

E0/SBI/KD/SBI+KD là giai thừa 2×2; BAKD − (SBI+KD) cô lập hiệu ứng của cổng w(x).

**Dữ liệu (chỉ từ Drive `newResearch`).** Toàn bộ FF++ c23 train (719 real + 4 × ~719 fake) và val theo manifest/split đã khoá trong `work/baseline_JPEGaug_CSS/manifests`; **8 frame/video khi train** (quy ước SBI), 8 frame/video cho validation mỗi epoch, **32 frame/video khi test** (quy ước GenD/BlenD; dùng tất cả nếu video có < 32 frame). Test đủ cohort: FF++ test 700 video, Celeb-DFv2 518, DFDC 4.704, DFDCP 654. Ảnh và landmark từ `rgb/*.zip`; khởi tạo từ `initialization/seed_42/imagenet.pt`. Ngoại lệ duy nhất: trọng số GenD-CLIP tải từ Hugging Face, ghim revision + SHA-256.

**SBI.** Tái hiện ý tưởng SBI (không phải code chính thức): convex hull landmark 68/81 điểm, co giãn ngẫu nhiên, erode/dilate, Gaussian blur, tỉ lệ blend ∈ {0.25, 0.5, 0.75, 1, 1, 1}; nguồn biến đổi màu, tần số và lệch hình học nhỏ. Bank cố định **4 biến thể/frame real**, mỗi epoch dùng biến thể `epoch mod 4` (một ảnh SBI cho mỗi frame real mỗi epoch). Khác SBI gốc (sinh mới mỗi lần) để teacher chỉ cần chạy một lần.

**Huấn luyện.** 1 seed (42), 15 epoch, batch 64, AdamW lr 2e-4 (wd 0.05, không decay bias/norm), warmup 1 epoch rồi cosine về 0, clip grad 1.0, AMP (fp16 trên T4, bf16 trên Ampere+). Head khởi tạo 0. Augmentation: crop-resize ngẫu nhiên scale 0.8–1 + lật (GPU), JPEG Q40–100 p = 0.3 (CPU). BCE có `pos_weight = n_real/n_fake` theo epoch, như nhau ở mọi nhánh. Teacher GenD-CLIP đóng băng, chạy một lần (fp16) trên ảnh sạch để cache logit và CLS L2-normalised.

**Hàm mất mát.** `L = BCE + α·mean(g·T²·KL_Bern) + β·mean(g·(1 − cos(P(f_s), f_t)))`, α = 1, β = 0.5, T = 2, τ = 0.7, `c = 1[p_t(y|x) ≥ τ]`, `w = λ_sbi` trên SBI và 1 với mẫu khác. P: Linear 1280→1024, chỉ dùng khi train.

**Chọn checkpoint (định trước).** Epoch có AUROC video FF++ val (real vs FF fake) cao nhất; hoà chọn epoch sớm hơn. Epoch cuối cũng được chấm để báo độ nhạy. Không dùng nhãn test để chọn.

**Đánh giá.** Video-level = trung bình xác suất các frame (bảng chính); frame-level báo riêng. AUROC, AP, EER. So sánh ghép cặp bằng bootstrap phân tầng theo nhãn trên video (1.000 lần); với trung bình 3-OOD, mỗi tập được lấy mẫu lại độc lập. Hiệu năng: tham số suy luận, GMACs 224 px, độ trễ batch 1 trên GPU (AMP) và CPU (fp32, 1 luồng).

**Tiêu chí kiểm định (định trước).**
- H0 — tiền đề: AUROC teacher real vs SBI trên FF++ val ≥ 0.90.
- H1 — SBI có ích: SBI − E0 trên Celeb-DFv2, CI 95 % > 0.
- H2 — KD có ích: KD − E0 trên DFDC, CI 95 % > 0.
- H3 — cổng: BAKD − (SBI+KD) trên 3-OOD ≥ 0 (không kém); có ích nếu CI 95 % > 0.
- H4 — mục tiêu bài: BAKD video-level đạt mức sàn CDF 87 / DFDC 74 / DFDCP 84 / 3-OOD 82; mức chắc chắn 90 / 76 / 86 / 84.
- Sanity: AUROC video FF++ test ≥ 0.90 ở mọi nhánh.

**Giới hạn.** Một seed: CI bootstrap không phản ánh biến thiên giữa các seed. Kết quả dương tính cần lặp lại ≥ 3 seed trước khi đưa vào bài. Celeb-DFv2/DFDC/DFDCP đã được xem trong giai đoạn phát triển; DFD, WildDeepfake, DF40 để dành cho lần chạy held-out duy nhất.

**Nhánh DEG — sàng lọc cho bài phương pháp (thêm 2026-11-22, sau chẩn đoán D1–D5).** E0 + augmentation suy giảm mạnh, không teacher: với xác suất 0.5 mỗi ảnh train bị downscale-upscale (0.35–0.7), Gaussian blur (bán kính 0–1.2) và JPEG Q20–60, áp trước crop/lật trên GPU; ảnh còn lại dùng JPEG Q40–100 p = 0.3 như mọi nhánh. Thông số giống "augment mạnh" của D5, chọn trước, không chỉnh theo test. Lý do: D5 cho thấy nhánh KD bền hơn E0 khi ảnh suy giảm mạnh (AUROC 0.85 so với 0.78); DEG kiểm tra xem augmentation có cho được độ bền đó mà không cần teacher không. Chữ ký của 5 nhánh gốc giữ nguyên (`CODE_SIG` tính từ 5 nhánh gốc), DEG có chữ ký riêng gồm cấu hình suy giảm; bước đánh giá chỉ chấm thêm checkpoint còn thiếu và ghép vào file dự đoán cũ.
- *Quy tắc sàng lọc (seed 42, định trước):* đi tiếp sang nhiều seed nếu DEG − E0 trên 3-OOD ≥ +1.0 điểm, ít nhất 2/3 tập ngoài miền dương, FF++ test giảm ≤ 0.5 điểm và Celeb-DFv2 giảm ≤ 1.0 điểm. Không đạt ⇒ dừng DEG.

**Nhánh độ phân giải RES256 / RES320 (thêm 2026-11-22, sau khi khoá mục tiêu trong `targets_lightweight.md`).** E0 giữ nguyên mọi thứ, chỉ đổi kích thước ảnh vào mạng. Ảnh train/val vốn lưu 256 px; E0 thu nhỏ xuống 224. RES256 dùng thẳng 256 (kiểm giả thuyết: thu nhỏ làm mất chi tiết tần số cao); RES320 phóng 256 → 320 (kiểm: feature map lớn hơn có giúp khi không thêm chi tiết thật). Test giải mã ở kích thước của nhánh; notebook in kích thước gốc của frame để biết 320 có phải phóng ảnh. Tham số không đổi (2.49M); GMACs và độ trễ đo riêng theo từng kích thước. Lý do: cả hai mốc dẫn đầu < 10M (SFMFNet 256 px, SBI-b1 ≥ 240 px) đều dùng ảnh lớn hơn 224 và khoảng thiếu lớn nhất là DFDCP.
- *Quy tắc sàng lọc (seed 42, định trước, như DEG):* đi tiếp nếu nhánh − E0 trên 3-OOD ≥ +1.0 điểm, ít nhất 2/3 tập ngoài miền dương, FF++ test giảm ≤ 0.5 và Celeb-DFv2 giảm ≤ 1.0 điểm.

**Tiết kiệm GPU.** Teacher chạy đúng một lần (cache trên Drive); ảnh train giải mã một lần vào memmap; augmentation vector hoá trên GPU; AMP + channels_last + fused AdamW; mỗi tập test đọc một lần và chấm đồng thời 10 checkpoint; mọi bước resume được (`last.pt`, `completed.json`, dự đoán theo tập). Có thể bỏ nhánh qua `ARMS_TO_RUN`.
