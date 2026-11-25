---
title: "Vì sao SBI, chưng cất VFM và các thủ thuật huấn luyện không giúp detector deepfake siêu nhẹ tổng quát hoá"
type: plan
created: 2026-11-23
updated: 2026-11-23
status: pre-registered
author: mixed
design: "[[lightweight-negative-analysis-design]]"
methodology: quantitative
---

# Detector deepfake < 3M tham số: giới hạn tổng quát hoá — Kế hoạch nghiên cứu

> **For agentic workers:** REQUIRED SUB-SKILL: Use `research-superpowers:executing-research-plan` to run this plan task by task. Tasks use checkbox (`- [ ]`) syntax.

**Research Question:** Với MobileNetV4-Conv-Small (2.49M, 0.18 GMACs) train trên FF++ c23, các đòn bẩy SBI, chưng cất từ GenD-CLIP (KD, BAKD), augmentation suy giảm và tăng độ phân giải có cải thiện AUROC video ngoài miền so với baseline E0 không, và cơ chế nào giải thích kết quả?

**Hypotheses (pre-registered, immutable sau khi ký):**
- **H1 — baseline:** Cận dưới một phía 95 % (t theo seed) của AUROC video E0 lớn hơn 82.77 trên Celeb-DFv2 **và** lớn hơn 73.57 trên DFDC (mốc EfficientNet-b0, Guo 2024); báo kèm kết quả 8 frame/video để khớp giao thức của mốc.
- **H2 — không đòn bẩy nào cho cải thiện đáng kể:** Với mỗi đòn bẩy L ∈ {SBI, KD, BAKD}, hiệu Δ = L − E0 trên trung bình 3-OOD (Celeb-DFv2, DFDC, DFDCP; video, checkpoint best-val) nằm **trong biên tương đương ±1.5 điểm** (kiểm định TOST, α = 0.05).
- **H3 — đánh đổi chi tiết:** DEG − E0 < 0 và RES320 − E0 < 0 trên 3-OOD (một phía, α = 0.05, Holm cho hai phép thử); đồng thời RES320 − E0 > 0 trên FF++ test.
- **H4 — cơ chế KD:** Trung bình theo seed, tỉ lệ video "student sai – teacher đúng" ngoài miền (giao thức D4) của KD và BAKD **không thấp hơn** E0 quá 2 điểm phần trăm (biên tương đương −2, một phía).
- **H5 — SBI trùng lặp:** Trung bình theo seed, E0 đạt AUROC video real-vs-SBI (val, cả hai lớp nén JPEG Q75, giao thức D1) ≥ 0.85.

**Falsification Criteria:**
- H1 bác bỏ nếu trung bình của E0 ≤ 82.77 trên CDF **hoặc** ≤ 73.57 trên DFDC; nếu trung bình vượt nhưng cận dưới không vượt ⇒ "chưa kết luận" (chỉ được viết "ngang mốc").
- H2 bác bỏ cho đòn bẩy L nếu CI 90 % của Δ (t theo seed, ghép cặp theo seed) nằm ngoài [−1.5; +1.5]. Nếu cận dưới > +1.5 ⇒ L **có ích** — kết quả trở thành kết quả phương pháp, không phải kết quả âm, và phải báo như vậy. Nếu CI chứa ±1.5 ⇒ "chưa kết luận" cho L (không được viết là "không có tác dụng").
- H3 bác bỏ nếu một trong hai Δ không âm có ý nghĩa sau Holm.
- H4 bác bỏ nếu KD hoặc BAKD giảm tỉ lệ "student sai – teacher đúng" hơn 2 điểm phần trăm với CI một phía loại trừ −2.
- H5 bác bỏ nếu trung bình < 0.85.

**Stop Criterion:** Các giả thuyết được hình thành **sau khi xem seed 42**, nên **chỉ seed mới là xác nhận**; seed 42 báo riêng, đánh dấu *thăm dò*. Seed xác nhận: {123, 456, 789, 2026} cho E0, KD, BAKD; {123, 456, 789} cho SBI, DEG, RES320. SBI+KD và RES256 chỉ có seed 42 (mô tả). "Trung bình theo seed" trong H1–H5 nghĩa là trung bình trên các seed xác nhận. Không thêm seed sau khi xem kết quả. Held-out chạy **một lần**, sau khi H1–H5 đã chốt.

**Method:** Cùng dữ liệu, cùng lịch huấn luyện, cùng checkpoint rule như `work/BAKD_eval/protocol.md` (15 epoch, lr 2e-4, 8 frame train / 32 frame test, best-val theo FF++ val). Thống kê chính: trung bình ± độ lệch chuẩn theo seed; Δ ghép cặp theo seed với CI t; TOST cho tương đương; bootstrap phân cấp (seed → video) là phân tích phụ. Chẩn đoán D1 và D4 lặp lại trên mọi seed của E0/KD/BAKD.

**Output target:** article (IEEE 4 + 1 trang; ICIP 2027 hoặc ICASSP)
**Language:** en (bài), vi (ghi chú nội bộ)

---

## Data Sources

- FF++ c23, Celeb-DFv2, DFDC, DFDCP: `newResearch/rgb/*.zip` + manifest `work/baseline_JPEGaug_CSS/manifests/*` — *trên Drive, đã dùng*.
- Held-out: WildDeepfake (`newResearch/WildDeepfake/deepfake_in_the_wild/{real_test,fake_test}/*.tar.gz`) — *trên Drive, chưa dùng*; DFD — *chưa xác minh có trong `FaceForensics++.zip`*; DF40 (`newResearch/DF40`, shortcut) — *chưa xác minh cấu trúc*.
- Checkpoint và dự đoán seed 42: `newResearch/work/BAKD_eval/{runs,eval}` — *trên Drive*.
- Mốc so sánh: [[guo-2024]], [[lv-2025]], [[shiohara-2022]], [[yan-2023]] — *BibTeX có; PDF chưa acquire*.

## Tasks

### Task 1: Acquire các nguồn mốc
**Files:** `input/bibliography/acquisition-todo.md`

- [ ] Chạy `acquire-sources` cho hạng A+B của `input/bibliography/literaturguide-lightweight.md`
- [ ] Ghi các bài trả phí (LDFnet TCSVT, IEEE Access 2026) vào worklist thủ công

### Task 2: Ingest bốn mốc chính
**Files:** `knowledge/sources/guo-2024.md`, `knowledge/sources/lv-2025.md`, `knowledge/sources/shiohara-2022.md`, `knowledge/sources/yan-2023.md`

- [ ] Ingest Guo 2024 (focus: Bảng I, giao thức 8 frame, FF++ c23)
- [ ] Ingest Lv 2025 SFMFNet (focus: Bảng 2, tập DFDCP dùng gì)
- [ ] Ingest Shiohara 2022 (focus: Bảng 7, độ phân giải đầu vào của b1)
- [ ] Ingest Yan 2023 DeepfakeBench (focus: Bảng 3, định nghĩa tập DFDCP test)

### Task 3: Xác minh dữ liệu held-out (không chấm điểm)
**Files:** `work/BAKD_eval/notebook_cells.py` (ô mới `heldout_check`), `work/BAKD_eval/heldout_inventory.json`

- [ ] Liệt kê member của `FaceForensics++.zip` khớp `DeepFakeDetection` và đếm video thật/giả
- [ ] Đếm chuỗi khuôn mặt trong archive WildDeepfake test (kỳ vọng 806, như `baseline_kd_genD`)
- [ ] Liệt kê cấu trúc `DF40` và chọn tập con cố định; ghi vào `heldout_inventory.json` **trước** khi chấm bất kỳ mô hình nào

### Task 4: Hỗ trợ nhiều seed mà không đổi chữ ký seed 42
**Files:** `work/BAKD_eval/notebook_cells.py`, `work/BAKD_eval/build_notebook.py`

- [x] Tách seed khỏi `CFG` khi tính chữ ký cho seed ≠ 42; seed 42 giữ nguyên thư mục run hiện có
- [x] Danh sách `RUN_PLAN = {seed: [arms]}` theo Stop Criterion
- [x] Đánh giá: mỗi (nhánh, seed) là một cột riêng trong file dự đoán; kiểm CPU rằng thư mục run seed 42 không đổi

### Task 5: Chạy huấn luyện theo seed (Colab, người dùng chạy)
**Files:** `newResearch/work/BAKD_eval/runs/*`

- [ ] Seed 123: E0, KD, BAKD, SBI, DEG, RES320
- [ ] Seed 456: E0, KD, BAKD, SBI, DEG, RES320
- [ ] Seed 789: E0, KD, BAKD, SBI, DEG, RES320
- [ ] Seed 2026: E0, KD, BAKD
- [ ] Chấm 32 frame và 8 frame cho mọi checkpoint mới — *[làm rõ 2026-11-23: chấm một lần ≤32 frame; biến thể 8 frame lấy 8 frame đều theo chỉ số frame trong số các frame đã chấm, tính trong `seed_stats.py`]*

### Task 6: Phân tích thống kê theo kế hoạch
**Files:** `output/data-analysis/seed_stats.py`, `output/data-analysis/results/seed_stats.json`, `output/data-analysis/results/tables.md`

- [ ] Đọc mọi `eval/<sig>/*.csv.gz`, dựng bảng video/frame theo (nhánh, seed)
- [ ] H1: các seed xác nhận của E0 so với 82.77 / 73.57 (32 và 8 frame) — *[làm rõ 2026-11-23: "5 seed" là lỗi viết; theo Stop Criterion là 4 seed xác nhận {123, 456, 789, 2026}, df = 3; xem log]*
- [ ] H2: TOST biên ±1.5 cho SBI, KD, BAKD trên 3-OOD
- [ ] H3: kiểm một phía + Holm cho DEG, RES320; RES320 trên FF++
- [ ] Phân tích phụ: bootstrap phân cấp seed → video; bảng frame-level so với SFMFNet / DeepfakeBench

### Task 7: Chẩn đoán lặp theo seed
**Files:** `work/BAKD_diag/diag_cells.py`, `output/data-analysis/results/diag_by_seed.json`

- [ ] Chạy D1 (biến thể SBI) cho E0 mọi seed → H5
- [ ] Chạy D4 (khoảng cách teacher–student) cho E0, KD, BAKD mọi seed → H4

### Task 8: Held-out một lần
**Files:** `output/data-analysis/results/heldout.json`

- [ ] Chấm mọi checkpoint best-val (mọi nhánh × seed) trên tập trong `heldout_inventory.json`, một lần
- [ ] Báo AUROC video theo nhánh, trung bình theo seed; không chỉnh gì sau khi xem

### Task 9: Tổng hợp tri thức
**Files:** `knowledge/synthesis/lightweight-generalization-limits.md`

- [ ] Kết quả H1–H5 với trạng thái xác nhận / bác bỏ / chưa kết luận
- [ ] Lập luận cơ chế từ D1–D5, trích ≥ 10 nguồn có BibTeX
- [ ] Đặt `status: stable` sau khi người dùng duyệt

### Task 10: Viết bản thảo
**Files:** `output/paper/main.qmd`

- [ ] Kiểm `wiki-lint` xanh
- [ ] Viết khoảng 3 500–4 500 từ (IEEE 4 trang + 1 trang tài liệu) qua `drafting-manuscript`
- [ ] Bảng frame-level và video-level tách riêng; bảng hiệu năng (tham số, GMACs, độ trễ)

### Task 11: Phản biện
- [ ] `requesting-peer-review` (constructive + adversarial) trên `output/paper/main.qmd`

## Verification

Dự án hoàn tất khi:
- [ ] `seed_stats.json` có kết quả H1–H5, mỗi giả thuyết ghi rõ xác nhận / bác bỏ / chưa kết luận
- [ ] `heldout_inventory.json` có dấu thời gian trước `heldout.json`
- [ ] ≥ 4 nguồn mốc đã ingest, synthesis `status: stable`
- [ ] Bản thảo render không lỗi; peer review hai vòng đã ghi vào `knowledge/_meta/log.md`

## Ngân sách tính toán (ước, Colab T4)

Huấn luyện mới: E0/KD/BAKD × 4 seed ≈ 4 × 67 phút ≈ 4.5 giờ; SBI/DEG/RES320 × 3 seed ≈ 3 × 104 phút ≈ 5.2 giờ; cộng chấm điểm và dựng dữ liệu mỗi phiên (~1 giờ/phiên) ⇒ **khoảng 12–14 giờ T4** qua 5–6 phiên. Rút gọn được (phải quyết **trước** khi ký): bỏ RES320 khỏi phần xác nhận (−1.5 giờ, H3 chỉ còn DEG), hoặc bỏ DEG (−2.4 giờ, H3 chỉ còn RES320).

## Deviations Log

Mọi thay đổi phạm vi, phương pháp, dữ liệu sau khi ký ghi vào `knowledge/_meta/log.md` với slug `lightweight-negative-analysis`.
