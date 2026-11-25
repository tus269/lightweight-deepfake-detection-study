# Mục tiêu cho MobileNetV4-Conv-Small (2.49M, 0.18 GMACs) — khoá ngày 2026-11-22

Nguồn mốc: `input/bibliography/literaturguide-lightweight.md` (đã kiểm Guo 2024 Bảng I và Lv 2025 Bảng 2 trên văn bản gốc). So **cùng mức** (frame với frame, video với video); mọi so sánh dùng trung bình ≥ 3 seed, kèm độ lệch chuẩn. Số "hiện tại" là seed 42 của `BAKD_eval` (E0 / nhánh tốt nhất).

## Bậc 1 — vượt backbone nhẹ thuần đã công bố (mức video)
Mốc: EfficientNet-b0, ImageNet-1K, FF++ c23 (Guo 2024): CDF **82.77**, DFDC **73.57**, FFIW 76.76; ~5.3M tham số (2.1× của bạn).

| | CDF | DFDC | Ghi chú |
|---|---|---|---|
| Mục tiêu | > 82.77 | > 73.57 | cả hai, trung bình 3 seed |
| Hiện tại E0 | 84.04 (+1.27) | 73.59 (+0.02) | DFDC chỉ hoà |
| Hiện tại BAKD | 84.45 (+1.68) | 75.14 (+1.57) | |

Chênh lệch quy trình: Guo dùng 8 frame/video, bạn 32 frame → để công bằng, báo thêm kết quả 8 frame (lấy mẫu đều) trong cùng bảng.

## Bậc 2 — vượt mốc mạnh nhất < 10M ở mức frame (DeepfakeBench)
Mốc: SFMFNet (Lv 2025): CDFv2 **81.11**, DFDC **73.07**, DFDCP **86.03**, DFD **87.81**; 6.64M, 1.27 GFLOPs (2.7× tham số, 6.9× tính toán của bạn).

| | CDFv2 | DFDC | DFDCP | DFD |
|---|---|---|---|---|
| Mục tiêu | > 81.11 | > 73.07 | > 86.03 | > 87.81 |
| Hiện tại E0 | 77.49 (−3.6) | 71.40 (−1.7) | 74.25 (**−11.8**) | chưa đo |
| Hiện tại BAKD | 76.30 (−4.8) | 73.57 (+0.5) | 74.03 (**−12.0**) | chưa đo |

Trước khi dùng mốc DFDCP 86.03: kiểm xem tập DFDCP của SFMFNet (DeepfakeBench) có trùng tập 654 video của bạn không — mọi dòng DeepfakeBench khác chỉ 0.60–0.76 trên DFDCP. Nếu khác tập, chỉ so CDFv2/DFDC/DFD.

## Bậc 3 — tiến tới SBI + EfficientNet-b1 với ~1/3 tham số (mức video)
Mốc: Shiohara 2022 Bảng 7: CDF **91.16**, DFDCP **84.58**, FFIW 80.23; ~7.8M (3.1× của bạn). Trùng với mức sàn đã đặt trong tài liệu BAKD gốc.

| | CDF | DFDCP | 3-OOD (CDF/DFDC/DFDCP) |
|---|---|---|---|
| Mục tiêu sàn | ≥ 87 | ≥ 84 | ≥ 82 |
| Mục tiêu chắc | ≥ 90 | ≥ 86 | ≥ 84 |
| Hiện tại tốt nhất | 84.45 (−2.6) | 78.94 (−5.1) | 79.07 (−2.9) |

## Ngân sách khoảng trống (đâu là đòn bẩy)
Khoảng thiếu lớn nhất ở mọi bậc là **DFDCP** (−5 điểm mức video, −12 điểm mức frame) và **CDF mức frame** (−3.6). Cả hai mốc dẫn đầu đều có đặc điểm mà bạn chưa có:
- SFMFNet: **nhánh tần số + đa tỉ lệ**, input 256.
- SBI-b1: SBI bản chính thức, input lớn hơn 224 (b1 mặc định 240).
Chẩn đoán D1–D5 cho thấy KD, SBI (bản tái hiện), cổng và augmentation suy giảm **không** lấp được khoảng này. Các giả thuyết đáng thử tiếp, theo mức rẻ:
1. **Độ phân giải đầu vào** 256/288 (tham số không đổi; GMACs ×1.3–1.65).
2. **Nhánh tần số nhẹ** (DCT/FFT hoặc SRM cố định ở tầng nông) — đúng đòn bẩy của SFMFNet; giữ < 3M.
3. **SBI bản chính thức** để loại khả năng bản tái hiện của bạn yếu hơn.

## Đo còn thiếu để so được
DFD (mốc 87.81 frame) và FFIW (mốc 80.23 / 76.76 video) chưa có trong pipeline. Kiểm `FaceForensics++.zip` có chứa `DeepFakeDetection` không (dataset_json có `DeepFakeDetection.json`); FFIW không thấy trên Drive. DFD có thể dùng làm tập held-out cuối cùng.

## Hiệu năng (báo kèm mọi bảng)
2.49M tham số, 0.185 GMACs, 6.7 ms (T4, batch 1, fp16), 13.5 ms (CPU 1 luồng) — so với 5.3M (b0), 6.64M / 1.27 GFLOPs (SFMFNet), 7.8M (b1).

## Đóng góp có thể nhận
Không tìm thấy kết quả có bình duyệt cho backbone họ MobileNet/ViT nhỏ train FF++ và test ngoài miền (cần tự kiểm thêm, vì Exa chưa xác thực). Nếu đạt Bậc 1 + Bậc 2 trên CDFv2/DFDC với ≤ 0.4× tham số và ≤ 0.15× FLOPs của SFMFNet, đó là một mốc mới cho phân khúc < 3M.
