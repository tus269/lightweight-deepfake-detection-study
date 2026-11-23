---
title: "Vì sao SBI, chưng cất VFM và các thủ thuật huấn luyện không giúp detector deepfake siêu nhẹ tổng quát hoá"
type: design
created: 2026-11-23
status: approved
methodology: quantitative
author: mixed
---

# Thiết kế — bài phân tích (chuyển hướng từ BAKD, 2026-11-23)

## Bối cảnh và lý do chuyển hướng
Bài phương pháp BAKD được thiết kế với mức sàn 3-OOD ≥ 82. Sau một lần eval đầy đủ (seed 42, FF++ c23 → Celeb-DFv2/DFDC/DFDCP, 32 frame/video) và năm chẩn đoán, **bảy đòn bẩy đều không vượt baseline E0** (MobileNetV4-Conv-Small 2.49M, BCE, công thức train mới) quá mức nhiễu; ba đòn bẩy còn kém có ý nghĩa: SBI −0.4, KD −0.2, SBI+KD +0.5, BAKD +0.4, augmentation suy giảm −2.5, RES256 −1.6, RES320 −3.0 điểm 3-OOD. Theo quy tắc của tài liệu gốc (3-OOD < 82 ⇒ chuyển trọng tâm sang phân tích), bài chuyển thành nghiên cứu có kiểm soát về **giới hạn tổng quát hoá của detector < 3M tham số**.

## Câu hỏi nghiên cứu
Với một detector khuôn mặt < 3M tham số train trên FF++, các đòn bẩy phổ biến để tăng tổng quát hoá (SBI, chưng cất từ VFM, augmentation suy giảm, tăng độ phân giải) có cải thiện AUROC ngoài miền so với một baseline được train cẩn thận không — và nếu không, cơ chế nào giải thích?

## Phát hiện hiện có (seed 42, cần xác nhận)
1. **Baseline mạnh.** E0 2.49M: video CDF 84.0 / DFDC 73.6 / DFDCP 78.0 — vượt EfficientNet-b0 5.3M đã công bố (CDF 82.77, DFDC 73.57; Guo 2024) với 0.18 GMACs.
2. **SBI trùng lặp.** E0 chưa thấy SBI vẫn nhận ra SBI (val, nén JPEG cân bằng) AUROC 0.90; tín hiệu = viền blending + dấu vết resample, không phải màu (D1).
3. **KD không chuyển được ưu thế ngoài miền.** Teacher GenD-CLIP hơn student 11–15 điểm ngoài miền; không nhánh KD nào giảm tỉ lệ "student sai – teacher đúng" (17–23 % video) (D4). Trên mọi ảnh dựng từ FF++, chỗ hai bên bất đồng thì teacher không đáng tin (AUROC 0.889, gọi "giả" 84 % ảnh suy giảm) (D5).
4. **Đánh đổi chi tiết.** Thêm chi tiết (256/320 px) tăng trong miền (+1.3 FF++) nhưng giảm ngoài miền (CDF −4…−5); bớt chi tiết (augmentation suy giảm) cũng giảm ngoài miền (DFDCP −4.9).

## Phạm vi đóng góp
- Một baseline < 3M được mô tả đủ để tái lập, so cùng giao thức với các mốc < 10M đã công bố (`input/bibliography/literaturguide-lightweight.md`).
- Kết quả âm có kiểm soát, nhiều seed, kiểm định tương đương (không chỉ "không có ý nghĩa").
- Chẩn đoán cơ chế (D1–D5) giải thích vì sao từng đòn bẩy không giúp.
- Xác nhận một lần trên tập held-out chưa dùng khi phát triển.

## Ngoài phạm vi
Phương pháp mới; backbone > 3M (MobileNetV4-Medium chỉ có thể là phụ lục); tập dữ liệu ngoài Drive `newResearch`.

## Rủi ro
- Nhiễu giữa seed có thể lớn hơn một số hiệu ứng đã thấy ⇒ một số kết luận "kém hơn" có thể thành "tương đương".
- Bài kết quả âm khó được nhận ở venue hạng B; cần lập luận cơ chế chặt và baseline mạnh.
- Các tập test ngoài miền đã bị nhìn trong quá trình phát triển ⇒ bắt buộc một lần held-out.
