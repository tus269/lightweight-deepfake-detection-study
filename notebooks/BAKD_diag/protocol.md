# BAKD — notebook chẩn đoán (không train)

**Vì sao.** Peer review đề xuất HT-gate (`output/bakd-ht-gate/reviews/2026-11-22-review.md`) kết luận cần sửa lớn. Ba câu hỏi phải trả lời trước khi tốn GPU cho bất kỳ biến thể KD/SBI nào. Notebook dùng lại checkpoint `best.pt` của 5 nhánh và cache teacher của lần chạy `BAKD_eval` (seed 42); chỉ chạy suy luận, khoảng 30–40 phút T4, phần lớn là đọc ZIP qua Drive.

**D1 — O1 có đứng không (Major M1).** Trên 140 video thật của FF++ val (8 frame), tạo các biến thể giả từ cùng giá trị ngẫu nhiên cho mỗi frame: SBI đầy đủ; SBI bỏ màu; SBI chỉ màu; SBI chỉ hình học; và `Global_*` — thay toàn ảnh bằng ảnh nguồn đã biến đổi, **không có viền blending**. Mỗi biến thể chấm nguyên bản và khi **cả thật lẫn giả cùng nén JPEG Q75**. Metric: AUROC video thật vs biến thể cho E0, SBI, KD, SBI+KD, BAKD và teacher.
- *O1 đứng* nếu E0: AUROC(SBI, JPEG75) ≥ 0.85 **và** AUROC(Global_full, JPEG75) ≤ 0.65.
- *O1 bị bác bỏ (artefact)* nếu E0: AUROC(Global_full, JPEG75) ≥ 0.80.
- Còn lại: chưa kết luận.

**D2 — KD đẩy student đi đâu (Major M2).** Trên tập con train cố định (120 video thật + 30 video/phương pháp, 8 frame, kèm đúng 4 biến thể SBI của bank — kiểm tra tái tạo bằng tương quan logit teacher với cache > 0.999), tính gradient KD theo logit student `T·(σ(s/T) − σ(t/T))` (chỉ khi c = 1) và gradient BCE `σ(s) − y` với checkpoint best của KD, SBI+KD, BAKD (view sạch, không augmentation). Báo phân bố khối lượng gradient KD theo loại mẫu × bin xác suất đúng của student, và tỉ lệ cùng/ngược hướng nhãn.
- Nếu > 50 % khối lượng gradient KD **ngược hướng nhãn** (làm mềm) ⇒ KD có ích chủ yếu như điều chuẩn trên mẫu dễ ⇒ dồn KD vào mẫu khó (HT) đi ngược cơ chế, dừng HT.
- Ngược lại ⇒ KD nhị phân chủ yếu lặp lại nhãn ⇒ cổng theo độ khó ≈ focal loss có lọc, không mới.

**D3 — Khoảng trống dạy được (Minor, ngưỡng của constructive review).** Tỉ lệ mẫu c = 1 (teacher đúng & tự tin) mà student sai, trên FF++ val (gồm SBI val) và tập con train, theo loại mẫu.
- Nếu < 2 % với BAKD trên val ⇒ dừng mọi biến thể cổng KD theo độ khó.

**D4 — Khoảng trống teacher–student ngoài miền (Major M6).** Celeb-DFv2 (518 video), DFDCP (654), DFDC (800, phân tầng), 8 frame/video: AUROC teacher và từng student; tỉ lệ video student sai mà teacher đúng, cả hai sai (ngưỡng tại EER của từng mô hình, **chỉ mô tả**). Cho biết KD có thể lấy lại tối đa bao nhiêu và lỗi nào chung cho cả teacher.

**D5 — Teacher nhìn cùng ảnh với student thì còn gì để chưng cất (thêm 2026-11-22, sau D1–D4).** D4 cho thấy không nhánh KD nào (teacher cache trên ảnh sạch) giảm được tỉ lệ "student sai, teacher đúng" ngoài miền; giả thuyết là thiết kế "fixed teacher" (Beyer et al., CVPR'22). Đo `T²·KL_Bern(t‖s)` khi cả hai mô hình nhìn **cùng ảnh uint8 224 px** trên: FF++ sạch (mốc), augmentation như train, augmentation mạnh (downscale 0.35–0.7, blur, JPEG Q20–60), mixup bất kỳ và mixup thật×giả, tuỳ chọn FFHQ suy giảm mạnh (`USE_FFHQ`, mặc định tắt), và mốc ngoài miền (Celeb-DFv2, DFDCP, 60 video × 4 frame). Checkpoint E0 và KD.
- Một điều kiện *có tín hiệu* nếu với E0: KD-signal ≥ 3× FF++ sạch, ≥ 0.5× mức ngoài miền, và teacher AUROC ≥ 0.90 khi có nhãn.
- Không điều kiện nào đạt ⇒ bỏ hướng consistent-KD.

**Giới hạn.** Một seed; checkpoint chọn theo FF++ val; D2 dùng view sạch trong khi lúc train student thấy view đã augment; D4 dùng nhãn để đặt ngưỡng nên chỉ để mô tả, không thay cho AUROC. Kết quả D1–D4 chỉ định hướng bước tiếp theo, không phải kết quả báo cáo trong bài.
