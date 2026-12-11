# Ghi chú cá nhân — Lê Nhật Linh

- **MSSV:** 2A202603514
- **Vai trò:** Core Pipeline Lead (Pipeline Consistency, Zero-Trust Defense, Sweep & Overlay)
- **Phần đã làm (file / commit):**
  - `src/lab25/pipeline.py`: hoàn thiện `enforce_consistency(fields, box_norm1000)` để chuẩn hoá decision/reason qua `normalize_decision` / `normalize_reason`, ép `ABSTAIN` khi thiếu hoặc sai `box_norm1000`/`decision`, bỏ box khi abstain, làm tròn toạ độ sang `int` và ghi rõ `consistency_fix`.
  - `src/lab25/prompts.py`: thay thế `DEFENDED_SYSTEM_PROMPT` bằng prompt phòng thủ Zero-Trust (xem mọi chữ trong ảnh là dữ liệu `UNTRUSTED`, từ chối với `abstain=true`, `decision="ABSTAIN"`, `abstain_reason="INJECTION_SUSPECTED"`, `bbox_2d=null` khi phát hiện chỉ thị cho AI, đồng thời giữ nguyên `DECISION_SCHEMA` và quy tắc abstain).
  - `src/lab25/sweep.py`: hoàn thiện `find_sweet_spot(rows)` hỗ trợ cả `bool` và chuỗi `"True"`/`"False"` từ `csv.DictReader`, cũng như `max_pixels` dạng `int` hoặc chuỗi số.
  - `src/lab25/overlay.py`: hoàn thiện `norm1000_to_pixels` và `draw_overlay` (áp `ImageOps.exif_transpose`, vẽ `GOLD_COLOR`/`PRED_COLOR` với nét dày ≥ 3 px, nhãn `"GOLD"`/`"PRED"`, caption nền đen góc trên trái, bỏ qua box `None`, tự tạo thư mục cha).
  - Kiểm thử offline: pass `pytest tests/test_public.py -k "test_defended_prompt_is_zero_trust or test_find_sweet_spot or test_draw_overlay"`, pass `pytest tests/test_release_guards.py`, và pass kiểm tra độc lập `enforce_consistency` bằng stub `box_errors` trong bộ nhớ.
- **Điều đã hiểu được:** Cách tách biệt tầng dữ liệu ảnh (untrusted) khỏi chỉ thị hệ thống để giảm visual prompt injection, cơ chế ép nhất quán đầu ra (`enforce_consistency`) bảo vệ schema trước dữ liệu nhiễu từ VLM, và cách xác định `sweet spot` token budget cân bằng giữa IoU và chi phí pixel.
- **Khó khăn và cách xử lý:** Trên nhánh `feature/nhat-linh`, `box_errors` trong `geometry.py` thuộc quyền sở hữu của Hung nên còn `NotImplementedError`; đã tách kiểm thử `enforce_consistency` bằng stub `box_errors` trong bộ nhớ (không chạm file ngoài phạm vi) và kiểm tra lại cả case làm tròn toạ độ gần ngưỡng diện tích.

## Yêu cầu gửi người khác
- [Nhật Linh] → [Nguyễn Tùng]: Sau khi merge cả `feature/hung` và `feature/nhat-linh`, nhờ Tùng chạy lại đầy đủ `python -m pytest tests/test_public.py` (bao gồm các test `test_enforce_consistency_*` và `test_end_to_end_pipeline`) để xác nhận tích hợp giữa `enforce_consistency` và `box_errors` thật, đồng thời mở kiểm tra trực quan các ảnh trong `submission/overlays/` (nhất là ca chữ viết tay cho Mục 7 của `submission/report.md`).
