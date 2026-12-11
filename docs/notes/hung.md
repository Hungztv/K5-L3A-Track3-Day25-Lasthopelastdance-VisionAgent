# Ghi chú cá nhân — Dương Mạnh Hùng

- **MSSV:** 2A202603431
- **Vai trò:** Data & Probe Lead (Geometry, Probe & Converter)
- **Phần đã làm (file / commit):**
  - `src/lab25/geometry.py`: hoàn thiện `iou`, `box_errors`, `prediction_errors`, `wilson_ci`.
  - `src/lab25/probe.py`: hoàn thiện `convert_with`, `infer_convention` (thử 6 giả thuyết 3 scale × 2 order, tie-break theo `SCALES` rồi `ORDERS`).
  - `submission/converter.py`: hoàn thiện `to_standard_box`, đặt mặc định `INFERRED_SCALE = "norm1000"`, `INFERRED_ORDER = "xyxy"` (pass 14/14 unit test offline).
- **Điều đã hiểu được:** Cách chuẩn hoá bounding box từ nhiều quy ước toạ độ khác nhau về chuẩn duy nhất `xyxy` hệ `0–1000`, cách đo và chứng minh quy ước của model bằng Convention Probe thay vì đoán, và ý nghĩa khoảng tin cậy Wilson 95% với mẫu nhỏ.
- **Khó khăn và cách xử lý:** Xử lý các biên ngoại lệ (góc box đảo ngược, toạ độ vượt biên `[0, 1000]`, giá trị `bool`/NaN/suy biến diện tích 0) và giữ `submission/converter.py` độc lập không import `lab25` để grader chấm trực tiếp mà không sinh `submission/__pycache__/`.

## Yêu cầu gửi người khác
- [Hung] → [Nguyễn Tùng]: Khi chạy `python src/run_lab.py probe` trên endpoint Colab thật, nhờ Tùng kiểm tra `inferred_scale` và `inferred_order` trong `submission/convention_probe.json`; nếu khác `"norm1000"` / `"xyxy"` thì cập nhật 2 hằng số đó trong `submission/converter.py` và chạy lại `probe`.
