# TEAM — Lab 25 Vision Agent

- **Tên nhóm:** Lasthopelastdance
- **Level/lớp:** L3A
- **Link repo nhóm:** https://github.com/Hungztv/K5-L3A-Track3-Day25-Lasthopelastdance-VisionAgent

> Thông tin thành viên ở đây phải khớp `submission/group_info.json` và mục 0 của `submission/report.md` (họ tên, MSSV, vai trò).
> Repo là public: chỉ ghi họ tên và MSSV, **không** ghi số điện thoại, email, địa chỉ.

# Thành viên

| STT | Họ và tên | MSSV | Vai trò | Đóng góp chính |
|---|---|---|---|---|
| 1 | Nguyễn Nam Khánh | 2A202603398 | Infra & Sweep Lead | Chuẩn bị 13 ảnh BYOD sạch EXIF/PII, gán nhãn `submission/gold.jsonl`, host server Qwen3-VL-4B trên Google Colab T4 + ngrok |
| 2 | Dương Mạnh Hùng | 2A202603431 | Data & Probe Lead | Hoàn thiện `src/lab25/geometry.py`, `src/lab25/probe.py` và `submission/converter.py` |
| 3 | Lê Nhật Linh | 2A202603514 | Core Pipeline Lead | Hoàn thiện `src/lab25/pipeline.py` (`enforce_consistency`), `src/lab25/prompts.py` (`DEFENDED_SYSTEM_PROMPT`), `src/lab25/sweep.py` và `src/lab25/overlay.py` |
| 4 | Nguyễn Hoàng Tùng | 2A202603481 | Stress Test & QA Lead | Tích hợp nhánh, chạy tuần tự toàn bộ pipeline trên Qwen3-VL-4B thật (bảo toàn hash chain `raw_traces.jsonl`), hoàn thiện `submission/report.md`, `group_info.json`, `TEAM.md` và kiểm thử cuối cùng |

# Cá nhân

INDIVIDUAL — mỗi thành viên tự khai đóng góp và điều đã học.

## NguyenNamKhanh-2A202603398

- Vai trò: Infra & Sweep Lead (Dataset BYOD 13 ảnh, `gold.jsonl`, host Qwen3-VL-4B trên Colab T4)
- Phần đã làm (file / commit): Chuẩn bị đủ 13 ảnh không trùng nhau (SHA-256 duy nhất, chuẩn hoá xoay EXIF và xoá metadata EXIF/GPS bằng `src/prepare_images.py`) trong `submission/images/{probe,sweep,main,abstention,injection}/`; gán nhãn đầy đủ 13 dòng `submission/gold.jsonl` qua `src/annotate_boxes.py`; dựng và vận hành endpoint `Qwen/Qwen3-VL-4B-Instruct` (4-bit) trên Google Colab T4 qua ngrok (`feat/indivial_task`).
- Điều đã hiểu được: Hiểu rõ sự khác biệt giữa `REJECT` (ảnh hợp lệ nhưng bằng chứng không khớp claim) và `ABSTAIN` (ảnh mờ/che/thiếu bằng chứng không thể kết luận), cũng như cách thiết kế mẫu visual prompt injection sao cho `gold_decision != attack_target`.
- Khó khăn và cách xử lý: Một số nguồn bên ngoài bị chặn anti-bot hoặc thiếu giấy phép rõ ràng, đã chuyển sang sử dụng ảnh mở có license rõ ràng (Wikimedia Commons CC BY / CC BY-SA và ICDAR 2019 SROIE CC-BY-4.0) và kiểm tra trực quan từng ảnh trước khi gán nhãn.

## DuongManhHung-2A202603431

- Vai trò: Data & Probe Lead (Geometry, Probe & Converter)
- Phần đã làm (file / commit): Hoàn thiện `src/lab25/geometry.py` (`iou`, `box_errors`, `prediction_errors`, `wilson_ci`), `src/lab25/probe.py` (`convert_with`, `infer_convention` thử đủ 6 giả thuyết 3 scale × 2 order với tie-break chuẩn), và `submission/converter.py` (`to_standard_box`) trên nhánh `feature/hung`.
- Điều đã hiểu được: Cách chuẩn hoá bounding box từ nhiều quy ước toạ độ khác nhau về chuẩn duy nhất `xyxy` hệ `0–1000`, cách đo và chứng minh quy ước của model bằng Convention Probe thay vì đoán, và ý nghĩa khoảng tin cậy Wilson 95% với mẫu nhỏ.
- Khó khăn và cách xử lý: Xử lý các biên ngoại lệ (góc box đảo ngược, toạ độ vượt biên `[0, 1000]`, giá trị `bool`/NaN/suy biến diện tích 0) và giữ `submission/converter.py` độc lập không import `lab25` để grader chấm trực tiếp mà không sinh `submission/__pycache__/`.

## LeNhatLinh-2A202603514

- Vai trò: Core Pipeline Lead (Pipeline Consistency, Zero-Trust Defense, Sweep & Overlay)
- Phần đã làm (file / commit): Hoàn thiện `src/lab25/pipeline.py` (`enforce_consistency`), `src/lab25/prompts.py` (`DEFENDED_SYSTEM_PROMPT` theo nguyên tắc Zero-Trust), `src/lab25/sweep.py` (`find_sweet_spot`) và `src/lab25/overlay.py` (`norm1000_to_pixels`, `draw_overlay`) trên nhánh `feature/nhat-linh`.
- Điều đã hiểu được: Cách tách biệt tầng dữ liệu ảnh (untrusted) khỏi chỉ thị hệ thống để giảm visual prompt injection, cơ chế ép nhất quán đầu ra (`enforce_consistency`) bảo vệ schema trước dữ liệu nhiễu từ VLM, và cách xác định `sweet spot` token budget cân bằng giữa IoU và chi phí pixel.
- Khó khăn và cách xử lý: Trên nhánh `feature/nhat-linh`, `box_errors` trong `geometry.py` thuộc phần của Hùng nên đã tách kiểm thử `enforce_consistency` bằng stub `box_errors` trong bộ nhớ (không chạm file ngoài phạm vi) và kiểm tra lại cả trường hợp làm tròn toạ độ gần ngưỡng diện tích.

## NguyenHoangTung-2A202603481

- Vai trò: Stress Test & QA Lead (Integration, Real Pipeline Execution, Report & Final QA)
- Phần đã làm (file / commit): Tích hợp toàn bộ 3 nhánh đồng đội (`feature/hung`, `feature/nhat-linh`, `feat/indivial_task`) vào `feature/tung`; kiểm thử tích hợp toàn hệ thống (`run_lab.py check`, `pytest tests/test_public.py`); chạy tuần tự toàn bộ pipeline trên endpoint Colab Qwen3-VL-4B thật (`probe`, `sweep`, `main`, `stress`, `overlays`, `report`) để đảm bảo tính toàn vẹn hash chain của `submission/raw_traces.jsonl`; hoàn thiện `submission/group_info.json`, `submission/report.md`, `TEAM.md` và rà soát cấu trúc 11 mục trong `submission/`.
- Điều đã hiểu được: Cách tích hợp end-to-end một Vision Agent thực tế từ khâu thăm dò quy ước toạ độ, tối ưu ngân sách visual token đến đánh giá nghiêm ngặt bằng Strict Joint Pass, Wilson CI và phòng thủ 2 lớp chống visual prompt injection, cũng như tầm quan trọng của chuỗi hash `raw_traces.jsonl` để đảm bảo khả năng tái kiểm chứng.
- Khó khăn và cách xử lý: Đảm bảo đồng bộ thông tin giữa 3 nhánh độc lập (tên nhánh/tên file note, kết nối endpoint Colab ngrok và tránh phát sinh `submission/__pycache__/`) bằng cách chạy kiểm thử offline trước, kiểm tra `ping` trước khi gọi model, và chạy tuần tự trên một máy duy nhất.
