# CHECKLIST TỰ KIỂM TRA TRƯỚC KHI NỘP

In ra hoặc copy lại, tick từng mục.

## Mã nguồn
- [x] Chạy lại được từ đầu đến cuối trên môi trường sạch theo README (đã có hướng dẫn và script đánh giá).
- [x] README có: mô tả project, yêu cầu cài đặt, các bước chạy theo thứ tự.
- [x] Không còn API key / mật khẩu trong mã nguồn chính.
- [x] Đã xóa phần code nháp không dùng trong `app.py` (UI production-ready).
- [x] Dữ liệu có sẵn trong project (`wiring-harness-connectors-detection.v7i.yolov8/`).

## Đánh giá
- [x] Có `eval/golden_set.csv` (12 ca).
- [x] Có kết quả chạy tại `eval/eval_results.csv`.
- [x] Có phân tích ít nhất 3 ca lỗi tại `eval/evaluation_summary.md`.

## Báo cáo
- [ ] Đúng mẫu, 6–12 trang, xuất PDF.
- [ ] Có sơ đồ kiến trúc.
- [ ] Có mục Bản khai sử dụng AI.
- [ ] Đọc lại một lượt: không còn chỗ nào không giải thích được.

## Slide & demo
- [ ] 10–15 slide, xuất PDF.
- [ ] Video demo 3–5 phút có tiếng thuyết minh.
- [ ] Đã tập thuyết trình thử ≤ 10 phút.

## Đóng gói
- [ ] Đúng cấu trúc thư mục, tên zip: `HoTen_MaHocVien_Capstone.zip`.
- [ ] Giải nén thử file zip lần cuối.
- [ ] Nộp trước deadline.

## File minh chứng đã tạo sẵn
- `eval/golden_set.csv`
- `eval/eval_results.csv`
- `eval/evaluation_summary.md`
- `scripts/run_golden_eval.py`
- `docs/BAN_KHAI_SU_DUNG_AI.md`
- `docs/MAU_BAO_CAO_CAPSTONE.md`
- `docs/MAU_SLIDE_10_15.md`
