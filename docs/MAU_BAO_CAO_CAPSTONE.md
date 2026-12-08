# MẪU BÁO CÁO CAPSTONE (6–12 trang)

## 1. Giới thiệu bài toán
- Bối cảnh kiểm định wiring harness trong sản xuất.
- Mục tiêu: từ object detection -> inspection decision (`OK/RECHECK/NG`).

## 2. Yêu cầu hệ thống
- Input/Output.
- Tiêu chí đánh giá.

## 3. Kiến trúc hệ thống
- Sơ đồ tổng quan (Data -> YOLOv8 -> Rule Engine -> Dashboard -> Export CSV).
- Mô tả từng module.

## 4. Dữ liệu và tiền xử lý
- Mô tả dataset.
- Chia train/val/test.
- Các vấn đề dữ liệu (mất cân bằng, ảnh khó).

## 5. Mô hình và huấn luyện
- Cấu hình YOLOv8.
- Các run đã thử.
- Lý do chọn model cuối.

## 6. Đánh giá
- Bảng số liệu từ `eval/eval_results.csv`.
- Chỉ số tổng hợp (vd. match_ratio trung bình).
- Phân tích ít nhất 3 ca lỗi từ `eval/evaluation_summary.md`.

## 7. Demo hệ thống
- Inspection Studio.
- Batch Analytics.
- Training Analytics.

## 8. Bản khai sử dụng AI
- Dán nội dung từ `docs/BAN_KHAI_SU_DUNG_AI.md`.

## 9. Kết luận và hướng phát triển
- Điểm đạt được.
- Hạn chế.
- Hướng nâng cấp.
