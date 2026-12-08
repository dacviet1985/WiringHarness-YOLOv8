# AI-based Wiring Harness Component Detection using YOLOv8

## 🚀 Phiên bản nâng cấp cho luận án cuối khóa
Project đã được nâng cấp từ demo detect cơ bản thành **AI Vision Inspection System** với các điểm mới:

- **Inspection Studio**: detect + kiểm định chất lượng theo BOM kỳ vọng.
- **Rule-based Decision Engine**: tự động kết luận `OK / RECHECK / NG`.
- **Quality Score (0-100)**: lượng hóa chất lượng kết quả phát hiện.
- **Batch Analytics**: chạy hàng loạt ảnh test và xuất báo cáo CSV.
- **Training Analytics**: đọc `runs/**/results.csv` để xem xu hướng train/val và mAP theo epoch.

> Luồng demo mới phù hợp báo cáo học thuật và ứng dụng công nghiệp: **Detection → Quality Rules → Decision → Analytics → Export Report**.

## 1. Giới thiệu
Project này phục vụ mục đích học tập cho bài toán Object Detection trong sản xuất, cụ thể là nhận diện các linh kiện/thành phần trên bộ dây điện ô tô (wiring harness) để hỗ trợ kiểm tra chất lượng.

## 2. Dataset hiện tại
- Dataset YOLOv8 được tìm thấy tại: `wiring-harness-connectors-detection.v7i.yolov8/`
- File cấu hình: `wiring-harness-connectors-detection.v7i.yolov8/data.yaml`
- Đã sửa lại đường dẫn trong `data.yaml` để phù hợp với workspace hiện tại:
  - `train: train/images`
  - `val: valid/images`
  - `test: test/images`
- Số class: **7**
- Danh sách class:
  1. cable tie
  2. clip
  3. connector
  4. fusible
  5. label
  6. relay
  7. terminal

### Số lượng ảnh/label thực tế
- Train: **2492** ảnh, **2492** label
- Validation: **243** ảnh, **243** label
- Test: **123** ảnh, **123** label
- Tổng số ảnh: **2858**

### Ghi chú quan trọng
Phần lớn label đang ở định dạng YOLO detection chuẩn (5 giá trị mỗi dòng). Tuy nhiên có một số annotation dùng polygon-style YOLO segmentation. Notebook đã được viết để:
- phát hiện tình huống này,
- phân tích an toàn,
- vẽ bounding box từ polygon khi cần,
- và vẫn phù hợp cho bài toán object detection học tập với YOLOv8.

## 3. Tạo môi trường ảo trên Windows
Mở Terminal trong VS Code tại thư mục project và chạy:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Nếu PowerShell chặn script, có thể chạy tạm:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

## 4. Cài thư viện
```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

> `ultralytics` thường sẽ tự kéo theo các dependency cần thiết cho YOLOv8. Nếu máy có GPU NVIDIA và bạn muốn dùng CUDA, hãy cài PyTorch phù hợp theo hướng dẫn chính thức của PyTorch.

## 5. Chọn Jupyter Kernel trong VS Code
1. Cài extension Jupyter và Python trong VS Code nếu chưa có.
2. Mở file `WiringHarness_ObjectDetection.ipynb`.
3. Chọn **Select Kernel** ở góc trên bên phải.
4. Chọn interpreter trong `.venv` vừa tạo.

## 6. Chạy Notebook
Chạy các cell theo thứ tự từ trên xuống:
1. Kiểm tra/cài thư viện.
2. Kiểm tra GPU/CPU.
3. Phân tích dataset.
4. Visualize ảnh mẫu và phân bố class.
5. Load model `yolov8n.pt`.
6. Train hoặc dùng lại `best.pt` nếu đã có.
7. Đánh giá, dự đoán test image, demo OK/NG.

## 7. Train model
Notebook đã cấu hình mặc định:
- model: `YOLO("yolov8n.pt")`
- epochs: `50`
- imgsz: `640`
- batch: `16`
- patience: `15`

Notebook sẽ:
- tự chọn `device=0` nếu có GPU CUDA,
- dùng `device='cpu'` nếu không có GPU,
- tự dùng lại model tốt nhất nếu đã tồn tại `best.pt`,
- thử giảm batch xuống `8` hoặc `4` nếu gặp lỗi thiếu VRAM.

## 8. Vị trí `best.pt`
Sau khi train, model tốt nhất thường nằm trong:
- `runs/wiring_harness_yolov8*/weights/best.pt`

Notebook không hard-code `train`, `train2`, ... mà sẽ tự tìm đúng thư mục kết quả gần nhất.

## 9. Test ảnh mới
Trong notebook có section **TEST 1 ẢNH TÙY CHỌN**.
Bạn chỉ cần sửa:

```python
CUSTOM_IMAGE = "duong_dan_den_anh_cua_ban.jpg"
```

Sau đó chạy cell tương ứng để xem kết quả detect.

## 10. Demo webcam
Section **VIDEO / WEBCAM DEMO** đã có sẵn code OpenCV realtime.
Mặc định:

```python
RUN_WEBCAM = False
```

Muốn chạy webcam, đổi thành `True` rồi chạy cell đó.

## 11. Web demo trong project
Project hiện có sẵn web demo tại file [app.py](app.py). Web này sẽ:
- tự tìm `best.pt` mới nhất trong thư mục `runs/`,
- tự đọc class names từ dataset `data.yaml`,
- cho phép upload ảnh để detect,
- cho phép chọn ảnh có sẵn từ tập `test/images`,
- hiển thị bảng detection + bảng kiểm định BOM,
- đưa ra quyết định `OK / RECHECK / NG` kèm **Quality Score**,
- có tab **Batch Analytics** để đánh giá hàng loạt và xuất CSV,
- có tab **Training Analytics** để theo dõi các run huấn luyện.

### Chạy web demo
Sau khi cài thư viện, mở terminal tại thư mục project và chạy:

```powershell
streamlit run app.py
```

Sau đó mở địa chỉ local mà Streamlit hiển thị trong terminal, thường là `http://localhost:8501`.

## 12. Thư mục output cho slide/presentation
Notebook sẽ lưu/copy các hình quan trọng vào:
- `outputs/presentation/01_dataset_sample.jpg`
- `outputs/presentation/02_class_distribution.png`
- `outputs/presentation/03_training_results.png`
- `outputs/presentation/04_confusion_matrix.png`
- `outputs/presentation/05_pr_curve.png`
- `outputs/presentation/06_detection_results.jpg`
- `outputs/presentation/07_quality_inspection.jpg`

## 13. File chính của project
- `WiringHarness_ObjectDetection.ipynb`: Notebook chính
- `app.py`: Web demo Streamlit
- `requirements.txt`: Danh sách thư viện cần cài
- `README.md`: Hướng dẫn chạy project
- `outputs/presentation/`: Nơi gom ảnh phục vụ làm slide

## 14. Bộ đánh giá trước khi nộp (Golden Set)
Project đã có sẵn bộ file đánh giá:
- `eval/golden_set.csv` (12 ca)
- `eval/eval_results.csv`
- `eval/evaluation_summary.md` (phân tích 3 ca lỗi)
- `scripts/run_golden_eval.py`

### Chạy lại đánh giá
```powershell
python scripts/run_golden_eval.py
```

## 15. Checklist tự kiểm tra trước khi nộp
- `CHECKLIST_TU_KIEM_TRA_TRUOC_NOP.md`
- `docs/BAN_KHAI_SU_DUNG_AI.md`
- `docs/MAU_BAO_CAO_CAPSTONE.md`
- `docs/MAU_SLIDE_10_15.md`
