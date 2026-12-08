# Evaluation Summary

- Model: `runs/wiring_harness_yolov8_100ep/weights/best.pt`
- Số ca đánh giá: **12**
- Match ratio trung bình (đếm linh kiện): **0.8732**

## 3 ca lỗi cần phân tích

### case_001
- Ảnh: `wiring-harness-connectors-detection.v7i.yolov8\test\images\15_jpg.rf.ade83606a4cecf907328f4173b720744.jpg`
- GT: `{"connector": 4}`
- Pred: `{"connector": 2}`
- abs_count_error: `2`
- match_ratio: `0.5000`
- Nhận xét gợi ý: kiểm tra hiện tượng che khuất / ánh sáng / class gần giống gây nhầm lẫn.

### case_009
- Ảnh: `wiring-harness-connectors-detection.v7i.yolov8\test\images\42_jpg.rf.468eaf3ca56c7b8d5cb41f4289630e49.jpg`
- GT: `{"connector": 2}`
- Pred: `{"connector": 1}`
- abs_count_error: `1`
- match_ratio: `0.5000`
- Nhận xét gợi ý: kiểm tra hiện tượng che khuất / ánh sáng / class gần giống gây nhầm lẫn.

### case_011
- Ảnh: `wiring-harness-connectors-detection.v7i.yolov8\test\images\9_24_jpg.rf.eb664f868387db13633be3152777af8a.jpg`
- GT: `{"connector": 3}`
- Pred: `{"connector": 2}`
- abs_count_error: `1`
- match_ratio: `0.6667`
- Nhận xét gợi ý: kiểm tra hiện tượng che khuất / ánh sáng / class gần giống gây nhầm lẫn.
