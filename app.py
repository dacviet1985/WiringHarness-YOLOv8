from __future__ import annotations

from collections import Counter
from io import BytesIO
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st
import torch
import yaml
from PIL import Image
from ultralytics import YOLO


PROJECT_ROOT = Path(__file__).resolve().parent
RUNS_DIR = PROJECT_ROOT / "runs"
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


st.set_page_config(
    page_title="Wiring Harness Detection Demo",
    page_icon="🔎",
    layout="wide",
)


st.markdown(
    """
    <style>
        .main-title {
            font-size: 2.2rem;
            font-weight: 700;
            margin-bottom: 0.25rem;
        }
        .subtitle {
            color: #94a3b8;
            margin-bottom: 1rem;
        }
        .metric-card {
            padding: 0.8rem 1rem;
            border-radius: 14px;
            background: rgba(148, 163, 184, 0.12);
            border: 1px solid rgba(148, 163, 184, 0.18);
        }
    </style>
    """,
    unsafe_allow_html=True,
)


def find_data_yaml(root: Path) -> Path:
    candidates = sorted(root.rglob("data.yaml"))
    if not candidates:
        raise FileNotFoundError("Không tìm thấy data.yaml trong project.")

    valid_candidates = []
    for candidate in candidates:
        try:
            config = yaml.safe_load(candidate.read_text(encoding="utf-8"))
        except Exception:
            continue
        if isinstance(config, dict) and "names" in config and any(key in config for key in ("train", "val", "valid")):
            valid_candidates.append(candidate)

    if not valid_candidates:
        raise FileNotFoundError("Có data.yaml nhưng không tìm thấy cấu hình YOLO hợp lệ.")

    preferred = [path for path in valid_candidates if "wiring-harness" in str(path).lower()]
    return preferred[0] if preferred else valid_candidates[0]


def normalize_class_names(names_value):
    if isinstance(names_value, dict):
        return [names_value[key] for key in sorted(names_value, key=lambda item: int(item) if str(item).isdigit() else str(item))]
    if isinstance(names_value, list):
        return names_value
    raise ValueError("Trường names trong data.yaml không hợp lệ.")


def resolve_dataset_root(yaml_path: Path, config: dict) -> Path:
    base_path = Path(str(config.get("path", ".")))
    if base_path.is_absolute():
        return base_path
    return (yaml_path.parent / base_path).resolve()


def resolve_split_path(dataset_root: Path, yaml_dir: Path, split_value: str | None) -> Path | None:
    if not split_value:
        return None
    split_path = Path(str(split_value))
    if split_path.is_absolute():
        return split_path
    candidate = (dataset_root / split_path).resolve()
    if candidate.exists():
        return candidate
    return (yaml_dir / split_path).resolve()


def list_images(folder: Path | None) -> list[Path]:
    if folder is None or not folder.exists():
        return []
    return sorted([path for path in folder.iterdir() if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES])


def find_best_weights(runs_dir: Path) -> Path:
    candidates = [path for path in runs_dir.rglob("best.pt") if path.is_file()]
    if not candidates:
        raise FileNotFoundError("Không tìm thấy file best.pt trong thư mục runs/.")

    preferred = [path for path in candidates if "wiring_harness" in str(path).lower()]
    return max(preferred or candidates, key=lambda path: path.stat().st_mtime)


@st.cache_data(show_spinner=False)
def load_project_info():
    data_yaml_path = find_data_yaml(PROJECT_ROOT)
    data_config = yaml.safe_load(data_yaml_path.read_text(encoding="utf-8"))
    class_names = normalize_class_names(data_config["names"])
    dataset_root = resolve_dataset_root(data_yaml_path, data_config)
    val_key = "val" if "val" in data_config else "valid"
    test_key = "test" if "test" in data_config else None
    train_path = resolve_split_path(dataset_root, data_yaml_path.parent, data_config.get("train"))
    valid_path = resolve_split_path(dataset_root, data_yaml_path.parent, data_config.get(val_key))
    test_path = resolve_split_path(dataset_root, data_yaml_path.parent, data_config.get(test_key))
    best_model_path = find_best_weights(RUNS_DIR)

    return {
        "data_yaml_path": data_yaml_path,
        "dataset_root": dataset_root,
        "class_names": class_names,
        "num_classes": len(class_names),
        "train_images": list_images(train_path),
        "valid_images": list_images(valid_path),
        "test_images": list_images(test_path),
        "best_model_path": best_model_path,
    }


@st.cache_resource(show_spinner=True)
def load_model(weights_path: str):
    return YOLO(weights_path)


def run_prediction(model: YOLO, image_bgr: np.ndarray, conf: float, iou: float, max_det: int):
    inference_device = 0 if torch.cuda.is_available() else "cpu"
    result = model.predict(
        source=image_bgr,
        conf=conf,
        iou=iou,
        max_det=max_det,
        device=inference_device,
        verbose=False,
    )[0]
    rendered_rgb = cv2.cvtColor(result.plot(), cv2.COLOR_BGR2RGB)

    rows = []
    if result.boxes is not None and len(result.boxes) > 0:
        names = result.names
        xyxy = result.boxes.xyxy.cpu().numpy()
        confs = result.boxes.conf.cpu().numpy()
        classes = result.boxes.cls.cpu().numpy().astype(int)

        for box, score, class_id in zip(xyxy, confs, classes):
            rows.append(
                {
                    "class_name": names.get(int(class_id), str(class_id)) if isinstance(names, dict) else names[int(class_id)],
                    "confidence": float(score),
                    "x1": int(box[0]),
                    "y1": int(box[1]),
                    "x2": int(box[2]),
                    "y2": int(box[3]),
                }
            )

    detections_df = pd.DataFrame(rows)
    detected_counter = Counter(detections_df["class_name"]) if not detections_df.empty else Counter()
    return result, rendered_rgb, detections_df, detected_counter


def build_quality_table(expected_components: dict[str, int], detected_counter: Counter):
    rows = []
    missing_items = {}
    extra_items = {}

    for class_name in sorted(set(expected_components) | set(detected_counter)):
        expected_count = int(expected_components.get(class_name, 0))
        detected_count = int(detected_counter.get(class_name, 0))
        missing_count = max(expected_count - detected_count, 0)
        extra_count = max(detected_count - expected_count, 0)

        if missing_count > 0:
            missing_items[class_name] = missing_count
        if extra_count > 0:
            extra_items[class_name] = extra_count

        rows.append(
            {
                "class_name": class_name,
                "expected": expected_count,
                "detected": detected_count,
                "missing": missing_count,
                "extra": extra_count,
            }
        )

    inspection_df = pd.DataFrame(rows)
    final_result = "OK" if not missing_items and not extra_items else "NG"
    return inspection_df, missing_items, extra_items, final_result


def image_to_download_bytes(image_rgb: np.ndarray) -> bytes:
    pil_image = Image.fromarray(image_rgb)
    buffer = BytesIO()
    pil_image.save(buffer, format="PNG")
    return buffer.getvalue()


project_info = load_project_info()
model = load_model(str(project_info["best_model_path"]))
class_names = project_info["class_names"]
test_images = project_info["test_images"]


with st.sidebar:
    st.header("Cấu hình demo")
    conf_threshold = st.slider("Confidence threshold", 0.05, 0.95, 0.25, 0.05)
    iou_threshold = st.slider("IoU threshold", 0.10, 0.95, 0.45, 0.05)
    max_det = st.slider("Max detections", 1, 100, 30, 1)
    expected_count = st.number_input("Số lượng mong đợi / class", min_value=0, max_value=20, value=1, step=1)
    selected_expected_classes = st.multiselect(
        "Class dùng cho kiểm tra OK/NG",
        options=class_names,
        default=class_names[: min(3, len(class_names))],
    )

expected_components = {class_name: int(expected_count) for class_name in selected_expected_classes}

st.markdown('<div class="main-title">Wiring Harness Detection Web Demo</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="subtitle">Demo phát hiện linh kiện wiring harness bằng YOLOv8, chạy trực tiếp từ model đã huấn luyện trong project.</div>',
    unsafe_allow_html=True,
)

col1, col2, col3, col4 = st.columns(4)
col1.metric("Số class", project_info["num_classes"])
col2.metric("Train images", len(project_info["train_images"]))
col3.metric("Valid images", len(project_info["valid_images"]))
col4.metric("Test images", len(test_images))

with st.expander("Thông tin model và dataset", expanded=False):
    st.write(f"Model đang dùng: {project_info['best_model_path']}")
    st.write(f"Data YAML: {project_info['data_yaml_path']}")
    st.write(f"Dataset root: {project_info['dataset_root']}")
    st.write(f"Thiết bị inference: {'GPU' if torch.cuda.is_available() else 'CPU'}")
    st.write("Danh sách class:", class_names)

source_tab, sample_tab = st.tabs(["Upload ảnh", "Test images có sẵn"])

with source_tab:
    uploaded_file = st.file_uploader("Chọn ảnh để detect", type=["jpg", "jpeg", "png", "bmp", "webp"])

    if uploaded_file is not None:
        uploaded_image = Image.open(uploaded_file).convert("RGB")
        original_rgb = np.array(uploaded_image)
        original_bgr = cv2.cvtColor(original_rgb, cv2.COLOR_RGB2BGR)

        _, rendered_rgb, detections_df, detected_counter = run_prediction(
            model,
            original_bgr,
            conf_threshold,
            iou_threshold,
            int(max_det),
        )

        left_col, right_col = st.columns(2)
        with left_col:
            st.subheader("Ảnh gốc")
            st.image(original_rgb, use_container_width=True)
        with right_col:
            st.subheader("Kết quả detection")
            st.image(rendered_rgb, use_container_width=True)

        metric_a, metric_b, metric_c = st.columns(3)
        metric_a.metric("Số box detect", len(detections_df))
        metric_b.metric("Số class detect", len(detected_counter))
        metric_c.metric("Class nổi bật", detected_counter.most_common(1)[0][0] if detected_counter else "None")

        st.subheader("Bảng detection")
        st.dataframe(detections_df, use_container_width=True)

        inspection_df, missing_items, extra_items, final_result = build_quality_table(expected_components, detected_counter)
        st.subheader("Demo kiểm tra chất lượng OK/NG")
        st.write(f"Expected components: {expected_components}")
        st.write(f"Kết luận: {final_result}")
        st.dataframe(inspection_df, use_container_width=True)
        if missing_items:
            st.warning(f"Thiếu linh kiện: {missing_items}")
        if extra_items:
            st.warning(f"Thừa linh kiện: {extra_items}")
        if final_result == "OK":
            st.success("Ảnh đạt điều kiện kiểm tra demo.")

        st.download_button(
            label="Tải ảnh kết quả",
            data=image_to_download_bytes(rendered_rgb),
            file_name="wiring_harness_detection_result.png",
            mime="image/png",
        )
    else:
        st.info("Hãy upload một ảnh để bắt đầu demo.")

with sample_tab:
    if not test_images:
        st.warning("Không tìm thấy ảnh trong tập test.")
    else:
        sample_path = st.selectbox(
            "Chọn ảnh test trong project",
            options=test_images,
            format_func=lambda path: path.name,
        )

        if sample_path is not None:
            sample_bgr = cv2.imread(str(sample_path))
            sample_rgb = cv2.cvtColor(sample_bgr, cv2.COLOR_BGR2RGB)
            _, rendered_rgb, detections_df, detected_counter = run_prediction(
                model,
                sample_bgr,
                conf_threshold,
                iou_threshold,
                int(max_det),
            )

            left_col, right_col = st.columns(2)
            with left_col:
                st.subheader("Ảnh test gốc")
                st.image(sample_rgb, use_container_width=True)
            with right_col:
                st.subheader("Kết quả detection")
                st.image(rendered_rgb, use_container_width=True)

            st.caption(f"Nguồn ảnh: {sample_path}")
            st.dataframe(detections_df, use_container_width=True)

            inspection_df, missing_items, extra_items, final_result = build_quality_table(expected_components, detected_counter)
            st.subheader("Demo kiểm tra chất lượng OK/NG")
            st.write(f"Expected components: {expected_components}")
            st.write(f"Kết luận: {final_result}")
            st.dataframe(inspection_df, use_container_width=True)
            if missing_items:
                st.warning(f"Thiếu linh kiện: {missing_items}")
            if extra_items:
                st.warning(f"Thừa linh kiện: {extra_items}")
            if final_result == "OK":
                st.success("Ảnh đạt điều kiện kiểm tra demo.")

st.markdown("---")
st.markdown("Gợi ý: dùng tab Upload ảnh để demo với ảnh riêng, hoặc tab Test images có sẵn để thuyết trình nhanh ngay trong project.")
