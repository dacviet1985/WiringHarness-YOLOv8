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
    page_title="AI Vision Inspection - Wiring Harness",
    page_icon="🧠",
    layout="wide",
)


st.markdown(
    """
    <style>
        .main-title {
            font-size: 2.25rem;
            font-weight: 800;
            margin-bottom: 0.2rem;
            letter-spacing: 0.2px;
        }
        .subtitle {
            color: #94a3b8;
            margin-bottom: 1rem;
        }
        .caption-box {
            padding: 0.7rem 0.9rem;
            border-radius: 12px;
            border: 1px solid rgba(148, 163, 184, 0.25);
            background: rgba(15, 23, 42, 0.45);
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


def to_relative(path: Path) -> str:
    try:
        return str(path.relative_to(PROJECT_ROOT))
    except Exception:
        return str(path)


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


@st.cache_data(show_spinner=False)
def load_training_runs(runs_dir: Path) -> pd.DataFrame:
    rows = []
    for csv_path in runs_dir.rglob("results.csv"):
        try:
            df = pd.read_csv(csv_path)
        except Exception:
            continue

        if df.empty:
            continue

        run_name = to_relative(csv_path.parent)
        if "epoch" not in df.columns:
            df["epoch"] = np.arange(1, len(df) + 1)

        numeric_cols = [col for col in df.columns if col != "epoch"]
        for col in numeric_cols:
            df[col] = pd.to_numeric(df[col], errors="coerce")

        best_map50 = None
        if "metrics/mAP50(B)" in df.columns:
            best_map50 = float(df["metrics/mAP50(B)"].max())
        elif "metrics/mAP50" in df.columns:
            best_map50 = float(df["metrics/mAP50"].max())

        rows.append(
            {
                "run_name": run_name,
                "file": str(csv_path),
                "epochs": int(df["epoch"].max()),
                "best_map50": best_map50,
                "df": df,
            }
        )

    if not rows:
        return pd.DataFrame(columns=["run_name", "file", "epochs", "best_map50", "df"])
    return pd.DataFrame(rows).sort_values(by="best_map50", ascending=False, na_position="last").reset_index(drop=True)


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
    return rendered_rgb, detections_df, detected_counter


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
    return inspection_df, missing_items, extra_items


def evaluate_inspection(
    detections_df: pd.DataFrame,
    expected_components: dict[str, int],
    mandatory_classes: set[str],
    min_mean_confidence: float,
    min_box_confidence: float,
    max_missing_ratio: float,
):
    detected_counter = Counter(detections_df["class_name"]) if not detections_df.empty else Counter()
    inspection_df, missing_items, extra_items = build_quality_table(expected_components, detected_counter)

    mean_conf = float(detections_df["confidence"].mean()) if not detections_df.empty else 0.0
    low_conf_boxes = int((detections_df["confidence"] < min_box_confidence).sum()) if not detections_df.empty else 0

    total_expected = max(int(sum(expected_components.values())), 1)
    total_missing = int(sum(missing_items.values()))
    total_extra = int(sum(extra_items.values()))
    missing_ratio = total_missing / total_expected

    mandatory_missing = [name for name in sorted(mandatory_classes) if detected_counter.get(name, 0) <= 0]

    coverage_score = max(0.0, 1.0 - (total_missing / total_expected))
    conf_score = max(0.0, min(1.0, (mean_conf - min_box_confidence) / max(1e-6, (1.0 - min_box_confidence))))
    extra_penalty = min(1.0, total_extra / total_expected)
    score = 100.0 * (0.6 * coverage_score + 0.3 * conf_score + 0.1 * (1.0 - extra_penalty))

    reasons = []
    decision = "OK"
    if mandatory_missing:
        decision = "NG"
        reasons.append(f"Thiếu class bắt buộc: {mandatory_missing}")
    if missing_ratio > max_missing_ratio:
        decision = "NG"
        reasons.append(f"Tỉ lệ thiếu linh kiện cao ({missing_ratio:.1%} > {max_missing_ratio:.1%})")
    if total_extra > 0 and decision == "OK":
        decision = "RECHECK"
        reasons.append("Có linh kiện thừa so với BOM kỳ vọng")
    if mean_conf < min_mean_confidence and decision == "OK":
        decision = "RECHECK"
        reasons.append(f"Confidence trung bình thấp ({mean_conf:.2f} < {min_mean_confidence:.2f})")
    if low_conf_boxes > 0 and decision == "OK":
        decision = "RECHECK"
        reasons.append(f"Có {low_conf_boxes} box dưới ngưỡng confidence tối thiểu")

    if decision == "NG":
        score = min(score, 59.0)
    elif decision == "RECHECK":
        score = min(max(score, 60.0), 79.0)
    else:
        score = max(score, 80.0)

    if score >= 85:
        severity = "PASS"
    elif score >= 70:
        severity = "CHECK"
    else:
        severity = "FAIL"

    return {
        "inspection_df": inspection_df,
        "detected_counter": detected_counter,
        "missing_items": missing_items,
        "extra_items": extra_items,
        "decision": decision,
        "quality_score": round(float(score), 2),
        "severity": severity,
        "mean_confidence": round(mean_conf, 4),
        "low_conf_boxes": low_conf_boxes,
        "missing_ratio": round(missing_ratio, 4),
        "reasons": reasons,
    }


def image_to_download_bytes(image_rgb: np.ndarray) -> bytes:
    pil_image = Image.fromarray(image_rgb)
    buffer = BytesIO()
    pil_image.save(buffer, format="PNG")
    return buffer.getvalue()


def dataframe_to_csv_bytes(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False).encode("utf-8")


def default_expected_df(class_names: list[str], default_count: int = 1) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "class_name": class_names,
            "expected": [default_count for _ in class_names],
            "mandatory": [False for _ in class_names],
        }
    )


def parse_expected_table(df: pd.DataFrame) -> tuple[dict[str, int], set[str]]:
    work_df = df.copy()
    work_df["expected"] = pd.to_numeric(work_df["expected"], errors="coerce").fillna(0).astype(int).clip(lower=0)
    work_df["mandatory"] = work_df["mandatory"].astype(bool)

    expected_components = {
        row["class_name"]: int(row["expected"])
        for _, row in work_df.iterrows()
        if int(row["expected"]) > 0
    }
    mandatory_classes = set(work_df.loc[work_df["mandatory"], "class_name"].tolist())
    return expected_components, mandatory_classes


def render_decision_badge(decision: str):
    if decision == "OK":
        st.success("Kết luận: OK")
    elif decision == "RECHECK":
        st.warning("Kết luận: RECHECK")
    else:
        st.error("Kết luận: NG")


def render_inspection_result(
    title: str,
    original_rgb: np.ndarray,
    rendered_rgb: np.ndarray,
    detections_df: pd.DataFrame,
    evaluation: dict,
    key_prefix: str,
):
    st.subheader(title)

    left_col, right_col = st.columns(2)
    with left_col:
        st.image(original_rgb, caption="Ảnh gốc", use_container_width=True)
    with right_col:
        st.image(rendered_rgb, caption="Ảnh sau detection", use_container_width=True)

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Boxes", len(detections_df))
    m2.metric("Detected classes", len(evaluation["detected_counter"]))
    m3.metric("Quality score", evaluation["quality_score"])
    m4.metric("Mean confidence", evaluation["mean_confidence"])
    m5.metric("Severity", evaluation["severity"])

    render_decision_badge(evaluation["decision"])

    if evaluation["reasons"]:
        for reason in evaluation["reasons"]:
            st.caption(f"• {reason}")

    det_col, quality_col = st.columns(2)
    with det_col:
        st.markdown("**Bảng detection**")
        st.dataframe(detections_df, use_container_width=True)
    with quality_col:
        st.markdown("**Bảng kiểm định theo BOM kỳ vọng**")
        st.dataframe(evaluation["inspection_df"], use_container_width=True)

    if evaluation["missing_items"]:
        st.warning(f"Thiếu linh kiện: {evaluation['missing_items']}")
    if evaluation["extra_items"]:
        st.warning(f"Thừa linh kiện: {evaluation['extra_items']}")

    dl1, dl2 = st.columns(2)
    with dl1:
        st.download_button(
            label="Tải ảnh kết quả",
            data=image_to_download_bytes(rendered_rgb),
            file_name="inspection_result.png",
            mime="image/png",
            use_container_width=True,
            key=f"{key_prefix}_download_image",
        )
    with dl2:
        st.download_button(
            label="Tải bảng detection (CSV)",
            data=dataframe_to_csv_bytes(detections_df),
            file_name="inspection_detections.csv",
            mime="text/csv",
            use_container_width=True,
            key=f"{key_prefix}_download_csv",
        )


project_info = load_project_info()
class_names = project_info["class_names"]
test_images = project_info["test_images"]
training_runs_df = load_training_runs(RUNS_DIR)


with st.sidebar:
    st.header("⚙️ Inspection Configuration")
    conf_threshold = st.slider("Confidence threshold", 0.05, 0.95, 0.25, 0.05)
    iou_threshold = st.slider("IoU threshold", 0.10, 0.95, 0.45, 0.05)
    max_det = st.slider("Max detections", 1, 200, 30, 1)

    st.markdown("---")
    st.subheader("Quality policy")
    min_mean_confidence = st.slider("Mean confidence tối thiểu", 0.10, 0.95, 0.45, 0.05)
    min_box_confidence = st.slider("Confidence tối thiểu / box", 0.05, 0.95, 0.25, 0.05)
    max_missing_ratio = st.slider("Ngưỡng tỉ lệ thiếu linh kiện", 0.00, 1.00, 0.15, 0.05)

    default_count = st.number_input("Default BOM count / class", min_value=0, max_value=20, value=1, step=1)


st.markdown('<div class="main-title">AI Vision Inspection for Wiring Harness</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="subtitle">Nâng cấp từ bài toán detection sang hệ thống kiểm định chất lượng công nghiệp (Detect + Rule Engine + Quality Score + Analytics).</div>',
    unsafe_allow_html=True,
)

col1, col2, col3, col4, col5 = st.columns(5)
col1.metric("Classes", project_info["num_classes"])
col2.metric("Train", len(project_info["train_images"]))
col3.metric("Valid", len(project_info["valid_images"]))
col4.metric("Test", len(test_images))
col5.metric("Device", "GPU" if torch.cuda.is_available() else "CPU")

with st.expander("Model & Dataset Info", expanded=False):
    st.write(f"Model: {project_info['best_model_path']}")
    st.write(f"Data YAML: {project_info['data_yaml_path']}")
    st.write(f"Dataset root: {project_info['dataset_root']}")
    st.write("Class list:", class_names)

if "expected_table" not in st.session_state:
    st.session_state["expected_table"] = default_expected_df(class_names, default_count=int(default_count))

with st.expander("BOM / Expected Components Setup", expanded=True):
    st.caption("Thiết lập số lượng kỳ vọng theo từng class và đánh dấu class bắt buộc để ra quyết định OK/RECHECK/NG.")

    if st.button("Reset theo default", use_container_width=True):
        st.session_state["expected_table"] = default_expected_df(class_names, default_count=int(default_count))

    edited_expected_df = st.data_editor(
        st.session_state["expected_table"],
        use_container_width=True,
        num_rows="fixed",
        hide_index=True,
        column_config={
            "class_name": st.column_config.TextColumn("class_name", disabled=True),
            "expected": st.column_config.NumberColumn("expected", min_value=0, max_value=100, step=1),
            "mandatory": st.column_config.CheckboxColumn("mandatory"),
        },
    )
    st.session_state["expected_table"] = edited_expected_df

expected_components, mandatory_classes = parse_expected_table(st.session_state["expected_table"])


@st.cache_resource(show_spinner=False)
def get_cached_model(weights_path: str):
    return load_model(weights_path)

tab_inspect, tab_batch, tab_training, tab_overview = st.tabs(
    [
        "🔍 Inspection Studio",
        "📊 Batch Analytics",
        "📈 Training Analytics",
        "🧾 Thesis Overview",
    ]
)

with tab_inspect:
    source_tab, sample_tab = st.tabs(["Upload ảnh", "Test images có sẵn"])

    with source_tab:
        uploaded_file = st.file_uploader("Chọn ảnh để inspect", type=["jpg", "jpeg", "png", "bmp", "webp"])

        if uploaded_file is not None:
            with st.spinner("Đang nạp model YOLOv8..."):
                model = get_cached_model(str(project_info["best_model_path"]))

            uploaded_image = Image.open(uploaded_file).convert("RGB")
            original_rgb = np.array(uploaded_image)
            original_bgr = cv2.cvtColor(original_rgb, cv2.COLOR_RGB2BGR)

            rendered_rgb, detections_df, _ = run_prediction(
                model,
                original_bgr,
                conf_threshold,
                iou_threshold,
                int(max_det),
            )
            evaluation = evaluate_inspection(
                detections_df,
                expected_components,
                mandatory_classes,
                min_mean_confidence,
                min_box_confidence,
                max_missing_ratio,
            )
            render_inspection_result(
                "Kết quả inspection (Upload)",
                original_rgb,
                rendered_rgb,
                detections_df,
                evaluation,
                key_prefix="upload",
            )
        else:
            st.info("Hãy upload ảnh để chạy inspection.")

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
                if sample_bgr is None:
                    st.error("Không thể đọc ảnh test đã chọn.")
                else:
                    with st.spinner("Đang nạp model YOLOv8..."):
                        model = get_cached_model(str(project_info["best_model_path"]))

                    sample_rgb = cv2.cvtColor(sample_bgr, cv2.COLOR_BGR2RGB)
                    rendered_rgb, detections_df, _ = run_prediction(
                        model,
                        sample_bgr,
                        conf_threshold,
                        iou_threshold,
                        int(max_det),
                    )
                    evaluation = evaluate_inspection(
                        detections_df,
                        expected_components,
                        mandatory_classes,
                        min_mean_confidence,
                        min_box_confidence,
                        max_missing_ratio,
                    )
                    st.caption(f"Nguồn ảnh: {to_relative(sample_path)}")
                    render_inspection_result(
                        "Kết quả inspection (Sample)",
                        sample_rgb,
                        rendered_rgb,
                        detections_df,
                        evaluation,
                        key_prefix="sample",
                    )

with tab_batch:
    st.subheader("Batch Evaluation trên tập test")
    if not test_images:
        st.warning("Không có ảnh test để đánh giá batch.")
    else:
        max_default = min(30, len(test_images))
        num_eval = st.slider("Số ảnh test chạy batch", 1, len(test_images), max_default, 1)
        selected_batch = st.multiselect(
            "Chọn ảnh (để trống sẽ lấy top theo slider)",
            options=test_images,
            default=[],
            format_func=lambda path: path.name,
        )
        batch_list = selected_batch if selected_batch else test_images[:num_eval]

        if st.button("Run Batch Inspection", use_container_width=True):
            with st.spinner("Đang nạp model YOLOv8..."):
                model = get_cached_model(str(project_info["best_model_path"]))

            progress = st.progress(0.0)
            batch_rows = []

            for idx, img_path in enumerate(batch_list, start=1):
                bgr = cv2.imread(str(img_path))
                if bgr is None:
                    continue
                rendered_rgb, detections_df, detected_counter = run_prediction(
                    model,
                    bgr,
                    conf_threshold,
                    iou_threshold,
                    int(max_det),
                )
                _ = rendered_rgb
                eval_result = evaluate_inspection(
                    detections_df,
                    expected_components,
                    mandatory_classes,
                    min_mean_confidence,
                    min_box_confidence,
                    max_missing_ratio,
                )
                top_class = detected_counter.most_common(1)[0][0] if detected_counter else "None"

                batch_rows.append(
                    {
                        "image": to_relative(img_path),
                        "decision": eval_result["decision"],
                        "quality_score": eval_result["quality_score"],
                        "severity": eval_result["severity"],
                        "mean_confidence": eval_result["mean_confidence"],
                        "boxes": len(detections_df),
                        "detected_classes": len(eval_result["detected_counter"]),
                        "missing_ratio": eval_result["missing_ratio"],
                        "top_class": top_class,
                    }
                )
                progress.progress(idx / len(batch_list))

            if not batch_rows:
                st.error("Batch không có kết quả hợp lệ.")
            else:
                batch_df = pd.DataFrame(batch_rows)
                st.success(f"Hoàn thành batch trên {len(batch_df)} ảnh.")

                k1, k2, k3, k4 = st.columns(4)
                k1.metric("Avg quality score", round(float(batch_df["quality_score"].mean()), 2))
                k2.metric("OK", int((batch_df["decision"] == "OK").sum()))
                k3.metric("RECHECK", int((batch_df["decision"] == "RECHECK").sum()))
                k4.metric("NG", int((batch_df["decision"] == "NG").sum()))

                st.markdown("**Decision distribution**")
                decision_count = batch_df["decision"].value_counts().rename_axis("decision").to_frame("count")
                st.bar_chart(decision_count)

                st.markdown("**Batch results table**")
                st.dataframe(batch_df.sort_values(by=["decision", "quality_score"], ascending=[True, False]), use_container_width=True)

                st.download_button(
                    label="Tải Batch Report (CSV)",
                    data=dataframe_to_csv_bytes(batch_df),
                    file_name="batch_inspection_report.csv",
                    mime="text/csv",
                    use_container_width=True,
                )

with tab_training:
    st.subheader("Training Performance Analytics")
    if training_runs_df.empty:
        st.info("Không tìm thấy results.csv trong runs/.")
    else:
        show_df = training_runs_df[["run_name", "epochs", "best_map50"]].copy()
        st.dataframe(show_df, use_container_width=True)

        selected_run = st.selectbox("Chọn run để xem chi tiết", options=training_runs_df["run_name"].tolist())
        run_row = training_runs_df.loc[training_runs_df["run_name"] == selected_run].iloc[0]
        run_df = run_row["df"]

        metric_options = [
            col
            for col in run_df.columns
            if col not in {"epoch"}
            and pd.api.types.is_numeric_dtype(run_df[col])
        ]
        default_metrics = [m for m in ["train/box_loss", "val/box_loss", "metrics/mAP50(B)", "metrics/precision(B)", "metrics/recall(B)"] if m in metric_options]
        selected_metrics = st.multiselect("Chọn metric", metric_options, default=default_metrics[:3] if default_metrics else metric_options[:3])

        if selected_metrics:
            chart_df = run_df[["epoch"] + selected_metrics].set_index("epoch")
            st.line_chart(chart_df)

        best_map_col = "metrics/mAP50(B)" if "metrics/mAP50(B)" in run_df.columns else ("metrics/mAP50" if "metrics/mAP50" in run_df.columns else None)
        if best_map_col is not None:
            best_idx = run_df[best_map_col].idxmax()
            best_row = run_df.loc[best_idx]
            st.success(f"Best {best_map_col}: {best_row[best_map_col]:.4f} tại epoch {int(best_row['epoch'])}")

with tab_overview:
    st.subheader("Điểm mới cho báo cáo luận án")
    st.markdown(
        """
        - Nâng cấp từ **Object Detection** sang **AI Vision Inspection System**.
        - Tích hợp **Rule-based Quality Engine**: quyết định `OK / RECHECK / NG`.
        - Có **Quality Score** để lượng hoá chất lượng từng ảnh.
        - Có **Batch Analytics** và xuất **CSV report** cho đánh giá vận hành.
        - Có **Training Analytics** trực quan để so sánh run và lựa chọn mô hình tốt nhất.
        """
    )

    st.markdown("<div class='caption-box'>Gợi ý khi thuyết trình: trình bày baseline cũ (detect-only) và phiên bản mới (inspection system) để nhấn mạnh tính ứng dụng công nghiệp.</div>", unsafe_allow_html=True)

st.markdown("---")
st.markdown("Demo đã sẵn sàng cho báo cáo cuối khoá: Detection + Inspection + Analytics + Report Export.")
