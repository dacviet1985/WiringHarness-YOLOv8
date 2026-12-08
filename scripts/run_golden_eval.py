from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path

import cv2
import pandas as pd
import yaml
from ultralytics import YOLO


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_DIR = PROJECT_ROOT / "wiring-harness-connectors-detection.v7i.yolov8"
DATA_YAML = DATASET_DIR / "data.yaml"
TEST_IMAGES = DATASET_DIR / "test" / "images"
TEST_LABELS = DATASET_DIR / "test" / "labels"
EVAL_DIR = PROJECT_ROOT / "eval"
GOLDEN_CSV = EVAL_DIR / "golden_set.csv"
RESULTS_CSV = EVAL_DIR / "eval_results.csv"
SUMMARY_MD = EVAL_DIR / "evaluation_summary.md"


def load_class_names() -> list[str]:
    cfg = yaml.safe_load(DATA_YAML.read_text(encoding="utf-8"))
    names = cfg.get("names", [])
    if isinstance(names, dict):
        return [names[k] for k in sorted(names, key=lambda x: int(x))]
    return list(names)


def find_best_weights() -> Path:
    candidates = [p for p in (PROJECT_ROOT / "runs").rglob("best.pt") if p.is_file()]
    if not candidates:
        raise FileNotFoundError("Không tìm thấy best.pt trong runs/")
    return max(candidates, key=lambda p: p.stat().st_mtime)


def read_label_counts(label_path: Path, class_names: list[str]) -> Counter:
    counts: Counter = Counter()
    if not label_path.exists():
        return counts
    lines = label_path.read_text(encoding="utf-8").strip().splitlines()
    for line in lines:
        parts = line.split()
        if not parts:
            continue
        cls_id = int(float(parts[0]))
        if 0 <= cls_id < len(class_names):
            counts[class_names[cls_id]] += 1
    return counts


def counts_to_jsonable(counts: Counter, class_names: list[str]) -> str:
    obj = {name: int(counts.get(name, 0)) for name in class_names if counts.get(name, 0) > 0}
    return json.dumps(obj, ensure_ascii=False)


def create_golden_set_if_missing(class_names: list[str], min_cases: int = 12) -> None:
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    if GOLDEN_CSV.exists():
        df = pd.read_csv(GOLDEN_CSV)
        if len(df) >= 10:
            return

    image_files = sorted([p for p in TEST_IMAGES.iterdir() if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}])[:min_cases]

    rows = []
    for idx, img_path in enumerate(image_files, start=1):
        label_name = f"{img_path.stem}.txt"
        label_path = TEST_LABELS / label_name
        gt_counts = read_label_counts(label_path, class_names)
        rows.append(
            {
                "case_id": f"case_{idx:03d}",
                "image_path": img_path.relative_to(PROJECT_ROOT).as_posix(),
                "label_path": label_path.relative_to(PROJECT_ROOT).as_posix(),
                "expected_counts_json": counts_to_jsonable(gt_counts, class_names),
                "notes": "auto-generated from YOLO labels",
            }
        )

    with GOLDEN_CSV.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["case_id", "image_path", "label_path", "expected_counts_json", "notes"])
        writer.writeheader()
        writer.writerows(rows)


def predict_counts(model: YOLO, image_path: Path, conf: float = 0.25, iou: float = 0.45) -> Counter:
    image_bgr = cv2.imread(str(image_path))
    result = model.predict(source=image_bgr, conf=conf, iou=iou, verbose=False)[0]
    counter: Counter = Counter()
    if result.boxes is None or len(result.boxes) == 0:
        return counter

    cls_ids = result.boxes.cls.cpu().numpy().astype(int)
    names = result.names
    for cls_id in cls_ids:
        if isinstance(names, dict):
            name = names.get(int(cls_id), str(cls_id))
        else:
            name = names[int(cls_id)]
        counter[name] += 1
    return counter


def evaluate():
    class_names = load_class_names()
    create_golden_set_if_missing(class_names)

    golden_df = pd.read_csv(GOLDEN_CSV)
    if len(golden_df) < 10:
        raise RuntimeError("golden_set.csv cần tối thiểu 10 ca")

    weights = find_best_weights()
    model = YOLO(str(weights))

    rows = []
    for _, row in golden_df.iterrows():
        image_path = PROJECT_ROOT / row["image_path"]
        gt_counts = Counter(json.loads(row["expected_counts_json"]))
        pred_counts = predict_counts(model, image_path)

        all_classes = sorted(set(gt_counts) | set(pred_counts))
        abs_error = 0
        for name in all_classes:
            abs_error += abs(int(gt_counts.get(name, 0)) - int(pred_counts.get(name, 0)))

        gt_total = max(sum(gt_counts.values()), 1)
        match_ratio = max(0.0, 1.0 - abs_error / gt_total)

        rows.append(
            {
                "case_id": row["case_id"],
                "image_path": row["image_path"],
                "gt_counts_json": json.dumps(dict(gt_counts), ensure_ascii=False),
                "pred_counts_json": json.dumps(dict(pred_counts), ensure_ascii=False),
                "abs_count_error": abs_error,
                "gt_total": gt_total,
                "match_ratio": round(match_ratio, 4),
            }
        )

    result_df = pd.DataFrame(rows)
    result_df.to_csv(RESULTS_CSV, index=False, encoding="utf-8")

    avg_match = float(result_df["match_ratio"].mean())
    worst3 = result_df.sort_values(by=["match_ratio", "abs_count_error"], ascending=[True, False]).head(3)

    lines = [
        "# Evaluation Summary",
        "",
        f"- Model: `{weights.relative_to(PROJECT_ROOT).as_posix()}`",
        f"- Số ca đánh giá: **{len(result_df)}**",
        f"- Match ratio trung bình (đếm linh kiện): **{avg_match:.4f}**",
        "",
        "## 3 ca lỗi cần phân tích",
        "",
    ]

    for _, r in worst3.iterrows():
        lines.extend(
            [
                f"### {r['case_id']}",
                f"- Ảnh: `{r['image_path']}`",
                f"- GT: `{r['gt_counts_json']}`",
                f"- Pred: `{r['pred_counts_json']}`",
                f"- abs_count_error: `{int(r['abs_count_error'])}`",
                f"- match_ratio: `{float(r['match_ratio']):.4f}`",
                "- Nhận xét gợi ý: kiểm tra hiện tượng che khuất / ánh sáng / class gần giống gây nhầm lẫn.",
                "",
            ]
        )

    SUMMARY_MD.write_text("\n".join(lines), encoding="utf-8")
    print(f"Saved: {GOLDEN_CSV}")
    print(f"Saved: {RESULTS_CSV}")
    print(f"Saved: {SUMMARY_MD}")


if __name__ == "__main__":
    evaluate()
