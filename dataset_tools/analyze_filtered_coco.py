import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean
from typing import Any

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]

ANNOTATIONS_DIR = (
    PROJECT_ROOT
    / "outputs"
    / "filtered_coco"
    / "annotations"
)

TRAIN_JSON = ANNOTATIONS_DIR / "instances_train_filtered.json"
VAL_JSON = ANNOTATIONS_DIR / "instances_val_filtered.json"

REPORTS_DIR = PROJECT_ROOT / "outputs" / "reports"
REPORTS_DIR.mkdir(parents=True, exist_ok=True)


def load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def analyze_split(
    annotation_path: Path,
    split_name: str,
) -> pd.DataFrame:
    print(f"\nLoading {split_name} filtered dataset...")
    data = load_json(annotation_path)

    category_names = {
        int(category["id"]): str(category["name"])
        for category in data["categories"]
    }

    images_by_id = {
        int(image["id"]): image
        for image in data["images"]
    }

    annotation_count: Counter[int] = Counter()
    images_per_category: dict[int, set[int]] = defaultdict(set)

    bbox_area_ratios: dict[int, list[float]] = defaultdict(list)
    polygon_point_counts: dict[int, list[int]] = defaultdict(list)

    small_objects: Counter[int] = Counter()
    medium_objects: Counter[int] = Counter()
    large_objects: Counter[int] = Counter()

    for annotation in data["annotations"]:
        category_id = int(annotation["category_id"])
        image_id = int(annotation["image_id"])

        annotation_count[category_id] += 1
        images_per_category[category_id].add(image_id)

        image_info = images_by_id[image_id]
        image_area = (
            float(image_info["width"])
            * float(image_info["height"])
        )

        bbox = annotation["bbox"]
        bbox_area = float(bbox[2]) * float(bbox[3])

        if image_area > 0:
            bbox_area_ratios[category_id].append(
                bbox_area / image_area
            )

        # Standard COCO object-size groups based on annotation area.
        object_area = float(annotation.get("area", bbox_area))

        if object_area < 32 ** 2:
            small_objects[category_id] += 1
        elif object_area < 96 ** 2:
            medium_objects[category_id] += 1
        else:
            large_objects[category_id] += 1

        segmentation = annotation.get("segmentation")

        if isinstance(segmentation, list):
            total_points = 0

            for polygon in segmentation:
                total_points += len(polygon) // 2

            polygon_point_counts[category_id].append(total_points)

    rows: list[dict[str, Any]] = []

    for category_id in sorted(category_names):
        annotations = annotation_count[category_id]
        image_count = len(images_per_category[category_id])

        average_instances = (
            annotations / image_count
            if image_count > 0
            else 0.0
        )

        average_bbox_ratio = (
            mean(bbox_area_ratios[category_id])
            if bbox_area_ratios[category_id]
            else 0.0
        )

        average_polygon_points = (
            mean(polygon_point_counts[category_id])
            if polygon_point_counts[category_id]
            else 0.0
        )

        rows.append(
            {
                "split": split_name,
                "category_id": category_id,
                "category_name": category_names[category_id],
                "annotation_count": annotations,
                "image_count": image_count,
                "average_instances_per_image": round(
                    average_instances,
                    3,
                ),
                "average_bbox_area_percent": round(
                    average_bbox_ratio * 100,
                    3,
                ),
                "average_polygon_points": round(
                    average_polygon_points,
                    2,
                ),
                "small_objects": small_objects[category_id],
                "medium_objects": medium_objects[category_id],
                "large_objects": large_objects[category_id],
            }
        )

    report = pd.DataFrame(rows)

    output_path = (
        REPORTS_DIR
        / f"{split_name}_filtered_dataset_analysis.csv"
    )

    report.to_csv(output_path, index=False)

    print(f"\n{split_name.upper()} DATASET ANALYSIS")
    print("-" * 110)

    print(
        report[
            [
                "category_name",
                "annotation_count",
                "image_count",
                "average_instances_per_image",
                "average_bbox_area_percent",
                "small_objects",
                "medium_objects",
                "large_objects",
            ]
        ].to_string(index=False)
    )

    print(f"\nSaved report to: {output_path}")

    return report


def main() -> None:
    train_report = analyze_split(
        TRAIN_JSON,
        "train",
    )

    val_report = analyze_split(
        VAL_JSON,
        "val",
    )

    combined_report = pd.concat(
        [train_report, val_report],
        ignore_index=True,
    )

    combined_path = (
        REPORTS_DIR
        / "filtered_dataset_analysis_all_splits.csv"
    )

    combined_report.to_csv(combined_path, index=False)

    print(f"\nSaved combined report to: {combined_path}")


if __name__ == "__main__":
    main()