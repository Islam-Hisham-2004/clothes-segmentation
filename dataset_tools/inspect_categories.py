import json
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_ROOT = PROJECT_ROOT / "Fashionpedia-Dataset"

TRAIN_JSON = DATASET_ROOT / "instances_attributes_train2020.json"
VAL_JSON = DATASET_ROOT / "instances_attributes_val2020.json"

REPORTS_DIR = PROJECT_ROOT / "outputs" / "reports"
REPORTS_DIR.mkdir(parents=True, exist_ok=True)


def inspect_split(json_path: Path, split_name: str) -> pd.DataFrame:
    if not json_path.exists():
        raise FileNotFoundError(f"Annotation file not found: {json_path}")

    print(f"\nLoading {split_name} annotations...")
    with json_path.open("r", encoding="utf-8") as file:
        data = json.load(file)

    categories = {
        category["id"]: category["name"]
        for category in data["categories"]
    }

    annotation_counts = Counter()
    image_ids_per_category = defaultdict(set)

    polygon_count = 0
    rle_count = 0
    crowd_count = 0

    for annotation in data["annotations"]:
        category_id = annotation["category_id"]
        image_id = annotation["image_id"]

        annotation_counts[category_id] += 1
        image_ids_per_category[category_id].add(image_id)

        segmentation = annotation.get("segmentation")

        if isinstance(segmentation, list):
            polygon_count += 1
        elif isinstance(segmentation, dict):
            rle_count += 1

        if annotation.get("iscrowd", 0) == 1:
            crowd_count += 1

    rows = []

    for category_id, category_name in sorted(categories.items()):
        rows.append(
            {
                "split": split_name,
                "category_id": category_id,
                "category_name": category_name,
                "annotation_count": annotation_counts.get(category_id, 0),
                "image_count": len(image_ids_per_category.get(category_id, set())),
            }
        )

    report = pd.DataFrame(rows)

    print(f"\n{split_name.upper()} SUMMARY")
    print("-" * 50)
    print(f"Images:              {len(data['images']):,}")
    print(f"Annotations:         {len(data['annotations']):,}")
    print(f"Categories:          {len(data['categories']):,}")
    print(f"Polygon annotations: {polygon_count:,}")
    print(f"RLE annotations:     {rle_count:,}")
    print(f"Crowd annotations:   {crowd_count:,}")

    output_path = REPORTS_DIR / f"{split_name}_category_counts.csv"
    report.to_csv(output_path, index=False)

    print(f"\nSaved report to: {output_path}")

    return report


def main() -> None:
    train_report = inspect_split(TRAIN_JSON, "train")
    val_report = inspect_split(VAL_JSON, "val")

    combined = pd.concat([train_report, val_report], ignore_index=True)

    combined_path = REPORTS_DIR / "all_category_counts.csv"
    combined.to_csv(combined_path, index=False)

    print("\nCombined category counts:")
    print(
        combined[
            [
                "split",
                "category_id",
                "category_name",
                "annotation_count",
                "image_count",
            ]
        ].to_string(index=False)
    )

    print(f"\nSaved combined report to: {combined_path}")


if __name__ == "__main__":
    main()