import json
from collections import Counter
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]

FILTERED_ROOT = PROJECT_ROOT / "outputs" / "filtered_coco"
ANNOTATIONS_DIR = FILTERED_ROOT / "annotations"

TRAIN_JSON = ANNOTATIONS_DIR / "instances_train_filtered.json"
VAL_JSON = ANNOTATIONS_DIR / "instances_val_filtered.json"


def load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def validate_split(path: Path, split_name: str) -> None:
    print(f"\nValidating {split_name}...")
    data = load_json(path)

    image_ids = {int(image["id"]) for image in data["images"]}
    category_ids = {int(category["id"]) for category in data["categories"]}

    annotation_ids: set[int] = set()

    errors: Counter[str] = Counter()
    polygon_annotations = 0
    rle_annotations = 0

    for annotation in data["annotations"]:
        annotation_id = int(annotation["id"])
        image_id = int(annotation["image_id"])
        category_id = int(annotation["category_id"])

        if annotation_id in annotation_ids:
            errors["duplicate_annotation_id"] += 1
        annotation_ids.add(annotation_id)

        if image_id not in image_ids:
            errors["missing_image_id"] += 1

        if category_id not in category_ids:
            errors["missing_category_id"] += 1

        bbox = annotation.get("bbox", [])
        if len(bbox) != 4:
            errors["invalid_bbox_length"] += 1
        else:
            _, _, width, height = bbox
            if width <= 0 or height <= 0:
                errors["non_positive_bbox"] += 1

        segmentation = annotation.get("segmentation")

        if isinstance(segmentation, list):
            polygon_annotations += 1

            if len(segmentation) == 0:
                errors["empty_segmentation"] += 1

            for polygon in segmentation:
                if len(polygon) < 6:
                    errors["polygon_too_short"] += 1

                if len(polygon) % 2 != 0:
                    errors["polygon_odd_coordinate_count"] += 1

        elif isinstance(segmentation, dict):
            rle_annotations += 1

            if "size" not in segmentation or "counts" not in segmentation:
                errors["invalid_rle"] += 1

        else:
            errors["unknown_segmentation_type"] += 1

        area = annotation.get("area", 0)
        if area <= 0:
            errors["non_positive_area"] += 1

    expected_category_ids = set(range(1, len(category_ids) + 1))

    print(f"\n{split_name.upper()} VALIDATION SUMMARY")
    print("-" * 60)
    print(f"Images:               {len(image_ids):,}")
    print(f"Annotations:          {len(data['annotations']):,}")
    print(f"Categories:           {len(category_ids):,}")
    print(f"Polygon annotations:  {polygon_annotations:,}")
    print(f"RLE annotations:      {rle_annotations:,}")
    print(f"Category IDs:         {sorted(category_ids)}")

    if category_ids != expected_category_ids:
        errors["non_contiguous_category_ids"] += 1

    if errors:
        print("\nValidation issues:")
        for error_name, count in errors.items():
            print(f"- {error_name}: {count:,}")
    else:
        print("\nNo structural validation issues found.")


def main() -> None:
    validate_split(TRAIN_JSON, "train")
    validate_split(VAL_JSON, "val")


if __name__ == "__main__":
    main()