import copy
import json
from collections import Counter
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]

RAW_DATASET_ROOT = PROJECT_ROOT / "Fashionpedia-Dataset"
CONFIG_PATH = PROJECT_ROOT / "configs" / "class_mapping.json"

OUTPUT_ROOT = PROJECT_ROOT / "outputs" / "filtered_coco"
ANNOTATIONS_DIR = OUTPUT_ROOT / "annotations"

TRAIN_JSON = RAW_DATASET_ROOT / "instances_attributes_train2020.json"
VAL_JSON = RAW_DATASET_ROOT / "instances_attributes_val2020.json"


def load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def save_json(data: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as file:
        json.dump(data, file, ensure_ascii=False)


def build_mapping(
    config: dict[str, Any],
) -> tuple[dict[int, int], dict[int, str]]:
    source_to_target: dict[int, int] = {}
    target_names: dict[int, str] = {}

    for item in config["selected_classes"]:
        target_id = int(item["target_id"])
        target_name = str(item["target_name"])

        target_names[target_id] = target_name

        for source_id in item["source_category_ids"]:
            source_to_target[int(source_id)] = target_id

    return source_to_target, target_names


def filter_split(
    input_json: Path,
    output_json: Path,
    split_name: str,
    source_to_target: dict[int, int],
    target_names: dict[int, str],
) -> None:
    print(f"\nLoading {split_name} data...")
    data = load_json(input_json)

    retained_annotations: list[dict[str, Any]] = []
    retained_image_ids: set[int] = set()
    class_counts: Counter[int] = Counter()

    next_annotation_id = 1

    for annotation in data["annotations"]:
        source_category_id = int(annotation["category_id"])

        if source_category_id not in source_to_target:
            continue

        filtered_annotation = copy.deepcopy(annotation)

        target_id = source_to_target[source_category_id]

        filtered_annotation["id"] = next_annotation_id
        filtered_annotation["category_id"] = target_id

        retained_annotations.append(filtered_annotation)
        retained_image_ids.add(int(annotation["image_id"]))
        class_counts[target_id] += 1

        next_annotation_id += 1

    retained_images = [
        image
        for image in data["images"]
        if int(image["id"]) in retained_image_ids
    ]

    filtered_categories = [
        {
            "id": target_id,
            "name": target_names[target_id],
            "supercategory": "garment",
        }
        for target_id in sorted(target_names)
    ]

    filtered_data: dict[str, Any] = {
        "info": data.get("info", {}),
        "licenses": data.get("licenses", []),
        "images": retained_images,
        "annotations": retained_annotations,
        "categories": filtered_categories,
    }

    save_json(filtered_data, output_json)

    print(f"\n{split_name.upper()} FILTERED COCO SUMMARY")
    print("-" * 60)
    print(f"Images:       {len(retained_images):,}")
    print(f"Annotations:  {len(retained_annotations):,}")
    print(f"Categories:   {len(filtered_categories):,}")
    print(f"Saved to:     {output_json}")

    print("\nClass distribution:")
    for target_id in sorted(target_names):
        print(
            f"{target_id:>2} | "
            f"{target_names[target_id]:<12} | "
            f"{class_counts[target_id]:,}"
        )


def main() -> None:
    config = load_json(CONFIG_PATH)
    source_to_target, target_names = build_mapping(config)

    ANNOTATIONS_DIR.mkdir(parents=True, exist_ok=True)

    filter_split(
        input_json=TRAIN_JSON,
        output_json=ANNOTATIONS_DIR / "instances_train_filtered.json",
        split_name="train",
        source_to_target=source_to_target,
        target_names=target_names,
    )

    filter_split(
        input_json=VAL_JSON,
        output_json=ANNOTATIONS_DIR / "instances_val_filtered.json",
        split_name="val",
        source_to_target=source_to_target,
        target_names=target_names,
    )


if __name__ == "__main__":
    main()