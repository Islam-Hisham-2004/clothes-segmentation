import json
from collections import Counter
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATASET_ROOT = PROJECT_ROOT / "Fashionpedia-Dataset"
CONFIG_PATH = PROJECT_ROOT / "configs" / "class_mapping.json"

TRAIN_JSON = DATASET_ROOT / "instances_attributes_train2020.json"
VAL_JSON = DATASET_ROOT / "instances_attributes_val2020.json"


def load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def build_class_mapping(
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


def dry_run_split(
    annotation_path: Path,
    split_name: str,
    source_to_target: dict[int, int],
    target_names: dict[int, str],
) -> None:
    print(f"\nLoading {split_name} annotations...")
    data = load_json(annotation_path)

    retained_annotations = 0
    retained_image_ids: set[int] = set()
    target_counts: Counter[int] = Counter()

    for annotation in data["annotations"]:
        source_category_id = int(annotation["category_id"])

        if source_category_id not in source_to_target:
            continue

        target_id = source_to_target[source_category_id]

        retained_annotations += 1
        retained_image_ids.add(int(annotation["image_id"]))
        target_counts[target_id] += 1

    print(f"\n{split_name.upper()} DRY-RUN SUMMARY")
    print("-" * 60)
    print(f"Original images:       {len(data['images']):,}")
    print(f"Retained images:       {len(retained_image_ids):,}")
    print(f"Original annotations:  {len(data['annotations']):,}")
    print(f"Retained annotations:  {retained_annotations:,}")

    image_reduction = 1 - (
        len(retained_image_ids) / len(data["images"])
    )
    annotation_reduction = 1 - (
        retained_annotations / len(data["annotations"])
    )

    print(f"Image reduction:       {image_reduction:.2%}")
    print(f"Annotation reduction:  {annotation_reduction:.2%}")

    print("\nRetained class distribution:")
    for target_id in sorted(target_names):
        print(
            f"{target_id:>2} | "
            f"{target_names[target_id]:<12} | "
            f"{target_counts[target_id]:,}"
        )


def analyze_mixed_images(
    annotation_path: Path,
    split_name: str,
    selected_source_ids: set[int],
) -> None:
    print(f"\nAnalyzing mixed classes in {split_name}...")
    data = load_json(annotation_path)

    categories = {
        int(category["id"]): str(category["name"])
        for category in data["categories"]
    }

    main_category_ids = set(range(28))
    excluded_main_ids = main_category_ids - selected_source_ids

    selected_by_image: dict[int, set[int]] = {}
    excluded_main_by_image: dict[int, set[int]] = {}

    excluded_annotation_counts: Counter[int] = Counter()
    excluded_image_ids: dict[int, set[int]] = {}

    for annotation in data["annotations"]:
        image_id = int(annotation["image_id"])
        category_id = int(annotation["category_id"])

        if category_id in selected_source_ids:
            selected_by_image.setdefault(image_id, set()).add(category_id)

        if category_id in excluded_main_ids:
            excluded_main_by_image.setdefault(image_id, set()).add(category_id)
            excluded_annotation_counts[category_id] += 1
            excluded_image_ids.setdefault(category_id, set()).add(image_id)

    retained_images = set(selected_by_image)
    mixed_images = retained_images.intersection(excluded_main_by_image)
    clean_images = retained_images - mixed_images

    # Count excluded categories only inside retained/mixed images
    mixed_category_annotations: Counter[int] = Counter()
    mixed_category_images: dict[int, set[int]] = {}

    for annotation in data["annotations"]:
        image_id = int(annotation["image_id"])
        category_id = int(annotation["category_id"])

        if image_id not in mixed_images:
            continue

        if category_id not in excluded_main_ids:
            continue

        mixed_category_annotations[category_id] += 1
        mixed_category_images.setdefault(category_id, set()).add(image_id)

    print(f"\n{split_name.upper()} MIXED-IMAGE ANALYSIS")
    print("-" * 70)
    print(f"Retained images:      {len(retained_images):,}")
    print(f"Clean images:         {len(clean_images):,}")
    print(f"Mixed images:         {len(mixed_images):,}")

    mixed_ratio = len(mixed_images) / max(len(retained_images), 1)
    print(f"Mixed image ratio:    {mixed_ratio:.2%}")

    print("\nExcluded main categories inside mixed images:")
    print("-" * 70)

    for category_id, annotation_count in mixed_category_annotations.most_common():
        category_name = categories.get(category_id, "unknown")
        image_count = len(mixed_category_images.get(category_id, set()))

        print(
            f"{category_id:>2} | "
            f"{category_name:<45} | "
            f"annotations: {annotation_count:>7,} | "
            f"images: {image_count:>7,}"
        )
        
def main() -> None:
    config = load_json(CONFIG_PATH)

    source_to_target, target_names = build_class_mapping(config)
    selected_source_ids = set(source_to_target)

    print("Source-to-target mapping:")
    for source_id, target_id in sorted(source_to_target.items()):
        print(
            f"source {source_id:>2} -> "
            f"target {target_id:>2} "
            f"({target_names[target_id]})"
        )

    dry_run_split(
        TRAIN_JSON,
        "train",
        source_to_target,
        target_names,
    )

    dry_run_split(
        VAL_JSON,
        "val",
        source_to_target,
        target_names,
    )

    analyze_mixed_images(
        TRAIN_JSON,
        "train",
        selected_source_ids,
    )

    analyze_mixed_images(
        VAL_JSON,
        "val",
        selected_source_ids,
    )


if __name__ == "__main__":
    main()