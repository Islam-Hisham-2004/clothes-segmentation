import json
import os
import shutil
from pathlib import Path
from typing import Any

from tqdm import tqdm


PROJECT_ROOT = Path(__file__).resolve().parents[1]

V1_ROOT = PROJECT_ROOT / "outputs" / "Fashionpedia-v1-COCO"
V2_ROOT = PROJECT_ROOT / "outputs" / "Fashionpedia-v2-COCO"

CONFIG_SOURCE = V1_ROOT / "class_mapping.json"
REPORTS_SOURCE = V1_ROOT / "reports"

TRAIN_JSON = V2_ROOT / "annotations" / "instances_train.json"
VAL_JSON = V2_ROOT / "annotations" / "instances_val.json"


def load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def link_images_for_split(
    annotation_path: Path,
    source_images_dir: Path,
    destination_images_dir: Path,
    split_name: str,
) -> tuple[int, int, int]:
    data = load_json(annotation_path)

    destination_images_dir.mkdir(parents=True, exist_ok=True)

    linked_count = 0
    copied_fallback_count = 0
    missing_count = 0

    for image_info in tqdm(
        data["images"],
        desc=f"Packaging {split_name} images",
    ):
        file_name = str(image_info["file_name"])

        source_path = source_images_dir / file_name
        destination_path = destination_images_dir / file_name

        if not source_path.exists():
            missing_count += 1
            continue

        if destination_path.exists():
            linked_count += 1
            continue

        try:
            os.link(source_path, destination_path)
            linked_count += 1
        except OSError:
            shutil.copy2(source_path, destination_path)
            copied_fallback_count += 1

    return linked_count, copied_fallback_count, missing_count


def copy_metadata_files() -> None:
    if CONFIG_SOURCE.exists():
        shutil.copy2(
            CONFIG_SOURCE,
            V2_ROOT / "class_mapping.json",
        )

    if REPORTS_SOURCE.exists():
        destination_reports = V2_ROOT / "reports"

        if destination_reports.exists():
            shutil.rmtree(destination_reports)

        shutil.copytree(
            REPORTS_SOURCE,
            destination_reports,
        )


def create_readme() -> None:
    train_data = load_json(TRAIN_JSON)
    val_data = load_json(VAL_JSON)

    readme_content = f"""# Fashionpedia-v2-COCO

Cleaned COCO-format instance segmentation dataset derived from Fashionpedia-v1-COCO.

## Changes from v1

- Removed 4 nested duplicate annotations from the training split.
- Removed 0 annotations from the validation split.
- Preserved all remaining images, masks, bounding boxes, categories, and metadata.

## Classes

1. top
2. jacket
3. pants
4. shorts
5. skirt
6. coat
7. dress
8. shoe
9. bag

## Statistics

- Train images: {len(train_data["images"]):,}
- Train annotations: {len(train_data["annotations"]):,}
- Validation images: {len(val_data["images"]):,}
- Validation annotations: {len(val_data["annotations"]):,}
- Categories: {len(train_data["categories"])}

## Structure

Fashionpedia-v2-COCO/
├── images/
│   ├── train/
│   └── val/
├── annotations/
│   ├── instances_train.json
│   └── instances_val.json
├── reports/
├── class_mapping.json
└── README.md

## Intended use

This version is the cleaned COCO reference dataset for:

- Mask R-CNN
- Detectron2
- Torchvision
- MMDetection
- conversion to YOLO segmentation format
"""

    readme_path = V2_ROOT / "README.md"

    readme_path.write_text(
        readme_content,
        encoding="utf-8",
    )


def main() -> None:
    print("\nPackaging Fashionpedia-v2-COCO...")

    train_linked, train_copied, train_missing = link_images_for_split(
        annotation_path=TRAIN_JSON,
        source_images_dir=V1_ROOT / "images" / "train",
        destination_images_dir=V2_ROOT / "images" / "train",
        split_name="train",
    )

    val_linked, val_copied, val_missing = link_images_for_split(
        annotation_path=VAL_JSON,
        source_images_dir=V1_ROOT / "images" / "val",
        destination_images_dir=V2_ROOT / "images" / "val",
        split_name="val",
    )

    copy_metadata_files()
    create_readme()

    print("\nFASHIONPEDIA V2 PACKAGE SUMMARY")
    print("-" * 60)
    print(f"Train hard-linked/existing: {train_linked:,}")
    print(f"Train copied fallback:      {train_copied:,}")
    print(f"Train missing:              {train_missing:,}")
    print(f"Val hard-linked/existing:   {val_linked:,}")
    print(f"Val copied fallback:        {val_copied:,}")
    print(f"Val missing:                {val_missing:,}")
    print(f"Output:                     {V2_ROOT}")


if __name__ == "__main__":
    main()