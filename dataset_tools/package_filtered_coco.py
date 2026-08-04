import json
import shutil
from pathlib import Path
from typing import Any

from tqdm import tqdm


PROJECT_ROOT = Path(__file__).resolve().parents[1]

RAW_DATASET_ROOT = PROJECT_ROOT / "Fashionpedia-Dataset"

FILTERED_COCO_ROOT = PROJECT_ROOT / "outputs" / "filtered_coco"
FILTERED_ANNOTATIONS_DIR = FILTERED_COCO_ROOT / "annotations"

REPORTS_SOURCE_DIR = PROJECT_ROOT / "outputs" / "reports"
CONFIG_PATH = PROJECT_ROOT / "configs" / "class_mapping.json"

OUTPUT_ROOT = PROJECT_ROOT / "outputs" / "Fashionpedia-v1-COCO"

TRAIN_IMAGES_SOURCE = RAW_DATASET_ROOT / "train"
VAL_IMAGES_SOURCE = RAW_DATASET_ROOT / "test"

TRAIN_JSON_SOURCE = (
    FILTERED_ANNOTATIONS_DIR
    / "instances_train_filtered.json"
)

VAL_JSON_SOURCE = (
    FILTERED_ANNOTATIONS_DIR
    / "instances_val_filtered.json"
)


def load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def copy_file(source: Path, destination: Path) -> None:
    if not source.exists():
        raise FileNotFoundError(f"File not found: {source}")

    destination.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    shutil.copy2(source, destination)


def copy_images_for_split(
    annotation_path: Path,
    source_images_dir: Path,
    destination_images_dir: Path,
    split_name: str,
) -> tuple[int, int]:
    data = load_json(annotation_path)

    destination_images_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    copied_count = 0
    missing_count = 0

    for image_info in tqdm(
        data["images"],
        desc=f"Copying {split_name} images",
    ):
        file_name = str(image_info["file_name"])

        source_path = source_images_dir / file_name
        destination_path = destination_images_dir / file_name

        if not source_path.exists():
            missing_count += 1
            continue

        if not destination_path.exists():
            shutil.copy2(
                source_path,
                destination_path,
            )

        copied_count += 1

    return copied_count, missing_count


def copy_reports() -> None:
    destination_reports_dir = OUTPUT_ROOT / "reports"

    destination_reports_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    report_names = [
        "all_category_counts.csv",
        "filtered_dataset_analysis_all_splits.csv",
        "train_category_counts.csv",
        "train_filtered_dataset_analysis.csv",
        "val_category_counts.csv",
        "val_filtered_dataset_analysis.csv",
    ]

    for report_name in report_names:
        source_path = REPORTS_SOURCE_DIR / report_name

        if source_path.exists():
            shutil.copy2(
                source_path,
                destination_reports_dir / report_name,
            )


def create_readme(
    train_images: int,
    val_images: int,
) -> None:
    readme_content = f"""# Fashionpedia-v1-COCO

Filtered COCO-format instance segmentation dataset derived from the official Fashionpedia dataset.

## Selected classes

1. top
2. jacket
3. pants
4. shorts
5. skirt
6. coat
7. dress
8. shoe
9. bag

The original Fashionpedia categories:

- shirt, blouse
- top, t-shirt, sweatshirt

were merged into the `top` class.

## Dataset structure

Fashionpedia-v1-COCO/
├── images/
│   ├── train/
│   └── val/
├── annotations/
│   ├── instances_train.json
│   └── instances_val.json
├── reports/
├── class_mapping.json
└── README.md

## Dataset statistics

- Train images: {train_images:,}
- Validation images: {val_images:,}
- Train annotations: 126,212
- Validation annotations: 3,736
- Categories: 9

## Annotation format

The annotations follow COCO instance segmentation format.

Each annotation contains:

- image_id
- category_id
- segmentation
- bbox
- area
- iscrowd
- id

Segmentation may be stored as polygon coordinates or RLE.

## Intended use

This dataset can be used with:

- Mask R-CNN
- Detectron2
- Torchvision detection models
- MMDetection
- Other COCO-compatible instance segmentation frameworks

It may also be converted later to YOLO segmentation format.
"""

    readme_path = OUTPUT_ROOT / "README.md"

    readme_path.write_text(
        readme_content,
        encoding="utf-8",
    )


def main() -> None:
    print("\nCreating final COCO dataset package...")

    annotations_dir = OUTPUT_ROOT / "annotations"
    train_images_dir = OUTPUT_ROOT / "images" / "train"
    val_images_dir = OUTPUT_ROOT / "images" / "val"

    annotations_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    copy_file(
        TRAIN_JSON_SOURCE,
        annotations_dir / "instances_train.json",
    )

    copy_file(
        VAL_JSON_SOURCE,
        annotations_dir / "instances_val.json",
    )

    copy_file(
        CONFIG_PATH,
        OUTPUT_ROOT / "class_mapping.json",
    )

    train_copied, train_missing = copy_images_for_split(
        annotation_path=TRAIN_JSON_SOURCE,
        source_images_dir=TRAIN_IMAGES_SOURCE,
        destination_images_dir=train_images_dir,
        split_name="train",
    )

    val_copied, val_missing = copy_images_for_split(
        annotation_path=VAL_JSON_SOURCE,
        source_images_dir=VAL_IMAGES_SOURCE,
        destination_images_dir=val_images_dir,
        split_name="val",
    )

    copy_reports()

    create_readme(
        train_images=train_copied,
        val_images=val_copied,
    )

    print("\nFINAL COCO PACKAGE SUMMARY")
    print("-" * 60)
    print(f"Train images copied:   {train_copied:,}")
    print(f"Train images missing:  {train_missing:,}")
    print(f"Val images copied:     {val_copied:,}")
    print(f"Val images missing:    {val_missing:,}")
    print(f"Output directory:      {OUTPUT_ROOT}")


if __name__ == "__main__":
    main()