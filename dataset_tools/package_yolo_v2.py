import json
import shutil
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]

YOLO_ROOT = (
    PROJECT_ROOT
    / "outputs"
    / "Fashionpedia-v2-YOLO-Seg"
)

COCO_V2_ROOT = (
    PROJECT_ROOT
    / "outputs"
    / "Fashionpedia-v2-COCO"
)

REPORTS_SOURCE = (
    PROJECT_ROOT
    / "outputs"
    / "reports"
)

CLASS_MAPPING_SOURCE = (
    PROJECT_ROOT
    / "configs"
    / "class_mapping.json"
)


def copy_metadata() -> None:
    if CLASS_MAPPING_SOURCE.exists():
        shutil.copy2(
            CLASS_MAPPING_SOURCE,
            YOLO_ROOT / "class_mapping.json",
        )

    reports_destination = YOLO_ROOT / "reports"
    reports_destination.mkdir(
        parents=True,
        exist_ok=True,
    )

    report_names = [
        "train_filtered_dataset_analysis.csv",
        "val_filtered_dataset_analysis.csv",
        "filtered_dataset_analysis_all_splits.csv",
        "removed_duplicates_report.csv",
    ]

    for report_name in report_names:
        source = REPORTS_SOURCE / report_name

        if source.exists():
            shutil.copy2(
                source,
                reports_destination / report_name,
            )


def load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def create_readme() -> None:
    train_json = (
        COCO_V2_ROOT
        / "annotations"
        / "instances_train.json"
    )

    val_json = (
        COCO_V2_ROOT
        / "annotations"
        / "instances_val.json"
    )

    train_data = load_json(train_json)
    val_data = load_json(val_json)

    readme_content = f"""# Fashionpedia-v2-YOLO-Seg

YOLO instance-segmentation dataset derived from the cleaned Fashionpedia-v2-COCO dataset.

## Classes

0. top
1. jacket
2. pants
3. shorts
4. skirt
5. coat
6. dress
7. shoe
8. bag

The original Fashionpedia classes:

- shirt, blouse
- top, t-shirt, sweatshirt

were merged into the `top` class.

## Dataset statistics

- Train images: {len(train_data["images"]):,}
- Train instances: {len(train_data["annotations"]):,}
- Validation images: {len(val_data["images"]):,}
- Validation instances: {len(val_data["annotations"]):,}
- Classes: 9

## Dataset structure

Fashionpedia-v2-YOLO-Seg/
├── images/
│   ├── train/
│   └── val/
├── labels/
│   ├── train/
│   └── val/
├── reports/
├── class_mapping.json
├── data.yaml
└── README.md

## YOLO segmentation label format

Each line in a label file follows:

class_id x1 y1 x2 y2 x3 y3 ...

All polygon coordinates are normalized to the range 0–1.

## Validation status

- Missing label files: 0
- Orphan label files: 0
- Empty label files: 0
- Skipped instances during conversion: 0
- Missing images during conversion: 0

## Intended use

This dataset is prepared for training YOLO segmentation models using Ultralytics on Kaggle or another compatible environment.
"""

    (YOLO_ROOT / "README.md").write_text(
        readme_content,
        encoding="utf-8",
    )


def main() -> None:
    copy_metadata()
    create_readme()

    print("Fashionpedia-v2-YOLO-Seg package prepared successfully.")
    print(YOLO_ROOT)


if __name__ == "__main__":
    main()