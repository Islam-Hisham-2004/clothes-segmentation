import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

ANNOTATIONS = (
    PROJECT_ROOT
    / "outputs"
    / "filtered_coco"
    / "annotations"
    / "instances_train_filtered.json"
)

IMAGE_NAME = "04eaadc7b310fb9f4f12349e3ee098e1.jpg"


with open(ANNOTATIONS, "r", encoding="utf-8") as f:
    coco = json.load(f)


image = None

for img in coco["images"]:
    if img["file_name"] == IMAGE_NAME:
        image = img
        break

if image is None:
    print("Image not found.")
    raise SystemExit

print("=" * 80)
print("IMAGE")
print("=" * 80)

print(image)

print("\n")

print("=" * 80)
print("ANNOTATIONS")
print("=" * 80)

for ann in coco["annotations"]:
    if ann["image_id"] == image["id"]:
        print(
            {
                "annotation_id": ann["id"],
                "category_id": ann["category_id"],
                "bbox": ann["bbox"],
                "area": ann["area"],
            }
        )