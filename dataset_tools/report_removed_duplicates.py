import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from pycocotools import mask as mask_utils
from tqdm import tqdm


PROJECT_ROOT = Path(__file__).resolve().parents[1]

SOURCE_JSON = (
    PROJECT_ROOT
    / "outputs"
    / "Fashionpedia-v1-COCO"
    / "annotations"
    / "instances_train.json"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "outputs"
    / "reports"
)

OUTPUT_DIR.mkdir(exist_ok=True)

REPORT_PATH = OUTPUT_DIR / "removed_duplicates_report.csv"


def load_json(path: Path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def segmentation_to_mask(segmentation, h, w):
    if isinstance(segmentation, list):
        mask = np.zeros((h, w), np.uint8)

        polygons = []

        for poly in segmentation:

            pts = np.asarray(
                poly,
                dtype=np.float32,
            ).reshape(-1, 2)

            polygons.append(
                pts.astype(np.int32)
            )

        if polygons:
            cv2.fillPoly(mask, polygons, 1)

        return mask

    rle = segmentation

    if isinstance(rle["counts"], list):
        rle = mask_utils.frPyObjects(
            rle,
            h,
            w,
        )

    decoded = mask_utils.decode(rle)

    if decoded.ndim == 3:
        decoded = np.any(decoded, axis=2)

    return decoded.astype(np.uint8)


def containment_ratio(
    small,
    large,
):
    small_area = small.sum()

    if small_area == 0:
        return 0

    inter = np.logical_and(
        small,
        large,
    ).sum()

    return inter / small_area


data = load_json(SOURCE_JSON)

images = {
    img["id"]: img
    for img in data["images"]
}

categories = {
    c["id"]: c["name"]
    for c in data["categories"]
}

groups = defaultdict(list)

for ann in data["annotations"]:

    groups[
        (
            ann["image_id"],
            ann["category_id"],
        )
    ].append(ann)

rows = []

for (
    image_id,
    category_id,
), anns in tqdm(groups.items()):

    if len(anns) < 2:
        continue

    img = images[image_id]

    h = img["height"]
    w = img["width"]

    masks = []

    for ann in anns:

        mask = segmentation_to_mask(
            ann["segmentation"],
            h,
            w,
        )

        masks.append(
            (
                ann,
                mask,
                ann["area"],
            )
        )

    for i in range(len(masks)):
        for j in range(i + 1, len(masks)):

            ann1, mask1, area1 = masks[i]
            ann2, mask2, area2 = masks[j]

            if area1 <= area2:

                small_ann = ann1
                small_mask = mask1
                small_area = area1

                big_ann = ann2
                big_mask = mask2
                big_area = area2

            else:

                small_ann = ann2
                small_mask = mask2
                small_area = area2

                big_ann = ann1
                big_mask = mask1
                big_area = area1

            if small_area / big_area > 0.40:
                continue

            contain = containment_ratio(
                small_mask,
                big_mask,
            )

            if contain >= 0.80:

                rows.append(
                    {
                        "image_name": img["file_name"],
                        "category": categories[
                            category_id
                        ],
                        "removed_annotation": small_ann["id"],
                        "kept_annotation": big_ann["id"],
                        "removed_area": small_area,
                        "kept_area": big_area,
                        "containment": round(
                            contain,
                            4,
                        ),
                    }
                )

with open(
    REPORT_PATH,
    "w",
    newline="",
    encoding="utf-8",
) as f:

    writer = csv.DictWriter(
        f,
        fieldnames=rows[0].keys(),
    )

    writer.writeheader()

    writer.writerows(rows)

print()

print("=" * 60)
print("Removed duplicate report created.")
print(REPORT_PATH)
print("Rows:", len(rows))