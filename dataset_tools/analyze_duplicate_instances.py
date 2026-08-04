import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from pycocotools import mask as mask_utils
from tqdm import tqdm


PROJECT_ROOT = Path(__file__).resolve().parents[1]

ANNOTATIONS_DIR = (
    PROJECT_ROOT
    / "outputs"
    / "filtered_coco"
    / "annotations"
)

TRAIN_JSON = ANNOTATIONS_DIR / "instances_train_filtered.json"
VAL_JSON = ANNOTATIONS_DIR / "instances_val_filtered.json"


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def segmentation_to_mask(
    segmentation: Any,
    height: int,
    width: int,
) -> np.ndarray:
    if isinstance(segmentation, list):
        mask = np.zeros((height, width), dtype=np.uint8)

        polygons = []

        for polygon in segmentation:
            if len(polygon) < 6 or len(polygon) % 2 != 0:
                continue

            points = np.asarray(
                polygon,
                dtype=np.float32,
            ).reshape(-1, 2)

            polygons.append(points.astype(np.int32))

        if polygons:
            cv2.fillPoly(mask, polygons, 1)

        return mask

    if isinstance(segmentation, dict):
        rle = segmentation.copy()

        if isinstance(rle.get("counts"), list):
            rle = mask_utils.frPyObjects(
                rle,
                height,
                width,
            )

        decoded = mask_utils.decode(rle)

        if decoded.ndim == 3:
            decoded = np.any(decoded, axis=2)

        return decoded.astype(np.uint8)

    return np.zeros((height, width), dtype=np.uint8)


def containment_ratio(
    small_mask: np.ndarray,
    large_mask: np.ndarray,
) -> float:
    small_area = int(small_mask.sum())

    if small_area == 0:
        return 0.0

    intersection = np.logical_and(
        small_mask > 0,
        large_mask > 0,
    ).sum()

    return float(intersection) / float(small_area)


def analyze_split(
    annotation_path: Path,
    split_name: str,
    containment_threshold: float = 0.80,
    area_ratio_threshold: float = 0.40,
) -> None:
    print(f"\nLoading {split_name}...")
    data = load_json(annotation_path)

    images_by_id = {
        int(image["id"]): image
        for image in data["images"]
    }

    annotations_by_image_and_class: dict[
        tuple[int, int],
        list[dict[str, Any]]
    ] = defaultdict(list)

    for annotation in data["annotations"]:
        key = (
            int(annotation["image_id"]),
            int(annotation["category_id"]),
        )
        annotations_by_image_and_class[key].append(annotation)

    duplicate_counts: Counter[int] = Counter()
    duplicate_pairs = 0
    affected_images: set[int] = set()

    candidate_groups = [
        (key, annotations)
        for key, annotations in annotations_by_image_and_class.items()
        if len(annotations) > 1
    ]

    for (image_id, category_id), annotations in tqdm(
        candidate_groups,
        desc=f"Analyzing {split_name}",
    ):
        image_info = images_by_id[image_id]
        height = int(image_info["height"])
        width = int(image_info["width"])

        masks = []

        for annotation in annotations:
            mask = segmentation_to_mask(
                annotation["segmentation"],
                height,
                width,
            )

            masks.append(
                (
                    annotation,
                    mask,
                    float(annotation.get("area", mask.sum())),
                )
            )

        for index_a in range(len(masks)):
            for index_b in range(index_a + 1, len(masks)):
                ann_a, mask_a, area_a = masks[index_a]
                ann_b, mask_b, area_b = masks[index_b]

                if area_a <= area_b:
                    small_ann, small_mask, small_area = ann_a, mask_a, area_a
                    large_ann, large_mask, large_area = ann_b, mask_b, area_b
                else:
                    small_ann, small_mask, small_area = ann_b, mask_b, area_b
                    large_ann, large_mask, large_area = ann_a, mask_a, area_a

                if large_area <= 0:
                    continue

                relative_area = small_area / large_area

                if relative_area > area_ratio_threshold:
                    continue

                contained = containment_ratio(
                    small_mask,
                    large_mask,
                )

                if contained >= containment_threshold:
                    duplicate_pairs += 1
                    duplicate_counts[category_id] += 1
                    affected_images.add(image_id)

    category_names = {
        int(category["id"]): str(category["name"])
        for category in data["categories"]
    }

    print(f"\n{split_name.upper()} DUPLICATE ANALYSIS")
    print("-" * 70)
    print(f"Candidate same-class groups: {len(candidate_groups):,}")
    print(f"Duplicate pairs found:       {duplicate_pairs:,}")
    print(f"Affected images:             {len(affected_images):,}")

    print("\nPotential duplicates by class:")
    for category_id, count in duplicate_counts.most_common():
        print(
            f"{category_id:>2} | "
            f"{category_names[category_id]:<12} | "
            f"{count:,}"
        )


def main() -> None:
    analyze_split(TRAIN_JSON, "train")
    analyze_split(VAL_JSON, "val")


if __name__ == "__main__":
    main()