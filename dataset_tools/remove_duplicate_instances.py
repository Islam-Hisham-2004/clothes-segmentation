import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from pycocotools import mask as mask_utils
from tqdm import tqdm


PROJECT_ROOT = Path(__file__).resolve().parents[1]

SOURCE_ROOT = (
    PROJECT_ROOT
    / "outputs"
    / "Fashionpedia-v1-COCO"
)

OUTPUT_ROOT = (
    PROJECT_ROOT
    / "outputs"
    / "Fashionpedia-v2-COCO"
)

TRAIN_JSON = SOURCE_ROOT / "annotations" / "instances_train.json"
VAL_JSON = SOURCE_ROOT / "annotations" / "instances_val.json"


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def save_json(data: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as file:
        json.dump(data, file, ensure_ascii=False)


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


def remove_duplicates_from_split(
    input_json: Path,
    output_json: Path,
    split_name: str,
    containment_threshold: float = 0.80,
    area_ratio_threshold: float = 0.40,
) -> None:
    print(f"\nLoading {split_name}...")
    data = load_json(input_json)

    images_by_id = {
        int(image["id"]): image
        for image in data["images"]
    }

    grouped: dict[
        tuple[int, int],
        list[dict[str, Any]]
    ] = defaultdict(list)

    for annotation in data["annotations"]:
        key = (
            int(annotation["image_id"]),
            int(annotation["category_id"]),
        )
        grouped[key].append(annotation)

    annotation_ids_to_remove: set[int] = set()

    candidate_groups = [
        (key, annotations)
        for key, annotations in grouped.items()
        if len(annotations) > 1
    ]

    for (image_id, _), annotations in tqdm(
        candidate_groups,
        desc=f"Checking {split_name}",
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

            area = float(
                annotation.get(
                    "area",
                    mask.sum(),
                )
            )

            masks.append(
                (
                    annotation,
                    mask,
                    area,
                )
            )

        for index_a in range(len(masks)):
            for index_b in range(index_a + 1, len(masks)):
                ann_a, mask_a, area_a = masks[index_a]
                ann_b, mask_b, area_b = masks[index_b]

                if area_a <= area_b:
                    small_ann = ann_a
                    small_mask = mask_a
                    small_area = area_a
                    large_mask = mask_b
                    large_area = area_b
                else:
                    small_ann = ann_b
                    small_mask = mask_b
                    small_area = area_b
                    large_mask = mask_a
                    large_area = area_a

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
                    annotation_ids_to_remove.add(
                        int(small_ann["id"])
                    )

    filtered_annotations = [
        annotation
        for annotation in data["annotations"]
        if int(annotation["id"])
        not in annotation_ids_to_remove
    ]

    for new_id, annotation in enumerate(
        filtered_annotations,
        start=1,
    ):
        annotation["id"] = new_id

    output_data = {
        "info": data.get("info", {}),
        "licenses": data.get("licenses", []),
        "images": data["images"],
        "annotations": filtered_annotations,
        "categories": data["categories"],
    }

    save_json(output_data, output_json)

    print(f"\n{split_name.upper()} DUPLICATE REMOVAL SUMMARY")
    print("-" * 60)
    print(
        f"Original annotations: "
        f"{len(data['annotations']):,}"
    )
    print(
        f"Removed annotations:  "
        f"{len(annotation_ids_to_remove):,}"
    )
    print(
        f"Final annotations:    "
        f"{len(filtered_annotations):,}"
    )
    print(f"Saved to:             {output_json}")


def main() -> None:
    train_output = (
        OUTPUT_ROOT
        / "annotations"
        / "instances_train.json"
    )

    val_output = (
        OUTPUT_ROOT
        / "annotations"
        / "instances_val.json"
    )

    remove_duplicates_from_split(
        TRAIN_JSON,
        train_output,
        "train",
    )

    remove_duplicates_from_split(
        VAL_JSON,
        val_output,
        "val",
    )


if __name__ == "__main__":
    main()