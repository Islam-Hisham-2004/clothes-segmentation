import argparse
import json
import shutil
from collections import defaultdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml
from pycocotools import mask as mask_utils
from tqdm import tqdm


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DEFAULT_COCO_ROOT = (
    PROJECT_ROOT
    / "outputs"
    / "Fashionpedia-v2-COCO"
)

DEFAULT_OUTPUT_ROOT = (
    PROJECT_ROOT
    / "outputs"
    / "Fashionpedia-v2-YOLO-Seg"
)


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Convert a COCO instance-segmentation dataset to "
            "YOLO segmentation format while preserving one YOLO line "
            "for each COCO annotation."
        )
    )

    parser.add_argument(
        "--coco-root",
        type=Path,
        default=DEFAULT_COCO_ROOT,
        help="Root directory of the COCO dataset.",
    )

    parser.add_argument(
        "--output-root",
        type=Path,
        default=DEFAULT_OUTPUT_ROOT,
        help="Output directory for the YOLO segmentation dataset.",
    )

    parser.add_argument(
        "--train-limit",
        type=int,
        default=50,
        help="Maximum train images to convert. Use 0 for all images.",
    )

    parser.add_argument(
        "--val-limit",
        type=int,
        default=20,
        help="Maximum validation images to convert. Use 0 for all images.",
    )

    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Delete the output directory before conversion.",
    )

    return parser.parse_args()


def load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"JSON file not found: {path}")

    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def minimum_distance_indices(
    segment_a: np.ndarray,
    segment_b: np.ndarray,
) -> tuple[int, int]:
    distances = (
        (segment_a[:, None, 0] - segment_b[None, :, 0]) ** 2
        + (segment_a[:, None, 1] - segment_b[None, :, 1]) ** 2
    )

    flat_index = int(np.argmin(distances))
    return tuple(
        int(index)
        for index in np.unravel_index(flat_index, distances.shape)
    )


def merge_multiple_segments(
    segments: list[np.ndarray],
) -> np.ndarray | None:
    """
    Merge disconnected polygon parts into one continuous polygon.

    YOLO segmentation stores one polygon line per object, while one COCO
    instance may contain several disconnected polygons. This function joins
    those parts at their nearest points so that one COCO annotation remains
    one YOLO instance.
    """
    valid_segments = [
        np.asarray(segment, dtype=np.float64).reshape(-1, 2)
        for segment in segments
        if np.asarray(segment).size >= 6
    ]

    if not valid_segments:
        return None

    if len(valid_segments) == 1:
        return valid_segments[0]

    merged = valid_segments[0]

    for next_segment in valid_segments[1:]:
        merged_index, next_index = minimum_distance_indices(
            merged,
            next_segment,
        )

        merged = np.roll(
            merged,
            -merged_index,
            axis=0,
        )
        next_segment = np.roll(
            next_segment,
            -next_index,
            axis=0,
        )

        # Repeat the joining points so the polygon travels to the next
        # disconnected part and then returns to the original contour.
        merged = np.vstack(
            [
                merged,
                merged[:1],
                next_segment,
                next_segment[:1],
                merged[:1],
            ]
        )

    return merged if merged.shape[0] >= 3 else None


def polygon_segmentation_to_points(
    segmentation: list[list[float]],
    image_height: int,
    image_width: int,
) -> np.ndarray | None:
    segments: list[np.ndarray] = []

    for polygon in segmentation:
        if len(polygon) < 6 or len(polygon) % 2 != 0:
            continue

        points = np.asarray(
            polygon,
            dtype=np.float64,
        ).reshape(-1, 2)

        points[:, 0] = np.clip(
            points[:, 0],
            0,
            image_width - 1,
        )
        points[:, 1] = np.clip(
            points[:, 1],
            0,
            image_height - 1,
        )

        if points.shape[0] >= 3:
            segments.append(points)

    return merge_multiple_segments(segments)


def rle_to_mask(
    segmentation: dict[str, Any],
    image_height: int,
    image_width: int,
) -> np.ndarray:
    rle = segmentation.copy()

    if isinstance(rle.get("counts"), list):
        rle = mask_utils.frPyObjects(
            rle,
            image_height,
            image_width,
        )

    decoded_mask = mask_utils.decode(rle)

    if decoded_mask.ndim == 3:
        decoded_mask = np.any(
            decoded_mask,
            axis=2,
        )

    return decoded_mask.astype(np.uint8)


def mask_to_points(
    mask: np.ndarray,
) -> np.ndarray | None:
    contours, _ = cv2.findContours(
        mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )

    segments: list[np.ndarray] = []

    for contour in contours:
        if contour.shape[0] < 3:
            continue

        if cv2.contourArea(contour) <= 0:
            continue

        # Light simplification reduces huge polygons without changing
        # their shape materially.
        epsilon = 0.001 * cv2.arcLength(
            contour,
            closed=True,
        )

        simplified = cv2.approxPolyDP(
            contour,
            epsilon,
            closed=True,
        ).reshape(-1, 2)

        if simplified.shape[0] >= 3:
            segments.append(
                simplified.astype(np.float64)
            )

    return merge_multiple_segments(segments)


def segmentation_to_points(
    segmentation: Any,
    image_height: int,
    image_width: int,
) -> np.ndarray | None:
    if isinstance(segmentation, list):
        return polygon_segmentation_to_points(
            segmentation,
            image_height,
            image_width,
        )

    if isinstance(segmentation, dict):
        mask = rle_to_mask(
            segmentation,
            image_height,
            image_width,
        )
        return mask_to_points(mask)

    return None


def points_to_yolo_line(
    points: np.ndarray,
    class_id: int,
    image_width: int,
    image_height: int,
) -> str | None:
    points = np.asarray(
        points,
        dtype=np.float64,
    ).reshape(-1, 2)

    if points.shape[0] < 3:
        return None

    points[:, 0] /= image_width
    points[:, 1] /= image_height

    points = np.clip(
        points,
        0.0,
        1.0,
    )

    coordinates = " ".join(
        f"{value:.6f}"
        for point in points
        for value in point
    )

    return f"{class_id} {coordinates}"


def convert_split(
    annotation_path: Path,
    source_images_dir: Path,
    output_root: Path,
    split_name: str,
    image_limit: int,
) -> dict[str, int]:
    print(f"\nLoading {split_name} annotations...")
    data = load_json(annotation_path)

    output_images_dir = output_root / "images" / split_name
    output_labels_dir = output_root / "labels" / split_name

    output_images_dir.mkdir(
        parents=True,
        exist_ok=True,
    )
    output_labels_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    annotations_by_image: dict[
        int,
        list[dict[str, Any]],
    ] = defaultdict(list)

    for annotation in data["annotations"]:
        annotations_by_image[
            int(annotation["image_id"])
        ].append(annotation)

    image_records = list(data["images"])

    if image_limit > 0:
        image_records = image_records[:image_limit]

    statistics = {
        "images_seen": 0,
        "images_written": 0,
        "instances_written": 0,
        "polygon_instances": 0,
        "rle_instances": 0,
        "skipped_instances": 0,
        "missing_images": 0,
    }

    for image_info in tqdm(
        image_records,
        desc=f"Converting {split_name}",
    ):
        statistics["images_seen"] += 1

        image_id = int(image_info["id"])
        image_width = int(image_info["width"])
        image_height = int(image_info["height"])
        file_name = str(image_info["file_name"])

        source_image_path = source_images_dir / file_name

        if not source_image_path.exists():
            statistics["missing_images"] += 1
            continue

        yolo_lines: list[str] = []

        for annotation in annotations_by_image.get(image_id, []):
            segmentation = annotation.get("segmentation")

            if isinstance(segmentation, list):
                statistics["polygon_instances"] += 1
            elif isinstance(segmentation, dict):
                statistics["rle_instances"] += 1

            points = segmentation_to_points(
                segmentation,
                image_height,
                image_width,
            )

            if points is None:
                statistics["skipped_instances"] += 1
                continue

            # COCO category IDs are 1..N in this packaged dataset.
            # YOLO class IDs must be 0..N-1.
            yolo_class_id = int(annotation["category_id"]) - 1

            line = points_to_yolo_line(
                points,
                yolo_class_id,
                image_width,
                image_height,
            )

            if line is None:
                statistics["skipped_instances"] += 1
                continue

            # Exactly one YOLO line for exactly one COCO annotation.
            yolo_lines.append(line)
            statistics["instances_written"] += 1

        if not yolo_lines:
            continue

        label_path = (
            output_labels_dir
            / f"{Path(file_name).stem}.txt"
        )

        label_path.write_text(
            "\n".join(yolo_lines),
            encoding="utf-8",
        )

        shutil.copy2(
            source_image_path,
            output_images_dir / file_name,
        )

        statistics["images_written"] += 1

    print(f"\n{split_name.upper()} CONVERSION SUMMARY")
    print("-" * 60)

    for name, value in statistics.items():
        print(f"{name:<22}: {value:,}")

    return statistics


def create_data_yaml(
    output_root: Path,
    categories: list[dict[str, Any]],
) -> None:
    ordered_categories = sorted(
        categories,
        key=lambda category: int(category["id"]),
    )

    class_names = {
        index: str(category["name"])
        for index, category in enumerate(ordered_categories)
    }

    # A relative path keeps data.yaml portable between Windows and Kaggle.
    data = {
        "path": ".",
        "train": "images/train",
        "val": "images/val",
        "names": class_names,
    }

    yaml_path = output_root / "data.yaml"

    with yaml_path.open(
        "w",
        encoding="utf-8",
    ) as file:
        yaml.safe_dump(
            data,
            file,
            sort_keys=False,
            allow_unicode=True,
        )

    print(f"\nCreated: {yaml_path}")


def main() -> None:
    args = parse_arguments()

    coco_root = args.coco_root.resolve()
    output_root = args.output_root.resolve()

    if args.overwrite and output_root.exists():
        shutil.rmtree(output_root)

    train_json = (
        coco_root
        / "annotations"
        / "instances_train.json"
    )
    val_json = (
        coco_root
        / "annotations"
        / "instances_val.json"
    )

    train_images_dir = (
        coco_root
        / "images"
        / "train"
    )
    val_images_dir = (
        coco_root
        / "images"
        / "val"
    )

    train_data = load_json(train_json)

    train_statistics = convert_split(
        annotation_path=train_json,
        source_images_dir=train_images_dir,
        output_root=output_root,
        split_name="train",
        image_limit=args.train_limit,
    )

    val_statistics = convert_split(
        annotation_path=val_json,
        source_images_dir=val_images_dir,
        output_root=output_root,
        split_name="val",
        image_limit=args.val_limit,
    )

    create_data_yaml(
        output_root=output_root,
        categories=train_data["categories"],
    )

    print("\nYOLO segmentation dataset created successfully:")
    print(output_root)

    print("\nFINAL INSTANCE CHECK")
    print("-" * 60)
    print(
        "Train instances written: "
        f"{train_statistics['instances_written']:,}"
    )
    print(
        "Val instances written:   "
        f"{val_statistics['instances_written']:,}"
    )


if __name__ == "__main__":
    main()