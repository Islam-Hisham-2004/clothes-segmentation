import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Polygon as PolygonPatch
from matplotlib.patches import Rectangle
from PIL import Image
from pycocotools import mask as mask_utils


PROJECT_ROOT = Path(__file__).resolve().parents[1]

RAW_DATASET_ROOT = PROJECT_ROOT / "Fashionpedia-Dataset"
FILTERED_ROOT = PROJECT_ROOT / "outputs" / "filtered_coco"

TRAIN_IMAGES_DIR = RAW_DATASET_ROOT / "train"
VAL_IMAGES_DIR = RAW_DATASET_ROOT / "test"

TRAIN_JSON = (
    FILTERED_ROOT
    / "annotations"
    / "instances_train_filtered.json"
)

VAL_JSON = (
    FILTERED_ROOT
    / "annotations"
    / "instances_val_filtered.json"
)


def load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def visualize_split(
    annotation_path: Path,
    images_dir: Path,
    split_name: str,
    number_of_images: int = 6,
    seed: int = 42,
) -> None:
    data = load_json(annotation_path)

    category_names = {
        int(category["id"]): str(category["name"])
        for category in data["categories"]
    }

    annotations_by_image: dict[int, list[dict[str, Any]]] = defaultdict(list)

    for annotation in data["annotations"]:
        annotations_by_image[int(annotation["image_id"])].append(annotation)

    available_images = [
        image
        for image in data["images"]
        if int(image["id"]) in annotations_by_image
    ]

    random_generator = random.Random(seed)

    selected_images = random_generator.sample(
        available_images,
        k=min(number_of_images, len(available_images)),
    )

    columns = 2
    rows = (len(selected_images) + columns - 1) // columns

    figure, axes = plt.subplots(
        rows,
        columns,
        figsize=(16, rows * 8),
    )

    axes = np.array(axes).reshape(-1)

    for axis_index, image_info in enumerate(selected_images):
        axis = axes[axis_index]

        image_path = images_dir / image_info["file_name"]

        if not image_path.exists():
            axis.set_title(f"Missing image: {image_path.name}")
            axis.axis("off")
            continue

        image = Image.open(image_path).convert("RGB")
        axis.imshow(image)

        image_id = int(image_info["id"])
        annotations = annotations_by_image[image_id]

        for annotation in annotations:
            category_id = int(annotation["category_id"])
            category_name = category_names[category_id]

            bbox_x, bbox_y, bbox_width, bbox_height = annotation["bbox"]

            rectangle = Rectangle(
                (bbox_x, bbox_y),
                bbox_width,
                bbox_height,
                fill=False,
                linewidth=2,
            )

            axis.add_patch(rectangle)

            axis.text(
                bbox_x,
                max(0, bbox_y - 5),
                category_name,
                fontsize=10,
                bbox={"alpha": 0.7},
            )

            segmentation = annotation["segmentation"]

            if isinstance(segmentation, list):
                for polygon in segmentation:
                    points = np.array(polygon, dtype=np.float32).reshape(-1, 2)

                    polygon_patch = PolygonPatch(
                        points,
                        closed=True,
                        alpha=0.45,
                        edgecolor="red",
                        linewidth=2,
                    )

                    axis.add_patch(polygon_patch)

            elif isinstance(segmentation, dict):
                rle = segmentation.copy()

                if isinstance(rle.get("counts"), list):
                    rle = mask_utils.frPyObjects(
                        rle,
                        image_info["height"],
                        image_info["width"],
                    )

                decoded_mask = mask_utils.decode(rle)

                if decoded_mask.ndim == 3:
                    decoded_mask = np.any(decoded_mask, axis=2)

                masked_overlay = np.ma.masked_where(
                    decoded_mask == 0,
                    decoded_mask,
                )

                axis.imshow(
                    masked_overlay,
                    alpha=0.5,
                    cmap="jet",
                )

        axis.set_title(
            f"{split_name} | Image ID: {image_id} | "
            f"Instances: {len(annotations)}"
        )
        axis.axis("off")

    for unused_axis in axes[len(selected_images):]:
        unused_axis.axis("off")

    plt.tight_layout()
    plt.show()


def main() -> None:
    visualize_split(
        annotation_path=TRAIN_JSON,
        images_dir=TRAIN_IMAGES_DIR,
        split_name="train",
        number_of_images=6,
    )

    visualize_split(
        annotation_path=VAL_JSON,
        images_dir=VAL_IMAGES_DIR,
        split_name="val",
        number_of_images=6,
    )


if __name__ == "__main__":
    main()