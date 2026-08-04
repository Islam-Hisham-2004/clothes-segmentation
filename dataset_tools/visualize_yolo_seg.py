import random
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import yaml
from matplotlib.patches import Polygon
from PIL import Image


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATASET_ROOT = (
    PROJECT_ROOT
    / "outputs"
    / "Fashionpedia-v1-YOLO-Seg-Fixed-Sample"
)

DATA_YAML = DATASET_ROOT / "data.yaml"


def load_class_names() -> dict[int, str]:
    with DATA_YAML.open("r", encoding="utf-8") as file:
        data = yaml.safe_load(file)

    return {
        int(class_id): str(class_name)
        for class_id, class_name in data["names"].items()
    }


def visualize_split(
    split_name: str,
    number_of_images: int = 6,
    seed: int = 42,
) -> None:
    images_dir = DATASET_ROOT / "images" / split_name
    labels_dir = DATASET_ROOT / "labels" / split_name

    class_names = load_class_names()

    image_paths = sorted(images_dir.glob("*"))

    if not image_paths:
        raise FileNotFoundError(
            f"No images found in: {images_dir}"
        )

    random_generator = random.Random(seed)

    selected_images = random_generator.sample(
        image_paths,
        k=min(number_of_images, len(image_paths)),
    )

    columns = 2
    rows = (len(selected_images) + columns - 1) // columns

    figure, axes = plt.subplots(
        rows,
        columns,
        figsize=(16, rows * 8),
    )

    axes = np.asarray(axes).reshape(-1)

    for axis_index, image_path in enumerate(selected_images):
        axis = axes[axis_index]

        image = Image.open(image_path).convert("RGB")
        image_width, image_height = image.size

        axis.imshow(image)

        label_path = labels_dir / f"{image_path.stem}.txt"

        instance_count = 0

        if label_path.exists():
            lines = [
                line.strip()
                for line in label_path.read_text(
                    encoding="utf-8"
                ).splitlines()
                if line.strip()
            ]

            for line in lines:
                values = line.split()

                if len(values) < 7:
                    continue

                class_id = int(values[0])

                coordinates = np.asarray(
                    [float(value) for value in values[1:]],
                    dtype=np.float32,
                )

                if len(coordinates) % 2 != 0:
                    continue

                points = coordinates.reshape(-1, 2)

                points[:, 0] *= image_width
                points[:, 1] *= image_height

                polygon = Polygon(
                    points,
                    closed=True,
                    alpha=0.35,
                    edgecolor="red",
                    linewidth=2,
                )

                axis.add_patch(polygon)

                x_min = float(points[:, 0].min())
                y_min = float(points[:, 1].min())

                axis.text(
                    x_min,
                    max(0, y_min - 5),
                    class_names.get(class_id, f"class_{class_id}"),
                    fontsize=10,
                    bbox={"alpha": 0.7},
                )

                instance_count += 1

        axis.set_title(
            f"{split_name} | {image_path.name} | "
            f"Instances: {instance_count}"
        )

        axis.axis("off")

    for unused_axis in axes[len(selected_images):]:
        unused_axis.axis("off")

    plt.tight_layout()
    plt.show()


def main() -> None:
    visualize_split(
        split_name="train",
        number_of_images=6,
    )

    visualize_split(
        split_name="val",
        number_of_images=6,
    )


if __name__ == "__main__":
    main()