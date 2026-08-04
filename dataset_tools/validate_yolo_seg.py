from collections import Counter
from pathlib import Path

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATASET_ROOT = (
    PROJECT_ROOT
    / "outputs"
    / "Fashionpedia-v2-YOLO-Seg"
)

DATA_YAML = DATASET_ROOT / "data.yaml"


def load_class_names() -> dict[int, str]:
    if not DATA_YAML.exists():
        raise FileNotFoundError(f"data.yaml not found: {DATA_YAML}")

    with DATA_YAML.open("r", encoding="utf-8") as file:
        data = yaml.safe_load(file)

    names = data.get("names")

    if not isinstance(names, dict):
        raise ValueError("The 'names' field in data.yaml must be a dictionary.")

    return {
        int(class_id): str(class_name)
        for class_id, class_name in names.items()
    }


def validate_split(
    split_name: str,
    class_names: dict[int, str],
) -> None:
    images_dir = DATASET_ROOT / "images" / split_name
    labels_dir = DATASET_ROOT / "labels" / split_name

    if not images_dir.exists():
        raise FileNotFoundError(f"Images directory not found: {images_dir}")

    if not labels_dir.exists():
        raise FileNotFoundError(f"Labels directory not found: {labels_dir}")

    image_extensions = {
        ".jpg",
        ".jpeg",
        ".png",
        ".bmp",
        ".webp",
    }

    image_paths = sorted(
        path
        for path in images_dir.iterdir()
        if path.is_file()
        and path.suffix.lower() in image_extensions
    )

    label_paths = sorted(labels_dir.glob("*.txt"))

    image_stems = {path.stem for path in image_paths}
    label_stems = {path.stem for path in label_paths}

    missing_labels = image_stems - label_stems
    orphan_labels = label_stems - image_stems

    errors: Counter[str] = Counter()
    class_counts: Counter[int] = Counter()

    total_lines = 0
    empty_label_files = 0
    min_points: int | None = None
    max_points = 0

    for label_path in label_paths:
        lines = [
            line.strip()
            for line in label_path.read_text(
                encoding="utf-8"
            ).splitlines()
            if line.strip()
        ]

        if not lines:
            empty_label_files += 1
            continue

        for line_number, line in enumerate(lines, start=1):
            total_lines += 1
            values = line.split()

            if len(values) < 7:
                errors["too_few_values"] += 1
                continue

            try:
                class_id = int(values[0])
            except ValueError:
                errors["invalid_class_id"] += 1
                continue

            if class_id not in class_names:
                errors["class_id_out_of_range"] += 1

            coordinate_strings = values[1:]

            if len(coordinate_strings) % 2 != 0:
                errors["odd_coordinate_count"] += 1
                continue

            try:
                coordinates = [
                    float(value)
                    for value in coordinate_strings
                ]
            except ValueError:
                errors["non_numeric_coordinate"] += 1
                continue

            point_count = len(coordinates) // 2

            if point_count < 3:
                errors["fewer_than_three_points"] += 1
                continue

            if any(
                coordinate < 0.0 or coordinate > 1.0
                for coordinate in coordinates
            ):
                errors["coordinate_out_of_range"] += 1

            class_counts[class_id] += 1

            if min_points is None or point_count < min_points:
                min_points = point_count

            if point_count > max_points:
                max_points = point_count

    print(f"\n{split_name.upper()} YOLO VALIDATION SUMMARY")
    print("-" * 70)
    print(f"Images:                    {len(image_paths):,}")
    print(f"Label files:               {len(label_paths):,}")
    print(f"Segmentation lines:        {total_lines:,}")
    print(f"Missing label files:       {len(missing_labels):,}")
    print(f"Orphan label files:        {len(orphan_labels):,}")
    print(f"Empty label files:         {empty_label_files:,}")
    print(f"Minimum polygon points:    {min_points or 0:,}")
    print(f"Maximum polygon points:    {max_points:,}")

    if missing_labels:
        print("\nFirst missing labels:")
        for stem in sorted(missing_labels)[:10]:
            print(f"- {stem}")

    if orphan_labels:
        print("\nFirst orphan labels:")
        for stem in sorted(orphan_labels)[:10]:
            print(f"- {stem}")

    if errors:
        print("\nValidation issues:")
        for error_name, count in errors.items():
            print(f"- {error_name}: {count:,}")
    else:
        print("\nNo YOLO label-format issues found.")

    print("\nClass distribution:")
    for class_id in sorted(class_names):
        print(
            f"{class_id:>2} | "
            f"{class_names[class_id]:<12} | "
            f"{class_counts[class_id]:,}"
        )


def main() -> None:
    class_names = load_class_names()

    expected_class_ids = set(range(len(class_names)))

    if set(class_names) != expected_class_ids:
        raise ValueError(
            "Class IDs in data.yaml must be contiguous and start from 0. "
            f"Found: {sorted(class_names)}"
        )

    validate_split(
        split_name="train",
        class_names=class_names,
    )

    validate_split(
        split_name="val",
        class_names=class_names,
    )


if __name__ == "__main__":
    main()