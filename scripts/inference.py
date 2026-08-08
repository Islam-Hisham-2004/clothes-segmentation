from pathlib import Path
import argparse
import shutil

import cv2
import numpy as np
from ultralytics import YOLO

from postprocess import filter_duplicate_detections


# =========================================================
# Project Paths
# =========================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = PROJECT_ROOT / "models" / "best.pt"

OUTPUT_ROOT = PROJECT_ROOT / "outputs" / "inference"


# Supported image extensions
IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp",
}


# Duplicate filtering threshold
DUPLICATE_IOU_THRESHOLD = 0.60


# =========================================================
# Model Loading
# =========================================================

def load_model():
    """
    Load the trained YOLO26 clothes segmentation model.
    """

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model not found: {MODEL_PATH}"
        )

    print(f"Loading model: {MODEL_PATH}")

    return YOLO(str(MODEL_PATH))


# =========================================================
# Segmented Item Extraction
# =========================================================

def save_segmented_items(
    result,
    original_image,
    output_directory,
):
    """
    Extract each detected garment using its segmentation mask
    and save it as a transparent PNG.
    """

    if result.boxes is None or len(result.boxes) == 0:
        print("No bounding boxes were produced.")
        return

    if result.masks is None:
        print("No segmentation masks were produced.")
        return

    # Remove previous segmented items from an older run
    if output_directory.exists():
        shutil.rmtree(output_directory)

    output_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    image_height, image_width = original_image.shape[:2]

    class_counter = {}

    for box, mask in zip(
        result.boxes,
        result.masks.data,
    ):

        # -------------------------------------------------
        # Detection Information
        # -------------------------------------------------

        class_id = int(
            box.cls.item()
        )

        class_name = result.names[
            class_id
        ]

        confidence = float(
            box.conf.item()
        )

        # Number repeated objects:
        # shoe_01, shoe_02, ...
        class_counter[class_name] = (
            class_counter.get(class_name, 0) + 1
        )

        instance_number = class_counter[
            class_name
        ]

        # -------------------------------------------------
        # Convert Mask Tensor to NumPy
        # -------------------------------------------------

        mask_array = (
            mask
            .cpu()
            .numpy()
        )

        # Resize mask to original image dimensions
        mask_array = cv2.resize(
            mask_array,
            (
                image_width,
                image_height,
            ),
            interpolation=cv2.INTER_NEAREST,
        )

        # Convert probability mask to binary mask
        binary_mask = (
            mask_array > 0.5
        ).astype(np.uint8)

        # -------------------------------------------------
        # Bounding Box
        # -------------------------------------------------

        x1, y1, x2, y2 = (
            box.xyxy[0]
            .cpu()
            .numpy()
            .astype(int)
        )

        # Keep coordinates inside image boundaries
        x1 = max(0, x1)
        y1 = max(0, y1)

        x2 = min(
            image_width,
            x2,
        )

        y2 = min(
            image_height,
            y2,
        )

        # -------------------------------------------------
        # Crop Image and Mask
        # -------------------------------------------------

        cropped_image = original_image[
            y1:y2,
            x1:x2
        ]

        cropped_mask = binary_mask[
            y1:y2,
            x1:x2
        ]

        if cropped_image.size == 0:
            continue

        # -------------------------------------------------
        # Create Transparent PNG
        # -------------------------------------------------

        blue, green, red = cv2.split(
            cropped_image
        )

        alpha = (
            cropped_mask * 255
        ).astype(np.uint8)

        transparent_image = cv2.merge(
            (
                blue,
                green,
                red,
                alpha,
            )
        )

        # -------------------------------------------------
        # Save File
        # -------------------------------------------------

        output_filename = (
            f"{class_name}_"
            f"{instance_number:02d}_"
            f"{confidence:.2f}.png"
        )

        output_path = (
            output_directory
            / output_filename
        )

        cv2.imwrite(
            str(output_path),
            transparent_image,
        )

        print(
            f"  Saved: {output_filename}"
        )


# =========================================================
# Duplicate Filtering
# =========================================================

def remove_duplicate_predictions(result):
    """
    Remove highly overlapping predictions of the same class.

    The higher-confidence prediction is kept when two
    detections of the same class overlap above the
    configured IoU threshold.
    """

    if result.boxes is None or len(result.boxes) == 0:
        return result, 0

    original_count = len(result.boxes)

    keep_indices = filter_duplicate_detections(
        result,
        iou_threshold=DUPLICATE_IOU_THRESHOLD,
    )

    if not keep_indices:
        return result, 0

    filtered_result = result[
        keep_indices
    ]

    filtered_count = len(
        filtered_result.boxes
    )

    removed_count = (
        original_count - filtered_count
    )

    return (
        filtered_result,
        removed_count,
    )


# =========================================================
# Single Image Inference
# =========================================================

def process_image(
    model,
    image_path,
    conf,
    imgsz,
):
    """
    Run inference on one image.
    """

    image_path = Path(
        image_path
    )

    print("\n" + "=" * 70)

    print(
        f"Processing: {image_path.name}"
    )

    print("=" * 70)

    original_image = cv2.imread(
        str(image_path)
    )

    if original_image is None:
        print(
            f"Could not read image: "
            f"{image_path}"
        )
        return

    # -----------------------------------------------------
    # Create Image-Specific Output Directory
    # -----------------------------------------------------

    image_output_directory = (
        OUTPUT_ROOT
        / image_path.stem
    )

    segmented_items_directory = (
        image_output_directory
        / "segmented_items"
    )

    image_output_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    # -----------------------------------------------------
    # Prediction
    # -----------------------------------------------------

    results = model.predict(
        source=str(image_path),
        imgsz=imgsz,
        conf=conf,
        save=False,
        verbose=False,
    )

    result = results[0]

    # -----------------------------------------------------
    # Initial Detection Count
    # -----------------------------------------------------

    raw_detection_count = (
        len(result.boxes)
        if result.boxes is not None
        else 0
    )

    if raw_detection_count == 0:
        print("\nDetected objects: 0")
        print("No garments detected.")
        return

    # -----------------------------------------------------
    # Duplicate Filtering
    # -----------------------------------------------------

    result, removed_duplicates = (
        remove_duplicate_predictions(
            result
        )
    )

    detection_count = (
        len(result.boxes)
        if result.boxes is not None
        else 0
    )

    print(
        f"\nRaw detections:      "
        f"{raw_detection_count}"
    )

    print(
        f"Duplicates removed:  "
        f"{removed_duplicates}"
    )

    print(
        f"Final detections:     "
        f"{detection_count}"
    )

    # -----------------------------------------------------
    # Print Detections
    # -----------------------------------------------------

    print("\nDetections:")

    for index, box in enumerate(
        result.boxes,
        start=1,
    ):

        class_id = int(
            box.cls.item()
        )

        class_name = result.names[
            class_id
        ]

        confidence = float(
            box.conf.item()
        )

        print(
            f"{index}. "
            f"{class_name:<10} "
            f"confidence={confidence:.2f}"
        )

    # -----------------------------------------------------
    # Save Annotated Prediction
    # -----------------------------------------------------

    annotated_image = result.plot()

    annotated_path = (
        image_output_directory
        / "annotated.jpg"
    )

    cv2.imwrite(
        str(annotated_path),
        annotated_image,
    )

    print(
        f"\nAnnotated image saved:"
        f"\n{annotated_path}"
    )

    # -----------------------------------------------------
    # Extract Individual Garments
    # -----------------------------------------------------

    print(
        "\nExtracting segmented garments..."
    )

    save_segmented_items(
        result=result,
        original_image=original_image,
        output_directory=segmented_items_directory,
    )

    print(
        f"\nSegmented garments saved:"
        f"\n{segmented_items_directory}"
    )


# =========================================================
# Source Handling
# =========================================================

def collect_images(source):
    """
    Accept either:
    - Single image
    - Directory containing images
    """

    source = Path(source)

    if not source.exists():
        raise FileNotFoundError(
            f"Source not found: {source}"
        )

    # Single image
    if source.is_file():

        if (
            source.suffix.lower()
            not in IMAGE_EXTENSIONS
        ):
            raise ValueError(
                f"Unsupported image format: "
                f"{source.suffix}"
            )

        return [source]

    # Directory
    images = [
        path
        for path in source.iterdir()
        if (
            path.is_file()
            and path.suffix.lower()
            in IMAGE_EXTENSIONS
        )
    ]

    images.sort()

    if not images:
        raise ValueError(
            f"No supported images found "
            f"in directory: {source}"
        )

    return images


# =========================================================
# Command-Line Arguments
# =========================================================

def parse_arguments():
    """
    Parse command-line arguments.
    """

    parser = argparse.ArgumentParser(
        description=(
            "YOLO26 Clothes Instance "
            "Segmentation Inference"
        )
    )

    parser.add_argument(
        "--source",
        type=str,
        required=True,
        help=(
            "Path to an image or "
            "directory containing images"
        ),
    )

    parser.add_argument(
        "--conf",
        type=float,
        default=0.40,
        help=(
            "Confidence threshold "
            "(default: 0.40)"
        ),
    )

    parser.add_argument(
        "--imgsz",
        type=int,
        default=1024,
        help=(
            "Inference image size "
            "(default: 1024)"
        ),
    )

    return parser.parse_args()


# =========================================================
# Main
# =========================================================

def main():

    args = parse_arguments()

    # Validate confidence threshold
    if not 0.0 <= args.conf <= 1.0:
        raise ValueError(
            "--conf must be between 0 and 1."
        )

    if args.imgsz <= 0:
        raise ValueError(
            "--imgsz must be greater than 0."
        )

    images = collect_images(
        args.source
    )

    print("\n" + "=" * 70)

    print(
        "YOLO26 CLOTHES SEGMENTATION"
    )

    print("=" * 70)

    print(
        f"Source:          {args.source}"
    )

    print(
        f"Images:          {len(images)}"
    )

    print(
        f"Confidence:      {args.conf}"
    )

    print(
        f"Image size:      {args.imgsz}"
    )

    print(
        f"Duplicate IoU:   "
        f"{DUPLICATE_IOU_THRESHOLD}"
    )

    print("=" * 70)

    # Load model only once
    model = load_model()

    # Process all images
    for image_path in images:

        process_image(
            model=model,
            image_path=image_path,
            conf=args.conf,
            imgsz=args.imgsz,
        )

    print("\n" + "=" * 70)

    print(
        "INFERENCE COMPLETED"
    )

    print(
        f"Results directory:"
        f"\n{OUTPUT_ROOT}"
    )

    print("=" * 70)


if __name__ == "__main__":
    main()