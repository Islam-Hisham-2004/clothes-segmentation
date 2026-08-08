from pathlib import Path
import time

import cv2
from ultralytics import YOLO

from postprocess import filter_duplicate_detections


# =========================================================
# Project Paths
# =========================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = PROJECT_ROOT / "models" / "best.pt"

OUTPUT_DIR = PROJECT_ROOT / "outputs" / "camera_inference"


# =========================================================
# Inference Settings
# =========================================================

IMAGE_SIZE = 1024
CONFIDENCE_THRESHOLD = 0.40

COUNTDOWN_SECONDS = 5

DUPLICATE_IOU_THRESHOLD = 0.60


# =========================================================
# Load Model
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
# Draw Countdown Number
# =========================================================

def draw_countdown(frame, seconds_left):
    """
    Draw a large countdown number
    in the center of the camera preview.
    """

    display_frame = frame.copy()

    text = str(seconds_left)

    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 5
    thickness = 8

    (text_width, text_height), _ = cv2.getTextSize(
        text,
        font,
        font_scale,
        thickness,
    )

    frame_height, frame_width = display_frame.shape[:2]

    x = (frame_width - text_width) // 2
    y = (frame_height + text_height) // 2

    # Dark outline
    cv2.putText(
        display_frame,
        text,
        (x, y),
        font,
        font_scale,
        (0, 0, 0),
        thickness + 6,
        cv2.LINE_AA,
    )

    # White number
    cv2.putText(
        display_frame,
        text,
        (x, y),
        font,
        font_scale,
        (255, 255, 255),
        thickness,
        cv2.LINE_AA,
    )

    return display_frame


# =========================================================
# Camera Capture
# =========================================================

def capture_image(camera_index=0):
    """
    Open the selected camera.

    Controls:
        SPACE -> start countdown and capture
        Q     -> quit
    """

    camera = cv2.VideoCapture(camera_index)

    if not camera.isOpened():
        raise RuntimeError(
            f"Could not open camera index {camera_index}"
        )

    print("\nCamera opened successfully.")
    print(f"Camera index: {camera_index}")
    print(f"Countdown: {COUNTDOWN_SECONDS} seconds")
    print("\nControls:")
    print("SPACE -> Start countdown and capture")
    print("Q     -> Quit")

    captured_frame = None

    while True:

        success, frame = camera.read()

        if not success:
            print("Could not read frame from camera.")
            break

        preview_frame = frame.copy()

        cv2.putText(
            preview_frame,
            "SPACE: Capture",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

        cv2.putText(
            preview_frame,
            "Q: Quit",
            (20, 75),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

        cv2.imshow(
            "Clothes Segmentation Camera",
            preview_frame,
        )

        key = cv2.waitKey(1) & 0xFF

        # -------------------------------------------------
        # SPACE -> Countdown
        # -------------------------------------------------

        if key == 32:

            print(
                f"\nStarting "
                f"{COUNTDOWN_SECONDS}-second countdown..."
            )

            countdown_cancelled = False

            for seconds_left in range(
                COUNTDOWN_SECONDS,
                0,
                -1,
            ):

                countdown_start = time.time()

                while (
                    time.time() - countdown_start
                    < 1.0
                ):

                    success, frame = camera.read()

                    if not success:
                        print(
                            "Could not read camera "
                            "during countdown."
                        )

                        countdown_cancelled = True
                        break

                    countdown_frame = draw_countdown(
                        frame,
                        seconds_left,
                    )

                    cv2.imshow(
                        "Clothes Segmentation Camera",
                        countdown_frame,
                    )

                    countdown_key = (
                        cv2.waitKey(1) & 0xFF
                    )

                    if countdown_key == ord("q"):
                        countdown_cancelled = True
                        break

                if countdown_cancelled:
                    break

            if countdown_cancelled:
                print("Capture cancelled.")
                continue

            # -------------------------------------------------
            # Final Capture
            # -------------------------------------------------

            success, captured_frame = camera.read()

            if not success:
                print(
                    "Could not capture final frame."
                )

                captured_frame = None
                continue

            # Flash-like preview
            flash_frame = captured_frame.copy()

            white_overlay = (
                flash_frame * 0
                + 255
            ).astype("uint8")

            flash_frame = cv2.addWeighted(
                flash_frame,
                0.25,
                white_overlay,
                0.75,
                0,
            )

            cv2.imshow(
                "Clothes Segmentation Camera",
                flash_frame,
            )

            cv2.waitKey(150)

            print("Photo captured successfully.")

            break

        # -------------------------------------------------
        # Q -> Quit
        # -------------------------------------------------

        elif key == ord("q"):

            print("Camera closed without capture.")
            break

    camera.release()
    cv2.destroyAllWindows()

    return captured_frame


# =========================================================
# Duplicate Filtering
# =========================================================

def remove_duplicate_predictions(result):
    """
    Remove highly overlapping predictions
    belonging to the same class.

    The highest-confidence prediction is kept.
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

    return filtered_result, removed_count


# =========================================================
# Run Inference
# =========================================================

def run_inference(
    model,
    image,
):
    """
    Run YOLO clothes segmentation
    on the captured image.
    """

    results = model.predict(
        source=image,
        imgsz=IMAGE_SIZE,
        conf=CONFIDENCE_THRESHOLD,
        verbose=False,
    )

    result = results[0]

    # Remove duplicate detections
    result, removed_duplicates = (
        remove_duplicate_predictions(
            result
        )
    )

    return result, removed_duplicates


# =========================================================
# Print Detections
# =========================================================

def print_detections(
    result,
    removed_duplicates,
):
    """
    Print detected garment classes
    and confidence scores.
    """

    detection_count = (
        len(result.boxes)
        if result.boxes is not None
        else 0
    )

    print("\n" + "=" * 60)

    print("CAMERA INFERENCE RESULTS")

    print("=" * 60)

    print(
        f"Duplicates removed: "
        f"{removed_duplicates}"
    )

    print(
        f"Final detected garments: "
        f"{detection_count}"
    )

    if detection_count == 0:

        print("No garments detected.")

        print("=" * 60)

        return

    print("\nDetections:")

    for index, box in enumerate(
        result.boxes,
        start=1,
    ):

        class_id = int(
            box.cls.item()
        )

        class_name = (
            result.names[class_id]
        )

        confidence = float(
            box.conf.item()
        )

        print(
            f"{index}. "
            f"{class_name:<10} "
            f"confidence={confidence:.2f}"
        )

    print("=" * 60)


# =========================================================
# Main
# =========================================================

def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("\n" + "=" * 60)

    print(
        "YOLO26 CLOTHES CAMERA INFERENCE"
    )

    print("=" * 60)

    print(
        f"Image size: "
        f"{IMAGE_SIZE}"
    )

    print(
        f"Confidence threshold: "
        f"{CONFIDENCE_THRESHOLD}"
    )

    print(
        f"Duplicate IoU threshold: "
        f"{DUPLICATE_IOU_THRESHOLD}"
    )

    print(
        f"Countdown: "
        f"{COUNTDOWN_SECONDS} seconds"
    )

    print("=" * 60)

    # -----------------------------------------------------
    # Load Model Once
    # -----------------------------------------------------

    model = load_model()

    # -----------------------------------------------------
    # Open Camera and Capture
    # -----------------------------------------------------

    frame = capture_image(
        camera_index=0
    )

    if frame is None:

        print("No image captured.")
        return

    # -----------------------------------------------------
    # Save Original Image
    # -----------------------------------------------------

    captured_path = (
        OUTPUT_DIR
        / "captured.jpg"
    )

    cv2.imwrite(
        str(captured_path),
        frame,
    )

    print(
        f"\nCaptured image saved to:\n"
        f"{captured_path}"
    )

    # -----------------------------------------------------
    # Inference
    # -----------------------------------------------------

    print(
        "\nRunning clothes segmentation..."
    )

    result, removed_duplicates = (
        run_inference(
            model=model,
            image=frame,
        )
    )

    print_detections(
        result=result,
        removed_duplicates=removed_duplicates,
    )

    # -----------------------------------------------------
    # Draw Filtered Masks + Boxes
    # -----------------------------------------------------

    annotated_image = result.plot()

    annotated_path = (
        OUTPUT_DIR
        / "annotated.jpg"
    )

    cv2.imwrite(
        str(annotated_path),
        annotated_image,
    )

    print(
        f"\nAnnotated result saved to:\n"
        f"{annotated_path}"
    )

    # -----------------------------------------------------
    # Show Result
    # -----------------------------------------------------

    cv2.imshow(
        "Clothes Segmentation Result",
        annotated_image,
    )

    print(
        "\nInference completed."
    )

    print(
        "Press any key on the result "
        "window to close."
    )

    cv2.waitKey(0)

    cv2.destroyAllWindows()


# =========================================================
# Entry Point
# =========================================================

if __name__ == "__main__":
    main()