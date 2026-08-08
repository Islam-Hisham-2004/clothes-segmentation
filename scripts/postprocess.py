import numpy as np


def calculate_iou(box_a, box_b):
    """
    Calculate IoU between two bounding boxes.

    Box format:
    [x1, y1, x2, y2]
    """

    x1 = max(box_a[0], box_b[0])
    y1 = max(box_a[1], box_b[1])
    x2 = min(box_a[2], box_b[2])
    y2 = min(box_a[3], box_b[3])

    intersection_width = max(0.0, x2 - x1)
    intersection_height = max(0.0, y2 - y1)

    intersection_area = (
        intersection_width
        * intersection_height
    )

    area_a = (
        max(0.0, box_a[2] - box_a[0])
        * max(0.0, box_a[3] - box_a[1])
    )

    area_b = (
        max(0.0, box_b[2] - box_b[0])
        * max(0.0, box_b[3] - box_b[1])
    )

    union_area = (
        area_a
        + area_b
        - intersection_area
    )

    if union_area <= 0:
        return 0.0

    return intersection_area / union_area


def filter_duplicate_detections(
    result,
    iou_threshold=0.60,
):
    """
    Remove highly overlapping detections
    of the same class.

    Higher-confidence detections are kept first.

    Returns:
        List of indices to keep.
    """

    if result.boxes is None:
        return []

    if len(result.boxes) == 0:
        return []

    boxes = (
        result.boxes.xyxy
        .cpu()
        .numpy()
    )

    classes = (
        result.boxes.cls
        .cpu()
        .numpy()
        .astype(int)
    )

    confidences = (
        result.boxes.conf
        .cpu()
        .numpy()
    )

    # Highest confidence first
    sorted_indices = np.argsort(
        confidences
    )[::-1]

    keep_indices = []

    for current_index in sorted_indices:

        duplicate = False

        for kept_index in keep_indices:

            # Only compare detections
            # belonging to the same class
            if (
                classes[current_index]
                != classes[kept_index]
            ):
                continue

            iou = calculate_iou(
                boxes[current_index],
                boxes[kept_index],
            )

            if iou >= iou_threshold:
                duplicate = True
                break

        if not duplicate:
            keep_indices.append(
                int(current_index)
            )

    # Restore original prediction order
    keep_indices.sort()

    return keep_indices