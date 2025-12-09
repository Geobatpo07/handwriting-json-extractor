"""
Geometric utilities for bounding boxes
"""
import numpy as np
from typing import List, Tuple

from ..models import BBox


def calculate_distance(bbox1: BBox, bbox2: BBox) -> float:
    """
    Calculate Euclidean distance between bbox centers

    Args:
        bbox1: First bounding box
        bbox2: Second bounding box

    Returns:
        Distance
    """
    center1 = bbox1.center()
    center2 = bbox2.center()

    return np.sqrt((center1[0] - center2[0]) ** 2 + (center1[1] - center2[1]) ** 2)


def find_nearest_bbox(target: BBox, candidates: List[BBox]) -> BBox:
    """
    Find nearest bounding box to target

    Args:
        target: Target bbox
        candidates: List of candidate bboxes

    Returns:
        Nearest bbox
    """
    if not candidates:
        raise ValueError("No candidates provided")

    min_distance = float("inf")
    nearest = candidates[0]

    for candidate in candidates:
        distance = calculate_distance(target, candidate)
        if distance < min_distance:
            min_distance = distance
            nearest = candidate

    return nearest


def merge_overlapping_boxes(boxes: List[BBox], iou_threshold: float = 0.5) -> List[BBox]:
    """
    Merge overlapping bounding boxes

    Args:
        boxes: List of bounding boxes
        iou_threshold: IoU threshold for merging

    Returns:
        Merged boxes
    """
    if not boxes:
        return []

    merged = []
    used = set()

    for i, box1 in enumerate(boxes):
        if i in used:
            continue

        # Find all overlapping boxes
        group = [box1]
        for j, box2 in enumerate(boxes[i + 1 :], start=i + 1):
            if j in used:
                continue

            if box1.iou(box2) > iou_threshold:
                group.append(box2)
                used.add(j)

        # Merge group
        if len(group) == 1:
            merged.append(box1)
        else:
            merged_box = _merge_box_group(group)
            merged.append(merged_box)

    return merged


def _merge_box_group(boxes: List[BBox]) -> BBox:
    """Merge a group of boxes into one"""
    x1 = min(box.x1 for box in boxes)
    y1 = min(box.y1 for box in boxes)
    x2 = max(box.x2 for box in boxes)
    y2 = max(box.y2 for box in boxes)

    return BBox(x1=x1, y1=y1, x2=x2, y2=y2)


def sort_boxes_reading_order(boxes: List[BBox]) -> List[BBox]:
    """
    Sort boxes in reading order (top-to-bottom, left-to-right)

    Args:
        boxes: List of bounding boxes

    Returns:
        Sorted boxes
    """
    # Sort by y-coordinate first, then x-coordinate
    return sorted(boxes, key=lambda b: (b.y1, b.x1))
