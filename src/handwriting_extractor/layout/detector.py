"""
Layout detection using YOLOv8
"""
import torch
import numpy as np
from typing import List, Optional
from PIL import Image
from ultralytics import YOLO
import cv2

from ..models import DetectionResult, BBox, RegionType


class LayoutDetector:
    """
    Detect form regions using YOLOv8
    """

    def __init__(
        self, model_path: str, device: str = "cuda", confidence_threshold: float = 0.5
    ):
        """
        Initialize layout detector

        Args:
            model_path: Path to YOLOv8 weights
            device: "cuda" or "cpu"
            confidence_threshold: Minimum confidence for detections
        """
        self.device = device
        self.confidence_threshold = confidence_threshold

        # Load YOLOv8 model
        self.model = YOLO(model_path)
        self.model.to(device)

        # Class mapping
        self.class_mapping = {
            0: RegionType.TEXT_FIELD,
            1: RegionType.CHECKBOX,
            2: RegionType.SIGNATURE,
            3: RegionType.HEADER,
            4: RegionType.PARAGRAPH,
            5: RegionType.LABEL,
        }

    def detect(self, image: np.ndarray) -> List[DetectionResult]:
        """
        Detect regions in a single image

        Args:
            image: Input image as numpy array (H, W, 3)

        Returns:
            List of detection results
        """
        # Run inference
        results = self.model(image, verbose=False)[0]

        detections = []

        # Parse results
        for box in results.boxes:
            confidence = float(box.conf[0])

            if confidence < self.confidence_threshold:
                continue

            # Extract bounding box
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
            bbox = BBox(x1=float(x1), y1=float(y1), x2=float(x2), y2=float(y2))

            # Get class
            class_id = int(box.cls[0])
            region_type = self.class_mapping.get(class_id, RegionType.TEXT_FIELD)

            detections.append(
                DetectionResult(bbox=bbox, region_type=region_type, confidence=confidence)
            )

        return detections

    def detect_batch(self, images: List[np.ndarray]) -> List[List[DetectionResult]]:
        """
        Detect regions in multiple images (batch processing)

        Args:
            images: List of input images

        Returns:
            List of detection results for each image
        """
        results = self.model(images, verbose=False)

        all_detections = []
        for result in results:
            detections = self._parse_result(result)
            all_detections.append(detections)

        return all_detections

    def visualize(self, image: np.ndarray, detections: List[DetectionResult]) -> np.ndarray:
        """
        Draw bounding boxes on image

        Args:
            image: Input image
            detections: Detection results

        Returns:
            Image with drawn boxes
        """
        vis_image = image.copy()

        # Color mapping for each region type
        colors = {
            RegionType.TEXT_FIELD: (0, 255, 0),  # Green
            RegionType.CHECKBOX: (255, 0, 0),  # Blue
            RegionType.SIGNATURE: (0, 0, 255),  # Red
            RegionType.HEADER: (255, 255, 0),  # Cyan
            RegionType.PARAGRAPH: (255, 0, 255),  # Magenta
            RegionType.LABEL: (0, 255, 255),  # Yellow
        }

        for det in detections:
            bbox = det.bbox
            color = colors.get(det.region_type, (255, 255, 255))

            # Draw rectangle
            cv2.rectangle(
                vis_image,
                (int(bbox.x1), int(bbox.y1)),
                (int(bbox.x2), int(bbox.y2)),
                color,
                2,
            )

            # Add label
            label = f"{det.region_type.value}: {det.confidence:.2f}"
            cv2.putText(
                vis_image,
                label,
                (int(bbox.x1), int(bbox.y1) - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                color,
                2,
            )

        return vis_image

    def _parse_result(self, result) -> List[DetectionResult]:
        """Parse YOLO result object"""
        detections = []

        for box in result.boxes:
            confidence = float(box.conf[0])

            if confidence < self.confidence_threshold:
                continue

            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
            bbox = BBox(x1=float(x1), y1=float(y1), x2=float(x2), y2=float(y2))

            class_id = int(box.cls[0])
            region_type = self.class_mapping.get(class_id, RegionType.TEXT_FIELD)

            detections.append(
                DetectionResult(bbox=bbox, region_type=region_type, confidence=confidence)
            )

        return detections
