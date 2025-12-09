"""
Checkbox state detection
"""
import cv2
import numpy as np
from typing import Optional

from ..models import CheckboxState, CheckboxResult, BBox


class CheckboxDetector:
    """
    Detect checkbox state (checked/unchecked)
    """

    def __init__(
        self, method: str = "cv", model_path: Optional[str] = None, threshold: float = 0.3
    ):
        """
        Initialize checkbox detector

        Args:
            method: Detection method ("cv" for OpenCV, "ml" for ML model)
            model_path: Path to ML model (if method="ml")
            threshold: Pixel density threshold for CV method
        """
        self.method = method
        self.threshold = threshold

        if method == "ml" and model_path:
            # Load ML model (YOLOv8 classifier or custom CNN)
            from ultralytics import YOLO

            self.model = YOLO(model_path)
        else:
            self.model = None

    def detect_state(self, checkbox_image: np.ndarray) -> CheckboxResult:
        """
        Detect checkbox state

        Args:
            checkbox_image: Cropped checkbox image

        Returns:
            Checkbox detection result
        """
        if self.method == "ml" and self.model:
            return self._detect_ml(checkbox_image)
        else:
            return self._detect_cv(checkbox_image)

    def _detect_cv(self, checkbox_image: np.ndarray) -> CheckboxResult:
        """
        OpenCV-based detection using pixel density

        Args:
            checkbox_image: Cropped checkbox image

        Returns:
            Checkbox result
        """
        # Convert to grayscale
        if len(checkbox_image.shape) == 3:
            gray = cv2.cvtColor(checkbox_image, cv2.COLOR_BGR2GRAY)
        else:
            gray = checkbox_image

        # Apply threshold
        _, binary = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY_INV)

        # Calculate pixel density in center region
        h, w = binary.shape
        center_region = binary[int(h * 0.2) : int(h * 0.8), int(w * 0.2) : int(w * 0.8)]

        density = np.sum(center_region > 0) / center_region.size

        # Determine state
        if density > self.threshold:
            state = CheckboxState.CHECKED
            confidence = min(density / self.threshold, 1.0)
        elif density > self.threshold * 0.5:
            state = CheckboxState.PARTIALLY_CHECKED
            confidence = 0.6
        else:
            state = CheckboxState.UNCHECKED
            confidence = 1.0 - (density / self.threshold)

        # Create dummy bbox
        h, w = checkbox_image.shape[:2]
        bbox = BBox(x1=0, y1=0, x2=float(w), y2=float(h))

        return CheckboxResult(state=state, confidence=float(confidence), bbox=bbox)

    def _detect_ml(self, checkbox_image: np.ndarray) -> CheckboxResult:
        """
        ML-based detection using trained model

        Args:
            checkbox_image: Cropped checkbox image

        Returns:
            Checkbox result
        """
        # Run inference
        results = self.model(checkbox_image, verbose=False)[0]

        # Get prediction
        if len(results.boxes) > 0:
            box = results.boxes[0]
            class_id = int(box.cls[0])
            confidence = float(box.conf[0])

            # Map class to state
            state_mapping = {
                0: CheckboxState.UNCHECKED,
                1: CheckboxState.CHECKED,
                2: CheckboxState.PARTIALLY_CHECKED,
            }

            state = state_mapping.get(class_id, CheckboxState.UNCLEAR)
        else:
            state = CheckboxState.UNCLEAR
            confidence = 0.0

        h, w = checkbox_image.shape[:2]
        bbox = BBox(x1=0, y1=0, x2=float(w), y2=float(h))

        return CheckboxResult(state=state, confidence=confidence, bbox=bbox)
