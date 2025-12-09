"""
Assign detected regions to JSON fields
"""
import re
from typing import List, Dict, Any, Optional
import numpy as np

from ..models import DetectionResult, OCRResult, CheckboxResult, FieldMapping, BBox, RegionType


class FieldAssigner:
    """
    Map detected regions to form fields (schema-agnostic)
    Works without predefined field mappings - extracts everything detected
    """

    def __init__(self, field_mappings: Optional[Dict[str, FieldMapping]] = None):
        """
        Initialize field assigner

        Args:
            field_mappings: Optional dictionary of field configurations (for validation only)
        """
        self.field_mappings = field_mappings or {}

    def assign_fields(
        self,
        detections: List[DetectionResult],
        ocr_results: Dict[int, OCRResult],
        checkbox_results: Dict[int, CheckboxResult],
    ) -> Dict[str, Any]:
        """
        Assign all detected regions to fields automatically
        
        This method is schema-agnostic and will extract ALL detected content,
        creating field names from nearby labels or generating automatic names.

        Args:
            detections: Layout detection results
            ocr_results: OCR results indexed by detection index
            checkbox_results: Checkbox results indexed by detection index

        Returns:
            Dictionary of field assignments
        """
        assignments = {}

        # Separate different types of detections
        labels = [d for d in detections if d.region_type == RegionType.LABEL]
        text_fields = [d for d in detections if d.region_type == RegionType.TEXT_FIELD]
        paragraphs = [d for d in detections if d.region_type == RegionType.PARAGRAPH]
        checkboxes = [d for d in detections if d.region_type == RegionType.CHECKBOX]
        signatures = [d for d in detections if d.region_type == RegionType.SIGNATURE]

        # Track used field names to avoid duplicates
        used_names = set()

        # Process text fields
        for i, field_det in enumerate(text_fields):
            ocr_result = ocr_results.get(i)
            if not ocr_result or not ocr_result.text.strip():
                continue

            # Find nearest label
            label_text = self._find_nearest_label_text(field_det.bbox, labels, ocr_results)
            
            # Generate field name from label or auto-generate
            field_name = self._generate_field_name(label_text, "text_field", used_names)
            used_names.add(field_name)

            assignments[field_name] = {
                "value": ocr_result.text.strip(),
                "confidence": ocr_result.confidence,
                "bbox": field_det.bbox,
                "type": "text",
                "label": label_text,
            }

        # Process paragraphs (multi-line text)
        for i, para_det in enumerate(paragraphs):
            # Paragraphs might not be in ocr_results with same index
            # Try to find corresponding OCR result
            ocr_result = self._find_ocr_for_detection(para_det, ocr_results, detections)
            if not ocr_result or not ocr_result.text.strip():
                continue

            label_text = self._find_nearest_label_text(para_det.bbox, labels, ocr_results)
            field_name = self._generate_field_name(label_text, "paragraph", used_names)
            used_names.add(field_name)

            assignments[field_name] = {
                "value": ocr_result.text.strip(),
                "confidence": ocr_result.confidence,
                "bbox": para_det.bbox,
                "type": "text",
                "multiline": True,
                "label": label_text,
            }

        # Process checkboxes
        for i, checkbox_det in enumerate(checkboxes):
            checkbox_result = checkbox_results.get(i)
            if not checkbox_result:
                continue

            label_text = self._find_nearest_label_text(checkbox_det.bbox, labels, ocr_results)
            field_name = self._generate_field_name(label_text, "checkbox", used_names)
            used_names.add(field_name)

            assignments[field_name] = {
                "value": checkbox_result.state.value == "checked",
                "confidence": checkbox_result.confidence,
                "bbox": checkbox_det.bbox,
                "type": "boolean",
                "label": label_text,
                "state": checkbox_result.state.value,
            }

        # Process signatures
        for i, sig_det in enumerate(signatures):
            label_text = self._find_nearest_label_text(sig_det.bbox, labels, ocr_results)
            field_name = self._generate_field_name(label_text, "signature", used_names)
            used_names.add(field_name)

            assignments[field_name] = {
                "value": True,  # Signature detected
                "confidence": sig_det.confidence,
                "bbox": sig_det.bbox,
                "type": "boolean",
                "label": label_text,
            }

        return assignments

    def _find_nearest_label_text(
        self,
        target_bbox: BBox,
        labels: List[DetectionResult],
        ocr_results: Dict[int, OCRResult],
    ) -> Optional[str]:
        """
        Find nearest label text to a target bbox
        
        Args:
            target_bbox: Target bounding box
            labels: List of label detections
            ocr_results: OCR results to get label text

        Returns:
            Label text or None
        """
        if not labels:
            return None

        min_distance = float("inf")
        nearest_label_text = None

        target_center = target_bbox.center()

        for label_det in labels:
            label_center = label_det.bbox.center()
            
            # Calculate distance
            distance = np.sqrt(
                (target_center[0] - label_center[0]) ** 2 + 
                (target_center[1] - label_center[1]) ** 2
            )

            # Prefer labels that are to the left or above (typical form layout)
            if label_center[0] < target_center[0]:  # Label is to the left
                distance *= 0.7  # Reduce distance (prefer left labels)
            if label_center[1] < target_center[1]:  # Label is above
                distance *= 0.8  # Reduce distance (prefer above labels)

            if distance < min_distance:
                min_distance = distance
                # Try to get label text from OCR results or use stored label
                nearest_label_text = label_det.label

        return nearest_label_text

    def _generate_field_name(
        self, 
        label_text: Optional[str], 
        field_type: str, 
        used_names: set
    ) -> str:
        """
        Generate a unique field name from label text or auto-generate
        
        Args:
            label_text: Detected label text
            field_type: Type of field (text_field, checkbox, etc.)
            used_names: Set of already used field names

        Returns:
            Unique field name
        """
        if label_text:
            # Clean label text to create field name
            base_name = self._clean_label_to_field_name(label_text)
        else:
            # Auto-generate name
            base_name = field_type

        # Ensure uniqueness
        field_name = base_name
        counter = 1
        while field_name in used_names:
            field_name = f"{base_name}_{counter}"
            counter += 1

        return field_name

    def _clean_label_to_field_name(self, label_text: str) -> str:
        """
        Convert label text to a clean field name
        
        Args:
            label_text: Raw label text

        Returns:
            Cleaned field name (lowercase, underscores, no special chars)
        """
        # Remove special characters and convert to lowercase
        cleaned = re.sub(r'[^\w\s]', '', label_text.lower())
        
        # Replace spaces with underscores
        cleaned = re.sub(r'\s+', '_', cleaned.strip())
        
        # Remove trailing colons, dots, etc.
        cleaned = cleaned.rstrip('_')
        
        # Limit length
        if len(cleaned) > 50:
            cleaned = cleaned[:50]
        
        # If empty after cleaning, use generic name
        if not cleaned:
            cleaned = "field"
        
        return cleaned

    def _find_ocr_for_detection(
        self,
        detection: DetectionResult,
        ocr_results: Dict[int, OCRResult],
        all_detections: List[DetectionResult],
    ) -> Optional[OCRResult]:
        """
        Find OCR result for a detection by matching bounding boxes
        
        Args:
            detection: Detection to find OCR for
            ocr_results: All OCR results
            all_detections: All detections

        Returns:
            Matching OCR result or None
        """
        # Try to find by index first
        for idx, det in enumerate(all_detections):
            if det == detection and idx in ocr_results:
                return ocr_results[idx]
        
        # Try to find by bbox overlap
        for idx, ocr_result in ocr_results.items():
            if ocr_result.bbox and detection.bbox.iou(ocr_result.bbox) > 0.5:
                return ocr_result
        
        return None

