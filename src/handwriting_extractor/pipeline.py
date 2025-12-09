"""
End-to-end form extraction pipeline
"""
import time
import numpy as np
from typing import Dict, Any, List, Optional
from PIL import Image
from pathlib import Path

from .models import (
    DetectionResult,
    OCRResult,
    CheckboxResult,
    FormExtractionResult,
    RegionType,
)
from .layout.detector import LayoutDetector
from .ocr.trocr_inference import TrOCREngine
from .checkbox.detector import CheckboxDetector
from .extraction.field_assigner import FieldAssigner
from .extraction.json_builder import JSONBuilder
from .ocr.postprocess import TextPostProcessor
from .utils.image_utils import preprocess_image, crop_region
from .utils.config_loader import load_config


class FormExtractionPipeline:
    """
    Complete form extraction pipeline
    """

    def __init__(self, config_path: str):
        """
        Initialize pipeline with configuration

        Args:
            config_path: Path to configuration file
        """
        # Load configuration
        config_file = Path(config_path)
        self.config = load_config(str(config_file))
        
        # Load field mappings from separate file (optional)
        field_mappings_path = config_file.parent / "field_mappings.yaml"
        field_mappings = {}
        if field_mappings_path.exists():
            import yaml
            with open(field_mappings_path, 'r', encoding='utf-8') as f:
                field_config = yaml.safe_load(f)
                if field_config and 'form_schema' in field_config:
                    field_mappings = field_config.get('form_schema', {})
        
        # Store in config (can be empty dict - field assigner will work without it)
        self.config['field_mappings'] = field_mappings

        # Initialize components
        self.layout_detector = LayoutDetector(
            model_path=self.config["models"]["layout_path"],
            device=self.config["device"],
            confidence_threshold=self.config["confidence_threshold"],
        )

        self.ocr_engine = TrOCREngine(
            model_name=self.config["models"]["ocr_model"], device=self.config["device"]
        )

        self.checkbox_detector = CheckboxDetector(
            method=self.config.get("checkbox", {}).get("method", "cv"),
            model_path=self.config["models"].get("checkbox_path"),
        )

        # Field assigner works with or without predefined mappings
        self.field_assigner = FieldAssigner(field_mappings=self.config.get("field_mappings"))


        self.json_builder = JSONBuilder(schema=self.config.get("json_schema", {}))

        self.postprocessor = TextPostProcessor(language=self.config.get("ocr", {}).get("language", "fr"))

        self.enable_preprocessing = self.config.get("preprocessing", {}).get("enabled", True)
        self.enable_postprocessing = self.config.get("postprocessing", {}).get("enabled", True)

    def process(self, image_path: str) -> FormExtractionResult:
        """
        Process a single form image

        Args:
            image_path: Path to input image

        Returns:
            Complete extraction result
        """
        start_time = time.time()

        # Load image
        image = Image.open(image_path).convert("RGB")
        image_np = np.array(image)

        # Preprocessing
        if self.enable_preprocessing:
            image_np = preprocess_image(
                image_np, deskew=True, denoise=True, enhance_contrast=True
            )

        # Step 1: Layout Detection
        detections = self.layout_detector.detect(image_np)

        # Step 2: Process each region
        ocr_results = {}
        checkbox_results = {}

        for i, detection in enumerate(detections):
            # Crop region
            region_img = crop_region(image_np, detection.bbox)

            if detection.region_type == RegionType.TEXT_FIELD:
                # OCR
                region_pil = Image.fromarray(region_img)
                ocr_result = self.ocr_engine.recognize(region_pil)

                # Post-process text
                if self.enable_postprocessing:
                    ocr_result.text = self.postprocessor.clean_text(ocr_result.text)

                ocr_results[i] = ocr_result

            elif detection.region_type == RegionType.CHECKBOX:
                # Checkbox detection
                checkbox_result = self.checkbox_detector.detect_state(region_img)
                checkbox_results[i] = checkbox_result

        # Step 3: Field Assignment
        field_assignments = self.field_assigner.assign_fields(
            detections=detections, ocr_results=ocr_results, checkbox_results=checkbox_results
        )

        # Step 4: Build JSON
        processing_time = (time.time() - start_time) * 1000

        form_id = Path(image_path).stem
        metadata = {
            "source_image": image_path,
            "num_detections": len(detections),
            "model_versions": {
                "layout": self.config["models"]["layout_path"],
                "ocr": self.config["models"]["ocr_model"],
            },
        }

        result = self.json_builder.build(
            field_data=field_assignments,
            form_id=form_id,
            processing_time_ms=processing_time,
            metadata=metadata,
        )

        return result

    def process_batch(self, image_paths: List[str]) -> List[FormExtractionResult]:
        """
        Process multiple form images

        Args:
            image_paths: List of image paths

        Returns:
            List of extraction results
        """
        results = []

        for image_path in image_paths:
            try:
                result = self.process(image_path)
                results.append(result)
            except Exception as e:
                print(f"Error processing {image_path}: {e}")
                continue

        return results

    def visualize_results(self, image_path: str, output_path: str):
        """
        Visualize detection results

        Args:
            image_path: Input image path
            output_path: Output visualization path
        """
        # Load image
        image = Image.open(image_path).convert("RGB")
        image_np = np.array(image)

        # Detect
        detections = self.layout_detector.detect(image_np)

        # Visualize
        vis_image = self.layout_detector.visualize(image_np, detections)

        # Save
        Image.fromarray(vis_image).save(output_path)
