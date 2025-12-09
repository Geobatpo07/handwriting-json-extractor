"""
Handwriting JSON Extractor

Open-source system for converting handwritten forms to structured JSON using deep learning.
"""

__version__ = "0.1.0"
__author__ = "Your Name"
__license__ = "MIT"

from .models import (
    BBox,
    RegionType,
    DetectionResult,
    OCRResult,
    CheckboxState,
    CheckboxResult,
    FieldType,
    FieldMapping,
    ExtractedField,
    FormExtractionResult,
)

from .pipeline import FormExtractionPipeline

__all__ = [
    "BBox",
    "RegionType",
    "DetectionResult",
    "OCRResult",
    "CheckboxState",
    "CheckboxResult",
    "FieldType",
    "FieldMapping",
    "ExtractedField",
    "FormExtractionResult",
    "FormExtractionPipeline",
]
