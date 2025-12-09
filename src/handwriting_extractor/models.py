"""
Pydantic models for type-safe data structures
"""
from typing import List, Optional, Dict, Any, Tuple
from pydantic import BaseModel, Field
from enum import Enum
from datetime import datetime


class BBox(BaseModel):
    """Bounding box representation"""

    x1: float = Field(..., description="Top-left x coordinate")
    y1: float = Field(..., description="Top-left y coordinate")
    x2: float = Field(..., description="Bottom-right x coordinate")
    y2: float = Field(..., description="Bottom-right y coordinate")

    def area(self) -> float:
        """Calculate bounding box area"""
        return (self.x2 - self.x1) * (self.y2 - self.y1)

    def center(self) -> Tuple[float, float]:
        """Get center point"""
        return ((self.x1 + self.x2) / 2, (self.y1 + self.y2) / 2)

    def iou(self, other: "BBox") -> float:
        """Calculate Intersection over Union with another bbox"""
        x_left = max(self.x1, other.x1)
        y_top = max(self.y1, other.y1)
        x_right = min(self.x2, other.x2)
        y_bottom = min(self.y2, other.y2)

        if x_right < x_left or y_bottom < y_top:
            return 0.0

        intersection = (x_right - x_left) * (y_bottom - y_top)
        union = self.area() + other.area() - intersection

        return intersection / union if union > 0 else 0.0

    def expand(self, margin: float) -> "BBox":
        """Expand bbox by margin"""
        return BBox(
            x1=self.x1 - margin, y1=self.y1 - margin, x2=self.x2 + margin, y2=self.y2 + margin
        )


class RegionType(str, Enum):
    """Types of detected regions"""

    TEXT_FIELD = "text_field"
    CHECKBOX = "checkbox"
    SIGNATURE = "signature"
    HEADER = "header"
    PARAGRAPH = "paragraph"
    LABEL = "label"


class DetectionResult(BaseModel):
    """Result from layout detection"""

    bbox: BBox
    region_type: RegionType
    confidence: float = Field(..., ge=0.0, le=1.0)
    label: Optional[str] = None


class OCRResult(BaseModel):
    """Result from OCR engine"""

    text: str
    confidence: float = Field(..., ge=0.0, le=1.0)
    bbox: Optional[BBox] = None


class CheckboxState(str, Enum):
    """Checkbox states"""

    CHECKED = "checked"
    UNCHECKED = "unchecked"
    PARTIALLY_CHECKED = "partially_checked"
    UNCLEAR = "unclear"


class CheckboxResult(BaseModel):
    """Result from checkbox detection"""

    state: CheckboxState
    confidence: float = Field(..., ge=0.0, le=1.0)
    bbox: BBox


class FieldType(str, Enum):
    """JSON field types"""

    TEXT = "text"
    DATE = "date"
    NUMBER = "number"
    BOOLEAN = "boolean"
    EMAIL = "email"


class FieldMapping(BaseModel):
    """Configuration for a form field"""

    name: str
    field_type: FieldType
    required: bool = False
    position: Optional[str] = None
    validation_regex: Optional[str] = None
    multiline: bool = False
    default_value: Optional[Any] = None


class ExtractedField(BaseModel):
    """Extracted field with metadata"""

    name: str
    value: Any
    confidence: float
    field_type: FieldType
    original_text: Optional[str] = None
    bbox: Optional[BBox] = None


class FormExtractionResult(BaseModel):
    """Complete extraction result"""

    form_id: str
    extraction_date: datetime
    confidence_score: float
    fields: Dict[str, ExtractedField]
    metadata: Dict[str, Any]
    processing_time_ms: float
