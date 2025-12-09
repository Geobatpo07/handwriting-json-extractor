"""
Build structured JSON output
"""
import json
import yaml
from typing import Dict, Any
from datetime import datetime
from pydantic import ValidationError

from ..models import FormExtractionResult, ExtractedField, FieldType


class JSONBuilder:
    """
    Construct final JSON output
    """

    def __init__(self, schema: Dict[str, Any]):
        """
        Initialize JSON builder

        Args:
            schema: JSON schema definition
        """
        self.schema = schema

    def build(
        self,
        field_data: Dict[str, Any],
        form_id: str,
        processing_time_ms: float,
        metadata: Dict[str, Any],
    ) -> FormExtractionResult:
        """
        Build complete extraction result

        Args:
            field_data: Extracted field data
            form_id: Unique form identifier
            processing_time_ms: Processing time
            metadata: Additional metadata

        Returns:
            Complete extraction result
        """
        # Convert to ExtractedField objects
        fields = {}
        total_confidence = 0.0

        for field_name, data in field_data.items():
            field = ExtractedField(
                name=field_name,
                value=data["value"],
                confidence=data["confidence"],
                field_type=self._infer_field_type(data["value"]),
                bbox=data.get("bbox"),
            )
            fields[field_name] = field
            total_confidence += data["confidence"]

        # Calculate average confidence
        avg_confidence = total_confidence / len(fields) if fields else 0.0

        # Create result
        result = FormExtractionResult(
            form_id=form_id,
            extraction_date=datetime.now(),
            confidence_score=avg_confidence,
            fields=fields,
            metadata=metadata,
            processing_time_ms=processing_time_ms,
        )

        return result

    def export_json(self, result: FormExtractionResult, output_path: str, pretty: bool = True):
        """
        Export to JSON file

        Args:
            result: Extraction result
            output_path: Output file path
            pretty: Pretty print JSON
        """
        data = result.model_dump(mode="json")

        with open(output_path, "w", encoding="utf-8") as f:
            if pretty:
                json.dump(data, f, indent=2, ensure_ascii=False)
            else:
                json.dump(data, f, ensure_ascii=False)

    def export_yaml(self, result: FormExtractionResult, output_path: str):
        """
        Export to YAML file

        Args:
            result: Extraction result
            output_path: Output file path
        """
        data = result.model_dump(mode="json")

        with open(output_path, "w", encoding="utf-8") as f:
            yaml.dump(data, f, allow_unicode=True, default_flow_style=False)

    def validate(self, data: Dict[str, Any]) -> bool:
        """
        Validate data against schema

        Args:
            data: Data to validate

        Returns:
            True if valid
        """
        try:
            FormExtractionResult(**data)
            return True
        except ValidationError:
            return False

    def _infer_field_type(self, value: Any) -> FieldType:
        """Infer field type from value"""
        if isinstance(value, bool):
            return FieldType.BOOLEAN
        elif isinstance(value, (int, float)):
            return FieldType.NUMBER
        elif isinstance(value, str):
            # Check if date
            if self._is_date(value):
                return FieldType.DATE
            # Check if email
            elif "@" in value:
                return FieldType.EMAIL
            else:
                return FieldType.TEXT
        else:
            return FieldType.TEXT

    def _is_date(self, text: str) -> bool:
        """Check if text is a date"""
        import re

        date_patterns = [
            r"\d{4}-\d{2}-\d{2}",  # ISO format
            r"\d{2}/\d{2}/\d{4}",  # DD/MM/YYYY
            r"\d{2}-\d{2}-\d{4}",  # DD-MM-YYYY
        ]
        return any(re.match(pattern, text) for pattern in date_patterns)
