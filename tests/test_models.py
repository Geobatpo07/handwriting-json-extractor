"""Tests for data models"""
import pytest
from handwriting_extractor.models import BBox, RegionType, DetectionResult, CheckboxState


def test_bbox_area():
    """Test bounding box area calculation"""
    bbox = BBox(x1=0, y1=0, x2=10, y2=10)
    assert bbox.area() == 100


def test_bbox_center():
    """Test bounding box center calculation"""
    bbox = BBox(x1=0, y1=0, x2=10, y2=10)
    center = bbox.center()
    assert center == (5.0, 5.0)


def test_bbox_iou():
    """Test IoU calculation"""
    bbox1 = BBox(x1=0, y1=0, x2=10, y2=10)
    bbox2 = BBox(x1=5, y1=5, x2=15, y2=15)

    iou = bbox1.iou(bbox2)
    assert 0 < iou < 1


def test_bbox_expand():
    """Test bbox expansion"""
    bbox = BBox(x1=5, y1=5, x2=10, y2=10)
    expanded = bbox.expand(2)

    assert expanded.x1 == 3
    assert expanded.y1 == 3
    assert expanded.x2 == 12
    assert expanded.y2 == 12


def test_detection_result():
    """Test detection result creation"""
    bbox = BBox(x1=0, y1=0, x2=10, y2=10)
    detection = DetectionResult(bbox=bbox, region_type=RegionType.TEXT_FIELD, confidence=0.9)

    assert detection.region_type == RegionType.TEXT_FIELD
    assert detection.confidence == 0.9


def test_checkbox_state():
    """Test checkbox state enum"""
    assert CheckboxState.CHECKED == "checked"
    assert CheckboxState.UNCHECKED == "unchecked"
