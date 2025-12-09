"""Tests for image utilities"""
import pytest
import numpy as np
from handwriting_extractor.utils.image_utils import (
    resize_maintain_aspect,
    convert_to_grayscale,
    crop_region,
)
from handwriting_extractor.models import BBox


def test_resize_maintain_aspect():
    """Test image resizing with aspect ratio preservation"""
    image = np.zeros((1000, 500, 3), dtype=np.uint8)
    resized = resize_maintain_aspect(image, 640)

    assert max(resized.shape[:2]) == 640
    assert resized.shape[0] / resized.shape[1] == 2.0  # Aspect ratio preserved


def test_convert_to_grayscale():
    """Test grayscale conversion"""
    # RGB image
    rgb_image = np.zeros((100, 100, 3), dtype=np.uint8)
    gray = convert_to_grayscale(rgb_image)

    assert len(gray.shape) == 2
    assert gray.shape == (100, 100)

    # Already grayscale
    gray_image = np.zeros((100, 100), dtype=np.uint8)
    result = convert_to_grayscale(gray_image)

    assert result.shape == gray_image.shape


def test_crop_region():
    """Test region cropping"""
    image = np.zeros((100, 100, 3), dtype=np.uint8)
    bbox = BBox(x1=10, y1=10, x2=50, y2=50)

    cropped = crop_region(image, bbox)

    assert cropped.shape == (40, 40, 3)
