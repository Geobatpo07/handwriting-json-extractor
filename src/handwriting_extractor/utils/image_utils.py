"""
Image preprocessing utilities
"""
import cv2
import numpy as np
from typing import Tuple, Optional
from PIL import Image

from ..models import BBox


def preprocess_image(
    image: np.ndarray,
    deskew: bool = True,
    denoise: bool = True,
    enhance_contrast: bool = True,
    resize_max: Optional[int] = None,
) -> np.ndarray:
    """
    Preprocess image for better detection/OCR

    Args:
        image: Input image
        deskew: Apply deskewing
        denoise: Apply denoising
        enhance_contrast: Enhance contrast
        resize_max: Maximum dimension for resizing

    Returns:
        Preprocessed image
    """
    processed = image.copy()

    # Resize if needed
    if resize_max:
        processed = resize_maintain_aspect(processed, resize_max)

    # Deskew
    if deskew:
        processed = deskew_image(processed)

    # Denoise
    if denoise:
        processed = denoise_image(processed)

    # Enhance contrast
    if enhance_contrast:
        processed = enhance_contrast_image(processed)

    return processed


def deskew_image(image: np.ndarray) -> np.ndarray:
    """
    Correct image rotation

    Args:
        image: Input image

    Returns:
        Deskewed image
    """
    # Convert to grayscale
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image

    # Detect edges
    edges = cv2.Canny(gray, 50, 150, apertureSize=3)

    # Detect lines using Hough transform
    lines = cv2.HoughLines(edges, 1, np.pi / 180, 200)

    if lines is None:
        return image

    # Calculate average angle
    angles = []
    for rho, theta in lines[:, 0]:
        angle = np.degrees(theta) - 90
        if -45 < angle < 45:
            angles.append(angle)

    if not angles:
        return image

    median_angle = np.median(angles)

    # Rotate image
    if abs(median_angle) > 0.5:  # Only rotate if significant
        h, w = image.shape[:2]
        center = (w // 2, h // 2)
        M = cv2.getRotationMatrix2D(center, median_angle, 1.0)
        rotated = cv2.warpAffine(
            image, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE
        )
        return rotated

    return image


def denoise_image(image: np.ndarray, method: str = "bilateral") -> np.ndarray:
    """
    Remove noise from image

    Args:
        image: Input image
        method: Denoising method ("bilateral", "gaussian", "median")

    Returns:
        Denoised image
    """
    if method == "bilateral":
        return cv2.bilateralFilter(image, 9, 75, 75)
    elif method == "gaussian":
        return cv2.GaussianBlur(image, (5, 5), 0)
    elif method == "median":
        return cv2.medianBlur(image, 5)
    else:
        return image


def enhance_contrast_image(image: np.ndarray) -> np.ndarray:
    """
    Enhance image contrast

    Args:
        image: Input image

    Returns:
        Enhanced image
    """
    # Convert to LAB color space
    if len(image.shape) == 3:
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)

        # Apply CLAHE to L channel
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        l = clahe.apply(l)

        # Merge channels
        enhanced = cv2.merge([l, a, b])
        enhanced = cv2.cvtColor(enhanced, cv2.COLOR_LAB2BGR)
    else:
        # Grayscale
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(image)

    return enhanced


def crop_region(image: np.ndarray, bbox: BBox) -> np.ndarray:
    """
    Crop region from image

    Args:
        image: Input image
        bbox: Bounding box

    Returns:
        Cropped image
    """
    x1 = max(0, int(bbox.x1))
    y1 = max(0, int(bbox.y1))
    x2 = min(image.shape[1], int(bbox.x2))
    y2 = min(image.shape[0], int(bbox.y2))

    return image[y1:y2, x1:x2]


def resize_maintain_aspect(image: np.ndarray, max_size: int) -> np.ndarray:
    """
    Resize image maintaining aspect ratio

    Args:
        image: Input image
        max_size: Maximum dimension

    Returns:
        Resized image
    """
    h, w = image.shape[:2]

    if max(h, w) <= max_size:
        return image

    if h > w:
        new_h = max_size
        new_w = int(w * (max_size / h))
    else:
        new_w = max_size
        new_h = int(h * (max_size / w))

    return cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)


def convert_to_grayscale(image: np.ndarray) -> np.ndarray:
    """Convert image to grayscale"""
    if len(image.shape) == 3:
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return image


def adaptive_threshold(image: np.ndarray) -> np.ndarray:
    """
    Apply adaptive thresholding

    Args:
        image: Input grayscale image

    Returns:
        Binary image
    """
    gray = convert_to_grayscale(image)

    return cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2)
