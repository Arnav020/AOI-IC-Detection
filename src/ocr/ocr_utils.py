import cv2
import numpy as np
import re

def preprocess_ic_image(image_path, scale_factor=2):
    """
    Preprocess the IC marking image to make text more OCR-friendly.
    - Converts to grayscale
    - Denoises
    - Applies adaptive threshold
    - Morphology closing
    - Optional upscaling for small text
    """
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"Image not found: {image_path}")

    # Resize to improve OCR on small markings
    img = cv2.resize(img, None, fx=scale_factor, fy=scale_factor, interpolation=cv2.INTER_CUBIC)

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Remove noise
    blur = cv2.GaussianBlur(gray, (3, 3), 0)

    # Adaptive threshold for better contrast
    thresh = cv2.adaptiveThreshold(
        blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV, 31, 10
    )

    # Morphology to clean text
    kernel = np.ones((1, 1), np.uint8)
    processed = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)

    return processed

def clean_ocr_text(text):
    """
    Clean OCR output text for comparison.
    - Keep only letters, digits, hyphens
    - Uppercase
    - Replace multiple hyphens with single
    """
    if not text:
        return ""
    text = text.upper().strip()
    text = ''.join(c for c in text if c.isalnum() or c == '-')
    # normalize multiple hyphens
    text = re.sub(r'-+', '-', text)
    return text
