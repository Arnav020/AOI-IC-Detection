import cv2
import numpy as np

def preprocess_ic_image(image_path):
    """
    Preprocess the IC marking image to make text more OCR-friendly.
    """
    img = cv2.imread(image_path)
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
    """
    text = text.upper()
    text = text.strip()
    text = ''.join(c for c in text if c.isalnum() or c == '-')
    return text
