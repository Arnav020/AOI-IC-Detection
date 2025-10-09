import os
import json
import pytesseract
import easyocr
import cv2
from .ocr_utils import preprocess_ic_image, clean_ocr_text

# Optional: Set tesseract path manually (Windows)
# pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

def run_ocr_tesseract(image_path):
    """Run Tesseract OCR with IC-specific preprocessing"""
    img = preprocess_ic_image(image_path)
    text = pytesseract.image_to_string(img, config='--psm 6')
    return clean_ocr_text(text)

# Load EasyOCR once
easyocr_reader = easyocr.Reader(['en'], gpu=False)

def run_ocr_easyocr(image_path):
    """Run EasyOCR on lightly preprocessed image (no heavy thresholding)"""
    img = cv2.imread(image_path)  # keep original image
    if img is None:
        return ""

    # Optional: slight blur to reduce noise
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (3, 3), 0)
    img_rgb = cv2.cvtColor(blur, cv2.COLOR_GRAY2RGB)

    result = easyocr_reader.readtext(img_rgb, detail=0)
    joined = ' '.join(result)
    return clean_ocr_text(joined)

def run_ocr_on_folder(folder="test_images", method="tesseract"):
    results = {}
    for file in os.listdir(folder):
        if file.lower().endswith(('.jpg', '.png', '.jpeg')):
            path = os.path.join(folder, file)
            print(f"🔍 Running OCR on {file} using {method}...")

            if method == "easyocr":
                text = run_ocr_easyocr(path)
            else:
                text = run_ocr_tesseract(path)

            if text:
                print(f"✅ {file} → {text}")
            else:
                print(f"⚠️ No text detected in {file}")

            results[file] = text

    os.makedirs("outputs", exist_ok=True)
    with open("outputs/ocr_results.json", "w") as f:
        json.dump(results, f, indent=4)

    print(json.dumps(results, indent=4))
    return results

if __name__ == "__main__":
    run_ocr_on_folder(method="easyocr")
