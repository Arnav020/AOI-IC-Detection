import os
import json
import pytesseract
import easyocr
from ocr_utils import preprocess_ic_image, clean_ocr_text

def run_ocr_tesseract(image_path, scale_factor=2):
    img = preprocess_ic_image(image_path, scale_factor)
    text = pytesseract.image_to_string(img, config='--psm 6')
    return clean_ocr_text(text)

def run_ocr_easyocr(reader, image_path, scale_factor=2):
    # Preprocess image for better OCR
    _ = preprocess_ic_image(image_path, scale_factor)  # can feed processed image if needed
    result = reader.readtext(image_path, detail=0)
    joined = ' '.join(result)
    return clean_ocr_text(joined)

def run_ocr_on_folder(folder="test_images", method="easyocr", scale_factor=2):
    results = {}
    reader = easyocr.Reader(['en'], gpu=False) if method == "easyocr" else None

    for file in os.listdir(folder):
        if file.lower().endswith(('.jpg', '.png', '.jpeg')):
            path = os.path.join(folder, file)
            print(f"🔍 Running OCR on {file} using {method}...")
            if method == "easyocr":
                text = run_ocr_easyocr(reader, path, scale_factor)
            else:
                text = run_ocr_tesseract(path, scale_factor)
            results[file] = text

    os.makedirs("outputs", exist_ok=True)
    with open("outputs/ocr_results.json", "w") as f:
        json.dump(results, f, indent=4)
    print(json.dumps(results, indent=4))
    return results

if __name__ == "__main__":
    run_ocr_on_folder(method="easyocr")
