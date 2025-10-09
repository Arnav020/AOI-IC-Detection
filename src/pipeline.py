# src/pipeline.py
import os
import json
from .detection.detect_crop import run_detection
from .detection.detector_utils import load_detector
from .ocr.run_ocr import run_ocr_on_folder
from .verification.match_verification import verify_markings

INPUT_FOLDER = "test_images"
CROPS_FOLDER = "outputs/crops"

def run_pipeline(input_folder=INPUT_FOLDER):
    os.makedirs("outputs", exist_ok=True)
    
    print("[*] Step 1: Detect and crop IC markings...")
    run_detection(input_folder=input_folder, crop_folder=CROPS_FOLDER)
    
    print("[*] Step 2: Run OCR on cropped images...")
    ocr_results = run_ocr_on_folder(folder=CROPS_FOLDER, method="easyocr")
    
    print("[*] Step 3: Verify OCR results against OEM datasheets...")
    verification_results = verify_markings()
    
    print("[*] Pipeline completed. Results saved in outputs/")
    return ocr_results, verification_results


if __name__ == "__main__":
    ocr_results, verification_results = run_pipeline()
    
    # Optionally, save combined results
    combined_path = "outputs/final_results.json"
    combined = {
        "ocr_results": ocr_results,
        "verification_results": verification_results
    }
    with open(combined_path, "w") as f:
        json.dump(combined, f, indent=4)
    print(f"[*] Combined results saved to {combined_path}")
