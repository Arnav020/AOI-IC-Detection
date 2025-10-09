from ultralytics import YOLO
import cv2
import os
from .detector_utils import crop_and_save_detections

def run_detection(input_folder="test_images", crop_folder="outputs/crops", vis_folder="outputs/vis"):
    """
    Run YOLO detection on test images and crop detected IC markings.
    - Crops saved in `crop_folder`
    - Visualization images saved in `vis_folder`
    """
    os.makedirs(crop_folder, exist_ok=True)
    os.makedirs(vis_folder, exist_ok=True)

    model = YOLO("models/detector_best.pt")

    for file in os.listdir(input_folder):
        if file.lower().endswith((".jpg", ".jpeg", ".png")):
            path = os.path.join(input_folder, file)
            print(f"🔍 Detecting objects in {file}...")

            results = model(path)
            result = results[0]

            # --- Save visualization image separately ---
            vis_path = os.path.join(vis_folder, f"vis_{file}")
            annotated = result.plot()
            cv2.imwrite(vis_path, annotated)

            # --- Crop detected IC marking(s) ---
            crop_and_save_detections(result, path, crop_folder)

if __name__ == "__main__":
    run_detection()
