# src/detection/detect_crop.py
from ultralytics import YOLO
import cv2
import os
from detector_utils import crop_and_save_detections

def run_detection(input_folder="test_images", output_folder="outputs/crops"):
    """
    Run YOLO detection on test images and crop detected IC markings.
    """
    os.makedirs(output_folder, exist_ok=True)

    model = YOLO("models/detector_best.pt")

    for file in os.listdir(input_folder):
        if file.lower().endswith((".jpg", ".jpeg", ".png")):
            path = os.path.join(input_folder, file)
            print(f"🔍 Detecting objects in {file}...")
            
            results = model(path)
            result = results[0]
            
            # Save visualization image
            vis_path = os.path.join(output_folder, f"vis_{file}")
            annotated = result.plot()
            cv2.imwrite(vis_path, annotated)

            # Crop detected IC marking(s)
            crop_and_save_detections(result, path, output_folder)

if __name__ == "__main__":
    run_detection()
