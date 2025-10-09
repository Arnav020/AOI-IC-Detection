import cv2
import os
import numpy as np

def crop_and_save_detections(result, image_path, output_folder, conf_thresh=0.4, save_all=False):
    """
    Crop detected regions (IC markings) from YOLO results and save them.
    - Keeps only high-confidence boxes
    - Picks largest box by default, or all if save_all=True
    """
    img = cv2.imread(image_path)
    if img is None:
        print(f"[!] Image not found: {image_path}")
        return

    boxes = result.boxes.xyxy.cpu().numpy()
    confs = result.boxes.conf.cpu().numpy()

    # Filter low-confidence detections
    filtered = [(box, conf) for box, conf in zip(boxes, confs) if conf >= conf_thresh]
    if not filtered:
        print(f"[!] No confident detections for {image_path}")
        return

    os.makedirs(output_folder, exist_ok=True)
    base_name = os.path.splitext(os.path.basename(image_path))[0]

    if save_all:
        # Save all confident crops
        for i, (box, conf) in enumerate(filtered, 1):
            x1, y1, x2, y2 = map(int, [
                max(0, box[0]), max(0, box[1]),
                min(img.shape[1], box[2]), min(img.shape[0], box[3])
            ])
            crop = img[y1:y2, x1:x2]
            crop_path = os.path.join(output_folder, f"{base_name}_crop{i}.jpg")
            cv2.imwrite(crop_path, crop)
            print(f"🖼️ Saved crop {i} to {crop_path}")
    else:
        # Pick largest bounding box by area
        largest_box, _ = max(filtered, key=lambda x: (x[0][2]-x[0][0]) * (x[0][3]-x[0][1]))
        x1, y1, x2, y2 = map(int, [
            max(0, largest_box[0]), max(0, largest_box[1]),
            min(img.shape[1], largest_box[2]), min(img.shape[0], largest_box[3])
        ])
        crop = img[y1:y2, x1:x2]
        crop_path = os.path.join(output_folder, f"{base_name}_crop.jpg")
        cv2.imwrite(crop_path, crop)
        print(f"🖼️ Saved crop to {crop_path}")


def load_detector(model_path="models/detector_best.pt"):
    """Utility to load YOLO detector model."""
    from ultralytics import YOLO
    return YOLO(model_path)
