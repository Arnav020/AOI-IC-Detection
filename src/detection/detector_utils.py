# src/detection/detector_utils.py
import cv2
import os

def crop_and_save_detections(result, image_path, output_folder):
    """
    Crop detected regions (IC markings) from YOLO results and save them.
    """
    import cv2, os
    img = cv2.imread(image_path)
    boxes = result.boxes.xyxy.cpu().numpy()  # [x1, y1, x2, y2]

    # Get confidence and class separately
    confs = result.boxes.conf.cpu().numpy()   # confidence scores
    classes = result.boxes.cls.cpu().numpy()  # class indices

    base_name = os.path.splitext(os.path.basename(image_path))[0]

    for i, box in enumerate(boxes):
        x1, y1, x2, y2 = box
        conf = confs[i]
        cls = classes[i]
        crop = img[int(y1):int(y2), int(x1):int(x2)]
        crop_path = os.path.join(output_folder, f"{base_name}_crop{i+1}.jpg")
        cv2.imwrite(crop_path, crop)
        print(f"🖼️ Saved crop {i+1} to {crop_path}")


def load_detector(model_path="models/detector_best.pt"):
    """
    Utility to load YOLO detector model.
    """
    from ultralytics import YOLO
    model = YOLO(model_path)
    return model
