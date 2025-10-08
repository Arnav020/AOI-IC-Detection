# src/detection/train_detector.py
from ultralytics import YOLO
import os

def train_yolo_detector():
    """
    Train YOLOv8 model on the IC marking dataset.
    """
    data_yaml = "data.yaml"  # path to your dataset config
    model = YOLO("yolov8n.pt")  # use a small base model (good for prototype)
    
    results = model.train(
        data=data_yaml,
        epochs=50,
        imgsz=640,
        batch=8,
        name="ic_detector",
        project="runs/detect",
        device="cpu"  # set to 'cpu' if no GPU
    )

    # Save best weights to models/
    os.makedirs("models", exist_ok=True)
    best_model_path = os.path.join("runs", "detect", "ic_detector", "weights", "best.pt")
    os.system(f"cp {best_model_path} models/detector_best.pt")
    print("✅ Training complete. Best model saved to models/detector_best.pt")

if __name__ == "__main__":
    train_yolo_detector()
