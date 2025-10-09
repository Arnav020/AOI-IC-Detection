from ultralytics import YOLO
import os
import shutil

def train_yolo_detector():
    """Train YOLOv8 model on the IC marking dataset."""
    
    data_yaml = "data.yaml"
    
    # Use small YOLOv8 model (pretrained)
    model = YOLO("yolov8n.pt")
    
    device = "cuda" if os.environ.get("CUDA_VISIBLE_DEVICES") else "cpu"
    
    results = model.train(
        data=data_yaml,
        epochs=100,
        imgsz=416,
        batch=8,
        name="ic_detector",
        project="runs/detect",
        device=device,
        patience=40
    )
    
    # Save best weights to models/
    os.makedirs("models", exist_ok=True)
    best_model_path = os.path.join("runs", "detect", "ic_detector", "weights", "best.pt")
    shutil.copy(best_model_path, "models/detector_best.pt")
    print("✅ Training complete. Best model saved to models/detector_best.pt")

if __name__ == "__main__":
    train_yolo_detector()
