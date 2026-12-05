from pathlib import Path
from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET = "datasets/flir_adas/data.yaml"

def main():
    model = YOLO("models/yolo26s.pt")
    model.train(
        data=PROJECT_ROOT / DATASET,
        epochs=100,
        imgsz=640,
        batch=0.80,
        device=0,
        workers=0,
        cache="ram",
        project="runs/detect",
        name="v2-train",
        exist_ok=True,
    )


if __name__ == "__main__":
    main()
