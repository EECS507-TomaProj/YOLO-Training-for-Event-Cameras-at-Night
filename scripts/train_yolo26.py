from pathlib import Path
from ultralytics import YOLO
from datetime import datetime
timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET = "datasets/tomaproj_thermal/data.yaml"


def main():
    model = YOLO("models/yolo26s.pt")
    model.train(
        data=PROJECT_ROOT / DATASET,
        patience=100,
        imgsz=640,
        batch=0.80,
        device=0,
        workers=8,
        cache="ram",
        name="train_yolo26_"+timestamp,
        exist_ok=True,
    )


if __name__ == "__main__":
    main()
