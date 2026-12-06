from pathlib import Path
from ultralytics import YOLO
from datetime import datetime
timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M")

DATASET = Path("datasets/tomaproj_thermal/data.yaml")
MODEL_PATH = Path("models/2026-12-05_best_thermal_jzpan.pt")

PROJECT_ROOT = Path(__file__).resolve().parent.parent

def main():
    model = YOLO(MODEL_PATH)
    model.train(
        data=PROJECT_ROOT / DATASET,
        epochs=100,
        imgsz=640,
        batch=0.80, # automatically batch by 80% of gpu memory
        device=0, # single gpu
        workers=8,
        cache="ram",
        name="pretrained_" + timestamp + "_" + str(MODEL_PATH.name)[:-3] + "_ON_" + str(DATASET.parent.name),
        exist_ok=True,
    )

if __name__ == "__main__":
    main()
