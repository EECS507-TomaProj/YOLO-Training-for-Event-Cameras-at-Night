import json
import shutil
from pathlib import Path
import kagglehub

PROJECT_ROOT = Path(__file__).resolve().parent.parent / "datasets"

# 1. Download (or load from local kagglehub cache if already downloaded)
dataset_root = Path(kagglehub.dataset_download("samdazel/teledyne-flir-adas-thermal-dataset-v2"))
print("Dataset root:", dataset_root)

# 2. Locate images_thermal_val automatically
matches = list(dataset_root.rglob("images_thermal_val"))
if not matches:
    raise FileNotFoundError(f"Could not find images_thermal_val inside {dataset_root}")
split_dir = matches[0]
print("Found thermal val split:", split_dir)

coco_json = split_dir / "coco.json"
if not coco_json.is_file():
    raise FileNotFoundError(f"Could not find coco.json inside {split_dir}")

# 3. Parse COCO annotations for 'person'
data = json.loads(coco_json.read_text(encoding="utf-8"))
person_cat_ids = {c["id"] for c in data["categories"] if c["name"].lower() == "person"}
imgs = {im["id"]: im for im in data["images"]}

boxes_by_img = {}
for ann in data["annotations"]:
    if ann["category_id"] in person_cat_ids:
        boxes_by_img.setdefault(ann["image_id"], []).append(ann["bbox"])

# 4. Write YOLO validation dataset
out_root = Path("flir_val_dataset").resolve()
out_img_dir = PROJECT_ROOT / out_root / "images" / "val"
out_lbl_dir = PROJECT_ROOT / out_root / "labels" / "val"
out_img_dir.mkdir(parents=True, exist_ok=True)
out_lbl_dir.mkdir(parents=True, exist_ok=True)

count = 0
for img_id, im in imgs.items():
    src = split_dir / im["file_name"]
    if not src.is_file():
        src = split_dir / "data" / Path(im["file_name"]).name
    if not src.is_file():
        continue

    w, h = im["width"], im["height"]
    lines = []
    for bx, by, bw, bh in boxes_by_img.get(img_id, []):
        xc = max(0.0, min(1.0, (bx + bw / 2) / w))
        yc = max(0.0, min(1.0, (by + bh / 2) / h))
        nw = max(0.0, min(1.0, bw / w))
        nh = max(0.0, min(1.0, bh / h))
        lines.append(f"0 {xc:.6f} {yc:.6f} {nw:.6f} {nh:.6f}")

    stem = f"flir_{src.stem}"
    shutil.copy2(src, out_img_dir / f"{stem}.jpg")
    (out_lbl_dir / f"{stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    count += 1

yaml_path = out_root / "data.yaml"
yaml_path.write_text(
    f"path: {out_root}\ntrain: images/val\nval: images/val\nnc: 1\nnames:\n  0: person\n",
    encoding="utf-8",
)
print(f"Ready! Converted {count} FLIR thermal frames to {out_root}")