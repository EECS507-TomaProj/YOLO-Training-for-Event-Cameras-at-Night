"""Download FLIR ADAS and convert its thermal train/val splits to YOLO format."""

import json
import shutil
from pathlib import Path

import kagglehub
from dataset_test_list import set_yaml_test, write_test_list


PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_ROOT = PROJECT_ROOT / "datasets" / "flir_adas"
SPLITS = ("train", "val")


def find_split(dataset_root: Path, split: str) -> Path:
    split_name = f"images_thermal_{split}"
    matches = list(dataset_root.rglob(split_name))
    if not matches:
        raise FileNotFoundError(f"Could not find {split_name} inside {dataset_root}")
    return matches[0]


def convert_split(split_dir: Path, split: str) -> int:
    coco_path = split_dir / "coco.json"
    if not coco_path.is_file():
        raise FileNotFoundError(f"Could not find {coco_path}")

    data = json.loads(coco_path.read_text(encoding="utf-8"))
    person_ids = {
        category["id"]
        for category in data["categories"]
        if category["name"].lower() == "person"
    }
    images = {image["id"]: image for image in data["images"]}
    boxes_by_image = {}
    for annotation in data["annotations"]:
        if annotation["category_id"] in person_ids:
            boxes_by_image.setdefault(annotation["image_id"], []).append(annotation["bbox"])

    image_dir = OUTPUT_ROOT / "images" / split
    label_dir = OUTPUT_ROOT / "labels" / split
    image_dir.mkdir(parents=True, exist_ok=True)
    label_dir.mkdir(parents=True, exist_ok=True)

    converted = 0
    for image_id, image in images.items():
        source = split_dir / image["file_name"]
        if not source.is_file():
            source = split_dir / "data" / Path(image["file_name"]).name
        if not source.is_file():
            print(f"Skipping missing image: {image['file_name']}")
            continue

        width, height = image["width"], image["height"]
        yolo_boxes = []
        for x, y, box_width, box_height in boxes_by_image.get(image_id, []):
            center_x = max(0.0, min(1.0, (x + box_width / 2) / width))
            center_y = max(0.0, min(1.0, (y + box_height / 2) / height))
            normalized_width = max(0.0, min(1.0, box_width / width))
            normalized_height = max(0.0, min(1.0, box_height / height))
            yolo_boxes.append(
                f"0 {center_x:.6f} {center_y:.6f} "
                f"{normalized_width:.6f} {normalized_height:.6f}"
            )

        filename = f"flir_{source.stem}"
        shutil.copy2(source, image_dir / f"{filename}{source.suffix.lower()}")
        (label_dir / f"{filename}.txt").write_text(
            "\n".join(yolo_boxes) + ("\n" if yolo_boxes else ""),
            encoding="utf-8",
        )
        converted += 1

    return converted


def main() -> None:
    dataset_root = Path(
        kagglehub.dataset_download("samdazel/teledyne-flir-adas-thermal-dataset-v2")
    )
    print("Dataset root:", dataset_root)

    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    for split in SPLITS:
        split_dir = find_split(dataset_root, split)
        count = convert_split(split_dir, split)
        print(f"Converted {count} FLIR thermal frames for {split}")

    test_list, test_count = write_test_list(OUTPUT_ROOT)
    yaml_path = OUTPUT_ROOT / "data.yaml"
    yaml_path.write_text(
        f'path: "{OUTPUT_ROOT.resolve().as_posix()}"\n'
        "train: images/train\nval: images/val\nnc: 1\nnames:\n  0: person\n",
        encoding="utf-8",
    )
    set_yaml_test(yaml_path, test_list)
    print(f"YOLO dataset ready at {OUTPUT_ROOT} ({test_count} images listed for test)")


if __name__ == "__main__":
    main()
