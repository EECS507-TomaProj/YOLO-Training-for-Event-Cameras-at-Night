"""Convert tomaproj_labeled into aligned, per-modality YOLO datasets.

Run from any working directory with: python scripts/convert_tomaproj_to_yolo.py
The input and output paths are anchored to the repository root (the parent of
this script's directory).
"""

import re
import shutil
from pathlib import Path
from dataset_test_list import write_test_list


PROJECT_ROOT = Path(__file__).resolve().parent.parent
SOURCE_ROOT = PROJECT_ROOT / "tomaproj_labeled"
OUTPUT_ROOT = PROJECT_ROOT / "datasets"
MODALITIES = ("rgb", "thermal", "event")
TRAIN_FRACTION = 0.8
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
FRAME_NUMBER = re.compile(r"(\d+)$")


def frame_number(path: Path) -> int:
    match = FRAME_NUMBER.search(path.stem)
    if not match:
        raise ValueError(f"Image filename has no trailing frame number: {path}")
    return int(match.group(1))


def session_images(modality: str, session: str) -> list[Path]:
    image_dir = SOURCE_ROOT / modality / "images" / session
    if not image_dir.is_dir():
        return []
    return sorted(
        (path for path in image_dir.iterdir()
         if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS),
        key=lambda path: (frame_number(path), path.name.lower()),
    )


def main() -> None:
    if not SOURCE_ROOT.is_dir():
        raise FileNotFoundError(f"Input folder not found: {SOURCE_ROOT}")

    sessions_by_modality = {
        modality: {
            path.name
            for path in (SOURCE_ROOT / modality / "images").iterdir()
            if path.is_dir()
        }
        for modality in MODALITIES
    }
    sessions = sorted(set.union(*sessions_by_modality.values()))
    if not sessions:
        raise FileNotFoundError(f"No session folders found under {SOURCE_ROOT}")

    # One cutoff per session, calculated from the union of frame numbers, so
    # every modality assigns the same temporal frames to train or validation.
    split_by_session: dict[str, tuple[int, set[int]]] = {}
    for session in sessions:
        images = {
            modality: session_images(modality, session)
            for modality in MODALITIES
        }
        frame_ids = sorted({frame_number(path) for paths in images.values() for path in paths})
        if not frame_ids:
            continue
        train_count = int(len(frame_ids) * TRAIN_FRACTION)
        train_count = max(1, min(train_count, len(frame_ids) - 1)) if len(frame_ids) > 1 else 1
        train_frames = set(frame_ids[:train_count])
        split_by_session[session] = (train_count, train_frames)

        for modality in MODALITIES:
            label_dir = SOURCE_ROOT / modality / "labels" / session
            output_base = OUTPUT_ROOT / f"tomaproj_{modality}"
            for image_path in images[modality]:
                split = "train" if frame_number(image_path) in train_frames else "val"
                # Include the session name to avoid filename collisions across sessions.
                output_stem = f"{session}__{image_path.stem}"
                image_out = output_base / "images" / split / f"{output_stem}{image_path.suffix.lower()}"
                label_out = output_base / "labels" / split / f"{output_stem}.txt"
                image_out.parent.mkdir(parents=True, exist_ok=True)
                label_out.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(image_path, image_out)

                label_in = label_dir / f"{image_path.stem}.txt"
                if label_in.is_file():
                    shutil.copy2(label_in, label_out)
                else:
                    # YOLO uses an empty label file for an image with no objects.
                    label_out.write_text("", encoding="utf-8")

    for modality in MODALITIES:
        output_base = OUTPUT_ROOT / f"tomaproj_{modality}"
        test_list, test_count = write_test_list(output_base)
        yaml_path = output_base / "data.yaml"
        # Ultralytics resolves relative YAML paths against its configured datasets
        # directory, so write a dynamically rooted absolute path for portability.
        dataset_path = output_base.resolve().as_posix()
        yaml_path.write_text(
            f'path: "{dataset_path}"\n'
            "train: images/train\n"
            "val: images/val\n"
            'test: "test.txt"\n'
            "nc: 1\n"
            "names:\n"
            "  0: person\n",
            encoding="utf-8",
        )
        print(f"  {modality}: {test_count} images in test list")

    print(f"Converted sessions from {SOURCE_ROOT}")
    for modality in MODALITIES:
        out = OUTPUT_ROOT / f"tomaproj_{modality}"
        print(f"  {modality}: {out}")
    print(f"Sequential aligned split: {TRAIN_FRACTION:.0%} train / {1 - TRAIN_FRACTION:.0%} val")


if __name__ == "__main__":
    main()
