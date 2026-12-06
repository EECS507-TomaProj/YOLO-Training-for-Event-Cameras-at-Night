"""Convert available RGB, thermal, and event data into a YOLO dataset."""

import argparse
import os
import shutil
from pathlib import Path
from dataset_test_list import set_yaml_test, write_test_list


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_ROOT = PROJECT_ROOT / "original_data"
DEFAULT_OUTPUT_ROOT = PROJECT_ROOT / "datasets" / "yolo_jpg_dataset"
IMAGE_DIRS = {
    "rgb": ("RGB_Data", "Labels_RGB"),
    "thermal": ("Thermal_Image_Data", "Labels_Thermal"),
    "event": ("Event_Data", "Labels_Event"),
}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
TRAIN_FRACTION = 0.8


def parse_cross_platform_path(raw: str) -> Path:
    cleaned = raw.strip().removeprefix("& ").strip().strip('"').strip("'")
    if os.name != "nt":
        cleaned = cleaned.replace("\\ ", " ")
    return Path(os.path.expandvars(cleaned)).expanduser().resolve()


def resolve_data_root(raw_input: str | None) -> Path:
    if raw_input and raw_input.strip():
        candidate = parse_cross_platform_path(raw_input)
        if candidate.is_dir():
            return candidate
        print(f"Warning: '{candidate}' is not a valid directory; using the default.")

    default = DEFAULT_DATA_ROOT.resolve()
    if not default.is_dir():
        raise FileNotFoundError(f"Default data root not found: {default}")
    return default


def resolve_output_dir(raw_output: str | None) -> Path:
    output = parse_cross_platform_path(raw_output) if raw_output else DEFAULT_OUTPUT_ROOT.resolve()
    output.mkdir(parents=True, exist_ok=True)
    return output


def find_named_dir(parent: Path, name: str) -> Path | None:
    if not parent.is_dir():
        return None
    return next(
        (path for path in parent.iterdir() if path.is_dir() and path.name.lower() == name.lower()),
        None,
    )


def get_modality_roots(data_root: Path) -> dict[str, tuple[Path | None, Path | None]]:
    roots = {}
    for modality, (image_dir_name, label_dir_name) in IMAGE_DIRS.items():
        roots[modality] = (
            find_named_dir(data_root, image_dir_name),
            find_named_dir(data_root, label_dir_name),
        )
    return roots


def available_dates(roots: dict[str, tuple[Path | None, Path | None]]) -> list[str]:
    dates = set()
    for image_root, _ in roots.values():
        if image_root:
            dates.update(path.name for path in image_root.iterdir() if path.is_dir())
    return sorted(dates)


def select_dates(
    dates_available: list[str], requested_dates: list[str] | None
) -> list[str]:
    if not dates_available:
        raise FileNotFoundError("No date folders found under any available modality image folder.")

    if not requested_dates:
        print("\nAvailable dates (from all available modalities):")
        for index, date in enumerate(dates_available, 1):
            print(f"  [{index}] {date}")
        raw = input("\nEnter date name(s) or number(s), comma-separated (Enter for all): ").strip()
        if not raw:
            return dates_available
        requested_dates = [value.strip() for value in raw.split(",") if value.strip()]

    selected = []
    for value in requested_dates:
        date = dates_available[int(value) - 1] if value.isdigit() and 1 <= int(value) <= len(dates_available) else value
        if date in dates_available:
            if date not in selected:
                selected.append(date)
        else:
            print(f"Warning: Date '{value}' was not found in any modality; skipping.")
    if not selected:
        raise FileNotFoundError("None of the requested dates were found.")
    return selected


def split_images(images: list[Path]) -> tuple[list[Path], list[Path]]:
    images = sorted(images, key=lambda path: path.name.lower())
    if len(images) <= 1:
        return images, []
    train_count = max(1, min(int(len(images) * TRAIN_FRACTION), len(images) - 1))
    return images[:train_count], images[train_count:]


def convert_date(
    date: str,
    roots: dict[str, tuple[Path | None, Path | None]],
    output_dir: Path,
    image_lists: dict[str, dict[str, list[Path]]],
) -> None:
    found_modalities = []
    for modality, (image_root, label_root) in roots.items():
        source_dir = image_root / date if image_root else None
        if source_dir is None or not source_dir.is_dir():
            continue
        images = sorted(
            (path for path in source_dir.iterdir()
             if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS),
            key=lambda path: path.name.lower(),
        )
        if not images:
            continue
        found_modalities.append(modality)

        label_dir = label_root / date if label_root else None
        split_groups = split_images(images)
        for split, group in zip(("train", "val"), split_groups):
            for image_path in group:
                output_stem = f"{modality}__{date}__{image_path.stem}"
                image_out = output_dir / "images" / split / f"{output_stem}{image_path.suffix.lower()}"
                label_out = output_dir / "labels" / split / f"{output_stem}.txt"
                image_out.parent.mkdir(parents=True, exist_ok=True)
                label_out.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(image_path, image_out)

                label_in = label_dir / f"{image_path.stem}.txt" if label_dir else None
                if label_in and label_in.is_file():
                    shutil.copy2(label_in, label_out)
                else:
                    label_out.write_text("", encoding="utf-8")
                image_lists[modality][split].append(image_out.resolve())

    if found_modalities:
        print(f"  {date}: converted {', '.join(found_modalities)}")
    else:
        print(f"  {date}: no images found; skipped")


def write_configs(
    output_dir: Path, image_lists: dict[str, dict[str, list[Path]]]
) -> None:
    configs_dir = PROJECT_ROOT / "configs"
    configs_dir.mkdir(parents=True, exist_ok=True)
    for modality, splits in image_lists.items():
        for split, images in splits.items():
            list_path = configs_dir / f"{modality}_{split}.txt"
            list_path.write_text(
                "".join(f"{image.as_posix()}\n" for image in images),
                encoding="utf-8",
            )

        test_images = splits["train"] + splits["val"]
        test_list = configs_dir / f"{modality}_test.txt"
        test_list.write_text(
            "".join(f"{image.as_posix()}\n" for image in test_images),
            encoding="utf-8",
        )

        yaml_path = configs_dir / f"{modality}.yaml"
        train_list = (configs_dir / f"{modality}_train.txt").resolve().as_posix()
        val_list = (configs_dir / f"{modality}_val.txt").resolve().as_posix()
        test_list_path = test_list.name
        yaml_path.write_text(
            f'path: "{output_dir.resolve().as_posix()}"\n'
            f'train: "{train_list}"\n'
            f'val: "{val_list}"\n'
            f'test: "{test_list_path}"\n'
            "nc: 1\nnames:\n  0: person\n",
            encoding="utf-8",
        )

    test_list, test_count = write_test_list(output_dir)
    (output_dir / "data.yaml").write_text(
        f'path: "{output_dir.resolve().as_posix()}"\n'
        "train: images/train\nval: images/val\nnc: 1\nnames:\n  0: person\n",
        encoding="utf-8",
    )
    set_yaml_test(output_dir / "data.yaml", test_list)
    print(f"Combined test list contains {test_count} images.")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Prepare YOLO data from whichever RGB, thermal, and event folders are present."
    )
    parser.add_argument("--data-root", help=f"Input root (default: {DEFAULT_DATA_ROOT})")
    parser.add_argument(
        "--dates", nargs="+", help="Date folder names or 1-based indices from the date list"
    )
    parser.add_argument("--out-dir", help=f"Output folder (default: {DEFAULT_OUTPUT_ROOT})")
    args = parser.parse_args()

    raw_root = args.data_root
    if raw_root is None:
        raw_root = input(f"Enter data root (Enter for default [{DEFAULT_DATA_ROOT}]): ")
    data_root = resolve_data_root(raw_root)
    roots = get_modality_roots(data_root)
    for modality, (image_root, _) in roots.items():
        if image_root is None:
            print(f"Warning: {IMAGE_DIRS[modality][0]} is missing; {modality} will be skipped.")

    dates = select_dates(available_dates(roots), args.dates)
    output_dir = resolve_output_dir(args.out_dir)
    for split in ("train", "val"):
        (output_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (output_dir / "labels" / split).mkdir(parents=True, exist_ok=True)

    image_lists = {
        modality: {"train": [], "val": []}
        for modality in IMAGE_DIRS
    }
    print(f"\nInput data root: {data_root}\nOutput dataset: {output_dir}\nSelected dates:")
    for date in dates:
        convert_date(date, roots, output_dir, image_lists)
    write_configs(output_dir, image_lists)
    print("Dataset YAML and per-modality config files written.")


if __name__ == "__main__":
    main()
