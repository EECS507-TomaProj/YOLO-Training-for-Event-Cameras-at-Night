import argparse
import os
from datetime import datetime
from pathlib import Path
from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASETS_DIR = PROJECT_ROOT / "datasets"
DEFAULT_DATASET_DIR = DATASETS_DIR / "tomaproj_thermal"


def parse_clean_path(raw: str) -> Path:
    cleaned = raw.strip().removeprefix("& ").strip().strip('"').strip("'")
    if os.name != "nt":
        cleaned = cleaned.replace("\\ ", " ")
    return Path(os.path.expandvars(cleaned)).expanduser()


def resolve_dataset_yaml(selection: Path | str | None) -> Path:
    if selection is None:
        target = DEFAULT_DATASET_DIR
    else:
        raw_path = parse_clean_path(str(selection)) if not isinstance(selection, Path) else selection
        if raw_path.is_absolute():
            target = raw_path
        elif (Path.cwd() / raw_path).exists():
            target = Path.cwd() / raw_path
        elif (PROJECT_ROOT / raw_path).exists():
            target = PROJECT_ROOT / raw_path
        elif (DATASETS_DIR / raw_path).exists():
            target = DATASETS_DIR / raw_path
        else:
            target = DATASETS_DIR / raw_path

    target = target.resolve()
    yaml_path = target / "data.yaml" if target.is_dir() else target
    if not yaml_path.is_file():
        raise FileNotFoundError(f"Could not find dataset YAML at: {yaml_path}")
    return yaml_path


def prompt_for_dataset() -> Path:
    available = (
        sorted([d for d in DATASETS_DIR.iterdir() if d.is_dir()])
        if DATASETS_DIR.is_dir()
        else []
    )
    if available:
        print(f"\nAvailable datasets in {DATASETS_DIR}:")
        for idx, folder in enumerate(available, 1):
            default_tag = " (default)" if folder.resolve() == DEFAULT_DATASET_DIR.resolve() else ""
            print(f"  [{idx}] {folder.name}{default_tag}")

    raw = input(
        f"\nEnter dataset number, folder name, or YAML path (press Enter for default [{DEFAULT_DATASET_DIR.name}]): "
    ).strip()

    if not raw:
        return resolve_dataset_yaml(DEFAULT_DATASET_DIR)

    if raw.isdigit() and 1 <= int(raw) <= len(available):
        return resolve_dataset_yaml(available[int(raw) - 1])

    return resolve_dataset_yaml(raw)


def main():
    parser = argparse.ArgumentParser(description="Train YOLO26s on a selected dataset.")
    parser.add_argument(
        "dataset",
        nargs="?",
        default=None,
        help=f"Dataset folder name or data.yaml path (prompts if omitted; default: {DEFAULT_DATASET_DIR.name})",
    )
    args = parser.parse_args()

    dataset_yaml = (
        resolve_dataset_yaml(args.dataset)
        if args.dataset is not None
        else prompt_for_dataset()
    )

    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M")
    run_name = f"train_yolo26_{dataset_yaml.parent.name}_{timestamp}"

    print(f"\nUsing dataset config: {dataset_yaml}")
    print(f"Saving run to:        {PROJECT_ROOT / 'runs' / 'detect' / run_name}\n")

    model = YOLO(PROJECT_ROOT / "models" / "yolo26s.pt")
    model.train(
        data=str(dataset_yaml),
        patience=100,
        imgsz=640,
        batch=0.80,
        device=0,
        workers=8,
        cache="ram",
        project=str(PROJECT_ROOT / "runs" / "detect"),
        name=run_name,
        exist_ok=True,
    )


if __name__ == "__main__":
    main()