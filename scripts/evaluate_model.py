"""Run Ultralytics validation on a trained YOLO model and a dataset.
Uses command line args if provided, otherwise default to the paths in this file
"""

import argparse
from datetime import datetime
from pathlib import Path

from ultralytics import YOLO
from package_run_plots import package_run_plots


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL = PROJECT_ROOT / "runs" / "detect" / "v2-train" / "weights" / "best.pt"
DEFAULT_DATA = PROJECT_ROOT / "datasets" / "tomaproj_thermal" / "data.yaml"
DEFAULT_PROJECT = PROJECT_ROOT / "runs" / "detect"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate a trained YOLO model against a test dataset."
    )
    parser.add_argument(
        "--model", type=Path, default=DEFAULT_MODEL,
        help=f"Trained weights file (default: {DEFAULT_MODEL})",
    )
    parser.add_argument(
        "--data", type=Path, default=DEFAULT_DATA,
        help=f"Dataset YAML file (default: {DEFAULT_DATA})",
    )
    parser.add_argument(
        "--split", choices=("train", "val", "test"), default="test",
        help="Dataset split to evaluate (default: test)",
    )
    parser.add_argument("--imgsz", type=int, default=640, help="Inference image size (default: 640)")
    parser.add_argument("--batch", type=int, default=16, help="Batch size (default: 16)")
    parser.add_argument("--device", default="0", help="Device, such as 0, cpu, or 0,1 (default: 0)")
    parser.add_argument("--workers", type=int, default=0, help="Data loader workers (default: 0)")
    parser.add_argument(
        "--project", type=Path, default=DEFAULT_PROJECT,
        help=f"Directory for validation outputs (default: {DEFAULT_PROJECT})",
    )
    parser.add_argument(
        "--name",
        help="Optional validation run name prefix (the model name is always appended)",
    )
    parser.add_argument(
        "--exist-ok", action="store_true",
        help="Allow saving into an existing run directory",
    )
    return parser.parse_args()


def resolve_input_path(path: Path, label: str) -> Path:
    """Accept absolute paths and relative paths from cwd or the project root."""
    path = path.expanduser()
    if path.is_absolute():
        resolved = path.resolve()
        if not resolved.is_file():
            raise FileNotFoundError(f"{label} not found: {resolved}")
        return resolved

    candidates = ((Path.cwd() / path).resolve(), (PROJECT_ROOT / path).resolve())
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    tried = " or ".join(str(candidate) for candidate in candidates)
    raise FileNotFoundError(f"{label} not found. Checked: {tried}")


def get_model_name(model_path: Path) -> str:
    """Use the training run folder for best.pt/last.pt, otherwise the file stem."""
    if model_path.parent.name.lower() == "weights" and model_path.parent.parent.name:
        name = model_path.parent.parent.name
    elif model_path.stem.lower() in {"best", "last"} and model_path.parent.name:
        name = model_path.parent.name
    else:
        name = model_path.stem
    return "".join(character if character.isalnum() or character in "-_" else "_" for character in name)


def main() -> None:
    args = parse_args()
    model_path = resolve_input_path(args.model, "Model weights")
    data_path = resolve_input_path(args.data, "Dataset YAML")
    model_name = get_model_name(model_path)
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M")
    run_name = f"{args.name}_{model_name}" if args.name else f"val_{model_name}_{timestamp}"
    project_path = args.project.expanduser()
    if not project_path.is_absolute():
        project_path = Path.cwd() / project_path
    project_path = project_path.resolve()

    model = YOLO(str(model_path))
    results = model.val(
        data=str(data_path),
        split=args.split,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        workers=args.workers,
        project=str(project_path),
        name=run_name,
        exist_ok=args.exist_ok,
    )
    run_dir = Path(results.save_dir)
    print(f"Validation results saved under: {run_dir}")
    pdf_path = package_run_plots(run_dir)
    print(f"Validation plots packaged into: {pdf_path}")


if __name__ == "__main__":
    main()
