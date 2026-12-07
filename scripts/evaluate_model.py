"""Run Ultralytics validation or visual prediction on a trained YOLO model.

Supports CLI arguments, arbitrary YOLO key=value overrides, or interactive
selection from runs/detect/, models/, datasets/, and configs/.
"""

import argparse
import os
from datetime import datetime
from pathlib import Path

from ultralytics import YOLO
from package_run_plots import package_run_plots


PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"
DATASETS_DIR = PROJECT_ROOT / "datasets"
CONFIGS_DIR = PROJECT_ROOT / "configs"
DEFAULT_PROJECT = PROJECT_ROOT / "runs" / "detect"


def parse_clean_path(raw: str) -> Path:
    cleaned = raw.strip().removeprefix("& ").strip().strip('"').strip("'")
    if os.name != "nt":
        cleaned = cleaned.replace("\\ ", " ")
    return Path(os.path.expandvars(cleaned)).expanduser()


def coerce_value(raw: str):
    low = raw.strip().lower()
    if low == "none":
        return None
    if low == "true":
        return True
    if low == "false":
        return False
    try:
        return int(raw)
    except ValueError:
        pass
    try:
        return float(raw)
    except ValueError:
        return raw


def parse_kv_overrides(tokens: list[str]) -> dict:
    overrides = {}
    for token in tokens:
        if "=" not in token:
            raise ValueError(f"Invalid override '{token}'. Expected key=value format (e.g., conf=0.25 iou=0.5).")
        key, val = token.split("=", 1)
        overrides[key.strip()] = coerce_value(val.strip())
    return overrides


def parse_args() -> tuple[argparse.Namespace, dict]:
    parser = argparse.ArgumentParser(
        description="Evaluate (val) or run visual inference (predict) with a trained YOLO model.",
        epilog="Any extra key=value arguments (e.g., iou=0.5 save_json=True) are passed directly to YOLO.",
    )
    parser.add_argument(
        "--mode", choices=("val", "predict"), default=None,
        help="Evaluation mode: 'val' for metrics/plots or 'predict' for annotated images (prompts if omitted)",
    )
    parser.add_argument(
        "--model", type=str, default=None,
        help="Trained weights file (.pt); scans runs/detect/ and models/ if omitted",
    )
    parser.add_argument(
        "--data", type=str, default=None,
        help="Dataset folder or YAML file for val mode; scans datasets/ and configs/ if omitted",
    )
    parser.add_argument(
        "--source", type=str, default=None,
        help="Image/video file or folder for predict mode; scans datasets/*/images/* if omitted",
    )
    parser.add_argument(
        "--split", choices=("train", "val", "test"), default="val",
        help="Dataset split to evaluate in val mode (default: val)",
    )
    parser.add_argument("--imgsz", type=int, default=640, help="Inference image size (default: 640)")
    parser.add_argument("--batch", type=int, default=16, help="Batch size for val mode (default: 16)")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold for predict mode (default: 0.25)")
    parser.add_argument("--device", default="0", help="Device, such as 0, cpu, or 0,1 (default: 0)")
    parser.add_argument("--workers", type=int, default=0, help="Data loader workers (default: 0)")
    parser.add_argument(
        "--project", type=Path, default=DEFAULT_PROJECT,
        help=f"Directory for outputs (default: {DEFAULT_PROJECT})",
    )
    parser.add_argument(
        "--name", default=None,
        help="Optional run name prefix (the model name is appended automatically)",
    )
    parser.add_argument(
        "--exist-ok", action="store_true",
        help="Allow saving into an existing run directory",
    )
    parser.add_argument(
        "--no-package", action="store_true",
        help="Skip packaging validation plots into a PDF",
    )

    args, extra_tokens = parser.parse_known_args()
    return args, parse_kv_overrides(extra_tokens)


def resolve_input_path(raw_input: str | Path, base_dirs: list[Path], label: str) -> Path:
    """Accept absolute paths and relative paths from cwd, project root, or known subdirectories."""
    candidate = parse_clean_path(str(raw_input)) if not isinstance(raw_input, Path) else raw_input.expanduser()
    if candidate.is_absolute():
        resolved = candidate.resolve()
        if resolved.exists():
            return resolved
        raise FileNotFoundError(f"{label} not found: {resolved}")

    search_roots = [Path.cwd(), PROJECT_ROOT, *base_dirs]
    for root in search_roots:
        resolved = (root / candidate).resolve()
        if resolved.exists():
            return resolved

    tried = ", ".join(str(r) for r in search_roots)
    raise FileNotFoundError(f"{label} '{raw_input}' not found. Checked: {tried}")


def discover_checkpoints() -> list[Path]:
    found: list[Path] = []
    if DEFAULT_PROJECT.is_dir():
        run_weights = sorted(
            DEFAULT_PROJECT.glob("*/weights/*.pt"),
            key=lambda p: (p.name != "best.pt", -p.stat().st_mtime),
        )
        found.extend(p.resolve() for p in run_weights)
    if MODELS_DIR.is_dir():
        found.extend(p.resolve() for p in sorted(MODELS_DIR.glob("*.pt")))
    return found


def discover_dataset_yamls() -> list[Path]:
    found: list[Path] = []
    if DATASETS_DIR.is_dir():
        for d in sorted(DATASETS_DIR.iterdir()):
            if d.is_dir() and (d / "data.yaml").is_file():
                found.append((d / "data.yaml").resolve())
    if CONFIGS_DIR.is_dir():
        for y in sorted(CONFIGS_DIR.glob("*.yaml")):
            found.append(y.resolve())
    return found


def discover_image_sources() -> list[Path]:
    found: list[Path] = []
    if DATASETS_DIR.is_dir():
        for split in ("val", "test", "train"):
            for d in sorted(DATASETS_DIR.iterdir()):
                img_dir = d / "images" / split
                if img_dir.is_dir():
                    found.append(img_dir.resolve())
    return found


def select_mode(args: argparse.Namespace) -> str:
    if args.mode is not None:
        return args.mode
    if args.source is not None and args.data is None:
        return "predict"
    if args.data is not None and args.source is None:
        return "val"

    print("\nSelect evaluation mode:")
    print("  [1] val     - Compute precision, recall, mAP50, mAP50-95, confusion matrix & PDF plots")
    print("  [2] predict - Run visual inference and save annotated bounding-box images")
    raw = input("\nEnter mode number or name (default: val): ").strip().lower()
    if raw in {"", "1", "val"}:
        return "val"
    if raw in {"2", "predict"}:
        return "predict"
    raise ValueError(f"Unknown mode '{raw}'. Choose 'val' or 'predict'.")


def select_checkpoint(selection: str | None) -> Path:
    if selection is not None:
        return resolve_input_path(selection, [DEFAULT_PROJECT, MODELS_DIR], "Model weights")

    available = discover_checkpoints()
    if not available:
        raise FileNotFoundError(f"No .pt checkpoints found in {DEFAULT_PROJECT} or {MODELS_DIR}")
    if len(available) == 1:
        print(f"Auto-selected checkpoint: {available[0].relative_to(PROJECT_ROOT)}")
        return available[0]

    print("\nAvailable checkpoints (runs/detect & models):")
    for idx, pt in enumerate(available, 1):
        rel = pt.relative_to(PROJECT_ROOT) if pt.is_relative_to(PROJECT_ROOT) else pt
        print(f"  [{idx}] {rel}")

    raw = input("\nEnter checkpoint number or .pt path: ").strip()
    if raw.isdigit() and 1 <= int(raw) <= len(available):
        return available[int(raw) - 1]
    return resolve_input_path(raw, [DEFAULT_PROJECT, MODELS_DIR], "Model weights")


def select_dataset_yaml(selection: str | None) -> Path:
    if selection is not None:
        target = resolve_input_path(selection, [DATASETS_DIR, CONFIGS_DIR], "Dataset YAML")
        yaml_path = target / "data.yaml" if target.is_dir() else target
        if not yaml_path.is_file():
            raise FileNotFoundError(f"Dataset YAML not found: {yaml_path}")
        return yaml_path.resolve()

    available = discover_dataset_yamls()
    if not available:
        raise FileNotFoundError(f"No dataset YAMLs found in {DATASETS_DIR} or {CONFIGS_DIR}")

    print("\nAvailable datasets & modality configs:")
    for idx, yml in enumerate(available, 1):
        rel = yml.relative_to(PROJECT_ROOT)
        label = f"{yml.parent.name} ({rel})" if yml.name == "data.yaml" else f"{yml.stem} ({rel})"
        print(f"  [{idx}] {label}")

    raw = input("\nEnter dataset/config number, folder name, or YAML path: ").strip()
    if raw.isdigit() and 1 <= int(raw) <= len(available):
        return available[int(raw) - 1]
    target = resolve_input_path(raw, [DATASETS_DIR, CONFIGS_DIR], "Dataset YAML")
    yaml_path = target / "data.yaml" if target.is_dir() else target
    if not yaml_path.is_file():
        raise FileNotFoundError(f"Dataset YAML not found: {yaml_path}")
    return yaml_path.resolve()


def select_predict_source(selection: str | None) -> Path:
    if selection is not None:
        return resolve_input_path(selection, [DATASETS_DIR], "Prediction source")

    available = discover_image_sources()
    if available:
        print("\nAvailable image folders in datasets/:")
        for idx, folder in enumerate(available, 1):
            print(f"  [{idx}] {folder.relative_to(PROJECT_ROOT)}")

    raw = input("\nEnter folder number or path to image(s)/video: ").strip()
    if raw.isdigit() and 1 <= int(raw) <= len(available):
        return available[int(raw) - 1]
    return resolve_input_path(raw, [DATASETS_DIR], "Prediction source")


def prompt_for_overrides(current_params: dict, mode: str) -> dict:
    print(f"\nCurrent YOLO {mode} parameters:")
    for k, v in current_params.items():
        if k not in {"data", "source", "project", "name", "exist_ok"}:
            print(f"  {k}={v}")

    example = "split=test imgsz=640 conf=0.001" if mode == "val" else "conf=0.25 imgsz=640 save=True"
    raw = input(
        f"\nEnter any YOLO parameter overrides as key=value (e.g., {example}), or press Enter to keep defaults: "
    ).strip()
    if not raw:
        return {}
    return parse_kv_overrides(raw.split())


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
    args, cli_overrides = parse_args()
    interactive_mode = args.model is None or (args.data is None and args.source is None)

    mode = select_mode(args)
    model_path = select_checkpoint(args.model)
    model_name = get_model_name(model_path)
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M")

    project_path = args.project.expanduser()
    if not project_path.is_absolute():
        project_path = PROJECT_ROOT / project_path
    project_path = project_path.resolve()

    model = YOLO(str(model_path))

    if mode == "val":
        data_path = select_dataset_yaml(args.data)
        target_label = data_path.parent.name if data_path.name == "data.yaml" else data_path.stem
        run_name = f"{args.name}_{model_name}" if args.name else f"val_{model_name}_ON_{target_label}_{timestamp}"

        val_kwargs = {
            "data": str(data_path),
            "split": args.split,
            "imgsz": args.imgsz,
            "batch": args.batch,
            "device": args.device,
            "workers": args.workers,
            "project": str(project_path),
            "name": run_name,
            "exist_ok": args.exist_ok,
        }
        val_kwargs.update(cli_overrides)
        if interactive_mode and not cli_overrides:
            val_kwargs.update(prompt_for_overrides(val_kwargs, "val"))

        results = model.val(**val_kwargs)
        run_dir = Path(results.save_dir)
        print(f"Validation results saved under: {run_dir}")
        if not args.no_package:
            pdf_path = package_run_plots(run_dir)
            print(f"Validation plots packaged into: {pdf_path}")

    else:
        source_path = select_predict_source(args.source)
        target_label = (
            f"{source_path.parent.parent.name}_{source_path.name}"
            if source_path.parent.name == "images"
            else source_path.name
        )
        run_name = f"{args.name}_{model_name}" if args.name else f"pred_{model_name}_ON_{target_label}_{timestamp}"

        pred_kwargs = {
            "source": str(source_path),
            "imgsz": args.imgsz,
            "conf": args.conf,
            "device": args.device,
            "save": True,
            "project": str(project_path),
            "name": run_name,
            "exist_ok": args.exist_ok,
        }
        pred_kwargs.update(cli_overrides)
        if interactive_mode and not cli_overrides:
            pred_kwargs.update(prompt_for_overrides(pred_kwargs, "predict"))

        results = model.predict(**pred_kwargs)
        if results:
            print(f"Prediction outputs saved under: {Path(results[0].save_dir)}")


if __name__ == "__main__":
    main()