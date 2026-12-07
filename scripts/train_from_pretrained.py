import argparse
import os
from datetime import datetime
from pathlib import Path
from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"
DATASETS_DIR = PROJECT_ROOT / "datasets"
CONFIGS_DIR = PROJECT_ROOT / "configs"
RUNS_DIR = PROJECT_ROOT / "runs" / "detect"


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
            raise ValueError(f"Invalid override '{token}'. Expected key=value format (e.g., epochs=50).")
        key, val = token.split("=", 1)
        overrides[key.strip()] = coerce_value(val.strip())
    return overrides


def resolve_path(raw_input: str | Path, base_dirs: list[Path]) -> Path:
    candidate = parse_clean_path(str(raw_input)) if not isinstance(raw_input, Path) else raw_input
    if candidate.is_absolute() and candidate.exists():
        return candidate.resolve()

    search_roots = [Path.cwd(), PROJECT_ROOT, *base_dirs]
    for root in search_roots:
        resolved = root / candidate
        if resolved.exists():
            return resolved.resolve()

    raise FileNotFoundError(f"Could not locate '{raw_input}' in {[str(r) for r in search_roots]}")


def discover_base_models() -> list[Path]:
    if not MODELS_DIR.is_dir():
        return []
    return sorted(MODELS_DIR.glob("*.pt"))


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


def select_base_model(selection: str | None) -> Path:
    if selection is not None:
        return resolve_path(selection, [MODELS_DIR, RUNS_DIR])

    available = discover_base_models()
    if not available:
        raise FileNotFoundError(f"No .pt base models found in {MODELS_DIR}")
    if len(available) == 1:
        print(f"Auto-selected base model: {available[0].relative_to(PROJECT_ROOT)}")
        return available[0].resolve()

    print(f"\nAvailable base models in {MODELS_DIR}:")
    for idx, pt in enumerate(available, 1):
        print(f"  [{idx}] {pt.relative_to(PROJECT_ROOT)}")

    raw = input("\nEnter model number or .pt path (press Enter for [1]): ").strip()
    if not raw:
        return available[0].resolve()
    if raw.isdigit() and 1 <= int(raw) <= len(available):
        return available[int(raw) - 1].resolve()
    return resolve_path(raw, [MODELS_DIR, RUNS_DIR])


def select_dataset_yaml(selection: str | None) -> Path:
    if selection is not None:
        target = resolve_path(selection, [DATASETS_DIR, CONFIGS_DIR])
        yaml_path = target / "data.yaml" if target.is_dir() else target
        if not yaml_path.is_file():
            raise FileNotFoundError(f"Could not find dataset YAML at: {yaml_path}")
        return yaml_path.resolve()

    available = discover_dataset_yamls()
    if not available:
        raise FileNotFoundError(f"No dataset YAMLs found in {DATASETS_DIR} or {CONFIGS_DIR}")
    if len(available) == 1:
        print(f"Auto-selected dataset: {available[0].relative_to(PROJECT_ROOT)}")
        return available[0]

    print("\nAvailable datasets / configs:")
    for idx, yml in enumerate(available, 1):
        rel = yml.relative_to(PROJECT_ROOT)
        label = f"{yml.parent.name} ({rel})" if yml.name == "data.yaml" else f"{yml.stem} ({rel})"
        print(f"  [{idx}] {label}")

    raw = input("\nEnter dataset number, folder name, or YAML path: ").strip()
    if raw.isdigit() and 1 <= int(raw) <= len(available):
        return available[int(raw) - 1]
    target = resolve_path(raw, [DATASETS_DIR, CONFIGS_DIR])
    yaml_path = target / "data.yaml" if target.is_dir() else target
    if not yaml_path.is_file():
        raise FileNotFoundError(f"Could not find dataset YAML at: {yaml_path}")
    return yaml_path.resolve()


def prompt_for_overrides(current_params: dict) -> dict:
    print("\nCurrent YOLO training parameters:")
    for k, v in current_params.items():
        if k not in {"data", "project", "name", "exist_ok"}:
            print(f"  {k}={v}")

    raw = input(
        "\nEnter any YOLO parameter overrides as key=value (e.g., epochs=50 patience=25 hsv_h=0 hsv_s=0), or press Enter to keep defaults: "
    ).strip()
    if not raw:
        return {}
    return parse_kv_overrides(raw.split())


def main():
    parser = argparse.ArgumentParser(
        description="Train YOLO on a selected dataset from datasets/ or configs/.",
        epilog="Any extra key=value arguments (e.g., epochs=50 lr0=0.001 hsv_h=0) are passed directly to model.train().",
    )
    parser.add_argument("dataset", nargs="?", default=None, help="Dataset folder name or YAML path")
    parser.add_argument("--model", default=None, help="Base model path in models/ (prompts if omitted & multiple exist)")
    parser.add_argument("--epochs", type=int, default=100, help="Max training epochs (default: 100)")
    parser.add_argument("--patience", type=int, default=100, help="Early stopping patience (default: 100)")
    parser.add_argument("--imgsz", type=int, default=640, help="Image size (default: 640)")
    parser.add_argument("--batch", type=float, default=0.80, help="Batch size or GPU VRAM fraction (default: 0.80)")
    parser.add_argument("--device", default="0", help="CUDA device index or 'cpu' (default: 0)")
    parser.add_argument("--workers", type=int, default=0, help="DataLoader workers (default: 0 for Windows)")
    parser.add_argument("--cache", default="ram", help="Cache mode: ram, disk, or False (default: ram)")
    parser.add_argument("--name", default=None, help="Custom run folder name inside runs/detect/")
    parser.add_argument(
        "--preserve-color",
        action="store_true",
        help="Set hsv_h=0.0 and hsv_s=0.0 (recommended for event/thermal datasets)",
    )

    args, extra_tokens = parser.parse_known_args()
    cli_overrides = parse_kv_overrides(extra_tokens)

    interactive_mode = args.dataset is None
    model_path = select_base_model(args.model)
    dataset_yaml = select_dataset_yaml(args.dataset)

    dataset_label = dataset_yaml.parent.name if dataset_yaml.name == "data.yaml" else dataset_yaml.stem
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M")
    run_name = args.name or f"train_yolo26_{dataset_label}_{timestamp}"

    batch_val = int(args.batch) if args.batch >= 1.0 else args.batch
    device_val = int(args.device) if args.device.isdigit() else args.device
    cache_val = coerce_value(str(args.cache))

    train_kwargs = {
        "data": str(dataset_yaml),
        "epochs": args.epochs,
        "patience": args.patience,
        "imgsz": args.imgsz,
        "batch": batch_val,
        "device": device_val,
        "workers": args.workers,
        "cache": cache_val,
        "project": str(RUNS_DIR),
        "name": run_name,
        "exist_ok": True,
    }

    if args.preserve_color:
        train_kwargs["hsv_h"] = 0.0
        train_kwargs["hsv_s"] = 0.0

    train_kwargs.update(cli_overrides)

    if interactive_mode and not cli_overrides:
        train_kwargs.update(prompt_for_overrides(train_kwargs))

    print(f"\nBase model:           {model_path}")
    print(f"Using dataset config: {dataset_yaml}")
    print(f"Saving run to:        {RUNS_DIR / train_kwargs['name']}")
    print(f"Training arguments:   { {k: v for k, v in train_kwargs.items() if k not in {'data', 'project'}} }\n")

    model = YOLO(model_path)
    model.train(**train_kwargs)


if __name__ == "__main__":
    main()