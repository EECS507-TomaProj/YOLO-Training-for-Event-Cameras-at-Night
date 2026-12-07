"""Evaluate multiple YOLO models across multiple dataset YAMLs and export a comparison table."""

import argparse
import csv
from pathlib import Path
from ultralytics import YOLO


PROJECT_ROOT = Path(__file__).resolve().parent.parent

DEFAULT_MODELS = {
    "ModelA_yolo_jpg": PROJECT_ROOT / "runs/detect/modelA_yolo_jpg/weights/best.pt",
    "ModelB_dsec": PROJECT_ROOT / "runs/detect/modelB_dsec/weights/best.pt",
    "ModelC_dsec_plus_yolo_jpg": PROJECT_ROOT / "runs/detect/modelC_dsec_plus_yolo_jpg/weights/best.pt",
}

DEFAULT_DATASETS = {
    "tomaproj_event": PROJECT_ROOT / "datasets/tomaproj_event/data.yaml",
    "tomaproj_thermal": PROJECT_ROOT / "datasets/tomaproj_thermal/data.yaml",
    "tomaproj_rgb": PROJECT_ROOT / "datasets/tomaproj_rgb/data.yaml",
}


def parse_named_paths(items: list[str] | None, defaults: dict[str, Path]) -> dict[str, Path]:
    if not items:
        return defaults
    parsed: dict[str, Path] = {}
    for item in items:
        if "=" in item:
            name, raw_path = item.split("=", 1)
            parsed[name.strip()] = Path(raw_path.strip()).expanduser().resolve()
        else:
            path = Path(item.strip()).expanduser().resolve()
            parsed[path.stem] = path
    return parsed


def print_table(rows: list[dict[str, str]]) -> None:
    headers = ["Model", "Dataset", "Split", "Precision", "Recall", "mAP50", "mAP50-95"]
    widths = {
        h: max(len(h), *(len(row[h]) for row in rows))
        for h in headers
    }
    sep = "+-" + "-+-".join("-" * widths[h] for h in headers) + "-+"
    header_line = "| " + " | ".join(h.ljust(widths[h]) for h in headers) + " |"

    print(f"\n{sep}\n{header_line}\n{sep}")
    for row in rows:
        print("| " + " | ".join(row[h].ljust(widths[h]) for h in headers) + " |")
    print(f"{sep}\n")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run a model x dataset evaluation matrix and save results to CSV."
    )
    parser.add_argument(
        "--models",
        nargs="+",
        help="Optional name=path pairs (e.g. ModelA=runs/detect/train/weights/best.pt)",
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        help="Optional name=path pairs (e.g. events=configs/tomaproj_events.yaml)",
    )
    parser.add_argument("--split", default="test", choices=["val", "test"], help="Dataset split (default: test)")
    parser.add_argument("--imgsz", type=int, default=640, help="Validation image size (default: 640)")
    parser.add_argument("--batch", type=int, default=16, help="Batch size (default: 16)")
    parser.add_argument("--device", default="0", help="CUDA device or 'cpu' (default: 0)")
    parser.add_argument("--workers", type=int, default=0, help="DataLoader workers (default: 0 for Windows)")
    parser.add_argument(
        "--out-csv",
        default=str(PROJECT_ROOT / "runs/eval_matrix.csv"),
        help="Output CSV path (default: runs/eval_matrix.csv)",
    )
    args = parser.parse_args()

    models = parse_named_paths(args.models, DEFAULT_MODELS)
    datasets = parse_named_paths(args.datasets, DEFAULT_DATASETS)

    rows: list[dict[str, str]] = []
    for model_name, model_path in models.items():
        if not model_path.is_file():
            print(f"[SKIP] Model not found: {model_name} -> {model_path}")
            continue

        model = YOLO(str(model_path))
        for ds_name, yaml_path in datasets.items():
            if not yaml_path.is_file():
                print(f"[SKIP] Dataset YAML not found: {ds_name} -> {yaml_path}")
                continue

            print(f"\n>>> Evaluating {model_name} on {ds_name} ({args.split})...")
            metrics = model.val(
                data=str(yaml_path),
                split=args.split,
                imgsz=args.imgsz,
                batch=args.batch,
                device=args.device,
                workers=args.workers,
                name=f"eval_{model_name}_on_{ds_name}",
                exist_ok=True,
                verbose=False,
            )

            rows.append({
                "Model": model_name,
                "Dataset": ds_name,
                "Split": args.split,
                "Precision": f"{float(metrics.box.mp):.4f}",
                "Recall": f"{float(metrics.box.mr):.4f}",
                "mAP50": f"{float(metrics.box.map50):.4f}",
                "mAP50-95": f"{float(metrics.box.map):.4f}",
            })

    if not rows:
        print("No evaluations completed. Check your model and dataset paths.")
        return

    print_table(rows)

    out_csv = Path(args.out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved comparison table to: {out_csv.resolve()}")


if __name__ == "__main__":
    main()