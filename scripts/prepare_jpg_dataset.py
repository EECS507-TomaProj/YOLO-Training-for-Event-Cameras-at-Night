import argparse
import os
from pathlib import Path

# Anchor paths relative to this script's folder (.../datalabel2)
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_ROOT = PROJECT_ROOT / "original_data"
DEFAULT_OUTPUT_ROOT = PROJECT_ROOT / "datasets" / "yolo_jpg_dataset"


def parse_cross_platform_path(raw: str) -> Path:
    # 1. Strip whitespace, quotes (Windows "Copy as path"), and PowerShell '& ' prefix
    cleaned = raw.strip().removeprefix("& ").strip().strip('"').strip("'")

    # 2. Unescape spaces added when dragging folders into macOS/Linux terminals
    if os.name != "nt":
        cleaned = cleaned.replace("\\ ", " ")

    # 3. Expand ~ and env vars ($HOME or %USERPROFILE%), then resolve
    return Path(os.path.expandvars(cleaned)).expanduser().resolve()


def resolve_data_root(raw_input: str | None) -> Path:
    if raw_input and raw_input.strip():
        candidate = parse_cross_platform_path(raw_input)
        if candidate.is_dir():
            return candidate
        print(f"Warning: '{candidate}' is not a valid directory. Falling back to default.")

    default_resolved = DEFAULT_DATA_ROOT.resolve()
    if not default_resolved.is_dir():
        raise FileNotFoundError(f"Default data root not found: {default_resolved}")
    return default_resolved


def resolve_output_dir(raw_output: str | None) -> Path:
    if raw_output and raw_output.strip():
        out_dir = parse_cross_platform_path(raw_output)
    else:
        out_dir = DEFAULT_OUTPUT_ROOT.resolve()

    # Automatically create .../datalabel2/datasets/<dataset_name> if missing
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir


def find_reference_rgb_dir(data_root: Path) -> Path:
    """Locate RGB_Data (or rgb_data) inside data_root to discover available dates."""
    for d in data_root.iterdir():
        if d.is_dir() and d.name.lower() == "rgb_data":
            return d
    raise FileNotFoundError(f"Could not find an 'RGB_Data' folder inside: {data_root}")


def select_dates(data_root: Path, requested_dates: list[str] | None) -> list[str]:
    rgb_dir = find_reference_rgb_dir(data_root)
    available = sorted([d.name for d in rgb_dir.iterdir() if d.is_dir()])
    if not available:
        raise FileNotFoundError(f"No date subfolders found inside: {rgb_dir}")

    if not requested_dates:
        print(f"\nAvailable dates (from {rgb_dir.name}):")
        for idx, date_name in enumerate(available, 1):
            print(f"  [{idx}] {date_name}")
        raw_dates = input(
            "\nEnter date name(s) or number(s) separated by commas (or press Enter for ALL): "
        ).strip()
        if not raw_dates:
            return available
        requested_dates = [item.strip() for item in raw_dates.split(",") if item.strip()]

    selected: list[str] = []
    for item in requested_dates:
        if item.isdigit() and 1 <= int(item) <= len(available):
            date_name = available[int(item) - 1]
        else:
            date_name = item

        if (rgb_dir / date_name).is_dir():
            if date_name not in selected:
                selected.append(date_name)
        else:
            print(f"Warning: Date '{item}' not found in {rgb_dir} — skipping.")

    if not selected:
        raise FileNotFoundError("None of the specified dates were found.")
    return selected


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Cross-platform data root & date-session loader")
    parser.add_argument("--data-root", type=str, help="Path to originaldata root folder")
    parser.add_argument(
        "--dates",
        nargs="+",
        help="Specific date folder names (e.g., --dates 2026_10_31_ap_2_1_night)",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        help=f"Output dataset directory (default: {DEFAULT_OUTPUT_ROOT})",
    )
    args = parser.parse_args()

    raw_path = (
        args.data_root
        if args.data_root is not None
        else input(f"Enter data root path (press Enter for default [{DEFAULT_DATA_ROOT}]): ")
    )
    data_root = resolve_data_root(raw_path)
    selected_dates = select_dates(data_root, args.dates)
    output_dir = resolve_output_dir(args.out_dir)

    # Create standard YOLO folder structure inside .../datalabel2/datasets/yolo_jpg_dataset
    for split in ("train", "val"):
        (output_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (output_dir / "labels" / split).mkdir(parents=True, exist_ok=True)

    print(f"\nInput data root:  {data_root}")
    print(f"Output dataset:   {output_dir}")
    print("Selected folders:")