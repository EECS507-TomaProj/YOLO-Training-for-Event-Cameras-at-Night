"""Collect a YOLO run's graph images into a single multi-page PDF."""

import argparse
import os
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


PROJECT_ROOT = Path(__file__).resolve().parent.parent
RUNS_DETECT_DIR = PROJECT_ROOT / "runs" / "detect"
DEFAULT_RUN_DIR = RUNS_DETECT_DIR / "v2-train"
PAGE_SIZE = (1650, 1275)  # landscape letter at 150 DPI
PLOT_PATTERNS = (
    "results.png",
    "labels.jpg",
    "*curve.png",
    "*curve.jpg",
    "confusion_matrix*.png",
    "confusion_matrix*.jpg",
)


def parse_clean_path(raw: str) -> Path:
    cleaned = raw.strip().removeprefix("& ").strip().strip('"').strip("'")
    if os.name != "nt":
        cleaned = cleaned.replace("\\ ", " ")
    return Path(os.path.expandvars(cleaned)).expanduser()


def resolve_input(path: Path) -> Path:
    path = path.expanduser()
    if path.is_absolute():
        return path.resolve()
    from_cwd = (Path.cwd() / path).resolve()
    from_project = (PROJECT_ROOT / path).resolve()
    from_runs = (RUNS_DETECT_DIR / path).resolve()
    if from_cwd.exists():
        return from_cwd
    if from_project.exists():
        return from_project
    if from_runs.exists():
        return from_runs
    return from_project


def prompt_for_run_dir() -> Path:
    available = (
        sorted([d for d in RUNS_DETECT_DIR.iterdir() if d.is_dir()])
        if RUNS_DETECT_DIR.is_dir()
        else []
    )
    if available:
        print(f"\nAvailable runs in {RUNS_DETECT_DIR}:")
        for idx, folder in enumerate(available, 1):
            default_tag = " (default)" if folder.resolve() == DEFAULT_RUN_DIR.resolve() else ""
            print(f"  [{idx}] {folder.name}{default_tag}")

    raw = input(
        f"\nEnter run number, folder name, or path (press Enter for default [{DEFAULT_RUN_DIR.name}]): "
    ).strip()

    if not raw:
        return DEFAULT_RUN_DIR

    if raw.isdigit() and 1 <= int(raw) <= len(available):
        return available[int(raw) - 1]

    return resolve_input(parse_clean_path(raw))


def find_plots(run_dir: Path) -> list[Path]:
    found = set()
    for pattern in PLOT_PATTERNS:
        found.update(path for path in run_dir.rglob(pattern) if path.is_file())
    return sorted(found, key=lambda path: (path.name.lower(), str(path).lower()))


def make_pdf_page(plot_path: Path, run_dir: Path, page_number: int, total: int) -> Image.Image:
    page = Image.new("RGB", PAGE_SIZE, "white")
    draw = ImageDraw.Draw(page)
    try:
        title_font = ImageFont.truetype("arial.ttf", 30)
        footer_font = ImageFont.truetype("arial.ttf", 18)
    except OSError:
        title_font = ImageFont.load_default()
        footer_font = ImageFont.load_default()

    draw.text((65, 38), plot_path.name, fill="black", font=title_font)
    draw.line((65, 90, PAGE_SIZE[0] - 65, 90), fill="#cccccc", width=2)

    with Image.open(plot_path) as source:
        plot = source.convert("RGB")
    plot.thumbnail((PAGE_SIZE[0] - 130, PAGE_SIZE[1] - 220), Image.Resampling.LANCZOS)
    x = (PAGE_SIZE[0] - plot.width) // 2
    y = 110 + (PAGE_SIZE[1] - 220 - plot.height) // 2
    page.paste(plot, (x, y))

    relative_source = plot_path.relative_to(run_dir)
    draw.text(
        (65, PAGE_SIZE[1] - 75),
        f"{relative_source}    |    {page_number} / {total}",
        fill="#555555",
        font=footer_font,
    )
    return page


def package_run_plots(run_dir: Path, output: Path | None = None) -> Path:
    run_dir = run_dir.expanduser().resolve()
    if not run_dir.is_dir():
        raise NotADirectoryError(f"YOLO run directory not found: {run_dir}")

    plots = find_plots(run_dir)
    if not plots:
        raise FileNotFoundError(f"No YOLO graph images found in: {run_dir}")

    output = output.expanduser() if output else run_dir / "plots.pdf"
    if not output.is_absolute():
        output = (Path.cwd() / output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)

    pages = [
        make_pdf_page(plot, run_dir, index, len(plots))
        for index, plot in enumerate(plots, start=1)
    ]
    pages[0].save(
        output,
        "PDF",
        save_all=True,
        append_images=pages[1:],
        resolution=150,
    )
    return output


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Package the graph images from a YOLO run into one PDF."
    )
    parser.add_argument(
        "run_dir",
        nargs="?",
        type=Path,
        default=None,
        help=f"YOLO run directory or name (prompts interactively if omitted; default: {DEFAULT_RUN_DIR})",
    )
    parser.add_argument(
        "-o", "--output", type=Path,
        help="PDF output path (default: <run_dir>/plots.pdf)",
    )
    args = parser.parse_args()

    run_dir = resolve_input(args.run_dir) if args.run_dir is not None else prompt_for_run_dir()
    output = package_run_plots(run_dir, args.output)
    print(f"Packaged plots into {output}")


if __name__ == "__main__":
    main()