"""Helpers for creating Ultralytics test image lists."""

import os
from pathlib import Path


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def write_test_list(dataset_root: Path, list_path: Path | None = None) -> tuple[Path, int]:
    """Write absolute paths for every image under the dataset's images folder."""
    dataset_root = dataset_root.resolve()
    image_root = dataset_root / "images"
    if not image_root.is_dir():
        image_root = dataset_root

    images = sorted(
        (
            path.resolve()
            for path in image_root.rglob("*")
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        ),
        key=lambda path: path.as_posix().lower(),
    )
    list_path = (list_path or dataset_root / "test.txt").resolve()
    list_path.parent.mkdir(parents=True, exist_ok=True)
    list_path.write_text(
        "".join(f"{image.as_posix()}\n" for image in images),
        encoding="utf-8",
    )
    return list_path, len(images)


def set_yaml_test(yaml_path: Path, test_list: Path) -> None:
    """Set/add test using a path relative to the YAML file's directory."""
    yaml_path = yaml_path.resolve()
    test_value = Path(os.path.relpath(test_list.resolve(), yaml_path.parent)).as_posix()
    lines = yaml_path.read_text(encoding="utf-8").splitlines()
    for index, line in enumerate(lines):
        if line.lstrip().startswith("test:"):
            lines[index] = f'test: "{test_value}"'
            break
    else:
        lines.append(f'test: "{test_value}"')
    yaml_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
