import time
import urllib.request
import zipfile
from pathlib import Path

import cv2
import h5py
import hdf5plugin  # Required to decompress DSEC HDF5 event chunks
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CACHE = PROJECT_ROOT / "datasets" / "dsec_cache"
OUT_ROOT = PROJECT_ROOT / "datasets" / "dsec_event_dataset"
CACHE.mkdir(parents=True, exist_ok=True)

SEQUENCE = "zurich_city_09_a"
LABELS_URL = "https://download.ifi.uzh.ch/rpg/DSEC/detection/dsec-det_left_object_detections.zip"
EVENTS_URL = "https://download.ifi.uzh.ch/rpg/DSEC/train/zurich_city_09_a/zurich_city_09_a_events_left.zip"

WINDOW_US = 33_000   # 33 ms event window (~30 FPS)
MAX_FRAMES = 1500
H, W = 480, 640


def log(msg: str) -> None:
    print(msg, flush=True)


def stream_download(url: str, dest: Path, label: str) -> Path:
    if dest.is_file() and dest.stat().st_size > 1024:
        log(f"[cached] {label}: {dest} ({dest.stat().st_size / (1024 * 1024):.1f} MB)")
        return dest

    log(f"[download] {label} from {url}")
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    tmp = dest.with_suffix(dest.suffix + ".part")
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            total = int(resp.headers.get("Content-Length", 0))
            downloaded = 0
            last_print = 0.0
            with open(tmp, "wb") as f:
                while True:
                    chunk = resp.read(1024 * 1024)  # 1 MB chunks
                    if not chunk:
                        break
                    f.write(chunk)
                    downloaded += len(chunk)
                    now = time.time()
                    if now - last_print >= 1.0 or downloaded == total:
                        mb = downloaded / (1024 * 1024)
                        if total > 0:
                            tot_mb = total / (1024 * 1024)
                            pct = 100.0 * downloaded / total
                            print(f"\r  -> {mb:.1f} / {tot_mb:.1f} MB ({pct:.1f}%)", end="", flush=True)
                        else:
                            print(f"\r  -> {mb:.1f} MB downloaded", end="", flush=True)
                        last_print = now
            print("", flush=True)
        tmp.replace(dest)
        return dest
    except Exception:
        if tmp.exists():
            tmp.unlink()
        raise


def ensure_extracted(zip_path: Path, target_dir: Path) -> Path:
    if not target_dir.exists() or not any(target_dir.iterdir()):
        target_dir.mkdir(parents=True, exist_ok=True)
        log(f"[extract] {zip_path.name} -> {target_dir} ...")
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(target_dir)

    # Unpack nested zips (e.g., train_object_detections.zip / test_object_detections.zip)
    for inner_zip in list(target_dir.glob("*.zip")):
        inner_out = target_dir / inner_zip.stem
        if not inner_out.exists() or not any(inner_out.iterdir()):
            inner_out.mkdir(parents=True, exist_ok=True)
            log(f"[extract] {inner_zip.name} -> {inner_out} ...")
            with zipfile.ZipFile(inner_zip, "r") as zf:
                zf.extractall(inner_out)

    return target_dir


def main() -> None:
    log(f"Starting DSEC setup (PROJECT_ROOT={PROJECT_ROOT})")

    labels_zip = stream_download(
        LABELS_URL,
        CACHE / "dsec-det_left_object_detections.zip",
        "DSEC detection labels (4.7 MB)",
    )
    events_zip = stream_download(
        EVENTS_URL,
        CACHE / f"{SEQUENCE}_events_left.zip",
        f"{SEQUENCE} events",
    )

    labels_dir = ensure_extracted(labels_zip, CACHE / "labels")
    events_dir = ensure_extracted(events_zip, CACHE / "events" / SEQUENCE)

    h5_matches = list(events_dir.rglob("events.h5"))
    if not h5_matches:
        raise FileNotFoundError(f"No events.h5 found inside {events_dir}")
    h5_file = h5_matches[0]

    tracks_matches = [p for p in labels_dir.rglob("tracks.npy") if SEQUENCE in str(p)]
    if not tracks_matches:
        tracks_matches = list(labels_dir.rglob("tracks.npy"))
    if not tracks_matches:
        raise FileNotFoundError(f"No tracks.npy found inside {labels_dir}")
    npy_file = tracks_matches[0]
    log(f"[files] Events: {h5_file}\n[files] Labels: {npy_file}")

    labels = np.load(npy_file)
    # DSEC-Detection classes: ('pedestrian', 'rider', 'car', 'bus', 'truck', 'bicycle', 'motorcycle', 'train')
    ped_labels = labels[labels["class_id"] == 0]
    log(f"[labels] Total rows: {len(labels)} | Pedestrian (class_id=0) rows: {len(ped_labels)}")

    for split in ("train", "val"):
        (OUT_ROOT / "images" / split).mkdir(parents=True, exist_ok=True)
        (OUT_ROOT / "labels" / split).mkdir(parents=True, exist_ok=True)

    saved = 0
    with h5py.File(h5_file, "r") as f:
        t_offset = np.int64(f["t_offset"][()])
        t = f["events/t"][:] + t_offset
        x = f["events/x"][:]
        y = f["events/y"][:]
        p = f["events/p"][:]
        log(f"[events] Loaded {len(t):,} events")

        for ts in np.unique(ped_labels["t"])[::2]:
            if saved >= MAX_FRAMES:
                break
            ts64 = np.int64(ts)
            i0 = np.searchsorted(t, ts64 - np.int64(WINDOW_US), side="left")
            i1 = np.searchsorted(t, ts64, side="right")
            if (i1 - i0) < 300:
                continue

            xs, ys, ps = x[i0:i1], y[i0:i1], p[i0:i1]
            canvas = np.full((H, W, 3), 128, dtype=np.uint8)  # Mid-gray background
            canvas[ys[ps == 1], xs[ps == 1]] = 255            # White = ON
            canvas[ys[ps == 0], xs[ps == 0]] = 0              # Black = OFF

            boxes = ped_labels[ped_labels["t"] == ts]
            lines = []
            for b in boxes:
                bx, by, bw, bh = float(b["x"]), float(b["y"]), float(b["w"]), float(b["h"])
                if bw <= 3 or bh <= 3:
                    continue
                xc = np.clip((bx + bw / 2.0) / W, 0.0, 1.0)
                yc = np.clip((by + bh / 2.0) / H, 0.0, 1.0)
                nw = np.clip(bw / W, 0.0, 1.0)
                nh = np.clip(bh / H, 0.0, 1.0)
                lines.append(f"0 {xc:.6f} {yc:.6f} {nw:.6f} {nh:.6f}")

            if not lines:
                continue

            split = "val" if (saved % 5 == 0) else "train"
            stem = f"event_dsec_{int(ts)}"
            cv2.imwrite(str(OUT_ROOT / "images" / split / f"{stem}.jpg"), canvas)
            (OUT_ROOT / "labels" / split / f"{stem}.txt").write_text(
                "\n".join(lines) + "\n", encoding="utf-8"
            )
            saved += 1
            if saved % 100 == 0:
                log(f"  -> Rendered {saved} frames...")

    data_yaml = OUT_ROOT / "data.yaml"
    data_yaml.write_text(
        f"path: {OUT_ROOT.resolve()}\n"
        f"train: images/train\n"
        f"val: images/val\n"
        f"nc: 1\n"
        f"names:\n"
        f"  0: person\n",
        encoding="utf-8",
    )
    log(f"Done! Saved {saved} labeled event frames to {OUT_ROOT}")
    log(f"Dataset YAML written to {data_yaml}")


if __name__ == "__main__":
    main()