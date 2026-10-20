"""File listing, YOLO label IO and the image index CSV."""
from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}

# (class_index, cx, cy, w, h) with coordinates normalised to [0, 1]
Box = tuple[int, float, float, float, float]


def is_image(p: Path) -> bool:
    # "._foo.JPG" are macOS resource-fork files, not images
    return p.is_file() and p.suffix.lower() in IMG_EXTS and not p.name.startswith(".")


def list_images(folder: Path) -> list[Path]:
    if not folder.is_dir():
        return []
    return sorted(p for p in folder.iterdir() if is_image(p))


def clamp01(x: float) -> float:
    return min(1.0, max(0.0, x))


def read_labels(path: Path) -> list[Box]:
    if not path.exists():
        return []
    boxes: list[Box] = []
    for ln, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        parts = line.split()
        if not parts:
            continue
        if len(parts) < 5:
            raise ValueError(f"{path}:{ln}: expected 'cls cx cy w h', got {line!r}")
        boxes.append((int(float(parts[0])), *(float(v) for v in parts[1:5])))
    return boxes


def write_labels(path: Path, boxes: list[Box]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [f"{c} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}" for c, cx, cy, w, h in boxes]
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


@dataclass
class IndexRow:
    stem: str      # file stem shared by data/images/<stem>.jpg and data/labels/<stem>.txt
    cls: str       # class folder the original came from
    source: str    # original path, relative to repo root (posix)


def read_index(path: Path) -> list[IndexRow]:
    if not path.exists():
        raise SystemExit(f"{path} not found. Run scripts/prepare_images.py first.")
    with open(path, newline="", encoding="utf-8") as f:
        return [IndexRow(r["stem"], r["cls"], r["source"]) for r in csv.DictReader(f)]


def write_index(path: Path, rows: list[IndexRow]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["stem", "cls", "source"])
        w.writeheader()
        for r in sorted(rows, key=lambda r: r.stem):
            w.writerow({"stem": r.stem, "cls": r.cls, "source": r.source})


def read_stem_set(path: Path) -> set[str]:
    if not path.exists():
        return set()
    return {ln.strip() for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()}


def write_stem_set(path: Path, stems: set[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(sorted(stems)) + ("\n" if stems else ""), encoding="utf-8")
