"""Project paths, class registry (classes.yaml) and device selection."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
CLASSES_YAML = ROOT / "classes.yaml"
TRAIN_CONFIG = ROOT / "configs" / "train.yaml"
BINARY_CONFIG = ROOT / "configs" / "binary.yaml"   # 2-class animal-vs-person dataset + Pi verdict thresholds

DATA = ROOT / "data"
RAW = DATA                               # data/<class>/*.JPG  (user-sorted originals)
RESERVED_DIRS = {"images", "labels", "raw", "preview", "__pycache__"}  # folders under data/ that are not classes
IMAGES = DATA / "images"                 # resized working copies, flat
LABELS = DATA / "labels"                 # YOLO txt labels, flat, same stem as image
TRAIN_LIST = DATA / "train.txt"          # split lists; lines are ./images/<stem>.jpg
VAL_LIST = DATA / "val.txt"
DATASET_YAML = DATA / "dataset.yaml"
INDEX_CSV = DATA / "image_classes.csv"   # stem,class,source  (written by prepare_images)
NEEDS_REVIEW = DATA / "needs_review.txt" # stems with no/uncertain boxes

DATA_BINARY = ROOT / "data_binary"       # 2-class dataset built by scripts/build_binary_dataset.py (gitignored)
BINARY_DATASET_YAML = DATA_BINARY / "dataset.yaml"

RUNS = ROOT / "runs"


@dataclass(frozen=True)
class ClassSpec:
    index: int                 # label id; -1 for a background folder (no boxes, not in dataset names)
    name: str
    prompts: tuple[str, ...]
    max_boxes: int = 1
    background: bool = False


def load_classes(path: Path = CLASSES_YAML) -> list[ClassSpec]:
    """Read classes.yaml. Detectable classes get ids 0..n-1 in file order; background entries get -1."""
    with open(path, encoding="utf-8") as f:
        doc = yaml.safe_load(f) or {}
    raw = doc.get("classes")
    if not raw:
        raise SystemExit(f"{path}: 'classes' list is missing or empty")
    specs: list[ClassSpec] = []
    seen: set[str] = set()
    next_index = 0
    for i, entry in enumerate(raw):
        if isinstance(entry, str):
            entry = {"name": entry}
        name = str(entry["name"]).strip()
        if not name or name in seen or name in RESERVED_DIRS:
            raise SystemExit(f"{path}: class #{i} has a missing, duplicate or reserved name {name!r}")
        seen.add(name)
        background = bool(entry.get("background", False))
        prompts = entry.get("prompts") or [name]
        specs.append(
            ClassSpec(
                index=-1 if background else next_index,
                name=name,
                prompts=tuple(str(p) for p in prompts),
                max_boxes=int(entry.get("max_boxes", 1)),
                background=background,
            )
        )
        if not background:
            next_index += 1
    if next_index == 0:
        raise SystemExit(f"{path}: at least one non-background class is required")
    return specs


def detect_classes(specs: list[ClassSpec] | None = None) -> list[ClassSpec]:
    """Classes the model predicts (background folders excluded), in id order."""
    return [c for c in (specs or load_classes()) if not c.background]


def class_names(specs: list[ClassSpec] | None = None) -> list[str]:
    return [c.name for c in detect_classes(specs)]


def background_names(specs: list[ClassSpec] | None = None) -> set[str]:
    return {c.name for c in (specs or load_classes()) if c.background}


def class_by_name(specs: list[ClassSpec], name: str) -> ClassSpec:
    for c in specs:
        if c.name == name:
            return c
    raise SystemExit(f"Unknown class {name!r}. Known: {[c.name for c in specs]} (edit classes.yaml)")


def pick_device(requested: str = "auto") -> str:
    """Return an ultralytics device string. 'auto' -> CUDA GPU 0, else Apple MPS, else CPU."""
    if requested and requested != "auto":
        return requested
    import torch  # imported lazily so the labeling GUI starts fast

    if torch.cuda.is_available():
        return "0"
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return "mps"
    return "cpu"
