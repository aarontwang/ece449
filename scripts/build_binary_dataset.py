"""Build the 2-class (stuffed animal / person) dataset in data_binary/ from the species labels in data/.

Nothing in data/ is modified. For every image in data/image_classes.csv the species label file is
re-written with the class ids collapsed as configured in configs/binary.yaml, the working copy is
hard-linked (or copied) into data_binary/images/, and a stratified train/val split + dataset.yaml are
written. data_binary/ is fully regenerable and gitignored; re-run this on every machine you train on.

Usage:
    python scripts/build_binary_dataset.py
    python scripts/build_binary_dataset.py --val-frac 0.25 --seed 1
    python scripts/build_binary_dataset.py --allow-empty    # keep non-background images that have no boxes
    python scripts/build_binary_dataset.py --clean          # also delete stale files in data_binary/
"""
from __future__ import annotations

import argparse
import os
import random
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from yolo_pipeline.common import Box, read_index, read_labels, write_labels  # noqa: E402
from yolo_pipeline.config import (  # noqa: E402
    BINARY_CONFIG,
    BINARY_DATASET_YAML,
    DATA_BINARY,
    IMAGES,
    INDEX_CSV,
    LABELS,
    background_names,
    class_names,
    load_classes,
)

BIN_IMAGES = DATA_BINARY / "images"
BIN_LABELS = DATA_BINARY / "labels"


def load_groups(path: Path, species: list[str]) -> tuple[list[str], dict[int, int]]:
    """Return (binary class names in id order, species id -> binary id)."""
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    groups: dict[str, list[str]] = cfg.get("classes") or {}
    if not groups:
        raise SystemExit(f"{path}: 'classes' mapping is missing or empty")
    names = [str(k) for k in groups]
    remap: dict[int, int] = {}
    for bid, (bname, members) in enumerate(groups.items()):
        for m in members or []:
            if m not in species:
                raise SystemExit(f"{path}: {bname!r} lists {m!r}, which is not a detectable class in classes.yaml {species}")
            sid = species.index(m)
            if sid in remap:
                raise SystemExit(f"{path}: class {m!r} appears in more than one group")
            remap[sid] = bid
    missing = [s for i, s in enumerate(species) if i not in remap]
    if missing:
        raise SystemExit(f"{path}: classes {missing} from classes.yaml are not assigned to any group")
    return names, remap


def link_or_copy(src: Path, dst: Path) -> str:
    """Hard-link src to dst (same volume, no privilege needed on NTFS); fall back to a copy."""
    if dst.exists():
        try:
            if os.path.samefile(src, dst) or dst.stat().st_mtime >= src.stat().st_mtime:
                return "kept"
        except OSError:
            pass
        dst.unlink()
    try:
        os.link(src, dst)
        return "linked"
    except OSError:
        shutil.copy2(src, dst)
        return "copied"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(BINARY_CONFIG))
    ap.add_argument("--val-frac", type=float, default=None, help="default from config (0.2)")
    ap.add_argument("--seed", type=int, default=None, help="default from config (0)")
    ap.add_argument("--allow-empty", action="store_true", help="accept non-background images whose label has no boxes")
    ap.add_argument("--clean", action="store_true", help="delete files in data_binary/ that no longer belong to the dataset")
    args = ap.parse_args()

    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    val_frac = args.val_frac if args.val_frac is not None else float(cfg.get("val_frac", 0.2))
    seed = args.seed if args.seed is not None else int(cfg.get("seed", 0))

    specs = load_classes()
    species = class_names(specs)
    bg = background_names(specs)
    names, remap = load_groups(Path(args.config), species)
    rows = read_index(INDEX_CSV)

    problems: list[str] = []
    empty: list[str] = []
    per_image: dict[str, list[Box]] = {}
    for r in rows:
        img = IMAGES / f"{r.stem}.jpg"
        lbl = LABELS / f"{r.stem}.txt"
        if not img.exists():
            problems.append(f"missing image {img}")
            continue
        if not lbl.exists():
            problems.append(f"missing label {lbl} (run scripts/bootstrap_labels.py)")
            continue
        try:
            boxes = read_labels(lbl)
        except ValueError as e:
            problems.append(str(e))
            continue
        if r.cls in bg and boxes:
            problems.append(f"{lbl}: {r.cls!r} is a background folder but the image has boxes")
            continue
        if r.cls not in bg and not boxes:
            empty.append(r.stem)
        out: list[Box] = []
        for c, cx, cy, w, h in boxes:
            if c not in remap:
                problems.append(f"{lbl}: class id {c} is not in classes.yaml")
                break
            out.append((remap[c], cx, cy, w, h))
        per_image[r.stem] = out
    if empty and not args.allow_empty:
        problems.append(f"{len(empty)} non-background images have no boxes (e.g. {empty[:3]}); fix them or pass --allow-empty")
    if problems:
        print("\n".join(problems[:30]))
        if len(problems) > 30:
            print(f"... and {len(problems) - 30} more")
        raise SystemExit(f"{len(problems)} problem(s); nothing written")

    BIN_IMAGES.mkdir(parents=True, exist_ok=True)
    BIN_LABELS.mkdir(parents=True, exist_ok=True)
    how: Counter[str] = Counter()
    for stem, boxes in per_image.items():
        how[link_or_copy(IMAGES / f"{stem}.jpg", BIN_IMAGES / f"{stem}.jpg")] += 1
        write_labels(BIN_LABELS / f"{stem}.txt", boxes)
    if args.clean:
        wanted = set(per_image)
        stale = [p for d, ext in ((BIN_IMAGES, ".jpg"), (BIN_LABELS, ".txt")) for p in d.glob(f"*{ext}") if p.stem not in wanted]
        for p in stale:
            p.unlink()
        for p in DATA_BINARY.glob("*.cache"):
            p.unlink()
        print(f"removed {len(stale)} stale files")

    by_cls: dict[str, list[str]] = defaultdict(list)
    for r in rows:
        if r.stem in per_image:
            by_cls[r.cls].append(r.stem)
    rng = random.Random(seed)
    train: list[str] = []
    val: list[str] = []
    for cls in sorted(by_cls):
        stems = sorted(by_cls[cls])
        rng.shuffle(stems)
        n_val = max(1, round(len(stems) * val_frac)) if len(stems) > 1 else 0
        val += stems[:n_val]
        train += stems[n_val:]
    train.sort()
    val.sort()
    (DATA_BINARY / "train.txt").write_text("".join(f"./images/{s}.jpg\n" for s in train), encoding="utf-8")
    (DATA_BINARY / "val.txt").write_text("".join(f"./images/{s}.jpg\n" for s in val), encoding="utf-8")
    dataset = {
        "path": str(DATA_BINARY.resolve()),
        "train": "train.txt",
        "val": "val.txt",
        "nc": len(names),
        "names": {i: n for i, n in enumerate(names)},
    }
    BINARY_DATASET_YAML.write_text(yaml.safe_dump(dataset, sort_keys=False), encoding="utf-8")

    box_counts: Counter[str] = Counter(names[b[0]] for boxes in per_image.values() for b in boxes)
    img_counts: Counter[str] = Counter()
    for boxes in per_image.values():
        for n in {names[b[0]] for b in boxes}:
            img_counts[n] += 1
    n_bg = sum(1 for boxes in per_image.values() if not boxes)
    print(f"classes ({len(names)}): {names}   (species -> binary id: { {species[s]: b for s, b in remap.items()} })")
    print(f"source folders: {dict(Counter(r.cls for r in rows if r.stem in per_image))}")
    print(f"images with a box of: {dict(img_counts)}   boxes: {dict(box_counts)}   images with no box: {n_bg}")
    print(f"images {dict(how)} -> {BIN_IMAGES}")
    print(f"train {len(train)} / val {len(val)}")
    print(f"wrote {BINARY_DATASET_YAML}")
    print(f"next:  python train.py --data {BINARY_DATASET_YAML.relative_to(DATA_BINARY.parent).as_posix()} --model yolov8s-worldv2.pt")


if __name__ == "__main__":
    main()
