"""Step 4: validate labels and write the train/val split + data/dataset.yaml for ultralytics.

The split is stratified by class folder and deterministic (seeded), so re-running after adding a
new class keeps existing images on the same side of the split. Split lists use paths relative to
data/ (./images/<stem>.jpg); ultralytics finds labels at data/labels/<stem>.txt.

Re-run this on every machine you train on: dataset.yaml needs an absolute `path`.

Usage:
    python scripts/build_dataset.py
    python scripts/build_dataset.py --val-frac 0.25 --seed 1
    python scripts/build_dataset.py --allow-empty      # keep images with no boxes as background
"""
from __future__ import annotations

import argparse
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from yolo_pipeline.common import read_index, read_labels  # noqa: E402
from yolo_pipeline.config import (  # noqa: E402
    DATA,
    DATASET_YAML,
    IMAGES,
    INDEX_CSV,
    LABELS,
    TRAIN_LIST,
    VAL_LIST,
    background_names,
    class_names,
    load_classes,
)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--val-frac", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--allow-empty", action="store_true", help="accept images whose label file has no boxes")
    args = ap.parse_args()

    specs = load_classes()
    names = class_names(specs)          # detectable classes only, id order
    bg = background_names(specs)        # folders whose images must have no boxes
    rows = read_index(INDEX_CSV)

    problems: list[str] = []
    empty: list[str] = []
    n_background = 0
    box_counts: Counter[str] = Counter()
    for r in rows:
        img = IMAGES / f"{r.stem}.jpg"
        lbl = LABELS / f"{r.stem}.txt"
        if not img.exists():
            problems.append(f"missing image {img}")
            continue
        if not lbl.exists():
            problems.append(f"missing label {lbl}")
            continue
        try:
            boxes = read_labels(lbl)
        except ValueError as e:
            problems.append(str(e))
            continue
        if r.cls in bg:
            if boxes:
                problems.append(
                    f"{lbl}: {r.cls!r} is a background folder but the image has boxes; "
                    "move the photo to a class folder or delete the boxes in review_labels.py"
                )
            n_background += 1
        elif not boxes:
            empty.append(r.stem)
        for b in boxes:
            c, cx, cy, w, h = b
            if not 0 <= c < len(names):
                problems.append(f"{lbl}: class id {c} out of range for {len(names)} classes")
            if not all(0.0 <= v <= 1.0 for v in (cx, cy, w, h)) or w <= 0 or h <= 0:
                problems.append(f"{lbl}: bad box {b}")
            box_counts[names[c] if 0 <= c < len(names) else str(c)] += 1

    if empty and not args.allow_empty:
        problems.append(
            f"{len(empty)} images have an empty label file (e.g. {empty[:3]}). "
            "Draw boxes with scripts/review_labels.py --needs-review, or pass --allow-empty."
        )
    if problems:
        print("\n".join(problems[:30]))
        if len(problems) > 30:
            print(f"... and {len(problems) - 30} more")
        raise SystemExit(f"{len(problems)} problem(s); nothing written")

    by_cls: dict[str, list[str]] = defaultdict(list)
    for r in rows:
        by_cls[r.cls].append(r.stem)
    rng = random.Random(args.seed)
    train: list[str] = []
    val: list[str] = []
    for cls in sorted(by_cls):
        stems = sorted(by_cls[cls])
        rng.shuffle(stems)
        n_val = max(1, round(len(stems) * args.val_frac)) if len(stems) > 1 else 0
        val += stems[:n_val]
        train += stems[n_val:]
    train.sort()
    val.sort()

    TRAIN_LIST.write_text("".join(f"./images/{s}.jpg\n" for s in train), encoding="utf-8")
    VAL_LIST.write_text("".join(f"./images/{s}.jpg\n" for s in val), encoding="utf-8")
    dataset = {
        "path": str(DATA.resolve()),
        "train": TRAIN_LIST.name,
        "val": VAL_LIST.name,
        "nc": len(names),
        "names": {i: n for i, n in enumerate(names)},
    }
    DATASET_YAML.write_text(yaml.safe_dump(dataset, sort_keys=False), encoding="utf-8")

    print(f"classes ({len(names)}): {names}")
    print(f"images per class: {dict(Counter(r.cls for r in rows))}")
    print(f"boxes per class:  {dict(box_counts)}")
    print(f"background images: {n_background}  (empty-label images in real classes: {len(empty)})")
    print(f"train {len(train)} / val {len(val)}")
    print(f"wrote {TRAIN_LIST.name}, {VAL_LIST.name}, {DATASET_YAML}")


if __name__ == "__main__":
    main()
