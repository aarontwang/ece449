"""Step 2: propose a bounding box for every image using a pretrained open-vocabulary detector.

The class folder (data/<class>/) is the ground truth for *what* is in the photo; the detector
is only used to find *where* it is. For each image we run YOLO-World with the class's text prompts
from classes.yaml and keep the top `max_boxes` proposals by confidence.

Images with no proposal get an empty label file and are listed in data/needs_review.txt so you can
draw the box by hand in scripts/review_labels.py. Background folders (background: true in
classes.yaml) always get an empty label file and skip the detector.

Usage:
    python scripts/bootstrap_labels.py                      # all images that have no label yet
    python scripts/bootstrap_labels.py --only-class person  # just a newly added class
    python scripts/bootstrap_labels.py --retry-empty        # retry only images that got no box (e.g. after adding prompts)
    python scripts/bootstrap_labels.py --force              # overwrite existing (reviewed!) labels
    python scripts/bootstrap_labels.py --detector coco      # fallback: COCO yolov8s, animal classes
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from yolo_pipeline.common import (  # noqa: E402
    Box,
    read_index,
    read_stem_set,
    write_labels,
    write_stem_set,
)
from yolo_pipeline.config import (  # noqa: E402
    IMAGES,
    INDEX_CSV,
    LABELS,
    NEEDS_REVIEW,
    ROOT,
    ClassSpec,
    load_classes,
    pick_device,
)

# COCO classes worth keeping when the fallback detector is used for an animal it does not know.
COCO_ANIMALS = {"bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe"}


def top_boxes(result, cls_index: int, k: int, allowed: set[int] | None = None) -> list[Box]:
    """Take the k most confident boxes of a result (optionally restricted to allowed detector ids)."""
    b = result.boxes
    if b is None or len(b) == 0:
        return []
    conf = b.conf.tolist()
    xywhn = b.xywhn.tolist()
    det_cls = b.cls.tolist()
    cands = [(c, xy) for c, xy, dc in zip(conf, xywhn, det_cls) if allowed is None or int(dc) in allowed]
    cands.sort(key=lambda t: -t[0])
    return [(cls_index, *xy) for _, xy in cands[:k]]


def load_detector(kind: str, weights: str | None):
    from ultralytics import YOLO, YOLOWorld

    if kind == "world":
        return YOLOWorld(weights or "yolov8s-worldv2.pt")
    return YOLO(weights or str(ROOT / "yolov8s.pt"))


def coco_allowed(model, spec: ClassSpec) -> set[int]:
    names = {v: k for k, v in model.names.items()}  # name -> id
    wanted = {p for p in (spec.name, *spec.prompts) if p in names}
    if not wanted:
        wanted = COCO_ANIMALS & set(names)
        print(f"  {spec.name!r} is not a COCO class; accepting any COCO animal box instead")
    return {names[n] for n in wanted}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument(
        "--detector",
        choices=["world", "coco"],
        default="world",
        help="world = YOLO-World with text prompts (default); coco = plain yolov8s.pt",
    )
    ap.add_argument("--weights", default=None, help="override detector weights file")
    ap.add_argument("--only-class", action="append", default=None, help="restrict to these class names")
    ap.add_argument("--conf", type=float, default=0.03,
                    help="min confidence for a proposal (low on purpose: small objects score low and we keep only the top box)")
    ap.add_argument("--imgsz", type=int, default=1280, help="inference size; keep large so small animals are found")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--retry-empty", action="store_true",
                    help="also redo images whose label file exists but is empty (keeps non-empty labels)")
    ap.add_argument("--force", action="store_true", help="overwrite label files that already exist")
    args = ap.parse_args()

    specs = load_classes()
    rows = read_index(INDEX_CSV)
    if args.only_class:
        rows = [r for r in rows if r.cls in set(args.only_class)]
    if not args.force:
        def todo(r):
            lbl = LABELS / f"{r.stem}.txt"
            if not lbl.exists():
                return True
            return args.retry_empty and lbl.stat().st_size == 0

        before = len(rows)
        rows = [r for r in rows if todo(r)]
        if before - len(rows):
            print(f"skipping {before - len(rows)} images that already have labels "
                  f"(--retry-empty redoes empty ones, --force redoes all)")
    if not rows:
        print("nothing to do")
        return

    device = pick_device(args.device)
    print(f"detector={args.detector} device={device} images={len(rows)}")
    model = None  # loaded on first non-background class
    needs_review = read_stem_set(NEEDS_REVIEW)
    LABELS.mkdir(parents=True, exist_ok=True)

    for spec in specs:
        todo = [r for r in rows if r.cls == spec.name]
        if not todo:
            continue
        if spec.background:
            for r in todo:
                write_labels(LABELS / f"{r.stem}.txt", [])
                needs_review.discard(r.stem)
            print(f"[{spec.name}] {len(todo)} background images -> empty label files")
            continue
        print(f"[{spec.name}] {len(todo)} images, prompts={list(spec.prompts)}, max_boxes={spec.max_boxes}")
        if model is None:
            model = load_detector(args.detector, args.weights)
        allowed = None
        if args.detector == "world":
            model.set_classes(list(spec.prompts))
        else:
            allowed = coco_allowed(model, spec)

        paths = [str(IMAGES / f"{r.stem}.jpg") for r in todo]
        n_empty = 0
        for i in range(0, len(paths), args.batch):
            chunk = paths[i : i + args.batch]
            results = model.predict(chunk, conf=args.conf, imgsz=args.imgsz, device=device, verbose=False)
            for p, res in zip(chunk, results):
                stem = Path(p).stem
                boxes = top_boxes(res, spec.index, spec.max_boxes, allowed)
                write_labels(LABELS / f"{stem}.txt", boxes)
                if boxes:
                    needs_review.discard(stem)
                else:
                    needs_review.add(stem)
                    n_empty += 1
            print(f"  {min(i + args.batch, len(paths))}/{len(paths)}", end="\r", flush=True)
        print(f"  done; {n_empty} images had no proposal -> needs_review.txt")

    write_stem_set(NEEDS_REVIEW, needs_review)
    print(f"labels in {LABELS}; {len(needs_review)} stems listed in {NEEDS_REVIEW}")
    print("Next: python scripts/review_labels.py   (check boxes; --needs-review for the empty ones)")


if __name__ == "__main__":
    main()
