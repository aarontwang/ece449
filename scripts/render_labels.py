"""Draw the current labels onto every image and save the previews to data/preview/<class>/.

Read-only: nothing in data/labels/ is changed. Use it to eyeball the boxes in a normal image
viewer; use scripts/review_labels.py to fix them.

Usage:
    python scripts/render_labels.py                 # all images
    python scripts/render_labels.py --class raccoon
    python scripts/render_labels.py --needs-review  # only images that have no box yet
    python scripts/render_labels.py --max-side 800  # smaller previews
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from yolo_pipeline.common import read_index, read_labels, read_stem_set  # noqa: E402
from yolo_pipeline.config import DATA, IMAGES, INDEX_CSV, LABELS, NEEDS_REVIEW, class_names  # noqa: E402

PREVIEW = DATA / "preview"
PALETTE = [(60, 180, 75), (230, 25, 75), (0, 130, 200), (245, 130, 48), (145, 30, 180),
           (70, 240, 240), (240, 50, 230), (210, 245, 60), (250, 190, 190), (0, 128, 128)]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--class", dest="cls", default=None, help="only images from this class folder")
    ap.add_argument("--needs-review", action="store_true", help="only stems listed in data/needs_review.txt")
    ap.add_argument("--max-side", type=int, default=1280, help="long side of the preview images")
    args = ap.parse_args()

    names = class_names()
    rows = read_index(INDEX_CSV)
    if args.cls:
        rows = [r for r in rows if r.cls == args.cls]
    if args.needs_review:
        wanted = read_stem_set(NEEDS_REVIEW)
        rows = [r for r in rows if r.stem in wanted]

    n_boxes = 0
    for r in rows:
        img = cv2.imread(str(IMAGES / f"{r.stem}.jpg"))
        if img is None:
            print(f"skip {r.stem}: no working copy (run prepare_images.py)")
            continue
        h, w = img.shape[:2]
        boxes = read_labels(LABELS / f"{r.stem}.txt")
        for c, cx, cy, bw, bh in boxes:
            x1, y1 = round((cx - bw / 2) * w), round((cy - bh / 2) * h)
            x2, y2 = round((cx + bw / 2) * w), round((cy + bh / 2) * h)
            color = PALETTE[c % len(PALETTE)]
            cv2.rectangle(img, (x1, y1), (x2, y2), color, 3)
            label = names[c] if 0 <= c < len(names) else str(c)
            cv2.putText(img, label, (x1 + 4, max(20, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
        n_boxes += len(boxes)
        if not boxes:
            cv2.putText(img, "NO BOX", (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 0, 255), 3)
        scale = args.max_side / max(h, w)
        if scale < 1:
            img = cv2.resize(img, (round(w * scale), round(h * scale)))
        out = PREVIEW / r.cls / f"{r.stem}.jpg"
        out.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out), img, [cv2.IMWRITE_JPEG_QUALITY, 85])

    print(f"{len(rows)} previews with {n_boxes} boxes -> {PREVIEW}")


if __name__ == "__main__":
    main()
