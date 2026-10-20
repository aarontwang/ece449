"""Step 3: look at every proposed box and fix the bad ones. Minimal OpenCV editor, no extra deps.

Mouse
    drag              draw a new box (class = the image's folder class, or the one chosen with 'a')
    click on a box    select it
Keys
    n / space   next image (saves)         p / backspace   previous image (saves)
    d           delete selected box        x               clear all boxes in the photo
    c           cycle class of selected box
    a           cycle class used for new boxes
    r           reset to the labels on disk     s   save now
    q / esc     quit (saves)

Usage:
    python scripts/review_labels.py                      # all images
    python scripts/review_labels.py --needs-review       # only images with no/uncertain boxes
    python scripts/review_labels.py --class squirrel     # one class
    python scripts/review_labels.py --start 120          # jump to the 120th image
"""
from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from yolo_pipeline.common import (  # noqa: E402
    Box,
    clamp01,
    read_index,
    read_labels,
    read_stem_set,
    write_labels,
    write_stem_set,
)
from yolo_pipeline.config import (  # noqa: E402
    IMAGES,
    INDEX_CSV,
    LABELS,
    NEEDS_REVIEW,
    background_names,
    class_names,
    load_classes,
)

WIN = "review_labels  (h = help in terminal)"
MAX_W, MAX_H = 1500, 900
MIN_DRAG_PX = 6
PALETTE = [(60, 180, 75), (230, 25, 75), (0, 130, 200), (245, 130, 48), (145, 30, 180),
           (70, 240, 240), (240, 50, 230), (210, 245, 60), (250, 190, 190), (0, 128, 128)]


@dataclass
class Item:
    stem: str
    cls_name: str
    img: Path
    lbl: Path


class Reviewer:
    def __init__(self, items: list[Item], names: list[str], start: int, bg_names: set[str] = frozenset()) -> None:
        self.items = items
        self.names = names
        self.bg_names = bg_names
        self.i = max(0, min(start, len(items) - 1))
        self.needs_review = read_stem_set(NEEDS_REVIEW)
        self.drag_start: tuple[int, int] | None = None
        self.drag_now: tuple[int, int] | None = None
        self.load()

    # ---- state -------------------------------------------------------------------------------
    def load(self) -> None:
        it = self.items[self.i]
        img = cv2.imread(str(it.img))
        if img is None:
            raise SystemExit(f"cannot read {it.img}")
        self.h, self.w = img.shape[:2]
        self.scale = min(MAX_W / self.w, MAX_H / self.h, 1.0)
        self.base = cv2.resize(img, (round(self.w * self.scale), round(self.h * self.scale))) if self.scale < 1 else img
        self.boxes: list[Box] = read_labels(it.lbl)
        self.sel: int | None = len(self.boxes) - 1 if self.boxes else None
        self.new_cls = self.names.index(it.cls_name) if it.cls_name in self.names else 0
        self.dirty = False

    def save(self) -> None:
        it = self.items[self.i]
        if self.dirty or not it.lbl.exists():
            write_labels(it.lbl, self.boxes)
            self.dirty = False
        if self.boxes or it.cls_name in self.bg_names:
            self.needs_review.discard(it.stem)
        else:
            self.needs_review.add(it.stem)
        write_stem_set(NEEDS_REVIEW, self.needs_review)

    def goto(self, j: int) -> None:
        self.save()
        self.i = j % len(self.items)
        self.load()

    # ---- geometry ----------------------------------------------------------------------------
    def box_to_disp(self, b: Box) -> tuple[int, int, int, int]:
        _, cx, cy, w, h = b
        dw, dh = self.base.shape[1], self.base.shape[0]
        return (round((cx - w / 2) * dw), round((cy - h / 2) * dh), round((cx + w / 2) * dw), round((cy + h / 2) * dh))

    def disp_to_box(self, x1: int, y1: int, x2: int, y2: int, cls: int) -> Box:
        dw, dh = self.base.shape[1], self.base.shape[0]
        x1, x2 = sorted((clamp01(x1 / dw), clamp01(x2 / dw)))
        y1, y2 = sorted((clamp01(y1 / dh), clamp01(y2 / dh)))
        return (cls, (x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1)

    def hit(self, x: int, y: int) -> int | None:
        best, best_area = None, float("inf")
        for k, b in enumerate(self.boxes):
            x1, y1, x2, y2 = self.box_to_disp(b)
            if x1 <= x <= x2 and y1 <= y <= y2:
                area = (x2 - x1) * (y2 - y1)
                if area < best_area:
                    best, best_area = k, area
        return best

    # ---- drawing -----------------------------------------------------------------------------
    def render(self) -> None:
        it = self.items[self.i]
        img = self.base.copy()
        for k, b in enumerate(self.boxes):
            x1, y1, x2, y2 = self.box_to_disp(b)
            color = PALETTE[b[0] % len(PALETTE)]
            thick = 3 if k == self.sel else 1
            cv2.rectangle(img, (x1, y1), (x2, y2), color, thick)
            name = self.names[b[0]] if 0 <= b[0] < len(self.names) else str(b[0])
            cv2.putText(img, name, (x1 + 3, max(14, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
        if self.drag_start and self.drag_now:
            cv2.rectangle(img, self.drag_start, self.drag_now, PALETTE[self.new_cls % len(PALETTE)], 2)
        flag = "  [NEEDS REVIEW]" if it.stem in self.needs_review else ""
        folder = it.cls_name + (" (background: no boxes expected)" if it.cls_name in self.bg_names else "")
        hud = (f"{self.i + 1}/{len(self.items)}  {it.stem}  folder={folder}  "
               f"boxes={len(self.boxes)}  new-box-class={self.names[self.new_cls]}{flag}{'  *' if self.dirty else ''}")
        cv2.rectangle(img, (0, 0), (img.shape[1], 24), (0, 0, 0), -1)
        cv2.putText(img, hud, (6, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        cv2.imshow(WIN, img)

    # ---- events ------------------------------------------------------------------------------
    def on_mouse(self, event: int, x: int, y: int, flags: int, _param) -> None:
        if event == cv2.EVENT_LBUTTONDOWN:
            self.drag_start = (x, y)
            self.drag_now = None
        elif event == cv2.EVENT_MOUSEMOVE and self.drag_start:
            self.drag_now = (x, y)
            self.render()
        elif event == cv2.EVENT_LBUTTONUP and self.drag_start:
            x0, y0 = self.drag_start
            self.drag_start = self.drag_now = None
            if abs(x - x0) >= MIN_DRAG_PX and abs(y - y0) >= MIN_DRAG_PX:
                self.boxes.append(self.disp_to_box(x0, y0, x, y, self.new_cls))
                self.sel = len(self.boxes) - 1
                self.dirty = True
            else:
                self.sel = self.hit(x, y)
            self.render()

    def key(self, k: int) -> bool:
        """Handle a key; return False to quit."""
        if k in (ord("q"), 27):
            self.save()
            return False
        if k in (ord("n"), ord(" ")):
            self.goto(self.i + 1)
        elif k in (ord("p"), 8):
            self.goto(self.i - 1)
        elif k == ord("d") and self.sel is not None:
            self.boxes.pop(self.sel)
            self.sel = len(self.boxes) - 1 if self.boxes else None
            self.dirty = True
        elif k == ord("x") and self.boxes:
            self.boxes.clear()
            self.sel = None
            self.dirty = True
        elif k == ord("c") and self.sel is not None:
            b = self.boxes[self.sel]
            self.boxes[self.sel] = ((b[0] + 1) % len(self.names), *b[1:])
            self.dirty = True
        elif k == ord("a"):
            self.new_cls = (self.new_cls + 1) % len(self.names)
        elif k == ord("r"):
            self.load()
        elif k == ord("s"):
            self.save()
        elif k == ord("h"):
            print(__doc__)
        self.render()
        return True

    def run(self) -> None:
        cv2.namedWindow(WIN, cv2.WINDOW_AUTOSIZE)
        cv2.setMouseCallback(WIN, self.on_mouse)
        self.render()
        while True:
            k = cv2.waitKey(20) & 0xFF
            if cv2.getWindowProperty(WIN, cv2.WND_PROP_VISIBLE) < 1:  # window closed with the X
                self.save()
                break
            if k != 0xFF and not self.key(k):
                break
        cv2.destroyAllWindows()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--needs-review", action="store_true", help="only stems listed in data/needs_review.txt")
    ap.add_argument("--class", dest="cls", default=None, help="only images from this class folder")
    ap.add_argument("--start", type=int, default=0, help="0-based index of the first image to show")
    args = ap.parse_args()

    specs = load_classes()
    names = class_names(specs)
    rows = read_index(INDEX_CSV)
    if args.cls:
        rows = [r for r in rows if r.cls == args.cls]
    if args.needs_review:
        wanted = read_stem_set(NEEDS_REVIEW)
        rows = [r for r in rows if r.stem in wanted]
    items = [Item(r.stem, r.cls, IMAGES / f"{r.stem}.jpg", LABELS / f"{r.stem}.txt") for r in rows]
    if not items:
        raise SystemExit("no images match (did you run prepare_images.py / bootstrap_labels.py?)")
    print(f"{len(items)} images. Keys: n/p next/prev, d delete, x clear all, c class, a new-box class, s save, q quit")
    Reviewer(items, names, args.start, background_names(specs)).run()


if __name__ == "__main__":
    main()
