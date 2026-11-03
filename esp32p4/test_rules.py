"""Laptop test of the hardware-free parts of the ESP32-P4 port (run with the repo .venv):

    python esp32p4/test_rules.py

1. jpeg_dimensions() against Pillow on real photos.
2. rules.decide() on espdl-style results produced by a COCO yolov8s on the indoor plush photos
   and on the ultralytics people photos (a stand-in for the board's COCO YOLO11n).
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rules  # noqa: E402
from imgutil import draw_rectangle, jpeg_dimensions  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent


def test_jpeg_dimensions() -> None:
    from PIL import Image

    paths = sorted((ROOT / "data" / "images").glob("*.jpg"))[:20]
    paths += sorted((ROOT / "indoor_animal_photos" / "iCloud Photos").glob("*.JPEG"))[:5]
    for p in paths:
        assert jpeg_dimensions(p.read_bytes()) == Image.open(p).size, p
    print(f"jpeg_dimensions ok on {len(paths)} files")


def test_draw_rectangle() -> None:
    w, h = 20, 10
    buf = bytearray(w * h * 3)
    draw_rectangle(buf, w, h, 2, 2, 10, 7, (255, 0, 0), thick=1)
    assert buf[(2 * w + 2) * 3] == 255 and buf[(7 * w + 10) * 3] == 255 and buf[(5 * w + 5) * 3] == 0
    draw_rectangle(buf, w, h, -5, -5, 99, 99)  # out-of-range boxes are clipped, not crashing
    print("draw_rectangle ok")


def espdl_results(result) -> list[dict]:
    """Convert an ultralytics Results object to the espdl dict format main.py consumes."""
    out = []
    for c, s, (x1, y1, x2, y2) in zip(result.boxes.cls.tolist(), result.boxes.conf.tolist(), result.boxes.xyxy.tolist()):
        out.append({"category": int(c), "score": float(s), "box": (int(x1), int(y1), int(x2), int(y2))})
    return out


def test_decide_on_photos() -> None:
    from ultralytics import YOLO
    from ultralytics.utils.callbacks import platform as cb

    cb.callbacks.clear()
    model = YOLO(str(ROOT / "yolov8s.pt"))
    assert model.names[rules.PERSON] == "person" and model.names[77] == "teddy bear"
    sets = {
        "indoor plush (expect stuffed_animal)": sorted((ROOT / "indoor_animal_photos" / "iCloud Photos").glob("*.JPEG")),
        "people (expect human)": sorted(Path(os.environ.get("TEMP", "/tmp"), "claude_people").glob("*.jpg")),
    }
    for name, paths in sets.items():
        if not paths:
            print(f"{name}: no photos found, skipped")
            continue
        counts: dict[str, int] = {}
        for r in model.predict([str(p) for p in paths], imgsz=640, conf=0.25, stream=True, verbose=False):
            w, h = r.orig_shape[1], r.orig_shape[0]
            label, person, plush = rules.decide(espdl_results(r), w, h)
            counts[label] = counts.get(label, 0) + 1
        print(f"{name}: {counts}")


if __name__ == "__main__":
    test_jpeg_dimensions()
    test_draw_rectangle()
    test_decide_on_photos()
