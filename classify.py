"""Label every image as `human` or `stuffed_animal` with a pretrained YOLOv8 detector. No training.

The detector (YOLOv8-World by default, prompts from configs/classifier.yaml) looks for people and
stuffed animals. An image is `human` when any human box scores >= threshold, else `stuffed_animal`,
so a person holding a plush is still `human`.

Usage:
    python classify.py                                      # data/images -> runs/classify/classify/labels.csv
    python classify.py --source some_folder --save          # also copy images into <label>/ subfolders
    python classify.py --expect stuffed_animal              # every image is a plush: report accuracy
    python classify.py --model yolov8s.pt                   # plain COCO weights (person / teddy bear)
    python classify.py --threshold 0.3
"""
from __future__ import annotations

import argparse
import csv
import shutil
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from yolo_pipeline.common import is_image, list_images  # noqa: E402
from yolo_pipeline.config import IMAGES, ROOT, RUNS, pick_device  # noqa: E402

CONFIG = ROOT / "configs" / "classifier.yaml"
HUMAN, PLUSH = "human", "stuffed_animal"


def load_model(weights: str, prompts: dict[str, list[str]]):
    """Load the detector and return (model, {label: set of detector class ids})."""
    from ultralytics import YOLO
    from ultralytics.utils.callbacks import platform as _platform_cb

    _platform_cb.callbacks.clear()  # never upload to platform.ultralytics.com
    model = YOLO(weights)
    if hasattr(model, "set_classes"):  # YOLO-World: the prompts become the classes
        flat = [p for ps in prompts.values() for p in ps]
        model.set_classes(flat)
        ids = {label: {flat.index(p) for p in ps} for label, ps in prompts.items()}
    else:  # fixed-vocabulary model (COCO): match prompts to its class names
        by_name = {n.lower(): i for i, n in model.names.items()}
        ids = {label: {by_name[p.lower()] for p in ps if p.lower() in by_name} for label, ps in prompts.items()}
        for label, ps in prompts.items():
            missing = [p for p in ps if p.lower() not in by_name]
            if missing:
                print(f"note: {weights} has no class for {missing}; {label} uses {sorted(ids[label])}")
    if not ids[HUMAN]:
        raise SystemExit(f"{weights} cannot detect any of the human prompts {prompts[HUMAN]}")
    return model, ids


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", default=str(IMAGES), help="image or folder (default: data/images)")
    ap.add_argument("--config", default=str(CONFIG))
    ap.add_argument("--model", default=None, help="detector weights (default from config)")
    ap.add_argument("--threshold", type=float, default=None, help="min human-box confidence (default from config)")
    ap.add_argument("--imgsz", type=int, default=None)
    ap.add_argument("--min-area", type=float, default=None,
                    help="ignore human boxes smaller than this fraction of the image, e.g. 0.01 skips "
                         "background pedestrians (default from config, 0 = any visible person counts)")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--name", default="classify", help="output folder under runs/classify/")
    ap.add_argument("--save", action="store_true", help="copy each image into runs/classify/<name>/<label>/")
    ap.add_argument("--expect", choices=[HUMAN, PLUSH], default=None,
                    help="true label of every image in --source; prints accuracy and the misses")
    args = ap.parse_args()

    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    prompts = {k: [str(p) for p in v] for k, v in cfg["classes"].items()}
    if set(prompts) != {HUMAN, PLUSH}:
        raise SystemExit(f"{args.config}: classes must be exactly {HUMAN} and {PLUSH}, got {list(prompts)}")
    weights = args.model or cfg.get("model", "yolov8s-worldv2.pt")
    threshold = args.threshold if args.threshold is not None else float(cfg.get("threshold", 0.5))
    imgsz = args.imgsz or int(cfg.get("imgsz", 640))
    min_area = args.min_area if args.min_area is not None else float(cfg.get("min_area", 0.0))

    src = Path(args.source)
    images = [src] if src.is_file() and is_image(src) else list_images(src)
    if not images:
        raise SystemExit(f"no images in {src}")
    out = RUNS / "classify" / args.name
    out.mkdir(parents=True, exist_ok=True)

    device = pick_device(args.device)
    model, ids = load_model(weights, prompts)
    print(f"model={weights} device={device} threshold={threshold} min_area={min_area} images={len(images)} -> {out}")

    rows: list[dict] = []
    # conf=0.01 so weak stuffed-animal evidence is still reported; the label only uses `threshold`
    results = model.predict(source=[str(p) for p in images], imgsz=imgsz, conf=0.01, device=device,
                            stream=True, verbose=False, save=False)
    for path, r in zip(images, results):
        best = {HUMAN: 0.0, PLUSH: 0.0}
        human_area = 0.0  # area fraction of the strongest human box
        for c, p, (w, h) in zip(r.boxes.cls.tolist(), r.boxes.conf.tolist(), r.boxes.xywhn[:, 2:].tolist()):
            for label, members in ids.items():
                if int(c) not in members:
                    continue
                if label == HUMAN and w * h < min_area:
                    continue  # background pedestrian
                if p > best[label]:
                    best[label] = p
                    if label == HUMAN:
                        human_area = w * h
        label = HUMAN if best[HUMAN] >= threshold else PLUSH
        rows.append({"image": path.name, "label": label, "human_conf": round(best[HUMAN], 4),
                     "human_area": round(human_area, 4), "stuffed_animal_conf": round(best[PLUSH], 4)})
        print(f"{path.name}: {label}  (human {best[HUMAN]:.2f} area {human_area:.3f}, stuffed_animal {best[PLUSH]:.2f})")
        if args.save:
            dst = out / label
            dst.mkdir(exist_ok=True)
            shutil.copy2(path, dst / path.name)

    csv_path = out / "labels.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    counts = {k: sum(r["label"] == k for r in rows) for k in (HUMAN, PLUSH)}
    print(f"\n{len(rows)} images: {counts}  -> {csv_path}")
    if args.expect:
        wrong = [r for r in rows if r["label"] != args.expect]
        print(f"accuracy vs '{args.expect}': {(len(rows) - len(wrong)) / len(rows):.1%}  ({len(wrong)} wrong)")
        for r in wrong:
            print(f"  {r['image']}: {r['label']}  (human {r['human_conf']:.2f}, stuffed_animal {r['stuffed_animal_conf']:.2f})")


if __name__ == "__main__":
    main()
