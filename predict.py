"""Run a trained detector on an image, a folder, a video or a webcam and save annotated output.

Usage:
    python predict.py --weights runs/detect/yolov8s_2cls/weights/best.pt --source photo.JPG
    python predict.py --weights ... --source data/images --conf 0.4
    python predict.py --weights ... --source clip.mp4
    python predict.py --weights ... --source 0 --show          # webcam
    python predict.py --weights ... --source some_dir --save-txt   # also write YOLO txt labels
Outputs go to runs/predict/<name>/.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from yolo_pipeline.config import RUNS, pick_device  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", required=True, help="path to best.pt")
    ap.add_argument("--source", required=True, help="image, folder, video, URL or webcam index")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--iou", type=float, default=0.7)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--name", default="predict")
    ap.add_argument("--show", action="store_true", help="display results in a window")
    ap.add_argument("--save-txt", action="store_true", help="also save YOLO-format txt per image")
    ap.add_argument("--no-save", action="store_true", help="do not write annotated images/videos")
    args = ap.parse_args()

    from ultralytics import YOLO

    model = YOLO(args.weights)
    print(f"classes: {model.names}")
    source = int(args.source) if args.source.isdigit() else args.source
    results = model.predict(
        source=source,
        conf=args.conf,
        iou=args.iou,
        imgsz=args.imgsz,
        device=pick_device(args.device),
        save=not args.no_save,
        save_txt=args.save_txt,
        show=args.show,
        project=str(RUNS / "predict"),
        name=args.name,
        exist_ok=True,
        stream=True,
        verbose=False,
    )
    n_img = n_det = 0
    for r in results:
        n_img += 1
        n_det += len(r.boxes)
        labels = [f"{model.names[int(c)]} {p:.2f}" for c, p in zip(r.boxes.cls.tolist(), r.boxes.conf.tolist())]
        print(f"{Path(r.path).name}: {labels or 'nothing'}")
    print(f"\n{n_img} frames, {n_det} detections -> {RUNS / 'predict' / args.name}")


if __name__ == "__main__":
    main()
