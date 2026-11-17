"""Evaluate trained weights on the held-out split: mAP, per-class P/R, confusion matrix.

Usage:
    python evaluate.py --weights runs/detect/yolov8s_3cls/weights/best.pt          # val split (default)
    python evaluate.py --weights ... --split train                                  # sanity: training set
    python evaluate.py --weights ... --conf 0.25 --name eval_v2
    python evaluate.py --weights runs/detect/binary_world_123/weights/best.pt --data data_binary/dataset.yaml
(For the per-image human / stuffed_animal / nothing accuracy the Pi cares about, use evaluate_binary.py.)
Outputs go to runs/eval/<name>/ (confusion_matrix.png, PR curves, val_batch*_pred.jpg).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from yolo_pipeline.config import DATASET_YAML, RUNS, class_names, pick_device  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", required=True, help="path to best.pt")
    ap.add_argument("--data", default=str(DATASET_YAML))
    ap.add_argument("--split", default="val", choices=["val", "train", "test"],
                    help="which list in dataset.yaml to score (test only if build_dataset wrote one)")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--conf", type=float, default=0.001,
                    help="confidence threshold; 0.001 is the mAP convention, use ~0.25 for deployment-like numbers")
    ap.add_argument("--iou", type=float, default=0.7, help="NMS IoU threshold")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--name", default=None, help="output folder under runs/eval/ (default: weights' run name)")
    ap.add_argument("--no-plots", action="store_true")
    args = ap.parse_args()

    if not Path(args.data).exists():
        raise SystemExit(f"{args.data} not found. Run scripts/build_dataset.py first.")
    with open(args.data, encoding="utf-8") as f:
        ds = yaml.safe_load(f)
    if args.split not in ds:
        raise SystemExit(f"{args.data} has no '{args.split}' entry (splits: {[k for k in ('train', 'val', 'test') if k in ds]})")
    ds_names = list(ds["names"].values()) if isinstance(ds["names"], dict) else ds["names"]
    if Path(args.data).resolve() == DATASET_YAML.resolve() and ds_names != class_names():
        raise SystemExit(f"classes.yaml {class_names()} != dataset.yaml {ds_names}. Re-run scripts/build_dataset.py.")

    weights = Path(args.weights)
    name = args.name or (weights.parent.parent.name if weights.parent.name == "weights" else weights.stem)
    device = pick_device(args.device)

    from ultralytics import YOLO
    from ultralytics.utils.callbacks import platform as _platform_cb

    _platform_cb.callbacks.clear()  # never upload to platform.ultralytics.com

    model = YOLO(str(weights))
    if list(model.names.values()) != ds_names:
        raise SystemExit(f"weights were trained on {list(model.names.values())}, dataset has {ds_names}")
    print(f"weights={weights} split={args.split} device={device} -> runs/eval/{name}")

    m = model.val(
        data=args.data,
        split=args.split,
        imgsz=args.imgsz,
        batch=args.batch,
        conf=args.conf,
        iou=args.iou,
        device=device,
        project=str(RUNS / "eval"),
        name=name,
        exist_ok=True,
        plots=not args.no_plots,
        verbose=True,
    )

    print(f"\n{'class':<12}{'P':>8}{'R':>8}{'mAP50':>8}{'mAP50-95':>10}")
    for i, n in enumerate(ds_names):
        if i in m.box.ap_class_index:
            k = list(m.box.ap_class_index).index(i)
            p, r, ap50, ap = m.box.p[k], m.box.r[k], m.box.ap50[k], m.box.ap[k]
        else:
            p = r = ap50 = ap = float("nan")
        print(f"{n:<12}{p:8.3f}{r:8.3f}{ap50:8.3f}{ap:10.3f}")
    print(f"{'all':<12}{m.box.mp:8.3f}{m.box.mr:8.3f}{m.box.map50:8.3f}{m.box.map:10.3f}")
    print(f"\nplots: {RUNS / 'eval' / name}  (confusion_matrix.png, BoxPR_curve.png, val_batch*_pred.jpg)")


if __name__ == "__main__":
    main()
