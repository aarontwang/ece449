"""Step 5: train YOLOv8s (or any ultralytics detector) on data/dataset.yaml.

Defaults come from configs/train.yaml; anything on the command line overrides them.

Usage:
    python train.py --smoke                       # 1 short epoch on CPU to prove the pipeline works
    python train.py                               # full run with configs/train.yaml defaults
    python train.py --epochs 150 --batch 32 --name v2
    python train.py --model runs/detect/v1/weights/best.pt --name v2_with_person   # fine-tune after adding a class
    python train.py --opt lr0=0.002 --opt mosaic=0.5   # any extra ultralytics train() argument
    python train.py --data data_binary/dataset.yaml --model yolov8s-worldv2.pt   # 2-class animal/person, fine-tuned YOLO-World
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from yolo_pipeline.config import DATASET_YAML, ROOT, RUNS, TRAIN_CONFIG, class_names, pick_device  # noqa: E402


def parse_opt(kv: str):
    if "=" not in kv:
        raise argparse.ArgumentTypeError(f"--opt expects key=value, got {kv!r}")
    k, v = kv.split("=", 1)
    return k.strip(), yaml.safe_load(v)  # "0.01" -> float, "true" -> bool, "ram" -> str


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=str(ROOT / "yolov8s.pt"),
                    help="starting weights (.pt) or architecture yaml (e.g. yolov8s.yaml for scratch)")
    ap.add_argument("--data", default=str(DATASET_YAML))
    ap.add_argument("--config", default=str(TRAIN_CONFIG), help="yaml with default train() arguments")
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--imgsz", type=int)
    ap.add_argument("--batch", type=int)
    ap.add_argument("--device", default="auto", help="auto | cpu | 0 | 0,1 | mps")
    ap.add_argument("--name", default=None, help="run name under runs/detect/ (default: model stem + nc)")
    ap.add_argument("--resume", action="store_true", help="resume the run named by --name from last.pt")
    ap.add_argument("--smoke", action="store_true", help="tiny run: 1 epoch, imgsz 320, 20%% of the data")
    ap.add_argument("--upload", action="store_true",
                    help="allow ultralytics to stream metrics/weights to platform.ultralytics.com "
                         "(off by default even if an API key is configured)")
    ap.add_argument("--opt", type=parse_opt, action="append", default=[], metavar="KEY=VALUE")
    args = ap.parse_args()

    if not Path(args.data).exists():
        raise SystemExit(f"{args.data} not found. Run scripts/build_dataset.py first.")
    with open(args.data, encoding="utf-8") as f:
        ds = yaml.safe_load(f)
    names = list(ds.get("names", {}).values()) if isinstance(ds.get("names"), dict) else ds.get("names")
    if Path(args.data).resolve() == DATASET_YAML.resolve() and names != class_names():
        # other datasets (e.g. data_binary/dataset.yaml) define their own classes
        raise SystemExit(
            f"classes.yaml {class_names()} != dataset.yaml {names}. Re-run scripts/build_dataset.py."
        )

    with open(args.config, encoding="utf-8") as f:
        train_args = yaml.safe_load(f) or {}
    for key in ("epochs", "imgsz", "batch"):
        if getattr(args, key) is not None:
            train_args[key] = getattr(args, key)
    if args.smoke:
        train_args.update(epochs=1, imgsz=320, batch=4, fraction=0.2, workers=0, cache=False, plots=False)
    train_args.update(dict(args.opt))

    device = pick_device(args.device)
    name = args.name or ("smoke" if args.smoke else f"{Path(args.model).stem}_{len(names)}cls")

    from ultralytics import YOLO

    if not args.upload:
        # The Platform integration uploads best.pt whenever an API key is found in the ultralytics
        # settings file or ULTRALYTICS_API_KEY. Disable it in-process; the settings file is untouched.
        from ultralytics.utils.callbacks import platform as _platform_cb

        _platform_cb.callbacks.clear()

    print(f"model={args.model} data={args.data} device={device} name={name}")
    print(f"classes ({len(names)}): {names}")
    print("train args:", train_args)

    if args.resume:
        last = RUNS / "detect" / name / "weights" / "last.pt"
        if not last.exists():
            raise SystemExit(f"--resume: {last} not found")
        YOLO(str(last)).train(resume=True)
        return

    model = YOLO(args.model)
    model.train(
        data=args.data,
        device=device,
        project=str(RUNS / "detect"),
        name=name,
        exist_ok=True,
        **train_args,
    )
    best = RUNS / "detect" / name / "weights" / "best.pt"
    print(f"\nbest weights: {best}")
    print(f"try it:  python predict.py --weights {best} --source data/images")


if __name__ == "__main__":
    main()  # the __main__ guard is required for dataloader workers on Windows
