"""Score detector weights the way the Pi uses them: one human / stuffed_animal / nothing verdict per image.

Ground truth comes from the data_binary/ labels with the same rule (a person box covering >= min_area
-> human; else any stuffed-animal box -> stuffed_animal; else nothing). Predictions use the thresholds in
configs/binary.yaml, which are the constants in pir_camera_animal_light.py. Several --weights can be
given to compare models side by side (e.g. the fine-tuned World model, the COCO fine-tune and the
deployed zero-shot NCNN export).

Usage:
    python evaluate_binary.py --weights runs/detect/binary_world_1234/weights/best.pt
    python evaluate_binary.py --weights runs/detect/binary_world_1234/weights/best.pt \
                              --weights runs/detect/binary_coco_1234/weights/best.pt \
                              --weights yolov8s-worldv2_ncnn_model          # deployed baseline
    python evaluate_binary.py --weights ... --split train
Outputs: a confusion matrix per model on screen and runs/eval_binary/<name>/predictions.csv.
"""
from __future__ import annotations

import argparse
import csv
import sys
from collections import Counter
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from yolo_pipeline.common import read_labels  # noqa: E402
from yolo_pipeline.config import BINARY_CONFIG, BINARY_DATASET_YAML, RUNS, pick_device  # noqa: E402
from yolo_pipeline.verdict import HUMAN, LABELS, NOTHING, PLUSH, VerdictConfig, decide, person_ids, result_boxes, truth  # noqa: E402


def run_name(weights: Path) -> str:
    if weights.parent.name == "weights":          # runs/detect/<name>/weights/best.pt or .../best_ncnn_model/
        name = weights.parent.parent.name
        return name + "_ncnn" if weights.is_dir() else name
    return weights.stem if weights.is_file() else weights.name


def confusion_table(cm: dict[tuple[str, str], int]) -> str:
    w = max(len(x) for x in LABELS) + 2
    head = "truth \\ pred".ljust(w + 2) + "".join(p.rjust(w) for p in LABELS)
    lines = [head]
    for t in LABELS:
        lines.append(t.ljust(w + 2) + "".join(str(cm[(t, p)]).rjust(w) for p in LABELS))
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", action="append", required=True, help="best.pt or an *_ncnn_model folder; repeatable")
    ap.add_argument("--data", default=str(BINARY_DATASET_YAML))
    ap.add_argument("--split", default="val", choices=["val", "train"])
    ap.add_argument("--config", default=str(BINARY_CONFIG), help="yaml with the 'verdict' thresholds")
    ap.add_argument("--imgsz", type=int, default=None, help="override the config imgsz")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--name", default=None, help="output folder under runs/eval_binary/ (default: the weights' run name)")
    ap.add_argument("--max-misses", type=int, default=25, help="how many wrong images to list per model")
    args = ap.parse_args()

    data = Path(args.data)
    if not data.exists():
        raise SystemExit(f"{data} not found. Run scripts/build_binary_dataset.py first.")
    with open(data, encoding="utf-8") as f:
        ds = yaml.safe_load(f)
    root = Path(ds["path"])
    ds_names = ds["names"] if isinstance(ds["names"], dict) else dict(enumerate(ds["names"]))
    gt_persons = person_ids(ds_names)
    if not gt_persons:
        raise SystemExit(f"{data}: no class called 'person' in {ds_names}")
    cfg = VerdictConfig.from_yaml(Path(args.config))
    if args.imgsz:
        cfg = VerdictConfig(**{**cfg.__dict__, "imgsz": args.imgsz})

    images = [root / ln.strip() for ln in (root / ds[args.split]).read_text(encoding="utf-8").splitlines() if ln.strip()]
    gts = {p: truth(read_labels(root / "labels" / f"{p.stem}.txt"), gt_persons, cfg) for p in images}
    print(f"{args.split}: {len(images)} images, truth {dict(Counter(gts.values()))}")
    print(f"rule: human>={cfg.human_threshold} (area>={cfg.min_area})  animal>={cfg.animal_threshold}  imgsz={cfg.imgsz}")

    device = pick_device(args.device)
    from ultralytics import YOLO
    from ultralytics.utils.callbacks import platform as _platform_cb

    _platform_cb.callbacks.clear()  # never upload to platform.ultralytics.com

    summary = []
    for w in args.weights:
        weights = Path(w)
        name = args.name if args.name and len(args.weights) == 1 else run_name(weights)
        model = YOLO(str(weights))
        persons = person_ids(model.names)
        if not persons:
            raise SystemExit(f"{weights} has no class called 'person' ({model.names})")
        print(f"\n=== {weights}  classes={model.names}  device={device}")
        rows = []
        cm: Counter[tuple[str, str]] = Counter()
        results = model.predict(source=[str(p) for p in images], imgsz=cfg.imgsz, conf=cfg.conf_floor,
                                max_det=cfg.max_det, device=device, stream=True, verbose=False, save=False)
        for p, r in zip(images, results):
            label, pc, ac = decide(result_boxes(r), persons, cfg)
            cm[(gts[p], label)] += 1
            rows.append({"image": p.name, "truth": gts[p], "pred": label, "person_conf": round(pc, 4), "plush_conf": round(ac, 4)})
        n = len(rows)
        correct = sum(cm[(t, t)] for t in LABELS)
        scare_human = cm[(HUMAN, PLUSH)]                      # would play the sound at a person
        missed_animal = cm[(PLUSH, NOTHING)] + cm[(PLUSH, HUMAN)]
        false_alarm = cm[(NOTHING, PLUSH)]
        print(confusion_table(cm))
        print(f"accuracy {correct}/{n} = {correct / n:.1%}   human->stuffed_animal (scares a person): {scare_human}   "
              f"stuffed_animal missed: {missed_animal}   nothing->stuffed_animal (false alarm): {false_alarm}")
        wrong = [r for r in rows if r["truth"] != r["pred"]]
        for r in wrong[: args.max_misses]:
            print(f"  {r['image']}: truth {r['truth']}, pred {r['pred']}  (person {r['person_conf']:.2f}, plush {r['plush_conf']:.2f})")
        if len(wrong) > args.max_misses:
            print(f"  ... and {len(wrong) - args.max_misses} more")
        out = RUNS / "eval_binary" / name
        out.mkdir(parents=True, exist_ok=True)
        with open(out / "predictions.csv", "w", newline="", encoding="utf-8") as f:
            wr = csv.DictWriter(f, fieldnames=list(rows[0]))
            wr.writeheader()
            wr.writerows(rows)
        print(f"-> {out / 'predictions.csv'}")
        summary.append((name, correct / n, scare_human, missed_animal, false_alarm))

    if len(summary) > 1:
        print(f"\n{'model':<34}{'accuracy':>10}{'scare_human':>13}{'miss_animal':>13}{'false_alarm':>13}")
        for name, acc, sh, ma, fa in summary:
            print(f"{name:<34}{acc:>10.1%}{sh:>13}{ma:>13}{fa:>13}")


if __name__ == "__main__":
    main()
