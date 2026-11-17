"""Export weights to NCNN (or another ultralytics format) for Raspberry Pi / CPU deployment.

YOLO-World weights need their text prompts baked in first; by default the prompts from
configs/classifier.yaml are applied so the exported model is the human / stuffed_animal classifier.

Usage:
    python export.py                                          # yolov8s-worldv2.pt + classifier prompts -> NCNN
    python export.py --weights runs/detect/v1/weights/best.pt # the trained raccoon/squirrel/groundhog detector
    python export.py --format onnx --imgsz 320
    python export.py --half                                   # fp16 weights (smaller, fine on Pi)
    python export.py --weights runs/detect/binary_world_123/weights/best.pt --no-prompts
                                        # fine-tuned 2-class World model: keep its trained classes (stuffed animal / person)
Output: a sibling folder/file next to the weights, e.g. yolov8s-worldv2_ncnn_model/ (model.ncnn.param,
model.ncnn.bin, metadata.yaml). Load it with YOLO("<that folder>") in predict.py / classify.py.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from yolo_pipeline.config import ROOT  # noqa: E402

CLASSIFIER_CONFIG = ROOT / "configs" / "classifier.yaml"


def prenormalize_text_features(model) -> None:
    """NCNN has no L2-normalize for the (nc, 512) text tensor the YOLO-World head normalises on every
    forward. The prompts are constants after set_classes, so normalise them once and drop the op."""
    import torch
    import torch.nn.functional as F
    from ultralytics.nn.modules.block import BNContrastiveHead

    net = model.model
    net.txt_feats = F.normalize(net.txt_feats, dim=-1, p=2)

    def forward_prenormed(self, x, w):
        x = self.norm(x)
        x = torch.einsum("bchw,bkc->bkhw", x, w)
        return x * self.logit_scale.exp() + self.bias

    BNContrastiveHead.forward = forward_prenormed


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", default=str(ROOT / "yolov8s-worldv2.pt"))
    ap.add_argument("--format", default="ncnn", help="ncnn | onnx | torchscript | openvino | tflite ...")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--half", action="store_true", help="fp16 weights")
    ap.add_argument("--prompts", default=str(CLASSIFIER_CONFIG),
                    help="yaml with a 'classes' mapping; its prompts are baked into YOLO-World weights")
    ap.add_argument("--no-prompts", action="store_true", help="export YOLO-World with its default vocabulary")
    args = ap.parse_args()

    from ultralytics import YOLO
    from ultralytics.utils.callbacks import platform as _platform_cb

    _platform_cb.callbacks.clear()  # never upload to platform.ultralytics.com

    from ultralytics.nn.tasks import WorldModel

    model = YOLO(args.weights)
    # A fine-tuned World checkpoint (runs/.../best.pt) loads as a plain YOLO wrapper, so look at the network
    if isinstance(model.model, WorldModel):
        if args.no_prompts:
            print(f"keeping the trained YOLO-World vocabulary: {list(model.names.values())}")
        else:
            with open(args.prompts, encoding="utf-8") as f:
                cfg = yaml.safe_load(f)
            prompts = [str(p) for ps in cfg["classes"].values() for p in ps]
            model.model.set_classes(prompts)
            model.model.names = prompts
            print(f"baked prompts into YOLO-World: {prompts}")
        prenormalize_text_features(model)  # required for NCNN whatever the vocabulary
    print(f"classes: {model.names}")

    out = model.export(format=args.format, imgsz=args.imgsz, half=args.half)
    print(f"\nexported: {out}")
    print(f"test it:  python predict.py --weights {out} --source data/images --conf 0.4")


if __name__ == "__main__":
    main()
