"""Export a fine-tuned YOLOv8n / YOLO11n to an int8 `.espdl` for ESP-DL on the ESP32-P4.

Pipeline (what Espressif does for their own yolo11n, esp-dl/models/coco_detect/models/export_onnx.py):
    best.pt --(ESP head: 6 raw outputs box0/score0/box1/score1/box2/score2)--> best_esp.onnx
            --(esp-ppq post-training quantization, calibration on our own photos)--> best_esp32p4.espdl
The DFL box decode, sigmoid and NMS are NOT in the graph; ESP-DL's yolo11PostProcessor does them on the
board (esp32p4/espdl_app/main/detector.cpp). The same decode is implemented here in numpy so the ONNX
and the quantized model can be scored with the Pi/board verdict rule before anything is flashed.

Needs the esp-ppq venv (Python 3.11-3.13; esp-ppq pins <3.13 but runs on 3.13):
    py -3.13 -m venv .venv-espdl
    .venv-espdl\\Scripts\\pip install --ignore-requires-python "esp-ppq @ git+https://github.com/espressif/esp-ppq.git"
    .venv-espdl\\Scripts\\pip install torch torchvision ultralytics

Usage:
    python export_espdl.py --weights runs/detect/binary_v8n/weights/best.pt              # export + quantize + eval, 640
    python export_espdl.py --weights ... --imgsz 320                                     # 4x faster on the board
    python export_espdl.py --weights ... --no-quant                                      # ONNX + float check only
    python export_espdl.py --weights ... --calib-n 256 --quant-preset bias               # more calibration, bias correction
    python export_espdl.py --weights ... --out esp32p4/espdl_app/model/animal_detect.espdl
Outputs next to the weights: best_esp.onnx, best_esp32p4.espdl (+ .info/.json from esp-ppq), and a copy of
the .espdl plus a generated model_meta.h in esp32p4/espdl_app/ so the firmware build picks it up.
"""
from __future__ import annotations

import argparse
import json
import random
import shutil
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from yolo_pipeline.common import read_labels  # noqa: E402
from yolo_pipeline.config import BINARY_CONFIG, BINARY_DATASET_YAML, ROOT  # noqa: E402
from yolo_pipeline.verdict import LABELS, VerdictConfig, decide, person_ids, truth  # noqa: E402

ESPDL_APP = ROOT / "esp32p4" / "espdl_app"
DEFAULT_OUT = ESPDL_APP / "model" / "animal_detect.espdl"
META_HEADER = ESPDL_APP / "main" / "model_meta.h"
OUTPUT_NAMES = ["box0", "score0", "box1", "score1", "box2", "score2"]
STRIDES = (8, 16, 32)
REG_MAX = 16
PAD = 114  # letterbox fill, same as the board (ImagePreprocessor::enable_letterbox({114,114,114}))


# ------------------------------------------------------------------ ONNX export with the ESP head
def esp_detect_forward(self, x):
    """Detect head without the decode: raw box-distribution (64 ch) and class logits per scale."""
    outs = []
    for i in range(self.nl):
        outs += [self.cv2[i](x[i]), self.cv3[i](x[i])]
    return tuple(outs)


def esp_attention_forward(self, x):
    """YOLO11 Attention written with ops esp-ppq handles (from esp-dl's export_onnx.py). No-op for YOLOv8."""
    B, C, H, W = x.shape
    N = H * W
    qkv = self.qkv(x)
    q, k, v = qkv.view(-1, self.num_heads, self.key_dim * 2 + self.head_dim, N).split(
        [self.key_dim, self.key_dim, self.head_dim], dim=2)
    attn = (q.transpose(-2, -1) @ k) * self.scale
    attn = attn.softmax(dim=-1)
    x = (v @ attn.transpose(-2, -1)).view(-1, C, H, W) + self.pe(v.reshape(-1, C, H, W))
    return self.proj(x)


def export_onnx(weights: Path, imgsz: int, out: Path) -> dict:
    import torch
    from ultralytics import YOLO
    from ultralytics.nn.modules import Detect
    from ultralytics.utils.callbacks import platform as _platform_cb

    _platform_cb.callbacks.clear()  # never upload to platform.ultralytics.com
    model = YOLO(str(weights))
    names = {int(k): str(v) for k, v in model.names.items()}
    if not person_ids(names):
        raise SystemExit(f"{weights}: no class called 'person' in {names}; the board rule needs one")
    net = model.model.float().eval()
    net.fuse(verbose=False)
    try:
        from ultralytics.nn.modules import Attention
    except ImportError:  # very old ultralytics
        Attention = ()
    n_det = 0
    for m in net.modules():
        if Attention and isinstance(m, Attention):
            m.forward = esp_attention_forward.__get__(m)
        if type(m) is Detect:
            m.forward = esp_detect_forward.__get__(m)
            n_det += 1
            if m.nl != 3 or m.reg_max != REG_MAX:
                raise SystemExit(f"Detect head has nl={m.nl} reg_max={m.reg_max}; the board decode expects 3 / 16")
    if n_det != 1:
        raise SystemExit(f"expected exactly one plain Detect head, found {n_det} (segment/pose/World heads are not supported)")

    im = torch.zeros(1, 3, imgsz, imgsz)
    out.parent.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        try:
            torch.onnx.export(net, (im,), str(out), input_names=["images"], output_names=OUTPUT_NAMES,
                              opset_version=13, do_constant_folding=True, dynamo=False)
        except TypeError:  # torch < 2.5 has no dynamo kwarg
            torch.onnx.export(net, (im,), str(out), input_names=["images"], output_names=OUTPUT_NAMES,
                              opset_version=13, do_constant_folding=True)
    import onnx

    m = onnx.load(str(out))
    try:
        import onnxsim

        m, ok = onnxsim.simplify(m)
        if not ok:
            print("warning: onnxsim could not validate the simplified graph; keeping the raw export")
            m = onnx.load(str(out))
    except ImportError:
        print("onnxsim not installed: skipping graph simplification (esp-ppq simplifies anyway)")
    m = onnx.shape_inference.infer_shapes(m)
    meta = {"names": json.dumps(names), "imgsz": str(imgsz), "stride": "8,16,32", "source": weights.name}
    for k, v in meta.items():
        p = m.metadata_props.add()
        p.key, p.value = k, v
    onnx.save(m, str(out))
    shapes = {o.name: [d.dim_value for d in o.type.tensor_type.shape.dim] for o in m.graph.output}
    print(f"ONNX: {out}  outputs {shapes}")
    for i, s in enumerate(STRIDES):
        assert shapes[f"box{i}"][1:] == [4 * REG_MAX, imgsz // s, imgsz // s], shapes
        assert shapes[f"score{i}"][1] == len(names), shapes
    return names


# ------------------------------------------------------------------ board-equivalent pre/post-processing in numpy
def letterbox(img_rgb: np.ndarray, size: int) -> tuple[np.ndarray, float, int, int]:
    """Resize keeping the aspect ratio, pad with 114 centred (ESP-DL puts pad_h/2 on top, pad_w/2 left).
    Returns (chw float32 in 0..1, scale, border_left, border_top)."""
    import cv2

    h, w = img_rgb.shape[:2]
    scale = min(size / w, size / h)
    nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
    resized = cv2.resize(img_rgb, (nw, nh), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((size, size, 3), PAD, dtype=np.uint8)
    top, left = (size - nh) // 2, (size - nw) // 2
    canvas[top:top + nh, left:left + nw] = resized
    chw = canvas.transpose(2, 0, 1).astype(np.float32) / 255.0
    return chw, scale, left, top


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def decode(outputs: dict[str, np.ndarray], scale: float, left: int, top: int, orig_w: int, orig_h: int,
           score_thr: float, nms_thr: float, top_k: int) -> list[tuple[int, float, float, float, float, float]]:
    """ESP-DL yolo11PostProcessor in numpy: every (cell, class) above score_thr becomes a candidate,
    DFL integral -> distances, letterbox undone, greedy class-agnostic NMS, top_k kept.
    Returns [(cls, score, x1, y1, x2, y2)] in original-image pixels."""
    cands = []
    for i, stride in enumerate(STRIDES):
        box = outputs[f"box{i}"][0]      # (64, H, W)
        logit = outputs[f"score{i}"][0]  # (nc, H, W)
        nc, H, W = logit.shape
        idx = np.argwhere(logit > np.log(score_thr / (1 - score_thr)))  # (n, 3): c, y, x  -- threshold on the logit, like the board
        if idx.size == 0:
            continue
        dist = box.reshape(4, REG_MAX, H, W)
        prob = np.exp(dist - dist.max(axis=1, keepdims=True))
        prob /= prob.sum(axis=1, keepdims=True)
        d = (prob * np.arange(REG_MAX, dtype=np.float32)[None, :, None, None]).sum(axis=1)  # (4, H, W) l,t,r,b
        for c, y, x in idx:
            cx, cy = x * stride + stride // 2, y * stride + stride // 2
            l, t, r, b = d[:, y, x] * stride
            x1 = (cx - l - left) / scale
            y1 = (cy - t - top) / scale
            x2 = (cx + r - left) / scale
            y2 = (cy + b - top) / scale
            cands.append((int(c), float(sigmoid(logit[c, y, x])), x1, y1, x2, y2))
    cands.sort(key=lambda r: -r[1])
    kept: list[tuple] = []
    for cand in cands:
        if len(kept) >= top_k:
            break
        _, _, x1, y1, x2, y2 = cand
        ok = True
        for k in kept:
            ix1, iy1, ix2, iy2 = max(x1, k[2]), max(y1, k[3]), min(x2, k[4]), min(y2, k[5])
            iw, ih = ix2 - ix1, iy2 - iy1
            if iw > 0 and ih > 0:
                inter = iw * ih
                union = (x2 - x1) * (y2 - y1) + (k[4] - k[2]) * (k[5] - k[3]) - inter
                if union > 0 and inter / union > nms_thr:
                    ok = False
                    break
        if ok:
            kept.append(cand)
    return [(c, s, max(0.0, x1), max(0.0, y1), min(orig_w - 1.0, x2), min(orig_h - 1.0, y2)) for c, s, x1, y1, x2, y2 in kept]


def load_rgb(path: Path) -> np.ndarray:
    import cv2

    img = cv2.imread(str(path))
    if img is None:
        raise SystemExit(f"cannot read {path}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


class OnnxRunner:
    def __init__(self, onnx_path: Path):
        import onnxruntime as ort

        self.sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        self.input = self.sess.get_inputs()[0].name

    def __call__(self, chw: np.ndarray) -> dict[str, np.ndarray]:
        outs = self.sess.run(OUTPUT_NAMES, {self.input: chw[None]})
        return dict(zip(OUTPUT_NAMES, outs))


class QuantRunner:
    """Runs the esp-ppq quantized graph (int8 simulated in torch) with the same interface."""

    def __init__(self, graph, device="cpu"):
        import torch
        from esp_ppq.executor import TorchExecutor

        self.torch = torch
        self.exec = TorchExecutor(graph=graph, device=device)
        self.names = list(graph.outputs.keys())

    def __call__(self, chw: np.ndarray) -> dict[str, np.ndarray]:
        outs = self.exec.forward(inputs=self.torch.from_numpy(chw[None]), output_names=OUTPUT_NAMES)
        return {n: o.detach().cpu().numpy() for n, o in zip(OUTPUT_NAMES, outs)}


# ------------------------------------------------------------------ checks and evaluation
def iou(a, b) -> float:
    ix1, iy1, ix2, iy2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def check_against_ultralytics(weights: Path, onnx_path: Path, images: list[Path], imgsz: int, conf: float) -> None:
    """The numpy decode of the ESP-head ONNX must reproduce ultralytics' own predictions on the .pt."""
    from ultralytics import YOLO
    from ultralytics.utils.callbacks import platform as _platform_cb

    _platform_cb.callbacks.clear()
    model = YOLO(str(weights))
    runner = OnnxRunner(onnx_path)
    matched = total = extra = 0
    for p in images:
        rgb = load_rgb(p)
        h, w = rgb.shape[:2]
        chw, scale, left, top = letterbox(rgb, imgsz)
        ours = decode(runner(chw), scale, left, top, w, h, conf, 0.7, 300)
        ref = model.predict(str(p), imgsz=imgsz, conf=conf, iou=0.7, max_det=300, verbose=False)[0]
        refs = [(int(c), float(s), *xyxy) for c, s, xyxy in
                zip(ref.boxes.cls.tolist(), ref.boxes.conf.tolist(), ref.boxes.xyxy.tolist())]
        total += len(refs)
        used = set()
        for r in refs:
            best = max(((iou(r[2:], o[2:]), j) for j, o in enumerate(ours) if o[0] == r[0] and j not in used),
                       default=(0.0, -1))
            if best[0] > 0.5:
                matched += 1
                used.add(best[1])
        extra += len(ours) - len(used)
    print(f"ONNX decode check on {len(images)} images: {matched}/{total} ultralytics boxes reproduced (IoU>0.5, same class), "
          f"{extra} extra boxes from the ESP decode (multi-label candidates / NMS differences are expected to be few)")
    if total and matched / total < 0.9:
        print("WARNING: the ESP-head export does not match the .pt predictions; do not deploy this model")


def evaluate(runner, images: list[Path], labels_dir: Path, persons: set[int], cfg: VerdictConfig, imgsz: int,
             title: str) -> dict:
    """Image-level verdict confusion matrix (same rule as evaluate_binary.py / the board)."""
    cm: Counter = Counter()
    misses = []
    t0 = time.time()
    for p in images:
        rgb = load_rgb(p)
        h, w = rgb.shape[:2]
        chw, scale, left, top = letterbox(rgb, imgsz)
        dets = decode(runner(chw), scale, left, top, w, h, cfg.conf_floor, 0.7, cfg.max_det)
        boxes = [(c, s, (x2 - x1) / w, (y2 - y1) / h) for c, s, x1, y1, x2, y2 in dets]
        pred = decide(boxes, persons, cfg)[0]
        gt = truth(read_labels(labels_dir / f"{p.stem}.txt"), persons, cfg)
        cm[(gt, pred)] += 1
        if gt != pred:
            misses.append((p.name, gt, pred))
    n = len(images)
    acc = sum(cm[(l, l)] for l in LABELS) / n if n else 0.0
    width = max(len(x) for x in LABELS) + 2
    print(f"\n{title}: {n} images, accuracy {acc:.1%}  ({(time.time() - t0) / max(n, 1) * 1000:.0f} ms/img on this PC)")
    print("truth \\ pred".ljust(width + 2) + "".join(l.rjust(width) for l in LABELS))
    for t in LABELS:
        print(t.ljust(width + 2) + "".join(str(cm[(t, pr)]).rjust(width) for pr in LABELS))
    danger = cm[("human", "stuffed_animal")]
    missed = cm[("stuffed_animal", "nothing")] + cm[("stuffed_animal", "human")]
    print(f"human -> stuffed_animal (would scare a person): {danger}    missed animals: {missed}")
    for name, gt, pred in misses[:15]:
        print(f"  {name}: truth {gt}, predicted {pred}")
    return {"accuracy": acc, "confusion": {f"{t}->{p}": v for (t, p), v in cm.items()}}


# ------------------------------------------------------------------ quantization
def quantize(onnx_path: Path, espdl_path: Path, calib: list[Path], imgsz: int, target: str, bits: int,
             batch: int, preset: str, device: str):
    import torch
    from esp_ppq import QuantizationSettingFactory
    from esp_ppq.api import espdl_quantize_onnx
    from torch.utils.data import DataLoader, Dataset

    class Calib(Dataset):
        def __len__(self):
            return len(calib)

        def __getitem__(self, i):
            return torch.from_numpy(letterbox(load_rgb(calib[i]), imgsz)[0])

    loader = DataLoader(Calib(), batch_size=batch, shuffle=False)
    steps = max(1, len(calib) // batch)

    setting = QuantizationSettingFactory.espdl_setting()
    if preset in ("equalize", "bias"):
        # esp-detection's recipe (deploy/quantize.py): cross-layer equalization before calibration
        setting.equalization = True
        setting.equalization_setting.iterations = 4
        setting.equalization_setting.value_threshold = 0.4
        setting.equalization_setting.opt_level = 2
        setting.equalization_setting.interested_layers = None
    if preset == "bias":
        # two of the three knobs Espressif's AutoQuant picked for yolo11n on the P4 (the third, TQT, needs a GPU + minutes)
        setting.quantize_activation_setting.calib_algorithm = "percentile"
        setting.bias_correct = True
        setting.bias_correct_setting.interested_layers = []
        setting.bias_correct_setting.block_size = 4
        setting.bias_correct_setting.steps = 32

    print(f"quantizing for {target}, {bits}-bit, {len(calib)} calibration images x {steps} steps, preset {preset}")
    graph = espdl_quantize_onnx(
        onnx_import_file=str(onnx_path),
        espdl_export_file=str(espdl_path),
        calib_dataloader=loader,
        calib_steps=steps,
        input_shape=[1, 3, imgsz, imgsz],
        target=target,
        num_of_bits=bits,
        collate_fn=lambda b: b.to(device),
        setting=setting,
        device=device,
        error_report=True,
        skip_export=False,
        export_test_values=True,   # lets the firmware call model->test() once to prove the flashed file is intact
        verbose=0,
    )
    print(f"espdl: {espdl_path} ({espdl_path.stat().st_size / 1e6:.2f} MB)")
    return graph


def write_meta_header(path: Path, names: dict[int, str], imgsz: int, source: str, espdl_name: str) -> None:
    person = sorted(person_ids(names))[0]
    lines = [
        "// Generated by export_espdl.py -- do not edit. Describes the model in espdl_app/model/.",
        "#pragma once",
        f"#define MODEL_SOURCE \"{source}\"",
        f"#define MODEL_FILE \"{espdl_name}\"",
        f"#define MODEL_IMGSZ {imgsz}",
        f"#define MODEL_NUM_CLASSES {len(names)}",
        f"#define MODEL_PERSON_CLASS_ID {person}",
        "static const char *const MODEL_CLASS_NAMES[MODEL_NUM_CLASSES] = {"
        + ", ".join(f"\"{names[i]}\"" for i in range(len(names))) + "};",
        "",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {path}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", required=True, help="fine-tuned yolov8n / yolo11n best.pt (plain Detect head)")
    ap.add_argument("--imgsz", type=int, default=640, help="square model input; 320 is ~4x faster on the P4")
    ap.add_argument("--data", default=str(BINARY_DATASET_YAML), help="dataset.yaml: calibration + eval images")
    ap.add_argument("--config", default=str(BINARY_CONFIG), help="yaml with the 'verdict' thresholds")
    ap.add_argument("--target", default="esp32p4", choices=["esp32p4", "esp32s3", "esp32s31"])
    ap.add_argument("--bits", type=int, default=8, choices=[8, 16])
    ap.add_argument("--calib-n", type=int, default=160, help="calibration images sampled from the train split")
    ap.add_argument("--calib-batch", type=int, default=8)
    ap.add_argument("--quant-preset", default="equalize", choices=["basic", "equalize", "bias"])
    ap.add_argument("--device", default="cpu", help="torch device for esp-ppq (cpu or cuda)")
    ap.add_argument("--check-n", type=int, default=24, help="val images for the ONNX-vs-ultralytics check (0 = skip)")
    ap.add_argument("--eval-n", type=int, default=0, help="val images for the verdict evaluation (0 = all)")
    ap.add_argument("--no-quant", action="store_true", help="stop after the ONNX export + check")
    ap.add_argument("--no-eval", action="store_true")
    ap.add_argument("--out", default=str(DEFAULT_OUT), help="where the firmware expects the .espdl")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    weights = Path(args.weights).resolve()
    if not weights.exists():
        raise SystemExit(f"{weights} not found")
    onnx_path = weights.with_name(weights.stem + f"_esp{args.imgsz}.onnx")
    espdl_path = weights.with_name(weights.stem + f"_esp{args.imgsz}_{args.target}.espdl")

    names = export_onnx(weights, args.imgsz, onnx_path)
    print(f"classes: {names}  person id(s): {sorted(person_ids(names))}")

    data = Path(args.data)
    train_imgs = val_imgs = []
    labels_dir = None
    if data.exists():
        with open(data, encoding="utf-8") as f:
            ds = yaml.safe_load(f)
        root = Path(ds["path"])
        train_imgs = [root / ln.strip() for ln in (root / ds["train"]).read_text(encoding="utf-8").splitlines() if ln.strip()]
        val_imgs = [root / ln.strip() for ln in (root / ds["val"]).read_text(encoding="utf-8").splitlines() if ln.strip()]
        labels_dir = root / "labels"
        ds_names = ds["names"] if isinstance(ds["names"], dict) else dict(enumerate(ds["names"]))
        if [str(v) for v in ds_names.values()] != [names[i] for i in range(len(names))]:
            print(f"WARNING: dataset classes {ds_names} differ from the model's {names}; eval truth may be wrong")
    else:
        print(f"{data} not found: no calibration/eval data (run scripts/build_binary_dataset.py); using zeros for calibration")

    rng = random.Random(args.seed)
    if args.check_n and val_imgs:
        check_against_ultralytics(weights, onnx_path, rng.sample(val_imgs, min(args.check_n, len(val_imgs))), args.imgsz, 0.25)

    cfg = VerdictConfig.from_yaml(Path(args.config))
    persons = person_ids(names)
    eval_imgs = val_imgs if not args.eval_n else rng.sample(val_imgs, min(args.eval_n, len(val_imgs)))
    results = {}
    if not args.no_eval and eval_imgs:
        results["onnx_float"] = evaluate(OnnxRunner(onnx_path), eval_imgs, labels_dir, persons, cfg, args.imgsz,
                                         f"float ONNX ({onnx_path.name}) with the board rule")
    if args.no_quant:
        return

    try:
        import esp_ppq  # noqa: F401
    except ImportError:
        raise SystemExit("esp_ppq is not installed in this Python. Use the .venv-espdl venv (see the docstring) "
                         "or pass --no-quant.")
    calib = rng.sample(train_imgs, min(args.calib_n, len(train_imgs))) if train_imgs else []
    if not calib:
        raise SystemExit("no calibration images: the dataset is required for quantization")
    graph = quantize(onnx_path, espdl_path, calib, args.imgsz, args.target, args.bits, args.calib_batch,
                     args.quant_preset, args.device)
    if not args.no_eval and eval_imgs:
        results["quantized"] = evaluate(QuantRunner(graph, args.device), eval_imgs, labels_dir, persons, cfg, args.imgsz,
                                        f"int{args.bits} quantized ({espdl_path.name}) with the board rule")
        (espdl_path.with_suffix(".eval.json")).write_text(json.dumps(results, indent=2), encoding="utf-8")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(espdl_path, out)   # the .info / .json quantization reports (20+ MB) stay next to the weights
    print(f"copied to {out}")
    write_meta_header(META_HEADER, names, args.imgsz, f"{weights.parent.parent.name}/{weights.name}", out.name)
    print("\nnext:  python esp32p4/deploy.py --idf build      (then --idf flash, --idf monitor)")


if __name__ == "__main__":
    main()
