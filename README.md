# ece449 – YOLOv8s animal / person detector

Train a YOLOv8s object detector on your own photos. Classes are defined in one file
(`classes.yaml`); adding a class later is a folder plus one yaml entry.

Current classes: `raccoon`, `squirrel`, `groundhog`, `person`, `animal` (night photos of any plush, not
sorted by species), plus a `no_animal` background folder. See "Animal vs person detector" below for the
2-class model that is actually deployed.

Data: 273 outdoor lawn photos + 58 indoor close-ups (`indoor_*`) of the three plushes, and 300 COCO
val2017 photos of people (`coco_*`, human-annotated boxes, CC-BY; see `data/person/`). People that
happen to appear in the plush photos (122 pedestrians, a hand, legs) are labelled too, otherwise
training would learn to ignore them.

## Setup (once)

Python 3.11–3.13 (3.14 does not have wheels for every dependency yet).

```powershell
py -3.13 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

On an NVIDIA machine install the CUDA build of torch *before* the requirements, e.g.
`pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124`
(pick the line for your CUDA version at https://pytorch.org/get-started/locally/).
Everything auto-detects the GPU; on this laptop it falls back to CPU.

## Workflow

```text
data/<class>/*.JPG          <- you: one folder per class, originals (gitignored)
data/images/<stem>.jpg      <- prepare_images.py: 1280px working copies (gitignored)
data/labels/<stem>.txt      <- bootstrap_labels.py + review_labels.py: YOLO labels (versioned)
data/train.txt, val.txt     <- build_dataset.py: split lists (versioned)
data/dataset.yaml           <- build_dataset.py: what ultralytics trains on
runs/detect/<name>/         <- train.py: weights, curves, confusion matrix
```

1. **Sort photos into class folders.** Move each photo into `data/raccoon/`, `data/squirrel/`,
   `data/groundhog/`, or `data/no_animal/` (photos with nothing to detect). The folder is the
   ground-truth class. Photos still loose in `data/` are ignored. Files starting with `._` are ignored.

2. **Make working copies.** Resizes the 4592x3448 originals to 1280px so CPU training is fast.
   ```powershell
   python scripts/prepare_images.py
   ```

3. **Propose boxes.** Runs YOLO-World (open-vocabulary detector) with the `prompts` from
   `classes.yaml` and keeps the top box per image. Downloads ~350 MB of weights the first time.
   Images where nothing was found are listed in `data/needs_review.txt`. Background folders get
   an empty label file. Existing label files are never overwritten unless you pass `--force`,
   so reviewed labels are safe.
   ```powershell
   python scripts/bootstrap_labels.py
   python scripts/bootstrap_labels.py --only-class squirrel --force   # redo one class
   python scripts/bootstrap_labels.py --detector coco                 # fallback, COCO yolov8s
   ```

4. **Review the boxes.** To just look, `python scripts/render_labels.py` writes annotated
   previews to `data/preview/<class>/` (images with no box are stamped "NO BOX"). To fix them,
   use the small OpenCV editor. Walk through every image once; fix or draw boxes.
   ```powershell
   python scripts/review_labels.py                 # everything
   python scripts/review_labels.py --needs-review  # only the empty ones
   python scripts/review_labels.py --class groundhog
   ```
   Keys: `n`/`space` next, `p` previous, drag to draw, click to select, `d` delete, `x` clear all, `c` change
   class of the selected box, `a` change class for new boxes, `r` reset, `s` save, `q` quit.
   Labels are saved automatically when you move to another image.

5. **Build the dataset.** Validates every label, writes a stratified 80/20 split and
   `data/dataset.yaml`. Fails if an image in a real class has no box (pass `--allow-empty` to
   keep those anyway) or if a background image has a box. Re-run on every new machine (the
   yaml holds an absolute path).
   ```powershell
   python scripts/build_dataset.py
   ```

6. **Train.**
   ```powershell
   python train.py --smoke                    # 1 tiny epoch: proves everything works (~20 s on CPU)
   python train.py                            # configs/train.yaml defaults: 100 epochs, 640px
   python train.py --epochs 150 --batch 32 --name v2 --device 0
   python train.py --opt lr0=0.002 --opt mosaic=0.5    # any ultralytics train() argument
   python train.py --name v2 --resume         # continue an interrupted run
   ```
   Results land in `runs/detect/<name>/` (`weights/best.pt`, `results.png`, confusion matrix).
   On this laptop's CPU expect roughly 1–3 minutes per epoch for the full dataset; do real runs
   on a GPU machine or Colab (clone the repo, copy the `data/<class>/` folders, run steps 2 and
   5, then train). Training never uploads to platform.ultralytics.com unless you pass `--upload`.

7. **Evaluate** on the held-out val split (mAP, per-class precision/recall, confusion matrix).
   ```powershell
   python evaluate.py --weights runs/detect/yolov8s_3cls/weights/best.pt
   python evaluate.py --weights ... --conf 0.25        # deployment-like threshold instead of the mAP convention
   ```
   Plots land in `runs/eval/<name>/`. There is no separate test split: `build_dataset.py` holds out
   20% as `val`, which training only uses for model selection, so it doubles as the test set.

8. **Predict.**
   ```powershell
   python predict.py --weights runs/detect/yolov8s_3cls/weights/best.pt --source some_photo.JPG
   python predict.py --weights ... --source data/images --conf 0.4
   python predict.py --weights ... --source clip.mp4
   python predict.py --weights ... --source 0 --show      # webcam
   ```
   Annotated output goes to `runs/predict/<name>/`.

## Training on a GPU machine or Colab

The repo carries everything training needs: the 1280px working copies in `data/images/`, the
labels, and the split lists. The 2 GB of camera originals stay on the laptop.

```bash
git clone https://github.com/aarontwang/ece449.git && cd ece449
python -m venv .venv && source .venv/bin/activate        # Linux/Colab
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124   # match your CUDA
pip install -r requirements.txt
python scripts/build_dataset.py        # rewrites dataset.yaml with this machine's absolute path
python train.py --epochs 100 --name yolov8s_3cls
```

`train.py` picks the GPU automatically. Copy `runs/detect/<name>/weights/best.pt` back when done.

### SLURM cluster

`slurm/train.sbatch` does all of the above inside a job: creates `.venv-linux` on the first run,
rebuilds `dataset.yaml`, trains on one GPU. Edit the `CHANGE ME` lines (partition, account,
modules) for your cluster, then submit from the repo root:

```bash
sbatch slurm/train.sbatch                                   # defaults: 100 epochs, batch 16
EPOCHS=150 BATCH=32 NAME=v2 sbatch slurm/train.sbatch       # override knobs via environment
MODEL=runs/detect/v1/weights/best.pt NAME=v2 sbatch slurm/train.sbatch   # fine-tune
squeue -u $USER                                             # job status
tail -f slurm/logs/yolov8s-<jobid>.out                      # live training log
```

The first run spends a few minutes installing packages; later runs reuse the venv. Logs go to
`slurm/logs/`, results to `runs/detect/<name>/`. To copy the weights back:
`scp user@cluster:ece449/runs/detect/<name>/weights/best.pt .`

## Human vs stuffed-animal classifier (zero-shot, `classify.py`)

A second, separate model labels each whole photo as `human` or `stuffed_animal`. It is **not
trained**: there are no human photos to train on, so it uses the pretrained YOLOv8-World detector
(`yolov8s-worldv2.pt`, the same weights the bootstrap uses) prompted with `person` and
`stuffed animal` from `configs/classifier.yaml`. Rule: a photo is `human` when any person box
scores >= `threshold` (0.5) and covers at least `min_area` (1%) of the frame; otherwise it is
`stuffed_animal`. The area filter exists because 30 of the 273 plush photos have pedestrians far in
the background; set `min_area: 0` if any visible person should count.

```powershell
python classify.py                                   # data/images -> runs/classify/classify/labels.csv
python classify.py --source some_folder --save       # also copies photos into human/ and stuffed_animal/
python classify.py --expect stuffed_animal           # all inputs are plushes: prints accuracy + misses
python classify.py --model yolov8s.pt                # plain COCO weights (person / teddy bear) instead
```

Checked: 273/273 plush photos -> `stuffed_animal`; the two people photos shipped with ultralytics
(`bus.jpg`, `zidane.jpg`) -> `human`, with either weights. If human photos ever exist, fine-tune
`yolov8s-cls.pt` instead: put them in `data_cls/{train,val}/{human,stuffed_animal}/` and run
`yolo classify train model=yolov8s-cls.pt data=data_cls`.

## Animal vs person detector (2 classes, trained)

The Pi only needs one verdict per photo: `human`, `stuffed_animal` or `nothing`. This pipeline trains a
2-class detector (`stuffed animal` = every plush, `person`) on all of `data/` plus the night flash photos,
and scores it with exactly the rule `pir_camera_animal_light.py` applies.

```text
data/animal/night_*            <- night photos of ANY plush, not sorted by species (class `animal`, id 4)
data/no_animal/night_*         <- night photos with nothing in them (background)
data/images + data/labels      <- prepare_images.py / bootstrap_labels.py as usual (species ids)
configs/binary.yaml            <- which class folders collapse into `stuffed animal` / `person` + the Pi thresholds
data_binary/                   <- build_binary_dataset.py: hard-linked images, remapped labels, split, dataset.yaml (gitignored)
runs/detect/binary_*/          <- train.py --data data_binary/dataset.yaml
runs/eval_binary/<name>/       <- evaluate_binary.py: per-image confusion matrix + predictions.csv
```

Adding more photos: put plush photos in `data/animal/` (any species) or a species folder, empty scenes in
`data/no_animal/`, then `prepare_images.py`, `bootstrap_labels.py --only-class animal`, check the boxes
(`render_labels.py --class animal` / `review_labels.py --class animal`; night frames with a tiny plush are
often missed and need a hand-drawn box), then rebuild.

```powershell
python scripts/build_binary_dataset.py                       # -> data_binary/dataset.yaml (nc 2)
python train.py --smoke --data data_binary/dataset.yaml --model yolov8s-worldv2.pt   # plumbing check
python train.py --data data_binary/dataset.yaml --model yolov8s-worldv2.pt --name binary_world   # fine-tune the deployed model
python train.py --data data_binary/dataset.yaml --model yolov8s.pt --name binary_coco              # plain COCO start
python evaluate_binary.py --weights runs/detect/binary_world/weights/best.pt `
                          --weights runs/detect/binary_coco/weights/best.pt `
                          --weights yolov8s-worldv2_ncnn_model              # deployed zero-shot model as the baseline
python export.py --weights runs/detect/binary_world/weights/best.pt --no-prompts   # -> best_ncnn_model/
```

Fine-tuning `yolov8s-worldv2.pt` keeps the YOLO-World head: the class names are embedded with CLIP
(frozen), so `stuffed animal` / `person` are kept as names and the `clip` package must be installed
(ultralytics' fork, `pip install git+https://github.com/ultralytics/CLIP.git`; the sbatch does it).
`yolov8s.pt` is the ordinary fine-tune without that dependency. `evaluate_binary.py` reports the two
numbers that matter on the Pi besides accuracy: `human -> stuffed_animal` (would scare a person) and
missed animals. `classify.py --config configs/classifier_binary.yaml --model <best.pt> --source <folder>`
runs the same kind of verdict on any folder of photos.

On the cluster, `slurm/train_binary.sbatch` is a job array: task 0 trains the World fine-tune, task 1 the
COCO fine-tune, task 2 a YOLOv8n fine-tune (for the ESP32-P4), each followed by `evaluate_binary.py`.

```bash
sbatch slurm/train_binary.sbatch                      # all three; runs land in runs/detect/binary_{world,coco,v8n}_<jobid>/
sbatch --array=0 slurm/train_binary.sbatch            # World only
sbatch --array=2 slurm/train_binary.sbatch            # yolov8n only (the ESP32-P4 model)
EPOCHS=150 BATCH=32 sbatch slurm/train_binary.sbatch
tail -f slurm/logs/binary-<jobid>_0.out
```

Deploying: export the winner (`export.py ... --no-prompts`), copy `best_ncnn_model/` to the Pi and point
`MODEL` in `pir_camera_animal_light.py` at that folder. `decide()` there needs no change: it looks up the
class named `person` and treats every other class as a plush.

The Pi currently runs the **YOLO26s** fine-tune (`slurm/train_yolo26s.sbatch`, 2 classes `stuffed animal` / `person`).
Its NCNN export is tracked at the repo root as `yolo26s_ncnn_model/` (36 MB) and is what `MODEL` in
`pir_camera_animal_light.py` points at; NCNN matches the PyTorch weights to within ~0.02 confidence on the
plush and person photos. To refresh it after a new training run:

```powershell
python export.py --weights runs/detect/yolo26s_<jobid>/weights/best.pt      # -> .../weights/best_ncnn_model/
Copy-Item runs/detect/yolo26s_<jobid>/weights/best_ncnn_model/{metadata.yaml,model.ncnn.bin,model.ncnn.param,model_ncnn.py} yolo26s_ncnn_model/
```

then commit and `git pull` on the Pi.

### Remote monitoring (`dashboard/`)

`dashboard/server.py` is a read-only web page served by the Pi itself (standard library only, nothing to
install): detector state and model, today's verdict counts, Pi health (under-voltage flags from
`vcgencmd get_throttled`, temperature, clock, load, memory, SD space), the latest annotated capture, a table
of recent triggers with thumbnails and inference time, and the detector's journal. The detector writes the
state it shows through `monitor.py` (`state/status.json`, `state/events.jsonl`, both gitignored).

```bash
python3 dashboard/server.py                      # http://<pi-ip>:8080  (prints the URL)
# run both at boot (edit User= and the paths in the unit files if the user is not 'kachow'):
sudo cp dashboard/systemd/*.service /etc/systemd/system/
sudo usermod -aG systemd-journal kachow          # lets the dashboard read the detector's log
sudo systemctl daemon-reload
sudo systemctl enable --now animal-scarer dashboard
journalctl -u animal-scarer -f                   # live detector output
sudo systemctl stop animal-scarer                # before running pir_camera_animal_light.py by hand
```

Away from home, reach it over [Tailscale](https://tailscale.com/download) rather than a port forward: install it
on the Pi (`curl -fsSL https://tailscale.com/install.sh | sh && sudo tailscale up`) and on your phone or
laptop, then open `http://<tailscale-ip>:8080`. The dashboard shows the Tailscale IP on the Pi card. It has
no login, so never expose port 8080 to the internet.

### Deploying on the ESP32-P4 (fine-tuned YOLOv8n, ESP-DL)

The ESP32-P4 kit cannot run the YOLOv8s models (too big for int8 inference on the chip) and DFRobot's
MicroPython firmware cannot load any custom model, so the board gets a **YOLOv8n** fine-tune of the same
2-class dataset, quantized to int8 and run by a native ESP-IDF firmware:

```powershell
python train.py --data data_binary/dataset.yaml --model yolov8n.pt --name binary_v8n   # or sbatch --array=2
.venv-espdl\Scripts\python export_espdl.py --weights runs/detect/binary_v8n/weights/best.pt   # ONNX -> int8 .espdl + eval
python esp32p4/deploy.py --idf build
python esp32p4/deploy.py --idf flash --idf monitor
```

`export_espdl.py` scores both the float ONNX and the quantized model with the same verdict rule as
`evaluate_binary.py`, so the int8 loss is visible before flashing. Toolchain setup and the firmware
itself are described in `esp32p4/README.md`, section "Custom model".

### Deploying on NCNN (Raspberry Pi)

`export.py` converts weights for CPU inference. For YOLO-World it bakes the classifier prompts in
first (the exported model has the fixed classes `person`, `stuffed animal`, `plush toy`, `teddy bear`)
and pre-normalises the prompt embeddings, because NCNN cannot run the head's normalize op.

```powershell
python export.py                                            # -> yolov8s-worldv2_ncnn_model/ (49 MB)
python export.py --weights yolov8s.pt                       # plain COCO -> yolov8s_ncnn_model/
python export.py --weights runs/detect/<name>/weights/best.pt   # the trained animal detector
python classify.py --model yolov8s-worldv2_ncnn_model       # scripts accept the folder in place of .pt
python predict.py --weights <name>_ncnn_model --source some_photo.JPG
```

Both NCNN exports reproduce the PyTorch results on the plush set and the people photos. Plain
`yolov8s.pt` also works as the classifier (`--model yolov8s.pt`, matching COCO `person` /
`teddy bear`) but is weaker: it calls one plush a person at 0.64 (272/273 correct) and only sees a
teddy bear in a quarter of the plush photos, whereas YOLO-World gets 273/273. Prefer the World export.

## The `no_animal` background folder

A detector has no "nothing here" class: it simply predicts no boxes. Photos in a folder marked
`background: true` in `classes.yaml` get an empty label file, do not get a class id, and are
mixed into train/val so the model learns to stay quiet on empty lawns. Ultralytics suggests
background images be roughly 0–10% of the dataset. If a photo in that folder does contain an
animal, move it to the right class folder; `build_dataset.py` refuses background images with boxes.

## Adding a new class (e.g. `person`)

1. Append to the **end** of `classes.yaml` (never reorder; the position among non-background
   entries is the class id):
   ```yaml
     - name: person
       prompts: [person, human]
       max_boxes: 10          # several people may appear in one photo
   ```
2. Put the photos in `data/person/`.
3. Run steps 2–5 again. Only the new images are resized and labeled:
   ```powershell
   python scripts/prepare_images.py
   python scripts/bootstrap_labels.py --only-class person
   python scripts/review_labels.py --class person
   python scripts/build_dataset.py
   ```
4. Train. Either from the COCO weights again, or fine-tune from your previous best model
   (ultralytics keeps every layer except the class head when the class count changes):
   ```powershell
   python train.py --model runs/detect/yolov8s_3cls/weights/best.pt --name yolov8s_4cls
   ```

If old photos also contain the new class (e.g. pedestrians behind the raccoon), add its boxes to
every other folder's images automatically, then eyeball them in `data/preview/`:
```powershell
python scripts/bootstrap_labels.py --add-to-existing person     # keeps existing boxes; conf >= 0.3;
                                                                 # skips proposals on an already-labelled object
```
Or open them in the review tool, press `a` until the new class is shown, and draw the box by hand.

The `person` class was built this way: 300 COCO val2017 images with people (200 with a prominent
person, 100 with only small ones) were placed in `data/person/` with their COCO person boxes
converted to class id 3, then `--add-to-existing person` labelled the people in the plush photos.
Close-up photos get better boxes at `--imgsz 640` than the 1280 default, which is tuned for tiny
distant plushes.

## Tuning the bootstrap

- Objects that are tiny in the frame score low. The defaults (`--conf 0.03 --imgsz 1280`) are
  deliberately permissive because only the single top box is kept and you review everything.
- If a class gets few proposals, add synonyms to its `prompts` (e.g. `stuffed animal`, `toy`),
  then `python scripts/bootstrap_labels.py --retry-empty` redoes only the images that got no box.
- `max_boxes` controls how many boxes are kept per image for that class.

## Layout

```text
classes.yaml            class registry (names, prompts, max_boxes, background)
configs/train.yaml      default training hyper-parameters
configs/classifier.yaml prompts/thresholds for the zero-shot human vs stuffed-animal classifier
configs/binary.yaml     class groups + Pi thresholds for the trained 2-class animal/person model
yolo_pipeline/          shared helpers: paths/class loading/device (config.py), label IO (common.py), Pi verdict rule (verdict.py)
scripts/                prepare_images, bootstrap_labels, review_labels, build_dataset, build_binary_dataset
train.py  evaluate.py  evaluate_binary.py  predict.py  classify.py  export.py    entry points
export_espdl.py         fine-tuned yolov8n -> ESP-head ONNX -> int8 .espdl for the ESP32-P4 (+ quantized eval)
esp32p4/                ESP32-P4 port: MicroPython app (DFRobot firmware) and espdl_app/ (native ESP-IDF + custom model)
slurm/                  train.sbatch (species detector), train_binary.sbatch (2-class job array)
```
