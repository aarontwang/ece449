# ece449 – YOLOv8s animal / person detector

Train a YOLOv8s object detector on your own photos. Classes are defined in one file
(`classes.yaml`); adding a class later is a folder plus one yaml entry.

Current classes: `raccoon`, `squirrel`, `groundhog`, `person`, plus a `no_animal` background folder.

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
yolo_pipeline/          shared helpers: paths/class loading/device (config.py), label IO (common.py)
scripts/                prepare_images, bootstrap_labels, review_labels, build_dataset
train.py  evaluate.py  predict.py  classify.py  export.py    entry points
```
