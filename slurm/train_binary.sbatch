#!/bin/bash
# Train the 2-class animal-vs-person detector on one GPU as a SLURM job ARRAY:
#   task 0 fine-tunes yolov8s-worldv2.pt (the model deployed on the Pi), task 1 fine-tunes yolov8s.pt (COCO),
#   task 2 fine-tunes yolov8n.pt (the only one small enough for the ESP32-P4: export_espdl.py afterwards),
# then each task scores its best.pt with the Pi's image-level rule (evaluate_binary.py).
#
# Submit from the repo root:
#     sbatch slurm/train_binary.sbatch                       # both models, defaults: 100 epochs, batch 16
#     EPOCHS=150 BATCH=32 sbatch slurm/train_binary.sbatch
#     sbatch --array=0 slurm/train_binary.sbatch             # only the World fine-tune
#     sbatch --array=2 slurm/train_binary.sbatch             # only the yolov8n for the ESP32-P4
#     MODEL=runs/detect/binary_world_123/weights/best.pt TAG=world2 sbatch --array=0 slurm/train_binary.sbatch
#     EXTRA="--opt lr0=0.002" sbatch slurm/train_binary.sbatch
#     EXPORT=1 sbatch slurm/train_binary.sbatch              # also export best.pt to NCNN (needs internet for pnnx)
#
# Watch it:   squeue -u $USER      tail -f slurm/logs/binary-<jobid>_<task>.out
# Compare afterwards (both tasks done):
#     python evaluate_binary.py --weights runs/detect/binary_world_<jobid>/weights/best.pt \
#                               --weights runs/detect/binary_coco_<jobid>/weights/best.pt \
#                               --weights yolov8s-worldv2_ncnn_model
#
# Cluster-specific lines are marked CHANGE ME (same values as slurm/train.sbatch).

#SBATCH --job-name=binary
#SBATCH --partition=scavenger-gpu          # CHANGE ME: e.g. gpu-common / scavenger-gpu (Duke DCC), gpu, a100 ...
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --array=0-2
#SBATCH --output=slurm/logs/%x-%A_%a.out
#SBATCH --error=slurm/logs/%x-%A_%a.err
##SBATCH --account=YOUR_GROUP            # CHANGE ME if your cluster bills to an account (remove one '#')
#SBATCH --mail-type=END,FAIL            # optional e-mail on finish/fail
#SBATCH --mail-user=atw34@duke.edu

set -euo pipefail

# ------------------------------------------------------------------ knobs (override via env)
MODELS=(yolov8s-worldv2.pt yolov8s.pt yolov8n.pt)  # array task id -> starting weights
TAGS=(world coco v8n)
TASK=${SLURM_ARRAY_TASK_ID:-0}
MODEL=${MODEL:-${MODELS[$TASK]}}
TAG=${TAG:-${TAGS[$TASK]}}
JOB=${SLURM_ARRAY_JOB_ID:-${SLURM_JOB_ID:-local}}
NAME=${NAME:-binary_${TAG}_${JOB}}
DATA=${DATA:-data_binary/dataset.yaml}
EPOCHS=${EPOCHS:-100}
BATCH=${BATCH:-16}
IMGSZ=${IMGSZ:-640}
EXTRA=${EXTRA:-}                                   # extra train.py arguments
EXPORT=${EXPORT:-0}                                # 1 = export best.pt to NCNN at the end
MODULES=${MODULES:-}                               # CHANGE ME if needed, e.g. "Python/3.11 CUDA/12.4"
TORCH_INDEX=${TORCH_INDEX:-https://download.pytorch.org/whl/cu124}   # match the cluster's CUDA driver
VENV=${VENV:-.venv-linux}                          # separate from the Windows .venv

# ------------------------------------------------------------------ environment
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"       # repo root (sbatch records where you ran it)
mkdir -p slurm/logs
echo "job ${JOB} task ${TASK} on $(hostname), $(date)"
echo "repo: $(pwd)   commit: $(git rev-parse --short HEAD 2>/dev/null || echo '?')"
echo "model=$MODEL  name=$NAME  epochs=$EPOCHS batch=$BATCH imgsz=$IMGSZ"

if [ -n "$MODULES" ] && command -v module >/dev/null 2>&1; then
    module purge
    module load $MODULES
fi

# keep ultralytics' settings/cache off the shared home dir and out of git
export YOLO_CONFIG_DIR="$PWD/.yolo_config"
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}

if [ ! -x "$VENV/bin/python" ]; then
    echo "creating $VENV with $(command -v python3): $(python3 --version)"
    python3 -c 'import sys; sys.exit(0 if sys.version_info >= (3, 9) else 1)' \
        || { echo "python3 is too old for torch; set MODULES to a Python>=3.9 module (see 'module avail')"; exit 1; }
    python3 -m venv "$VENV"
fi
PY="$VENV/bin/python"

# (re)install whenever the packages are missing, so a half-finished first run self-heals
if ! "$PY" -c "import torch, torchvision, ultralytics" >/dev/null 2>&1; then
    echo "installing packages into $VENV (takes a few minutes)"
    "$PY" -m pip install --upgrade pip
    "$PY" -m pip install torch torchvision --index-url "$TORCH_INDEX"
    "$PY" -m pip install -r requirements.txt
fi
# Fine-tuning YOLO-World embeds the class names with CLIP (ultralytics' fork). Only the World task
# needs it, but installing it once keeps both tasks identical.
if ! "$PY" -c "import clip" >/dev/null 2>&1; then
    echo "installing CLIP"
    "$PY" -m pip install "git+https://github.com/ultralytics/CLIP.git"
fi

nvidia-smi || echo "warning: nvidia-smi not found; train.py will fall back to CPU"
"$PY" -c "import torch, ultralytics; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), 'ultralytics', ultralytics.__version__)"

# ------------------------------------------------------------------ data + train + evaluate
"$PY" scripts/build_binary_dataset.py --clean      # rewrites dataset.yaml with this machine's path

"$PY" train.py \
    --data "$DATA" \
    --model "$MODEL" \
    --epochs "$EPOCHS" \
    --batch "$BATCH" \
    --imgsz "$IMGSZ" \
    --name "$NAME" \
    --opt "workers=${SLURM_CPUS_PER_TASK:-4}" \
    $EXTRA

BEST="runs/detect/$NAME/weights/best.pt"
"$PY" evaluate_binary.py --weights "$BEST" --name "$NAME"

if [ "$EXPORT" = "1" ]; then
    "$PY" export.py --weights "$BEST" --no-prompts
fi

echo "done $(date)"
echo "best weights: $BEST"
echo "compare: python evaluate_binary.py --weights runs/detect/binary_world_${JOB}/weights/best.pt --weights runs/detect/binary_coco_${JOB}/weights/best.pt --weights runs/detect/binary_v8n_${JOB}/weights/best.pt --weights yolov8s-worldv2_ncnn_model"
if [ "$TAG" = "v8n" ]; then
    echo "ESP32-P4: copy $BEST to the laptop and run  python export_espdl.py --weights $BEST  (needs the .venv-espdl venv, see README)"
fi
