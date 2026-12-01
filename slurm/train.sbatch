#!/bin/bash
# Train YOLOv8s on one GPU as a SLURM job.
#
# Submit from the repo root:
#     sbatch slurm/train.sbatch
#     EPOCHS=150 NAME=v2 BATCH=32 sbatch slurm/train.sbatch
#     MODEL=runs/detect/v1/weights/best.pt NAME=v2_finetune sbatch slurm/train.sbatch
#     EXTRA="--opt lr0=0.002 --opt mosaic=0.5" sbatch slurm/train.sbatch
#     DATA=data_binary/dataset.yaml NAME=binary_v8s sbatch slurm/train.sbatch   # 2-class dataset
#
# Watch it:   squeue -u $USER      tail -f slurm/logs/yolov8s-<jobid>.out
#
# Cluster-specific lines are marked CHANGE ME. Check `sinfo` for partition names and
# `module avail` for module names on your cluster.

#SBATCH --job-name=yolov8s
#SBATCH --partition=scavenger-gpu          # CHANGE ME: e.g. gpu-common / scavenger-gpu (Duke DCC), gpu, a100 ...
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=slurm/logs/%x-%j.out
#SBATCH --error=slurm/logs/%x-%j.err
##SBATCH --account=YOUR_GROUP            # CHANGE ME if your cluster bills to an account (remove one '#')
#SBATCH --mail-type=END,FAIL            # optional e-mail on finish/fail
#SBATCH --mail-user=atw34@duke.edu

set -euo pipefail

# ------------------------------------------------------------------ knobs (override via env)
EPOCHS=${EPOCHS:-100}
BATCH=${BATCH:-16}
IMGSZ=${IMGSZ:-640}
MODEL=${MODEL:-yolov8s.pt}
NAME=${NAME:-yolov8s_${SLURM_JOB_ID:-local}}
DATA=${DATA:-data/dataset.yaml}                    # or data_binary/dataset.yaml (2-class stuffed animal / person)
EXTRA=${EXTRA:-}                                   # extra train.py arguments
MODULES=${MODULES:-}                               # CHANGE ME if needed, e.g. "Python/3.11 CUDA/12.4"
TORCH_INDEX=${TORCH_INDEX:-https://download.pytorch.org/whl/cu124}   # match the cluster's CUDA driver
VENV=${VENV:-.venv-linux}                          # separate from the Windows .venv
MIN_ULTRALYTICS=${MIN_ULTRALYTICS:-}               # e.g. 8.3.203 for yolo26*; upgrades an older venv

# ------------------------------------------------------------------ environment
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"       # repo root (sbatch records where you ran it)
mkdir -p slurm/logs
echo "job ${SLURM_JOB_ID:-?} on $(hostname), $(date)"
echo "repo: $(pwd)   commit: $(git rev-parse --short HEAD 2>/dev/null || echo '?')"

if [ -n "$MODULES" ] && command -v module >/dev/null 2>&1; then
    module purge
    module load $MODULES
fi

# keep ultralytics' settings/cache off the shared home dir and out of git
export YOLO_CONFIG_DIR="$PWD/.yolo_config"
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}

if [ ! -x "$VENV/bin/python" ]; then
    echo "creating $VENV with $(command -v python3): $(python3 --version)"
    # torch wheels need Python >= 3.9; an older system python3 means you must set MODULES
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

if [ -n "$MIN_ULTRALYTICS" ]; then
    "$PY" -m pip install --quiet "ultralytics>=$MIN_ULTRALYTICS"   # no-op when already satisfied
fi

nvidia-smi || echo "warning: nvidia-smi not found; train.py will fall back to CPU"
"$PY" -c "import torch, ultralytics; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), 'ultralytics', ultralytics.__version__)"

# ------------------------------------------------------------------ data + train
# rebuild the split for the chosen dataset (also rewrites its dataset.yaml with this machine's path)
case "$DATA" in
    data_binary/*) "$PY" scripts/build_binary_dataset.py --clean ;;
    *)             "$PY" scripts/build_dataset.py ;;
esac

"$PY" train.py \
    --model "$MODEL" \
    --data "$DATA" \
    --epochs "$EPOCHS" \
    --batch "$BATCH" \
    --imgsz "$IMGSZ" \
    --name "$NAME" \
    --opt "workers=${SLURM_CPUS_PER_TASK:-4}" \
    $EXTRA

echo "done $(date)"
echo "best weights: runs/detect/$NAME/weights/best.pt"
