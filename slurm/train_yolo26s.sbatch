#!/bin/bash
# Train YOLO26s on the 2-class dataset (stuffed animal / person) as a SLURM job.
#
# Thin wrapper around slurm/train.sbatch: it only pins the YOLO26s defaults
# (MODEL=yolo26s.pt, DATA=data_binary/dataset.yaml, run name yolo26s_<jobid>)
# and then runs the shared script, so venv setup, dataset build and train.py
# behaviour stay in one place. The binary split is rebuilt from data/ on every run.
# YOLO26 needs ultralytics >= 8.3.203; MIN_ULTRALYTICS makes the shared script
# upgrade an older .venv-linux before training. YOLO26 is NMS-free end-to-end,
# so predict/export code that post-processes raw boxes with NMS does not apply.
#
# Submit from the repo root:
#     sbatch slurm/train_yolo26s.sbatch
#     EPOCHS=150 BATCH=32 sbatch slurm/train_yolo26s.sbatch
#     IMGSZ=1280 sbatch slurm/train_yolo26s.sbatch              # small squirrels in wide lawn shots
#     MODEL=runs/detect/yolo26s_123/weights/best.pt NAME=yolo26s_ft sbatch slurm/train_yolo26s.sbatch
#     EXTRA="--opt lr0=0.002 --opt mosaic=0.5" sbatch slurm/train_yolo26s.sbatch
#     DATA=data/dataset.yaml sbatch slurm/train_yolo26s.sbatch   # 5-class species dataset instead
#
# Watch it:   squeue -u $USER      tail -f slurm/logs/yolo26s-<jobid>.out
# Result:     runs/detect/yolo26s_<jobid>/weights/best.pt

#SBATCH --job-name=yolo26s
#SBATCH --partition=scavenger-gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --output=slurm/logs/%x-%j.out
#SBATCH --error=slurm/logs/%x-%j.err
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=atw34@duke.edu

set -euo pipefail

export MODEL=${MODEL:-yolo26s.pt}                  # ultralytics downloads it if not present (*.pt is gitignored)
export MIN_ULTRALYTICS=${MIN_ULTRALYTICS:-8.3.203} # first release with YOLO26 weights/configs
export DATA=${DATA:-data_binary/dataset.yaml}      # 2-class: 0 stuffed animal, 1 person
export NAME=${NAME:-yolo26s_${SLURM_JOB_ID:-local}}
export EPOCHS=${EPOCHS:-100}
export BATCH=${BATCH:-16}
export IMGSZ=${IMGSZ:-640}
export EXTRA=${EXTRA:-}

cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
exec bash slurm/train.sbatch
