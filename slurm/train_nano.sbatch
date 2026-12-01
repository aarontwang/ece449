#!/bin/bash
# Train YOLOv8n (nano) on the 2-class dataset (stuffed animal / person) as a SLURM job.
#
# Thin wrapper around slurm/train.sbatch: it only pins the nano defaults
# (MODEL=yolov8n.pt, DATA=data_binary/dataset.yaml, run name yolov8n_<jobid>)
# and then runs the shared script, so venv setup, dataset build and train.py
# behaviour stay in one place. The binary split is rebuilt from data/ on every run.
#
# Submit from the repo root:
#     sbatch slurm/train_nano.sbatch
#     EPOCHS=150 BATCH=32 sbatch slurm/train_nano.sbatch
#     IMGSZ=1280 sbatch slurm/train_nano.sbatch              # small squirrels in wide lawn shots
#     MODEL=runs/detect/yolov8n_123/weights/best.pt NAME=yolov8n_ft sbatch slurm/train_nano.sbatch
#     EXTRA="--opt lr0=0.002 --opt mosaic=0.5" sbatch slurm/train_nano.sbatch
#     DATA=data/dataset.yaml sbatch slurm/train_nano.sbatch   # 5-class species dataset instead
#
# Watch it:   squeue -u $USER      tail -f slurm/logs/yolov8n-<jobid>.out
# Result:     runs/detect/yolov8n_<jobid>/weights/best.pt

#SBATCH --job-name=yolov8n
#SBATCH --partition=scavenger-gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G                       # nano needs less than the v8s job
#SBATCH --time=04:00:00
#SBATCH --output=slurm/logs/%x-%j.out
#SBATCH --error=slurm/logs/%x-%j.err
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=atw34@duke.edu

set -euo pipefail

export MODEL=${MODEL:-yolov8n.pt}                  # ultralytics downloads it if not present (*.pt is gitignored)
export DATA=${DATA:-data_binary/dataset.yaml}      # 2-class: 0 stuffed animal, 1 person
export NAME=${NAME:-yolov8n_${SLURM_JOB_ID:-local}}
export EPOCHS=${EPOCHS:-100}
export BATCH=${BATCH:-32}                          # nano fits a bigger batch at 640
export IMGSZ=${IMGSZ:-640}
export EXTRA=${EXTRA:-}

cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
exec bash slurm/train.sbatch
