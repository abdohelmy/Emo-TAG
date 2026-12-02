#!/bin/bash
#SBATCH --partition=aicentre
#SBATCH --gres=gpu:a40:1
#SBATCH --time=72:00:00
#SBATCH --mem=64G
#SBATCH --cpus-per-task=12
#SBATCH --ntasks=1
#SBATCH --account=aicentre
#SBATCH --job-name=emote-mtag
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -euo pipefail

cd "${CODE_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}"
export WORK="${WORK:-$PWD}"
export TRAIN_CONFIG="${TRAIN_CONFIG:-$PWD/train_datasets.json}"
export EVAL_CONFIG="${EVAL_CONFIG:-$PWD/eval_datasets.json}"
export BACKBONE="${BACKBONE:-qwen2-audio}"
export OUTPUT_DIR="${OUTPUT_DIR:-$WORK/checkpoints/$BACKBONE-${SLURM_JOB_ID:-local}}"

export TARGET_MODE="${TARGET_MODE:-speech_timestamp_tone_emotion}"
export LOSS_MODE="${LOSS_MODE:-sft_emotion_timestamp}"
export LORA_PLACEMENT="${LORA_PLACEMENT:-llm_audio_encoder}"
export PER_DEVICE_TRAIN_BATCH_SIZE="${PER_DEVICE_TRAIN_BATCH_SIZE:-1}"
export PER_DEVICE_EVAL_BATCH_SIZE="${PER_DEVICE_EVAL_BATCH_SIZE:-1}"
export GRADIENT_ACCUMULATION_STEPS="${GRADIENT_ACCUMULATION_STEPS:-8}"
export DATALOADER_NUM_WORKERS="${DATALOADER_NUM_WORKERS:-4}"
export BF16="${BF16:-true}"
export USE_4BIT="${USE_4BIT:-false}"
export REPORT_TO="${REPORT_TO:-none}"
export PYTHONUNBUFFERED=1

# Use the Python environment activated before submission.
python_bin="${PYTHON_BIN:-python}"
"$python_bin" -c 'import torch
if not torch.version.cuda or not torch.cuda.is_available():
    raise SystemExit("Training requires an allocated NVIDIA GPU and a CUDA build of PyTorch.")
print("Training on", torch.cuda.get_device_name(0))'

exec "$python_bin" train_mtag.py
