#!/bin/bash
#SBATCH --job-name=qwen2_audio_lora_eval
#SBATCH --account=project_465002706
#SBATCH --partition=standard-g
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:8
#SBATCH --cpus-per-task=56
#SBATCH --mem=280G
#SBATCH --time=12:00:00
#SBATCH --output=/scratch/project_465002706/%u/logs/%x-%j.out

set -euo pipefail

export PROJECT=project_465002706
export WORK=/scratch/$PROJECT/$USER
mkdir -p "$WORK"/{code,data,logs,checkpoints,hf_cache,wandb,pip_cache,tmp,cached_audio,cached_eval_audio}

# Paste the exact container path that passed your smoke test.
export SIF="/appl/local/laifs/containers/lumi-multitorch-u24r64f21m43t29-20260124_092648/lumi-multitorch-full-u24r64f21m43t29-20260124_092648.sif"

module purge
module use /appl/local/laifs/modules
module load lumi-aif-singularity-bindings

export HF_HOME=$WORK/hf_cache
export TRANSFORMERS_CACHE=$WORK/hf_cache
export HF_DATASETS_CACHE=$WORK/hf_cache/datasets
export WANDB_DIR=$WORK/wandb
export PIP_CACHE_DIR=$WORK/pip_cache
export TMPDIR=$WORK/tmp
export WANDB_API_KEY="wandb_v1_Rsx2DmC7Fy7iOXiRfvciHBo4tKm"
# Update these paths if your config files are inside another folder.
export TRAIN_CONFIG=$WORK/code/train_datasets.json
export EVAL_CONFIG=$WORK/code/eval_datasets.json
export OUTPUT_DIR=$WORK/checkpoints/qwen2_audio_loratriple_V1
export CACHE_AUDIO_DIR=$WORK/cached_audio
export CACHE_EVAL_AUDIO_DIR=$WORK/cached_eval_audio

# LUMI/ROCm-safe defaults.
export USE_4BIT=false
export BF16=true
export PER_DEVICE_TRAIN_BATCH_SIZE=1
export GRADIENT_ACCUMULATION_STEPS=1
export DATALOADER_NUM_WORKERS=0
export DATALOADER_PIN_MEMORY=false

# Eval is enabled, but made conservative/safe for the first run.
export RUN_DEVSET_EVAL=true
export RUN_INITIAL_EVAL=false
export EVAL_MAX_SAMPLES_PER_DATASET=20
export EVAL_EVERY_N_STEPS=500
export EVAL_PRINT_FIRST=3
export STRICT_EVAL_CONFIG=false
export SKIP_BAD_EVAL_SAMPLES=true

# Optional: disable train generation while debugging eval/training stability.
export TRAIN_GEN_EVERY_N_STEPS=100000000

export WANDB_PROJECT=qwen2-audio-emotion
export WANDB_RUN_NAME=qwen2-audio-lora-triple-lumi-8gpu-evalsafe

# ROCm/RCCL/NCCL-compatible debug envs. Increase to INFO only when debugging hangs.
export NCCL_DEBUG=WARN
export TORCH_DISTRIBUTED_DEBUG=DETAIL

srun singularity exec "$SIF" bash -c "
source $WORK/envs/qwen-audio-env/bin/activate
cd $WORK/code
python -m torch.distributed.run --standalone --nproc_per_node=8 qwen_lumi_eval.py
"
