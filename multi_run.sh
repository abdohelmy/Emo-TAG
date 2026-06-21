#!/bin/bash
#SBATCH --job-name=qwen2_audio_lora
#SBATCH --account=project_465002706
#SBATCH --partition=standard-g
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:8
#SBATCH --cpus-per-task=32
#SBATCH --mem=128G
#SBATCH --time=47:59:59
#SBATCH --output=%x-%j.out


set -euo pipefail
#maybe use gpus in total better
export PROJECT=project_465002706
export WORK=/scratch/$PROJECT/$USER
mkdir -p "$WORK"/{code,data,logs,checkpoints,hf_cache,wandb,pip_cache,tmp,cached_audio,cached_eval_audio}

# Paste the exact container path that passed your smoke test.
export SIF="PASTE_THE_EXACT_WORKING_CONTAINER_PATH_HERE"

module purge
module use /appl/local/laifs/modules
module load lumi-aif-singularity-bindings

export HF_HOME=$WORK/hf_cache
export TRANSFORMERS_CACHE=$WORK/hf_cache
export HF_DATASETS_CACHE=$WORK/hf_cache/datasets
export WANDB_DIR=$WORK/wandb
export PIP_CACHE_DIR=$WORK/pip_cache
export TMPDIR=$WORK/tmp

export TRAIN_CONFIG=$WORK/code/train_datasets.json
export EVAL_CONFIG=$WORK/code/eval_datasets.json
export OUTPUT_DIR=$WORK/checkpoints/qwen2_audio_lora_V1
export CACHE_AUDIO_DIR=$WORK/cached_audio
export CACHE_EVAL_AUDIO_DIR=$WORK/cached_eval_audio

# First LUMI run: conservative. Increase after it works.
export USE_4BIT=false
export BF16=true
export PER_DEVICE_TRAIN_BATCH_SIZE=8
export GRADIENT_ACCUMULATION_STEPS=4
export DATALOADER_NUM_WORKERS=4
export DATALOADER_PIN_MEMORY=false

# For a first debug run, consider disabling expensive generation/eval.
# export RUN_INITIAL_EVAL=false
# export EVAL_MAX_SAMPLES_PER_DATASET=20
# export EVAL_EVERY_N_STEPS=100000000
# export TRAIN_GEN_EVERY_N_STEPS=100000000

export WANDB_PROJECT=qwen2-audio-emotion
export WANDB_RUN_NAME=qwen2-audio-lora-triple-lumi-multigpu

# ROCm/RCCL debugging; useful if there is a distributed timeout.
export NCCL_DEBUG=WARN
export TORCH_DISTRIBUTED_DEBUG=DETAIL

singularity exec "$SIF" bash -c "
source $WORK/envs/qwen-audio-env/bin/activate
cd $WORK/code
python -m torch.distributed.run --standalone --nproc_per_node=8 qwen2_audio_lumi_multigpu.py
"
