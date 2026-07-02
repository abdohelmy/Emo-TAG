#!/bin/bash
#SBATCH --job-name=multiple
#SBATCH --account=project_465002706
#SBATCH --partition=standard-g
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:8
#SBATCH --cpus-per-task=56
#SBATCH --mem=480G
#SBATCH --time=47:00:00
#SBATCH --output=logs/%x-%j_lora_proj_triple_multiple.out

set -euo pipefail

export PROJECT=project_465002706
export WORK=/scratch/$PROJECT/$USER
export CODE_DIR=${CODE_DIR:-$WORK/code/emote}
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
export PYTHONUNBUFFERED=1
export WANDB_API_KEY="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"
# Helps with allocator fragmentation on ROCm/HIP too; PyTorch still uses CUDA in the env var name.
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# Update CODE_DIR if your files are in $WORK/code rather than $WORK/code/emote.
export TRAIN_CONFIG=$CODE_DIR/train_datasets.json
export EVAL_CONFIG=$CODE_DIR/eval_datasets.json
export CACHE_AUDIO_DIR=$WORK/cached_audio
export CACHE_EVAL_AUDIO_DIR=$WORK/cached_eval_audio

# LUMI/ROCm-safe defaults. Increase only after this runs reliably.
export USE_4BIT=false
export BF16=true
export PER_DEVICE_TRAIN_BATCH_SIZE=3
export GRADIENT_ACCUMULATION_STEPS=4
export DATALOADER_NUM_WORKERS=3
export DATALOADER_PIN_MEMORY=false
export GEN_TOKENS_PER_TARGET_SEGMENT=200
export TRAIN_GEN_MAX_NEW_TOKENS_CAP=600
# Eval is enabled, but conservative and DDP-safe.
export RUN_DEVSET_EVAL=true
export RUN_INITIAL_EVAL=true
export EVAL_MAX_SAMPLES_PER_DATASET=None
export EVAL_EVERY_N_STEPS=500
export EVAL_PRINT_FIRST=3
export EVAL_MAX_NEW_TOKENS=800
export EMPTY_CACHE_DURING_EVAL=true
export STRICT_EVAL_CONFIG=false
export SKIP_BAD_EVAL_SAMPLES=true
export TRAIN_MULTI_MODAL_PROJECTOR=false
export FREEZE_MULTI_MODAL_PROJECTOR=true
export DDP_FIND_UNUSED_PARAMETERS=true
# Disable train-generation samples during debugging; eval already does generation.
export TRAIN_GEN_EVERY_N_STEPS=100000000
export TRAIN_GEN_MAX_NEW_TOKENS=600

export WANDB_PROJECT=LUMI_QWEN
export WANDB_RUN_NAME=lora-single
export OUTPUT_DIR=$WORK/checkpoints/lora-single

# Keep these at WARN unless debugging a distributed hang.
export NCCL_DEBUG=WARN
export TORCH_DISTRIBUTED_DEBUG=DETAIL

export NUM_TRAIN_EPOCHS=40

export SFT_LOSS_WEIGHT=1.0
export TIMESTAMP_LOSS_WEIGHT=2.0
export EMOTION_LOSS_WEIGHT=2.0

# Loss warmup:
# first N epochs use vanilla SFT only, then switch to triple loss
export VANILLA_SFT_WARMUP_EPOCHS=40

# Dataset warmup:
# first N epochs train only on single-span samples,
# then switch to full one/two/three/four-span mixture
export SINGLE_SPAN_DATASET_WARMUP_EPOCHS=40



srun singularity exec "$SIF" bash -c "
source $WORK/envs/qwen-audio-env/bin/activate
cd $CODE_DIR
python -m torch.distributed.run --standalone --nproc_per_node=8 qwen_multi_utterance.py
"
