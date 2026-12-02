#!/bin/bash
#SBATCH --job-name=qwen2_audio_grpo
#SBATCH --account=project_465002706
#SBATCH --partition=standard-g
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:8
#SBATCH --cpus-per-task=56
#SBATCH --mem=480G
#SBATCH --time=46:00:00
#SBATCH --output=logs/lumi_grpo_multiple_triple.out

set -euo pipefail

export PROJECT=project_465002706
export WORK=/scratch/$PROJECT/$USER
export CODE_DIR=${CODE_DIR:-$WORK/code/emote}

# Container used for the LUMI job.
export SIF="/appl/local/laifs/containers/lumi-multitorch-u24r64f21m43t29-20260124_092648/lumi-multitorch-full-u24r64f21m43t29-20260124_092648.sif"


mkdir -p "$WORK"/{logs,hf_cache,pip_cache,tmp,checkpoints}
mkdir -p "$WORK"/{cached_audio_manual_grpo,cached_eval_audio_manual_grpo}

module purge
module use /appl/local/laifs/modules
module load lumi-aif-singularity-bindings

# Cache and runtime locations.
export HF_HOME=$WORK/hf_cache
export TRANSFORMERS_CACHE=$WORK/hf_cache
export HF_DATASETS_CACHE=$WORK/hf_cache/datasets
export SENTENCE_TRANSFORMERS_HOME=$WORK/hf_cache/sentence_transformers
export PIP_CACHE_DIR=$WORK/pip_cache
export TMPDIR=$WORK/tmp
export WANDB_API_KEY="${WANDB_API_KEY:-}"
if [[ -n "${WANDB_API_KEY//[[:space:]]/}" && "${WANDB_MODE:-}" != disabled ]]; then
    export WANDB_DIR="${WANDB_DIR:-$WORK/wandb}"
    mkdir -p "$WANDB_DIR"
fi

# Memory allocation and tokenizer settings for ROCm.
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=7

# Leave 4-bit loading off unless bitsandbytes has been tested with ROCm.
export LUMI_FORCE_NO_4BIT=true
export LUMI_PER_RANK_CACHE=true

export WANDB_MODE=${WANDB_MODE:-online}

echo "WORK=$WORK"
echo "CODE_DIR=$CODE_DIR"
echo "SIF=$SIF"
ls -lh "$SIF"

srun singularity exec "$SIF" bash -lc "
source \$WORK/envs/qwen-audio-env/bin/activate
cd \$CODE_DIR

python -m torch.distributed.run \
  --standalone \
  --nproc_per_node=8 \
  train_grpo.py \
  --config grpo_lumi.yaml
"
