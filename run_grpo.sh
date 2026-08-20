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

# Replace this with the exact container path that passed your smoke test.
export SIF="/appl/local/laifs/containers/lumi-multitorch-u24r64f21m43t29-20260124_092648/lumi-multitorch-full-u24r64f21m43t29-20260124_092648.sif"


mkdir -p "$WORK"/{logs,hf_cache,pip_cache,wandb,tmp,checkpoints}
mkdir -p "$WORK"/{cached_audio_manual_grpo,cached_eval_audio_manual_grpo}

module purge
module use /appl/local/laifs/modules
module load lumi-aif-singularity-bindings

# Cache and runtime locations.
export HF_HOME=$WORK/hf_cache
export TRANSFORMERS_CACHE=$WORK/hf_cache
export HF_DATASETS_CACHE=$WORK/hf_cache/datasets
export SENTENCE_TRANSFORMERS_HOME=$WORK/hf_cache/sentence_transformers
export WANDB_DIR=$WORK/wandb
export PIP_CACHE_DIR=$WORK/pip_cache
export TMPDIR=$WORK/tmp
export WANDB_API_KEY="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"

# LUMI/ROCm memory and tokenizer safety.
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=7

# Avoid accidentally using ROCm bitsandbytes unless you intentionally built/tested it.
export LUMI_FORCE_NO_4BIT=true
export LUMI_PER_RANK_CACHE=true

# W&B: either set WANDB_API_KEY before sbatch, put it in $HOME/.wandb_key, or run offline.
if [[ -f "$HOME/.wandb_key" ]]; then
  export WANDB_API_KEY=$(cat "$HOME/.wandb_key")
fi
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
  grpo_multiple.py \
  --config GRPO_lumi_config.yaml
"
