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
export CODE_DIR="${CODE_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}"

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

# Uncomment individual overrides or pass them to sbatch. Otherwise the YAML values apply.
export GRPO_CONFIG="${GRPO_CONFIG:-configs/grpo_lumi.yaml}"
# export GRPO_SFT_CHECKPOINT_DIR="$WORK/checkpoints/mtag-adapter"
# export GRPO_PROCESSOR_DIR="$WORK/checkpoints/mtag-adapter"
# export GRPO_OUTPUT_DIR="$WORK/checkpoints/qwen2_audio_grpo_lumi_adv_timestamp"
# export GRPO_TRAIN_CONFIG="configs/train_datasets.json"
# export GRPO_EVAL_CONFIG="configs/eval_datasets.json"
# export GRPO_SEED=42
# export GRPO_LEARNING_RATE=1e-6
# export GRPO_NUM_EPOCHS=1
# export GRPO_GRAD_ACCUM_STEPS=4
# export GRPO_NUM_GENERATIONS_PER_GPU=2
# export GRPO_MAX_NEW_TOKENS=500
# export GRPO_TEMPERATURE=0.9
# export GRPO_TOP_P=0.95
# export GRPO_KL_BETA=0.01
# export GRPO_EVAL_EVERY_STEPS=500
# export GRPO_SAVE_EVERY_STEPS=250
# export GRPO_LOG_EVERY_STEPS=10

# Pass the key through the job environment. A blank key skips W&B.
export WANDB_API_KEY="${WANDB_API_KEY:-}"
export WANDB_MODE="${WANDB_MODE:-online}"
# export WANDB_PROJECT="lumi-grpo"
# export WANDB_ENTITY="your-team"
# export WANDB_RUN_NAME="grpo-$SLURM_JOB_ID"
# export GRPO_WANDB_LOG_EVERY_STEPS=10
# export GRPO_WANDB_LOG_COMPLETIONS_EVERY_STEPS=250
if [[ -n "${WANDB_API_KEY//[[:space:]]/}" && "$WANDB_MODE" != disabled ]]; then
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
  --config \"\$GRPO_CONFIG\"
"
