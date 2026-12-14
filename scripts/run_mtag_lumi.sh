#!/bin/bash
#SBATCH --job-name=emote-mtag
#SBATCH --account=project_465002706
#SBATCH --partition=standard-g
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:8
#SBATCH --cpus-per-task=56
#SBATCH --mem=480G
#SBATCH --time=47:00:00
#SBATCH --output=logs/%x-%j.out

set -euo pipefail

export PROJECT=project_465002706
export WORK=/scratch/$PROJECT/$USER
export CODE_DIR="${CODE_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}"
mkdir -p "$WORK"/{code,data,logs,checkpoints,hf_cache,pip_cache,tmp,cached_audio,cached_eval_audio}

# Container used for the LUMI job.
export SIF="/appl/local/laifs/containers/lumi-multitorch-u24r64f21m43t29-20260124_092648/lumi-multitorch-full-u24r64f21m43t29-20260124_092648.sif"

module purge
module use /appl/local/laifs/modules
module load lumi-aif-singularity-bindings

export HF_HOME=$WORK/hf_cache
export TRANSFORMERS_CACHE=$WORK/hf_cache
export HF_DATASETS_CACHE=$WORK/hf_cache/datasets
export PIP_CACHE_DIR=$WORK/pip_cache
export TMPDIR=$WORK/tmp
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export NCCL_DEBUG=WARN
export TORCH_DISTRIBUTED_DEBUG=DETAIL

# Model and data
# Choose qwen2-audio, qwen2.5-omni-3b or qwen2.5-omni-7b.
export BACKBONE="${BACKBONE:-qwen2-audio}"
export MODEL_ID="${MODEL_ID:-}"
export TRAIN_CONFIG="${TRAIN_CONFIG:-$CODE_DIR/configs/train_datasets.json}"
export EVAL_CONFIG="${EVAL_CONFIG:-$CODE_DIR/configs/eval_datasets.json}"
export CACHE_AUDIO_DIR="${CACHE_AUDIO_DIR:-$WORK/cached_audio}"
export CACHE_EVAL_AUDIO_DIR="${CACHE_EVAL_AUDIO_DIR:-$WORK/cached_eval_audio}"
export OUTPUT_DIR="${OUTPUT_DIR:-$WORK/checkpoints/$BACKBONE-${SLURM_JOB_ID:-local}}"
export CHECKPOINT="${CHECKPOINT:-}"

# Training
export SEED="${SEED:-42}"
export LEARNING_RATE="${LEARNING_RATE:-1e-4}"
export NUM_TRAIN_EPOCHS="${NUM_TRAIN_EPOCHS:-60}"
export MAX_STEPS="${MAX_STEPS:--1}"
export PER_DEVICE_TRAIN_BATCH_SIZE="${PER_DEVICE_TRAIN_BATCH_SIZE:-6}"
export GRADIENT_ACCUMULATION_STEPS="${GRADIENT_ACCUMULATION_STEPS:-4}"
export DATALOADER_NUM_WORKERS="${DATALOADER_NUM_WORKERS:-3}"
export DATALOADER_PIN_MEMORY="${DATALOADER_PIN_MEMORY:-false}"
export BF16="${BF16:-true}"
export USE_4BIT="${USE_4BIT:-false}"
export DDP_FIND_UNUSED_PARAMETERS="${DDP_FIND_UNUSED_PARAMETERS:-true}"
export LORA_PLACEMENT="${LORA_PLACEMENT:-llm_audio_encoder}"
export TRAIN_MULTI_MODAL_PROJECTOR="${TRAIN_MULTI_MODAL_PROJECTOR:-true}"
export AUGMENT_EDGE_AUDIO="${AUGMENT_EDGE_AUDIO:-false}"
export MAX_SECONDS="${MAX_SECONDS:-30.0}"
export TIMESTAMP_STEP="${TIMESTAMP_STEP:-0.25}"

# M-TAG objectives and warmup. Use LOSS_MODE=sft for the baseline.
export TARGET_MODE="${TARGET_MODE:-speech_timestamp_tone_emotion}"
export LOSS_MODE="${LOSS_MODE:-sft_emotion_timestamp}"
export SFT_LOSS_WEIGHT="${SFT_LOSS_WEIGHT:-1.0}"
export EMOTION_LOSS_WEIGHT="${EMOTION_LOSS_WEIGHT:-1.5}"
export TIMESTAMP_LOSS_WEIGHT="${TIMESTAMP_LOSS_WEIGHT:-0.25}"
export START_TIMESTAMP_LOSS_WEIGHT="${START_TIMESTAMP_LOSS_WEIGHT:-$TIMESTAMP_LOSS_WEIGHT}"
export END_TIMESTAMP_LOSS_WEIGHT="${END_TIMESTAMP_LOSS_WEIGHT:-$TIMESTAMP_LOSS_WEIGHT}"
export TIMESTAMP_DISTANCE_COEFF_ENABLED="${TIMESTAMP_DISTANCE_COEFF_ENABLED:-true}"
export TIMESTAMP_DISTANCE_COEFF_PIVOT_SEC="${TIMESTAMP_DISTANCE_COEFF_PIVOT_SEC:-0.75}"
export TIMESTAMP_DISTANCE_COEFF_MIN="${TIMESTAMP_DISTANCE_COEFF_MIN:-0.25}"
export TIMESTAMP_DISTANCE_COEFF_MAX="${TIMESTAMP_DISTANCE_COEFF_MAX:-4.0}"
export VANILLA_SFT_WARMUP_EPOCHS="${VANILLA_SFT_WARMUP_EPOCHS:-3.0}"
export TIMESTAMP_LOSS_WARMUP_EPOCHS="${TIMESTAMP_LOSS_WARMUP_EPOCHS:-$VANILLA_SFT_WARMUP_EPOCHS}"
export EMOTION_LOSS_WARMUP_EPOCHS="${EMOTION_LOSS_WARMUP_EPOCHS:-$VANILLA_SFT_WARMUP_EPOCHS}"
export SINGLE_SPAN_DATASET_WARMUP_EPOCHS="${SINGLE_SPAN_DATASET_WARMUP_EPOCHS:-13}"
export EMOTION_SINGLE_SPAN_INITIAL_WEIGHT="${EMOTION_SINGLE_SPAN_INITIAL_WEIGHT:-0.25}"
export MULTI_SPAN_AUX_LOSS_DISABLED_EPOCHS="${MULTI_SPAN_AUX_LOSS_DISABLED_EPOCHS:-2.0}"
export MULTI_SPAN_AUX_LOSS_RAMP_EPOCHS="${MULTI_SPAN_AUX_LOSS_RAMP_EPOCHS:-5.0}"
export EMOTION_MULTI_SPAN_INITIAL_WEIGHT="${EMOTION_MULTI_SPAN_INITIAL_WEIGHT:-0.5}"
export TIMESTAMP_MULTI_SPAN_INITIAL_WEIGHT="${TIMESTAMP_MULTI_SPAN_INITIAL_WEIGHT:-0.1}"

# Masking. The three tone combinations must sum to 1.
export MODALITY_MASK_START_EPOCH="${MODALITY_MASK_START_EPOCH:-3}"
export MODALITY_MASK_PROBABILITY="${MODALITY_MASK_PROBABILITY:-0.70}"
export MODALITY_MASK_TONE_ONLY_PROBABILITY="${MODALITY_MASK_TONE_ONLY_PROBABILITY:-0.7}"
export MODALITY_MASK_TONE_AUDIO_PROBABILITY="${MODALITY_MASK_TONE_AUDIO_PROBABILITY:-0.0}"
export MODALITY_MASK_TONE_SPEECH_PROBABILITY="${MODALITY_MASK_TONE_SPEECH_PROBABILITY:-0.3}"

# Evaluation and checkpoints
export RUN_DEVSET_EVAL="${RUN_DEVSET_EVAL:-true}"
export RUN_INITIAL_EVAL="${RUN_INITIAL_EVAL:-false}"
export PER_DEVICE_EVAL_BATCH_SIZE="${PER_DEVICE_EVAL_BATCH_SIZE:-16}"
export EVAL_EVERY_N_STEPS="${EVAL_EVERY_N_STEPS:-800}"
export EVAL_MAX_SAMPLES_PER_DATASET="${EVAL_MAX_SAMPLES_PER_DATASET:-None}"
export EVAL_MAX_NEW_TOKENS="${EVAL_MAX_NEW_TOKENS:-1200}"
export EVAL_MAX_NEW_TOKENS_CAP="${EVAL_MAX_NEW_TOKENS_CAP:-1200}"
export GEN_TOKENS_PER_TARGET_SEGMENT="${GEN_TOKENS_PER_TARGET_SEGMENT:-300}"
export EVAL_PRINT_FIRST="${EVAL_PRINT_FIRST:-3}"
export EMPTY_CACHE_DURING_EVAL="${EMPTY_CACHE_DURING_EVAL:-true}"
export STRICT_EVAL_CONFIG="${STRICT_EVAL_CONFIG:-false}"
export SKIP_BAD_EVAL_SAMPLES="${SKIP_BAD_EVAL_SAMPLES:-true}"
export RUN_SINGLE_SPAN_TRAIN_EVAL="${RUN_SINGLE_SPAN_TRAIN_EVAL:-true}"
export SINGLE_SPAN_TRAIN_EVAL_EVERY_N_STEPS="${SINGLE_SPAN_TRAIN_EVAL_EVERY_N_STEPS:-5000}"
export SINGLE_SPAN_TRAIN_EVAL_MAX_SAMPLES="${SINGLE_SPAN_TRAIN_EVAL_MAX_SAMPLES:-None}"
export SINGLE_SPAN_TRAIN_EVAL_MAX_NEW_TOKENS="${SINGLE_SPAN_TRAIN_EVAL_MAX_NEW_TOKENS:-600}"
export SINGLE_SPAN_TRAIN_EVAL_MAX_NEW_TOKENS_CAP="${SINGLE_SPAN_TRAIN_EVAL_MAX_NEW_TOKENS_CAP:-1000}"
export SAVE_STEPS="${SAVE_STEPS:-1000}"
export SAVE_BEST_CHECKPOINT="${SAVE_BEST_CHECKPOINT:-false}"
export BEST_CHECKPOINT_METRIC="${BEST_CHECKPOINT_METRIC:-single_span_emotion_accuracy}"

# Logging. Pass WANDB_API_KEY through the job environment. A blank key skips W&B.
export LOGGING_STEPS="${LOGGING_STEPS:-10}"
export REPORT_TO="${REPORT_TO:-wandb}"
export WANDB_API_KEY="${WANDB_API_KEY:-}"
export WANDB_MODE="${WANDB_MODE:-online}"
# export WANDB_ENTITY="your-team"
export WANDB_PROJECT="${WANDB_PROJECT:-LUMI_QWEN}"
export WANDB_RUN_NAME="${WANDB_RUN_NAME:-mtag-$BACKBONE-${SLURM_JOB_ID:-local}}"
if [[ -n "${WANDB_API_KEY//[[:space:]]/}" && "$WANDB_MODE" != disabled && ( "$REPORT_TO" == wandb || "$REPORT_TO" == all ) ]]; then
    export WANDB_DIR="${WANDB_DIR:-$WORK/wandb}"
    mkdir -p "$WANDB_DIR"
fi

# The LUMI experiments use their own prompt wording.
export SPEECH_EMOTION_SYSTEM_PROMPT=$'You are an affective audio expert in emotion recognition.\n\nGuidelines:\n- Focus only on the audio.\n- Infer speech before emotion.\n- Follow the requested output format exactly.'
export SPEECH_EMOTION_USER_PROMPT=$'Analyze the input audio and generate one structured annotation for emotion recognition.\n\nFirst determine the speaker’s speech, then output the final emotion label.\n\nOutput exactly in this format:\n[speech] <speakerX>: "transcript"\n[emotion] emotion label.\n\nRequirements:\n- The emotion label must be the final affective interpretation of the audio.'
export TIMESTAMP_EMOTION_USER_PROMPT=$'Analyze the input audio and generate one structured annotation for emotion recognition.\n\nOutput the final emotion label for each segement.\n\nOutput exactly in this format:\nFrom <|0.00|>s to <|0.25|>s,\n[emotion] emotion label.\n\nRequirements:\n- Use valid timestamp tokens such as <|0.00|>, <|0.25|>, <|0.50|>, and so on.\n- The emotion label must be the final affective interpretation of the audio.'
export TIMESTAMP_EMOTION_SYSTEM_PROMPT=$'You are an affective audio expert in emotion recognition.\n\nGuidelines:\n- Focus only on the audio.\n- Use timestamp tokens exactly as provided.\n- Follow the requested output format exactly.'
export SPEECH_TIMESTAMP_EMOTION_SYSTEM_PROMPT=$'You are an affective audio expert in emotion recognition.\n\nGuidelines:\n- Focus only on the audio.\n- Infer speech before emotion.\n- Use timestamp tokens exactly as provided.\n- Follow the requested output format exactly.'
export SPEECH_TIMESTAMP_EMOTION_USER_PROMPT=$'Analyze the input audio and generate one structured annotation for emotion recognition.\n\nFirst determine the speaker’s speech, then output the final emotion label.\n\nOutput exactly in this format:\n[speech] <speakerX>: "transcript" from <|0.00|>s to <|0.25|>s,\n[emotion] emotion label.\n\nRequirements:\n- Use valid timestamp tokens such as <|0.00|>, <|0.25|>, <|0.50|>, and so on.\n- The emotion label must be the final affective interpretation of the audio.'

export TONE_TIMESTAMP_EMOTION_SYSTEM_PROMPT=$'You are an affective audio expert in emotion recognition.\n\nGuidelines:\n- Focus only on the audio.\n- Infer tone before emotion.\n- Use timestamp tokens exactly as provided.\n- Follow the requested output format exactly.'

export TONE_TIMESTAMP_EMOTION_USER_PROMPT=$'Analyze the input audio and generate one structured annotation for emotion recognition.\n\nFirst determine the speaker’s tone, then output the final emotion label.\n\nOutput exactly in this format:\n[tone] <speakerX>: "tone description" from <|0.00|>s to <|0.25|>s,\n[emotion] emotion label.\n\nRequirements:\n- Use valid timestamp tokens such as <|0.00|>, <|0.25|>, <|0.50|>, and so on.\n- The emotion label must be the final affective interpretation of the audio.'

export SPEECH_TIMESTAMP_TONE_EMOTION_SYSTEM_PROMPT=$'You are an affective audio expert in emotion recognition.\n\nGuidelines:\n- Focus only on the audio.\n- Infer speech and tone before emotion.\n- Use timestamp tokens exactly as provided.\n- Follow the requested output format exactly.'

export SPEECH_TIMESTAMP_TONE_EMOTION_USER_PROMPT=$'Analyze the input audio and generate one structured annotation for emotion recognition.\n\nFirst determine the speaker’s speech and tone, then output the final emotion label.\n\nOutput exactly in this format:\n[speech] <speakerX>: "transcript" from <|0.00|>s to <|0.25|>s, [tone] tone description, [emotion] emotion label.\n\nRequirements:\n- Use valid timestamp tokens such as <|0.00|>, <|0.25|>, <|0.50|>, and so on.\n- The tone description must describe the speaker’s audible vocal characteristics.\n- The emotion label must be the final affective interpretation of the audio.'

export SPEECH_TIMESTAMP_SENTIMENT_EMOTION_SYSTEM_PROMPT=$'You are an affective audio expert in emotion recognition.\n\nGuidelines:\n- Focus only on the audio.\n- Infer speech before sentiment and emotion.\n- Use timestamp tokens exactly as provided.\n- Follow the requested output format exactly.'

export SPEECH_TIMESTAMP_SENTIMENT_EMOTION_USER_PROMPT=$'Analyze the input audio and generate one structured annotation for emotion recognition.\n\nFirst determine the speaker’s speech, then output the sentiment and final emotion label.\n\nOutput exactly in this format:\n[speech] <speakerX>: "transcript" from <|0.00|>s to <|0.25|>s, [sentiment] sentiment label, [emotion] emotion label.\n\nRequirements:\n- Use valid timestamp tokens such as <|0.00|>, <|0.25|>, <|0.50|>, and so on.\n- The emotion label sentiment label must be the final affective interpretation of the audio..'

srun singularity exec "$SIF" bash -c "
source $WORK/envs/qwen-audio-env/bin/activate
cd $CODE_DIR
python -m torch.distributed.run --standalone --nproc_per_node=8 train_mtag.py
"
