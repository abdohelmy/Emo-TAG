#!/bin/bash
#SBATCH --job-name=tp-multiple
#SBATCH --account=project_465002706
#SBATCH --partition=standard-g
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:8
#SBATCH --cpus-per-task=56
#SBATCH --mem=480G
#SBATCH --time=47:00:00
#SBATCH --output=logs/%x-%j_speech_timestamp_emotion_vanilla_triple.out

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
export GEN_TOKENS_PER_TARGET_SEGMENT=300
export TRAIN_GEN_MAX_NEW_TOKENS_CAP=1000
# Eval is enabled, but conservative and DDP-safe.
export RUN_DEVSET_EVAL=true
export RUN_INITIAL_EVAL=true
export EVAL_MAX_SAMPLES_PER_DATASET=None
export EVAL_EVERY_N_STEPS=500
export EVAL_PRINT_FIRST=3
export EVAL_MAX_NEW_TOKENS=1200
export EMPTY_CACHE_DURING_EVAL=true
export STRICT_EVAL_CONFIG=false
export SKIP_BAD_EVAL_SAMPLES=true
export TRAIN_MULTI_MODAL_PROJECTOR=true
export FREEZE_MULTI_MODAL_PROJECTOR=false
export DDP_FIND_UNUSED_PARAMETERS=true
# Disable train-generation samples during debugging; eval already does generation.
export TRAIN_GEN_EVERY_N_STEPS=100000000
export TRAIN_GEN_MAX_NEW_TOKENS=600

export WANDB_PROJECT=LUMI_QWEN
export WANDB_RUN_NAME=speech_timestamp_emotion_vanilla_triple
export OUTPUT_DIR=$WORK/checkpoints/speech_timestamp_emotion_vanilla_triple

# Keep these at WARN unless debugging a distributed hang.
export NCCL_DEBUG=WARN
export TORCH_DISTRIBUTED_DEBUG=DETAIL

export NUM_TRAIN_EPOCHS=100

export SFT_LOSS_WEIGHT=1.0
export TIMESTAMP_LOSS_WEIGHT=2.0
export EMOTION_LOSS_WEIGHT=2.0

export START_TIMESTAMP_LOSS_WEIGHT=2.0
export END_TIMESTAMP_LOSS_WEIGHT=2.0



export TIMESTAMP_DISTANCE_COEFF_ENABLED=true
export TIMESTAMP_DISTANCE_COEFF_WARMUP_EPOCHS=40
export TIMESTAMP_DISTANCE_COEFF_PIVOT_SEC=0.25
export TIMESTAMP_DISTANCE_COEFF_MIN=0.25
export TIMESTAMP_DISTANCE_COEFF_MAX=3.0
# Loss warmup:
# first N epochs use vanilla SFT only, then switch to triple loss
export VANILLA_SFT_WARMUP_EPOCHS=35

# Dataset warmup:
# first N epochs train only on single-span samples,
# then switch to full one/two/three/four-span mixture
export SINGLE_SPAN_DATASET_WARMUP_EPOCHS=100

# 1) Target format
# export TARGET_MODE=full
# or
export TARGET_MODE=speech_timestamp_emotion
# or
# export TARGET_MODE=timestamp_emotion

export SYSTEM_PROMPT_OVERRIDE=$'You are an affective audio expert in emotion recognition.\n\nGuidelines:\n- Focus only on the audio.\n- Infer tone and speech before emotion.\n- Describe tone using audible cues such as pitch, loudness, speaking rate, pauses, hesitation, tension, shakiness, breathiness, emphasis, sighing, confidence, uncertainty, or sarcasm when clearly supported.\n- Use the acoustic evidence to support the emotion label.\n- Do not invent details that are not supported by the audio.\n- Use timestamp tokens exactly as provided.\n- Follow the requested output format exactly.'


# export SYSTEM_PROMPT_OVERRIDE=$'You are an affective audio expert in emotion recognition.\n\nGuidelines:\n- Focus only on the audio.\n- Use timestamp tokens exactly as provided.\n- Follow the requested output format exactly.'

# export USER_PROMPT_OVERRIDE=$'Analyze the input audio and generate one structured annotation for emotion recognition.\n\nOutput exactly in this format:\nFrom <|0.00|>s to <|0.25|>s, [emotion] emotion label.\n\nRequirements:\n- Use valid timestamp tokens such as <|0.00|>, <|0.25|>, <|0.50|>, and so on.\n- The emotion label must be the final affective interpretation of the audio.'

export USER_PROMPT_OVERRIDE=$'Analyze the input audio and generate one structured annotation for emotion recognition.\n\nFirst determine the speaker’s vocal tone and delivery from the audio, then output the final emotion label.\n\nOutput exactly in this format:\n[speech] <speakerX>: "transcript" from <|0.00|>s to <|0.25|>s,\n[tone] tone description, [emotion] emotion label.\n\nRequirements:\n- Use valid timestamp tokens such as <|0.00|>, <|0.25|>, <|0.50|>, and so on.\n- The emotion label must be the final affective interpretation of the audio.'
export TARGET_TEXT_FIELD=target_text
# or
# export TARGET_TEXT_FIELD=alternative_original_timeline_target

export AUDIO_PATH_MODE=json_audio_path
# export AUDIO_PATH_MODE=original_audio_path
export CHECKPOINT="/scratch/project_465002706/abdelram/checkpoints/timestamp_emotion_vanilla_triple/checkpoint-18000"

srun singularity exec "$SIF" bash -c "
source $WORK/envs/qwen-audio-env/bin/activate
cd $CODE_DIR
python -m torch.distributed.run --standalone --nproc_per_node=8 ablation_training.py
"
# python -m torch.distributed.run --standalone --nproc_per_node=8 qwen_triple_loss_multiple.py