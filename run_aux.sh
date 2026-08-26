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
#SBATCH --output=logs/%x-%j_Emo-Chrono-proj-mask-0.4-60-new-mafw.out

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

# Reproducibility.
export SEED=42

# LUMI/ROCm-safe defaults. Increase only after this runs reliably.
export USE_4BIT=false
export BF16=true
export PER_DEVICE_TRAIN_BATCH_SIZE=5
export GRADIENT_ACCUMULATION_STEPS=4
export DATALOADER_NUM_WORKERS=3
export DATALOADER_PIN_MEMORY=false
export GEN_TOKENS_PER_TARGET_SEGMENT=300

# Development-set evaluation.
export RUN_DEVSET_EVAL=true
export RUN_INITIAL_EVAL=false
export EVAL_MAX_SAMPLES_PER_DATASET=None
export EVAL_EVERY_N_STEPS=1000
export EVAL_PRINT_FIRST=3
export EVAL_MAX_NEW_TOKENS=1200
export EVAL_MAX_NEW_TOKENS_CAP=1200
export EMPTY_CACHE_DURING_EVAL=true
export STRICT_EVAL_CONFIG=false
export SKIP_BAD_EVAL_SAMPLES=true

# Periodic evaluation on single-span training samples.
export RUN_SINGLE_SPAN_TRAIN_EVAL=true
export SINGLE_SPAN_TRAIN_EVAL_EVERY_N_STEPS=5000
export SINGLE_SPAN_TRAIN_EVAL_MAX_SAMPLES=None
export SINGLE_SPAN_TRAIN_EVAL_MAX_NEW_TOKENS=600
export SINGLE_SPAN_TRAIN_EVAL_MAX_NEW_TOKENS_CAP=1000
export PER_DEVICE_EVAL_BATCH_SIZE=16
export DDP_FIND_UNUSED_PARAMETERS=true

export WANDB_PROJECT=LUMI_QWEN

# Keep these at WARN unless debugging a distributed hang.
export NCCL_DEBUG=WARN
export TORCH_DISTRIBUTED_DEBUG=DETAIL


# Enable the revised argmax-based timestamp-distance policy from epoch 20.
export TIMESTAMP_DISTANCE_COEFF_PIVOT_SEC=0.75
export TIMESTAMP_DISTANCE_COEFF_MIN=1.0
export TIMESTAMP_DISTANCE_COEFF_MAX=4.0

export NUM_TRAIN_EPOCHS=60 #60

####### Experiments parameters
export WANDB_RUN_NAME=Emo-Chrono-proj-mask-0.4-60-new-mafw
export OUTPUT_DIR=$WORK/checkpoints/Emo-Chrono-proj-mask-0.4-60-new-mafw
export TRAIN_MULTI_MODAL_PROJECTOR=true
export TIMESTAMP_DISTANCE_COEFF_ENABLED=true #true
export SINGLE_SPAN_DATASET_WARMUP_EPOCHS=13 #13
export EMOTION_LOSS_WARMUP_EPOCHS=0 #0
export TIMESTAMP_LOSS_WARMUP_EPOCHS=0 #0
export TIMESTAMP_DISTANCE_COEFF_WARMUP_EPOCHS=15
export SFT_LOSS_WEIGHT=1.0
export EMOTION_LOSS_WEIGHT=1.5
export START_TIMESTAMP_LOSS_WEIGHT=0.25
export END_TIMESTAMP_LOSS_WEIGHT=0.25
export LEARNING_RATE=1e-4

# export TONE_MASK_PROBABILITY=0.0
# export TONE_MASK_START_EPOCH=100

export LORA_PLACEMENT=llm_audio_encoder
# export LORA_PLACEMENT=llm_only

export MODALITY_MASK_START_EPOCH=3.0 #2?

export MODALITY_MASK_PROBABILITY=0.40
export MODALITY_MASK_TONE_ONLY_PROBABILITY=0.60
export MODALITY_MASK_TONE_AUDIO_PROBABILITY=0.1
export MODALITY_MASK_TONE_SPEECH_PROBABILITY=0.30
# export CHECKPOINT="/scratch/project_465002706/abdelram/checkpoints/Emo-Chrono-lora-emov_new-proj_ordered-overlap-0.4mask-cont/checkpoint-11000"

srun singularity exec "$SIF" bash -c "
source $WORK/envs/qwen-audio-env/bin/activate
cd $CODE_DIR
python -m torch.distributed.run --standalone --nproc_per_node=8 Emo_auxilaries.py

"

# CUDA_VISIBLE_DEVICES=0 python  qwen_triple_loss_multiple.py
# python -m torch.distributed.run --standalone --nproc_per_node=8 qwen_triple_loss_multiple.py
# export NON_VANILLA_SYSTEM_PROMPT=$'You are an affective audio expert in emotion recognition.\n\nGuidelines:\n- Focus only on the audio.\n- Infer tone and speech before emotion.\n- Describe tone using audible cues such as pitch, loudness, speaking rate, pauses, hesitation, tension, shakiness, breathiness, emphasis, sighing, confidence, uncertainty, or sarcasm when clearly supported.\n- Use the acoustic evidence to support the emotion label.\n- Do not invent details that are not supported by the audio.\n- Use timestamp tokens exactly as provided.\n- Follow the requested output format exactly.'
# python -m torch.distributed.run --standalone --nproc_per_node=8 Emo_chrono_temp.py
# python -m torch.distributed.run --standalone --nproc_per_node=8 Emo_Chrono.py
# python -m torch.distributed.run --standalone --nproc_per_node=8 Emochrono_triple_mask.py
# python -m torch.distributed.run --standalone --nproc_per_node=8 Emo_chrono_temp.py

# python -m torch.distributed.run --standalone --nproc_per_node=8 Emo-chrono_final.py

# export VANILLA_SYSTEM_PROMPT=$'You are an affective audio expert in emotion recognition.\n\nGuidelines:\n- Focus only on the audio.\n- Use timestamp tokens exactly as provided.\n- Follow the requested output format exactly.'

# export VANILLA_USER_PROMPT=$'Analyze the input audio and generate one structured annotation for emotion recognition.\n\nOutput exactly in this format:\nFrom <|0.00|>s to <|0.25|>s, [emotion] emotion label.\n\nRequirements:\n- Use valid timestamp tokens such as <|0.00|>, <|0.25|>, <|0.50|>, and so on.\n- The emotion label must be the final affective interpretation of the audio.'

# export NON_VANILLA_USER_PROMPT=$'Analyze the input audio and generate one structured annotation for emotion recognition.\n\nFirst determine the speaker’s vocal tone and delivery from the audio, then output the final emotion label.\n\nOutput exactly in this format:\n[speech] <speakerX>: "transcript" from <|0.00|>s to <|0.25|>s,\n[tone] tone description, [emotion] emotion label.\n\nRequirements:\n- Use valid timestamp tokens such as <|0.00|>, <|0.25|>, <|0.50|>, and so on.\n- The emotion label must be the final affective interpretation of the audio.'

# export EVAL_BATCH_SIZE=8






# export PROJECT=project_465002706
# export WORK=/scratch/$PROJECT/$USER
# export CODE_DIR=${CODE_DIR:-$WORK/code/emote}
# mkdir -p "$WORK"/{code,data,logs,checkpoints,hf_cache,wandb,pip_cache,tmp,cached_audio,cached_eval_audio}

# # Paste the exact container path that passed your smoke test.
# export SIF="/appl/local/laifs/containers/lumi-multitorch-u24r64f21m43t29-20260124_092648/lumi-multitorch-full-u24r64f21m43t29-20260124_092648.sif"

# module purge
# module use /appl/local/laifs/modules
# module load lumi-aif-singularity-bindings

# export HF_HOME=$WORK/hf_cache
# export TRANSFORMERS_CACHE=$WORK/hf_cache
# export HF_DATASETS_CACHE=$WORK/hf_cache/datasets
# export WANDB_DIR=$WORK/wandb
# export PIP_CACHE_DIR=$WORK/pip_cache
# export TMPDIR=$WORK/tmp
# export PYTHONUNBUFFERED=1
# export WANDB_API_KEY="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"

# # Helps with allocator fragmentation on ROCm/HIP too; PyTorch still uses CUDA in the env var name.
# export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# # Update CODE_DIR if your files are in $WORK/code rather than $WORK/code/emote.
# export TRAIN_CONFIG=$CODE_DIR/train_datasets.json
# export EVAL_CONFIG=$CODE_DIR/eval_datasets.json
# export CACHE_AUDIO_DIR=$WORK/cached_audio
# export CACHE_EVAL_AUDIO_DIR=$WORK/cached_eval_audio

# # Reproducibility.
# export SEED=42

# # LUMI/ROCm-safe defaults. Increase only after this runs reliably.
# export USE_4BIT=false
# export BF16=true
# export PER_DEVICE_TRAIN_BATCH_SIZE=6
# export GRADIENT_ACCUMULATION_STEPS=4
# export DATALOADER_NUM_WORKERS=3
# export DATALOADER_PIN_MEMORY=false
# export GEN_TOKENS_PER_TARGET_SEGMENT=300

# # Development-set evaluation.
# export RUN_DEVSET_EVAL=true
# export RUN_INITIAL_EVAL=false
# export EVAL_MAX_SAMPLES_PER_DATASET=None
# export EVAL_EVERY_N_STEPS=1000
# export EVAL_PRINT_FIRST=3
# export EVAL_MAX_NEW_TOKENS=1200
# export EVAL_MAX_NEW_TOKENS_CAP=1200
# export EMPTY_CACHE_DURING_EVAL=true
# export STRICT_EVAL_CONFIG=false
# export SKIP_BAD_EVAL_SAMPLES=true

# # Periodic evaluation on single-span training samples.
# export RUN_SINGLE_SPAN_TRAIN_EVAL=true
# export SINGLE_SPAN_TRAIN_EVAL_EVERY_N_STEPS=5000
# export SINGLE_SPAN_TRAIN_EVAL_MAX_SAMPLES=None
# export SINGLE_SPAN_TRAIN_EVAL_MAX_NEW_TOKENS=600
# export SINGLE_SPAN_TRAIN_EVAL_MAX_NEW_TOKENS_CAP=1000
# export PER_DEVICE_EVAL_BATCH_SIZE=12
# export DDP_FIND_UNUSED_PARAMETERS=true

# export WANDB_PROJECT=LUMI_QWEN

# # Keep these at WARN unless debugging a distributed hang.
# export NCCL_DEBUG=WARN
# export TORCH_DISTRIBUTED_DEBUG=DETAIL


# # Enable the revised argmax-based timestamp-distance policy from epoch 20.
# export TIMESTAMP_DISTANCE_COEFF_PIVOT_SEC=1.00
# export TIMESTAMP_DISTANCE_COEFF_MIN=0.25
# export TIMESTAMP_DISTANCE_COEFF_MAX=3.0

# export NUM_TRAIN_EPOCHS=100 #50

# ####### Experiments parameters
# export WANDB_RUN_NAME=Emo-Chrono-proj-default_MAFDEF
# export OUTPUT_DIR=$WORK/checkpoints/Emo-Chrono-proj-default_MAFDEF
# export TRAIN_MULTI_MODAL_PROJECTOR=true
# export TIMESTAMP_DISTANCE_COEFF_ENABLED=false #true
# export SINGLE_SPAN_DATASET_WARMUP_EPOCHS=15 #13
# export EMOTION_LOSS_WARMUP_EPOCHS=100 #7
# export TIMESTAMP_LOSS_WARMUP_EPOCHS=100 #15
# export TIMESTAMP_DISTANCE_COEFF_WARMUP_EPOCHS=100
# export SFT_LOSS_WEIGHT=1.0
# export EMOTION_LOSS_WEIGHT=0.0
# export START_TIMESTAMP_LOSS_WEIGHT=0.0
# export END_TIMESTAMP_LOSS_WEIGHT=0.0
# export LEARNING_RATE=1e-4

# # export TONE_MASK_PROBABILITY=0.0
# # export TONE_MASK_START_EPOCH=100

# export LORA_PLACEMENT=llm_audio_encoder
# # export LORA_PLACEMENT=llm_only

# export MODALITY_MASK_START_EPOCH=100.0 #7

# export MODALITY_MASK_PROBABILITY=0.00
# export MODALITY_MASK_TONE_ONLY_PROBABILITY=0.60
# export MODALITY_MASK_TONE_AUDIO_PROBABILITY=0.1
# export MODALITY_MASK_TONE_SPEECH_PROBABILITY=0.30
# # export CHECKPOINT="/scratch/project_465002706/abdelram/checkpoints/Emo-Chrono-lora-emov_new-proj_ordered-overlap-0.4mask-cont/checkpoint-11000"

# srun singularity exec "$SIF" bash -c "
# source $WORK/envs/qwen-audio-env/bin/activate
# cd $CODE_DIR
# python -m torch.distributed.run --standalone --nproc_per_node=8 Emo-chrono_final.py

# "

# # CUDA_VISIBLE_DEVICES=0 python  qwen_triple_loss_multiple.py
# # python -m torch.distributed.run --standalone --nproc_per_node=8 qwen_triple_loss_multiple.py
# # export NON_VANILLA_SYSTEM_PROMPT=$'You are an affective audio expert in emotion recognition.\n\nGuidelines:\n- Focus only on the audio.\n- Infer tone and speech before emotion.\n- Describe tone using audible cues such as pitch, loudness, speaking rate, pauses, hesitation, tension, shakiness, breathiness, emphasis, sighing, confidence, uncertainty, or sarcasm when clearly supported.\n- Use the acoustic evidence to support the emotion label.\n- Do not invent details that are not supported by the audio.\n- Use timestamp tokens exactly as provided.\n- Follow the requested output format exactly.'
# # python -m torch.distributed.run --standalone --nproc_per_node=8 Emo_chrono_temp.py
# # python -m torch.distributed.run --standalone --nproc_per_node=8 Emo_Chrono.py
# # python -m torch.distributed.run --standalone --nproc_per_node=8 Emochrono_triple_mask.py
# # python -m torch.distributed.run --standalone --nproc_per_node=8 Emo_chrono_temp.py

# # python -m torch.distributed.run --standalone --nproc_per_node=8 Emo-chrono_final.py

# # export VANILLA_SYSTEM_PROMPT=$'You are an affective audio expert in emotion recognition.\n\nGuidelines:\n- Focus only on the audio.\n- Use timestamp tokens exactly as provided.\n- Follow the requested output format exactly.'

# # export VANILLA_USER_PROMPT=$'Analyze the input audio and generate one structured annotation for emotion recognition.\n\nOutput exactly in this format:\nFrom <|0.00|>s to <|0.25|>s, [emotion] emotion label.\n\nRequirements:\n- Use valid timestamp tokens such as <|0.00|>, <|0.25|>, <|0.50|>, and so on.\n- The emotion label must be the final affective interpretation of the audio.'

# # export NON_VANILLA_USER_PROMPT=$'Analyze the input audio and generate one structured annotation for emotion recognition.\n\nFirst determine the speaker’s vocal tone and delivery from the audio, then output the final emotion label.\n\nOutput exactly in this format:\n[speech] <speakerX>: "transcript" from <|0.00|>s to <|0.25|>s,\n[tone] tone description, [emotion] emotion label.\n\nRequirements:\n- Use valid timestamp tokens such as <|0.00|>, <|0.25|>, <|0.50|>, and so on.\n- The emotion label must be the final affective interpretation of the audio.'

# # export EVAL_BATCH_SIZE=8






