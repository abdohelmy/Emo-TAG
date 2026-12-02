"""Training for audio emotion training."""

import os
from pathlib import Path
import torch
from transformers import TrainingArguments, set_seed
from .collator import (
    QwenAudioCollator,
)
from .config import (
    AUDIO_PATH_MODE,
    AUGMENT_EDGE_AUDIO,
    AUTO_SCALE_MAX_NEW_TOKENS_FOR_CONCAT,
    BEST_CHECKPOINT_DIR,
    BEST_CHECKPOINT_METRIC,
    BEST_CHECKPOINT_MIN_DELTA,
    BEST_CHECKPOINT_MODE,
    BF16,
    CACHE_AUDIO_DIR,
    CACHE_EVAL_AUDIO_DIR,
    DATALOADER_NUM_WORKERS,
    DATALOADER_PIN_MEMORY,
    DDP_FIND_UNUSED_PARAMETERS,
    DELAY_LR_SCHEDULE_UNTIL_SINGLE_SPAN_WARMUP,
    EMOTION_ATTENTION_LOG_EVERY_N_STEPS,
    EMOTION_LOSS_WARMUP_EPOCHS,
    EMOTION_LOSS_WEIGHT,
    EMOTION_MULTI_SPAN_INITIAL_WEIGHT,
    EMOTION_SINGLE_SPAN_INITIAL_WEIGHT,
    EMPTY_CACHE_DURING_EVAL,
    END_TIMESTAMP_LOSS_WEIGHT,
    EVAL_CONFIG,
    EVAL_EVERY_N_STEPS,
    EVAL_FRAME_STEP,
    EVAL_MAX_NEW_TOKENS,
    EVAL_MAX_NEW_TOKENS_CAP,
    EVAL_MAX_SAMPLES_PER_DATASET,
    EVAL_PRINT_FIRST,
    FREEZE_MULTI_MODAL_PROJECTOR,
    GEN_TOKENS_PER_TARGET_SEGMENT,
    GRADIENT_ACCUMULATION_STEPS,
    LEARNING_RATE,
    LOGGING_STEPS,
    LOG_EMOTION_SOURCE_ATTENTION,
    LORA_PLACEMENT,
    LOSS_MODE,
    MAX_SECONDS,
    MAX_STEPS,
    MODALITY_MASK_PROBABILITY,
    MODALITY_MASK_START_EPOCH,
    MODALITY_MASK_TONE_AUDIO_PROBABILITY,
    MODALITY_MASK_TONE_ONLY_PROBABILITY,
    MODALITY_MASK_TONE_SPEECH_PROBABILITY,
    MODEL_ID,
    MULTI_SPAN_AUX_LOSS_DISABLED_EPOCHS,
    MULTI_SPAN_AUX_LOSS_RAMP_EPOCHS,
    NUM_TRAIN_EPOCHS,
    OUTPUT_DIR,
    PER_DEVICE_EVAL_BATCH_SIZE,
    PER_DEVICE_TRAIN_BATCH_SIZE,
    REPORT_TO,
    RUN_DEVSET_EVAL,
    RUN_INITIAL_EVAL,
    RUN_SINGLE_SPAN_TRAIN_EVAL,
    RUN_TRAIN_GENERATION,
    SAVE_BEST_CHECKPOINT,
    SAVE_STEPS,
    SEED,
    SFT_LOSS_WEIGHT,
    SINGLE_SPAN_DATASET_WARMUP_EPOCHS,
    SINGLE_SPAN_TRAIN_EVAL_EVERY_N_STEPS,
    SINGLE_SPAN_TRAIN_EVAL_MAX_NEW_TOKENS,
    SINGLE_SPAN_TRAIN_EVAL_MAX_NEW_TOKENS_CAP,
    SINGLE_SPAN_TRAIN_EVAL_MAX_SAMPLES,
    SINGLE_SPAN_TRAIN_EVAL_OUTPUT_DIR,
    SINGLE_SPAN_TRAIN_EVAL_PRINT_FIRST,
    SKIP_BAD_EVAL_SAMPLES,
    SPAN_EVAL_TOLERANCES,
    SPAN_TOLERANCE_MAX_FRACTION,
    SPAN_TOLERANCE_MIN_SEC,
    SR,
    START_TIMESTAMP_LOSS_WEIGHT,
    STRICT_EVAL_CONFIG,
    TARGET_MODE,
    TARGET_TEXT_FIELD,
    TIMESTAMP_DISTANCE_COEFF_ENABLED,
    TIMESTAMP_DISTANCE_COEFF_MAX,
    TIMESTAMP_DISTANCE_COEFF_MIN,
    TIMESTAMP_DISTANCE_COEFF_PIVOT_SEC,
    TIMESTAMP_DISTANCE_COEFF_WARMUP_EPOCHS,
    TIMESTAMP_LOSS_WARMUP_EPOCHS,
    TIMESTAMP_LOSS_WEIGHT,
    TIMESTAMP_MULTI_SPAN_INITIAL_WEIGHT,
    TRAIN_CONFIG,
    TRAIN_GEN_EVERY_N_STEPS,
    TRAIN_GEN_MAX_NEW_TOKENS,
    TRAIN_GEN_MAX_NEW_TOKENS_CAP,
    TRAIN_MULTI_MODAL_PROJECTOR,
    USE_4BIT,
    USE_EMOTION_LOSS,
    USE_SFT_LOSS,
    USE_TIMESTAMP_LOSS,
    WANDB_RUN_NAME,
    WORK,
)
from .datasets import (
    AudioJsonlDataset,
    SingleSpanTrainEvalDataset,
    load_eval_datasets,
)
from .distributed import (
    get_distributed_rank,
)
from .evaluation import (
    GenerateFromTrainCallback,
    JsonlGenerationEvalCallback,
)
from .models import (
    load_model_and_processor,
)
from .trainer import (
    DatasetWarmupCallback,
    WeightedSFTTrainer,
)

def main():
    # Seed before timestamp-row initialization and LoRA adapter creation.
    set_seed(SEED)

    Path(OUTPUT_DIR).mkdir(parents=True, exist_ok=True)
    Path(CACHE_AUDIO_DIR).mkdir(parents=True, exist_ok=True)
    Path(CACHE_EVAL_AUDIO_DIR).mkdir(parents=True, exist_ok=True)
    Path(SINGLE_SPAN_TRAIN_EVAL_OUTPUT_DIR).mkdir(parents=True, exist_ok=True)

    print("=" * 80)
    print("LUMI / distributed training configuration")
    print("=" * 80)
    print(f"WORK: {WORK}")
    print(f"TRAIN_CONFIG: {TRAIN_CONFIG}")
    print(f"EVAL_CONFIG: {EVAL_CONFIG}")
    print(f"OUTPUT_DIR: {OUTPUT_DIR}")
    print(f"CACHE_AUDIO_DIR: {CACHE_AUDIO_DIR}")
    print(f"CACHE_EVAL_AUDIO_DIR: {CACHE_EVAL_AUDIO_DIR}")
    print(f"RUN_DEVSET_EVAL: {RUN_DEVSET_EVAL}")
    print(f"RUN_INITIAL_EVAL: {RUN_INITIAL_EVAL}")
    print(f"PER_DEVICE_EVAL_BATCH_SIZE: {PER_DEVICE_EVAL_BATCH_SIZE}")
    print(f"EVAL_MAX_SAMPLES_PER_DATASET: {EVAL_MAX_SAMPLES_PER_DATASET}")
    print(f"EVAL_MAX_NEW_TOKENS: {EVAL_MAX_NEW_TOKENS}")
    print(f"EVAL_FRAME_STEP: {EVAL_FRAME_STEP}")
    print(f"SPAN_EVAL_TOLERANCES: {SPAN_EVAL_TOLERANCES}")
    print(f"SPAN_TOLERANCE_MAX_FRACTION: {SPAN_TOLERANCE_MAX_FRACTION}")
    print(f"SPAN_TOLERANCE_MIN_SEC: {SPAN_TOLERANCE_MIN_SEC}")
    print(f"TRAIN_GEN_MAX_NEW_TOKENS: {TRAIN_GEN_MAX_NEW_TOKENS}")
    print(f"RUN_SINGLE_SPAN_TRAIN_EVAL: {RUN_SINGLE_SPAN_TRAIN_EVAL}")
    print(f"SINGLE_SPAN_TRAIN_EVAL_EVERY_N_STEPS: {SINGLE_SPAN_TRAIN_EVAL_EVERY_N_STEPS}")
    print(f"SINGLE_SPAN_TRAIN_EVAL_MAX_SAMPLES: {SINGLE_SPAN_TRAIN_EVAL_MAX_SAMPLES}")
    print(f"SINGLE_SPAN_TRAIN_EVAL_MAX_NEW_TOKENS: {SINGLE_SPAN_TRAIN_EVAL_MAX_NEW_TOKENS}")
    print(f"SINGLE_SPAN_TRAIN_EVAL_MAX_NEW_TOKENS_CAP: {SINGLE_SPAN_TRAIN_EVAL_MAX_NEW_TOKENS_CAP}")
    print(f"SINGLE_SPAN_TRAIN_EVAL_OUTPUT_DIR: {SINGLE_SPAN_TRAIN_EVAL_OUTPUT_DIR}")
    print(f"AUTO_SCALE_MAX_NEW_TOKENS_FOR_CONCAT: {AUTO_SCALE_MAX_NEW_TOKENS_FOR_CONCAT}")
    print(f"GEN_TOKENS_PER_TARGET_SEGMENT: {GEN_TOKENS_PER_TARGET_SEGMENT}")
    print(f"EVAL_MAX_NEW_TOKENS_CAP: {EVAL_MAX_NEW_TOKENS_CAP}")
    print(f"TRAIN_GEN_MAX_NEW_TOKENS_CAP: {TRAIN_GEN_MAX_NEW_TOKENS_CAP}")
    print(f"SEED: {SEED}")
    print(f"NUM_TRAIN_EPOCHS: {NUM_TRAIN_EPOCHS}")
    print(f"MAX_STEPS: {MAX_STEPS}")
    print(f"TARGET_MODE: {TARGET_MODE}")
    print(f"LOSS_MODE: {LOSS_MODE}")
    print(f"USE_SFT_LOSS: {USE_SFT_LOSS}")
    print(f"USE_EMOTION_LOSS: {USE_EMOTION_LOSS}")
    print(f"USE_TIMESTAMP_LOSS: {USE_TIMESTAMP_LOSS}")
    if TARGET_MODE == "speech_emotion":
        print("ACTIVE_SYSTEM_PROMPT_ENV: SPEECH_EMOTION_SYSTEM_PROMPT")
        print("ACTIVE_USER_PROMPT_ENV: SPEECH_EMOTION_USER_PROMPT")
    elif TARGET_MODE == "speech_timestamp_emotion":
        print(
            "ACTIVE_SYSTEM_PROMPT_ENV: "
            "SPEECH_TIMESTAMP_EMOTION_SYSTEM_PROMPT"
        )
        print(
            "ACTIVE_USER_PROMPT_ENV: "
            "SPEECH_TIMESTAMP_EMOTION_USER_PROMPT"
        )
    elif TARGET_MODE == "speech_timestamp_sentiment_emotion":
        print(
            "ACTIVE_SYSTEM_PROMPT_ENV: "
            "SPEECH_TIMESTAMP_SENTIMENT_EMOTION_SYSTEM_PROMPT"
        )
        print(
            "ACTIVE_USER_PROMPT_ENV: "
            "SPEECH_TIMESTAMP_SENTIMENT_EMOTION_USER_PROMPT"
        )
    elif TARGET_MODE == "speech_timestamp_tone_emotion":
        print(
            "ACTIVE_SYSTEM_PROMPT_ENV: "
            "SPEECH_TIMESTAMP_TONE_EMOTION_SYSTEM_PROMPT"
        )
        print(
            "ACTIVE_USER_PROMPT_ENV: "
            "SPEECH_TIMESTAMP_TONE_EMOTION_USER_PROMPT"
        )
    elif TARGET_MODE == "tone_timestamp_emotion":
        print(
            "ACTIVE_SYSTEM_PROMPT_ENV: "
            "TONE_TIMESTAMP_EMOTION_SYSTEM_PROMPT"
        )
        print(
            "ACTIVE_USER_PROMPT_ENV: "
            "TONE_TIMESTAMP_EMOTION_USER_PROMPT"
        )
    else:
        print("ACTIVE_SYSTEM_PROMPT_ENV: TIMESTAMP_EMOTION_SYSTEM_PROMPT")
        print("ACTIVE_USER_PROMPT_ENV: TIMESTAMP_EMOTION_USER_PROMPT")
    print(f"TARGET_TEXT_FIELD: {TARGET_TEXT_FIELD}")
    print(f"AUDIO_PATH_MODE: {AUDIO_PATH_MODE}")
    print(f"AUGMENT_EDGE_AUDIO: {AUGMENT_EDGE_AUDIO}")
    print(f"RUN_TRAIN_GENERATION: {RUN_TRAIN_GENERATION}")
    print(f"SFT_LOSS_WEIGHT: {SFT_LOSS_WEIGHT}")
    print(f"TIMESTAMP_LOSS_WEIGHT fallback: {TIMESTAMP_LOSS_WEIGHT}")
    print(f"START_TIMESTAMP_LOSS_WEIGHT: {START_TIMESTAMP_LOSS_WEIGHT}")
    print(f"END_TIMESTAMP_LOSS_WEIGHT: {END_TIMESTAMP_LOSS_WEIGHT}")
    print(f"EMOTION_LOSS_WEIGHT: {EMOTION_LOSS_WEIGHT}")
    print(
        "AUXILIARY_LOSS_REDUCTION: "
        "mean_over_samples_of_within_sample_span_sum"
    )
    print(f"TIMESTAMP_DISTANCE_COEFF_ENABLED: {TIMESTAMP_DISTANCE_COEFF_ENABLED}")
    print(f"TIMESTAMP_DISTANCE_COEFF_WARMUP_EPOCHS: {TIMESTAMP_DISTANCE_COEFF_WARMUP_EPOCHS}")
    print(f"TIMESTAMP_DISTANCE_COEFF_PIVOT_SEC: {TIMESTAMP_DISTANCE_COEFF_PIVOT_SEC}")
    print(f"TIMESTAMP_DISTANCE_COEFF_MIN: {TIMESTAMP_DISTANCE_COEFF_MIN}")
    print(f"TIMESTAMP_DISTANCE_COEFF_MAX: {TIMESTAMP_DISTANCE_COEFF_MAX}")
    print(f"TIMESTAMP_LOSS_WARMUP_EPOCHS: {TIMESTAMP_LOSS_WARMUP_EPOCHS}")
    print(f"EMOTION_LOSS_WARMUP_EPOCHS: {EMOTION_LOSS_WARMUP_EPOCHS}")
    print(f"SINGLE_SPAN_DATASET_WARMUP_EPOCHS: {SINGLE_SPAN_DATASET_WARMUP_EPOCHS}")
    print(
        "EMOTION_SINGLE_SPAN_INITIAL_WEIGHT: "
        f"{EMOTION_SINGLE_SPAN_INITIAL_WEIGHT}"
    )
    print(
        "MULTI_SPAN_AUX_LOSS_DISABLED_EPOCHS: "
        f"{MULTI_SPAN_AUX_LOSS_DISABLED_EPOCHS}"
    )
    print(
        "MULTI_SPAN_AUX_LOSS_RAMP_EPOCHS: "
        f"{MULTI_SPAN_AUX_LOSS_RAMP_EPOCHS}"
    )
    print(
        "EMOTION_MULTI_SPAN_INITIAL_WEIGHT: "
        f"{EMOTION_MULTI_SPAN_INITIAL_WEIGHT}"
    )
    print(
        "TIMESTAMP_MULTI_SPAN_INITIAL_WEIGHT: "
        f"{TIMESTAMP_MULTI_SPAN_INITIAL_WEIGHT}"
    )
    print(
        "DELAY_LR_SCHEDULE_UNTIL_SINGLE_SPAN_WARMUP: "
        f"{DELAY_LR_SCHEDULE_UNTIL_SINGLE_SPAN_WARMUP}"
    )
    print(
        "LOG_EMOTION_SOURCE_ATTENTION: "
        f"{LOG_EMOTION_SOURCE_ATTENTION}"
    )
    print(
        "EMOTION_ATTENTION_LOG_EVERY_N_STEPS: "
        f"{EMOTION_ATTENTION_LOG_EVERY_N_STEPS}"
    )
    print(
        "MODALITY_MASK_PROBABILITY: "
        f"{MODALITY_MASK_PROBABILITY}"
    )
    print(
        "MODALITY_MASK_START_EPOCH: "
        f"{MODALITY_MASK_START_EPOCH}"
    )
    print(
        "MODALITY_MASK_TONE_ONLY_PROBABILITY: "
        f"{MODALITY_MASK_TONE_ONLY_PROBABILITY}"
    )
    print(
        "MODALITY_MASK_TONE_AUDIO_PROBABILITY: "
        f"{MODALITY_MASK_TONE_AUDIO_PROBABILITY}"
    )
    print(
        "MODALITY_MASK_TONE_SPEECH_PROBABILITY: "
        f"{MODALITY_MASK_TONE_SPEECH_PROBABILITY}"
    )
    print(f"SAVE_BEST_CHECKPOINT: {SAVE_BEST_CHECKPOINT}")
    print(f"BEST_CHECKPOINT_DIR: {BEST_CHECKPOINT_DIR}")
    print(f"BEST_CHECKPOINT_METRIC: {BEST_CHECKPOINT_METRIC}")
    print(f"BEST_CHECKPOINT_MODE: {BEST_CHECKPOINT_MODE}")
    print(f"BEST_CHECKPOINT_MIN_DELTA: {BEST_CHECKPOINT_MIN_DELTA}")
    print(f"EMPTY_CACHE_DURING_EVAL: {EMPTY_CACHE_DURING_EVAL}")
    print(f"STRICT_EVAL_CONFIG: {STRICT_EVAL_CONFIG}")
    print(f"SKIP_BAD_EVAL_SAMPLES: {SKIP_BAD_EVAL_SAMPLES}")
    print(f"TRAIN_MULTI_MODAL_PROJECTOR: {TRAIN_MULTI_MODAL_PROJECTOR}")
    print(f"FREEZE_MULTI_MODAL_PROJECTOR: {FREEZE_MULTI_MODAL_PROJECTOR}")
    print(f"LORA_PLACEMENT: {LORA_PLACEMENT}")
    print(f"DDP_FIND_UNUSED_PARAMETERS: {DDP_FIND_UNUSED_PARAMETERS}")
    print(f"USE_4BIT: {USE_4BIT}")
    print(f"BF16: {BF16}")
    print(f"torch.cuda.is_available(): {torch.cuda.is_available()}")
    print(f"torch.cuda.device_count(): {torch.cuda.device_count()}")
    print("=" * 80)

    train_dataset = AudioJsonlDataset(
        config_path=TRAIN_CONFIG,
        sr=SR,
        max_seconds=MAX_SECONDS,
        cache_dir=CACHE_AUDIO_DIR,
        augment_edge_audio=AUGMENT_EDGE_AUDIO,
        single_span_dataset_warmup_epochs=(
            SINGLE_SPAN_DATASET_WARMUP_EPOCHS
        ),
    )
    lr_schedule_delay_epochs = 0.0
    if (
        DELAY_LR_SCHEDULE_UNTIL_SINGLE_SPAN_WARMUP
        and train_dataset.single_span_indices
    ):
        lr_schedule_delay_epochs = min(
            SINGLE_SPAN_DATASET_WARMUP_EPOCHS,
            NUM_TRAIN_EPOCHS,
        )

    if RUN_DEVSET_EVAL:
        # Load the same eval datasets on every rank; each rank scores its own indices.
        eval_datasets = load_eval_datasets(
            config_path=EVAL_CONFIG,
            sr=SR,
            max_seconds=MAX_SECONDS,
            cache_dir=CACHE_EVAL_AUDIO_DIR,
            max_samples_per_dataset=EVAL_MAX_SAMPLES_PER_DATASET,
            strict_config=STRICT_EVAL_CONFIG,
            skip_bad_samples=SKIP_BAD_EVAL_SAMPLES,
        )
        if get_distributed_rank() == 0 and len(eval_datasets) == 0:
            print("[WARN] RUN_DEVSET_EVAL=true, but no valid eval datasets were loaded. Eval callback will still be registered safely.")
    else:
        eval_datasets = []
        if get_distributed_rank() == 0:
            print("Devset evaluation is disabled: skipping eval dataset loading and eval callback.")

    model, processor = load_model_and_processor(
        model_id=MODEL_ID,
        use_4bit=USE_4BIT,
        bf16=BF16,
    )

    collator = QwenAudioCollator(
        processor=processor,
        sr=SR,
        target_mode=TARGET_MODE,
    )

    args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        run_name=WANDB_RUN_NAME,

        num_train_epochs=NUM_TRAIN_EPOCHS,
        max_steps=MAX_STEPS,
        learning_rate=LEARNING_RATE,
        seed=SEED,
        data_seed=SEED,

        per_device_train_batch_size=PER_DEVICE_TRAIN_BATCH_SIZE,
        per_device_eval_batch_size=PER_DEVICE_EVAL_BATCH_SIZE,
        gradient_accumulation_steps=GRADIENT_ACCUMULATION_STEPS,

        logging_steps=LOGGING_STEPS,
        save_steps=SAVE_STEPS,
        save_total_limit=6,

        bf16=BF16,
        fp16=not BF16,

        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        remove_unused_columns=False,

        optim="paged_adamw_8bit" if USE_4BIT else "adamw_torch",
        warmup_ratio=0.03,
        lr_scheduler_type="cosine",

        dataloader_num_workers=DATALOADER_NUM_WORKERS,
        dataloader_pin_memory=DATALOADER_PIN_MEMORY,

        ddp_find_unused_parameters=DDP_FIND_UNUSED_PARAMETERS,
        save_on_each_node=False,
        log_on_each_node=False,

        report_to=REPORT_TO,
    )

    callbacks = [
        DatasetWarmupCallback(train_dataset=train_dataset),
    ]

    if RUN_TRAIN_GENERATION:
        callbacks.append(
            GenerateFromTrainCallback(
                processor=processor,
                dataset=train_dataset,
                collator=collator,
                num_samples=3,
                every_n_steps=TRAIN_GEN_EVERY_N_STEPS,
                max_new_tokens=TRAIN_GEN_MAX_NEW_TOKENS,
                max_new_tokens_cap=TRAIN_GEN_MAX_NEW_TOKENS_CAP,
                sr=SR,
            )
        )

    if RUN_SINGLE_SPAN_TRAIN_EVAL:
        single_span_train_eval_dataset = SingleSpanTrainEvalDataset(
            train_dataset=train_dataset,
            name="single-span-train",
            max_samples=SINGLE_SPAN_TRAIN_EVAL_MAX_SAMPLES,
        )

        if len(single_span_train_eval_dataset) == 0:
            if get_distributed_rank() == 0:
                print("[WARN] RUN_SINGLE_SPAN_TRAIN_EVAL=true, but no single-span training samples were found.")
        else:
            callbacks.append(
                JsonlGenerationEvalCallback(
                    processor=processor,
                    eval_datasets=[single_span_train_eval_dataset],
                    collator=collator,
                    every_n_steps=SINGLE_SPAN_TRAIN_EVAL_EVERY_N_STEPS,
                    max_samples_per_dataset=None,
                    max_new_tokens=SINGLE_SPAN_TRAIN_EVAL_MAX_NEW_TOKENS,
                    max_new_tokens_cap=SINGLE_SPAN_TRAIN_EVAL_MAX_NEW_TOKENS_CAP,
                    eval_batch_size=PER_DEVICE_EVAL_BATCH_SIZE,
                    sr=SR,
                    output_dir=Path(SINGLE_SPAN_TRAIN_EVAL_OUTPUT_DIR),
                    print_first=SINGLE_SPAN_TRAIN_EVAL_PRINT_FIRST,
                    run_initial_eval=False,
                    save_best_checkpoint=False,
                )
            )

    if RUN_DEVSET_EVAL and len(eval_datasets) > 0:
        callbacks.append(
            JsonlGenerationEvalCallback(
                processor=processor,
                eval_datasets=eval_datasets,
                collator=collator,
                every_n_steps=EVAL_EVERY_N_STEPS,
                max_samples_per_dataset=EVAL_MAX_SAMPLES_PER_DATASET,
                max_new_tokens=EVAL_MAX_NEW_TOKENS,
                max_new_tokens_cap=EVAL_MAX_NEW_TOKENS_CAP,
                eval_batch_size=PER_DEVICE_EVAL_BATCH_SIZE,
                sr=SR,
                output_dir=Path(OUTPUT_DIR) / "devset_eval",
                print_first=EVAL_PRINT_FIRST,
                run_initial_eval=False,
            )
        )

    trainer = WeightedSFTTrainer(
        model=model,
        args=args,
        train_dataset=train_dataset,
        data_collator=collator,
        callbacks=callbacks,
        use_sft_loss=USE_SFT_LOSS,
        use_timestamp_loss=USE_TIMESTAMP_LOSS,
        use_emotion_loss=USE_EMOTION_LOSS,
        sft_loss_weight=SFT_LOSS_WEIGHT,
        start_timestamp_loss_weight=START_TIMESTAMP_LOSS_WEIGHT,
        end_timestamp_loss_weight=END_TIMESTAMP_LOSS_WEIGHT,
        emotion_loss_weight=EMOTION_LOSS_WEIGHT,
        timestamp_distance_coeff_enabled=(
            TIMESTAMP_DISTANCE_COEFF_ENABLED
        ),
        timestamp_distance_coeff_warmup_epochs=(
            TIMESTAMP_DISTANCE_COEFF_WARMUP_EPOCHS
        ),
        timestamp_distance_coeff_pivot_sec=(
            TIMESTAMP_DISTANCE_COEFF_PIVOT_SEC
        ),
        timestamp_distance_coeff_min=TIMESTAMP_DISTANCE_COEFF_MIN,
        timestamp_distance_coeff_max=TIMESTAMP_DISTANCE_COEFF_MAX,
        timestamp_token_id_to_value=collator.timestamp_id_to_value,
        emotion_token_ids=collator.emotion_first_token_ids,
        timestamp_loss_warmup_epochs=TIMESTAMP_LOSS_WARMUP_EPOCHS,
        emotion_loss_warmup_epochs=EMOTION_LOSS_WARMUP_EPOCHS,
        single_span_dataset_warmup_epochs=(
            SINGLE_SPAN_DATASET_WARMUP_EPOCHS
        ),
        emotion_single_span_initial_weight=(
            EMOTION_SINGLE_SPAN_INITIAL_WEIGHT
        ),
        multi_span_aux_loss_disabled_epochs=(
            MULTI_SPAN_AUX_LOSS_DISABLED_EPOCHS
        ),
        multi_span_aux_loss_ramp_epochs=(
            MULTI_SPAN_AUX_LOSS_RAMP_EPOCHS
        ),
        emotion_multi_span_initial_weight=(
            EMOTION_MULTI_SPAN_INITIAL_WEIGHT
        ),
        timestamp_multi_span_initial_weight=(
            TIMESTAMP_MULTI_SPAN_INITIAL_WEIGHT
        ),
        lr_schedule_delay_epochs=lr_schedule_delay_epochs,
        log_emotion_source_attention=LOG_EMOTION_SOURCE_ATTENTION,
        emotion_attention_log_every_n_steps=(
            EMOTION_ATTENTION_LOG_EVERY_N_STEPS
        ),
        modality_mask_probability=MODALITY_MASK_PROBABILITY,
        modality_mask_start_epoch=MODALITY_MASK_START_EPOCH,
        modality_mask_tone_only_probability=(
            MODALITY_MASK_TONE_ONLY_PROBABILITY
        ),
        modality_mask_tone_audio_probability=(
            MODALITY_MASK_TONE_AUDIO_PROBABILITY
        ),
        modality_mask_tone_speech_probability=(
            MODALITY_MASK_TONE_SPEECH_PROBABILITY
        ),
    )

    checkpoint = os.getenv("CHECKPOINT")
    trainer.train(resume_from_checkpoint=checkpoint if checkpoint else None)

    trainer.save_model(OUTPUT_DIR)
    processor.save_pretrained(OUTPUT_DIR)

    print(f"Saved model to {OUTPUT_DIR}")
