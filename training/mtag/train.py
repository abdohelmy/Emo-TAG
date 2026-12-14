"""Assemble the M-TAG datasets, model, callbacks, and training loop."""

import os
from pathlib import Path

import torch
from transformers import TrainingArguments, set_seed

from . import config
from .collator import QwenAudioCollator
from .datasets import AudioJsonlDataset, SingleSpanTrainEvalDataset, load_eval_datasets
from .distributed import get_distributed_rank
from .evaluation import GenerateFromTrainCallback, JsonlGenerationEvalCallback
from .models import load_model_and_processor
from .trainer import DatasetWarmupCallback, WeightedSFTTrainer


def _print_training_config():
    print("=" * 80)
    print("M-TAG training configuration")
    print("=" * 80)
    for name in (
        "WORK", "MODEL_ID", "LEARNING_RATE", "PER_DEVICE_TRAIN_BATCH_SIZE",
        "GRADIENT_ACCUMULATION_STEPS", "TRAIN_CONFIG", "EVAL_CONFIG", "OUTPUT_DIR",
        "CACHE_AUDIO_DIR", "CACHE_EVAL_AUDIO_DIR", "RUN_DEVSET_EVAL", "RUN_INITIAL_EVAL",
        "PER_DEVICE_EVAL_BATCH_SIZE", "EVAL_MAX_SAMPLES_PER_DATASET", "EVAL_MAX_NEW_TOKENS",
        "EVAL_FRAME_STEP", "SPAN_EVAL_TOLERANCES", "SPAN_TOLERANCE_MAX_FRACTION",
        "SPAN_TOLERANCE_MIN_SEC", "TRAIN_GEN_MAX_NEW_TOKENS", "RUN_SINGLE_SPAN_TRAIN_EVAL",
        "SINGLE_SPAN_TRAIN_EVAL_EVERY_N_STEPS", "SINGLE_SPAN_TRAIN_EVAL_MAX_SAMPLES",
        "SINGLE_SPAN_TRAIN_EVAL_MAX_NEW_TOKENS", "SINGLE_SPAN_TRAIN_EVAL_MAX_NEW_TOKENS_CAP",
        "SINGLE_SPAN_TRAIN_EVAL_OUTPUT_DIR", "AUTO_SCALE_MAX_NEW_TOKENS_FOR_CONCAT",
        "GEN_TOKENS_PER_TARGET_SEGMENT", "EVAL_MAX_NEW_TOKENS_CAP",
        "TRAIN_GEN_MAX_NEW_TOKENS_CAP", "SEED", "NUM_TRAIN_EPOCHS", "MAX_STEPS", "TARGET_MODE",
        "LOSS_MODE", "USE_SFT_LOSS", "USE_EMOTION_LOSS", "USE_TIMESTAMP_LOSS",
        "TARGET_TEXT_FIELD", "AUDIO_PATH_MODE", "AUGMENT_EDGE_AUDIO", "RUN_TRAIN_GENERATION",
        "SFT_LOSS_WEIGHT", "TIMESTAMP_LOSS_WEIGHT", "START_TIMESTAMP_LOSS_WEIGHT",
        "END_TIMESTAMP_LOSS_WEIGHT", "EMOTION_LOSS_WEIGHT", "TIMESTAMP_DISTANCE_COEFF_ENABLED",
        "TIMESTAMP_DISTANCE_COEFF_WARMUP_EPOCHS", "TIMESTAMP_DISTANCE_COEFF_PIVOT_SEC",
        "TIMESTAMP_DISTANCE_COEFF_MIN", "TIMESTAMP_DISTANCE_COEFF_MAX",
        "TIMESTAMP_LOSS_WARMUP_EPOCHS", "EMOTION_LOSS_WARMUP_EPOCHS",
        "SINGLE_SPAN_DATASET_WARMUP_EPOCHS", "EMOTION_SINGLE_SPAN_INITIAL_WEIGHT",
        "MULTI_SPAN_AUX_LOSS_DISABLED_EPOCHS", "MULTI_SPAN_AUX_LOSS_RAMP_EPOCHS",
        "EMOTION_MULTI_SPAN_INITIAL_WEIGHT", "TIMESTAMP_MULTI_SPAN_INITIAL_WEIGHT",
        "DELAY_LR_SCHEDULE_UNTIL_SINGLE_SPAN_WARMUP", "LOG_EMOTION_SOURCE_ATTENTION",
        "EMOTION_ATTENTION_LOG_EVERY_N_STEPS", "MODALITY_MASK_PROBABILITY",
        "MODALITY_MASK_START_EPOCH", "MODALITY_MASK_TONE_ONLY_PROBABILITY",
        "MODALITY_MASK_TONE_AUDIO_PROBABILITY", "MODALITY_MASK_TONE_SPEECH_PROBABILITY",
        "SAVE_BEST_CHECKPOINT", "BEST_CHECKPOINT_DIR", "BEST_CHECKPOINT_METRIC",
        "BEST_CHECKPOINT_MODE", "BEST_CHECKPOINT_MIN_DELTA", "EMPTY_CACHE_DURING_EVAL",
        "STRICT_EVAL_CONFIG", "SKIP_BAD_EVAL_SAMPLES", "TRAIN_MULTI_MODAL_PROJECTOR",
        "FREEZE_MULTI_MODAL_PROJECTOR", "LORA_PLACEMENT", "DDP_FIND_UNUSED_PARAMETERS",
        "USE_4BIT", "BF16",
    ):
        print(f"{name}: {getattr(config, name)}")
    prefix = config.TARGET_MODE.upper()
    print(f"ACTIVE_SYSTEM_PROMPT_ENV: {prefix}_SYSTEM_PROMPT")
    print(f"ACTIVE_USER_PROMPT_ENV: {prefix}_USER_PROMPT")
    print("AUXILIARY_LOSS_REDUCTION: mean_over_samples_of_within_sample_span_sum")
    print(f"torch.cuda.is_available(): {torch.cuda.is_available()}")
    print(f"torch.cuda.device_count(): {torch.cuda.device_count()}")
    print("=" * 80)


def _load_datasets():
    train_dataset = AudioJsonlDataset(
        config_path=config.TRAIN_CONFIG,
        sr=config.SR,
        max_seconds=config.MAX_SECONDS,
        cache_dir=config.CACHE_AUDIO_DIR,
        augment_edge_audio=config.AUGMENT_EDGE_AUDIO,
        single_span_dataset_warmup_epochs=config.SINGLE_SPAN_DATASET_WARMUP_EPOCHS,
    )
    lr_schedule_delay_epochs = 0.0
    if (
        config.DELAY_LR_SCHEDULE_UNTIL_SINGLE_SPAN_WARMUP
        and train_dataset.single_span_indices
    ):
        lr_schedule_delay_epochs = min(
            config.SINGLE_SPAN_DATASET_WARMUP_EPOCHS,
            config.NUM_TRAIN_EPOCHS,
        )

    if config.RUN_DEVSET_EVAL:
        # Load the same eval datasets on every rank; each rank scores its own indices.
        eval_datasets = load_eval_datasets(
            config_path=config.EVAL_CONFIG,
            sr=config.SR,
            max_seconds=config.MAX_SECONDS,
            cache_dir=config.CACHE_EVAL_AUDIO_DIR,
            max_samples_per_dataset=config.EVAL_MAX_SAMPLES_PER_DATASET,
            strict_config=config.STRICT_EVAL_CONFIG,
            skip_bad_samples=config.SKIP_BAD_EVAL_SAMPLES,
        )
        if get_distributed_rank() == 0 and not eval_datasets:
            print("[WARN] No valid dev datasets were loaded. Skipping dev evaluation.")
    else:
        eval_datasets = []
        if get_distributed_rank() == 0:
            print("Dev evaluation is disabled.")

    return train_dataset, eval_datasets, lr_schedule_delay_epochs


def _training_arguments():
    return TrainingArguments(
        output_dir=config.OUTPUT_DIR,
        run_name=config.WANDB_RUN_NAME,

        num_train_epochs=config.NUM_TRAIN_EPOCHS,
        max_steps=config.MAX_STEPS,
        learning_rate=config.LEARNING_RATE,
        seed=config.SEED,
        data_seed=config.SEED,

        per_device_train_batch_size=config.PER_DEVICE_TRAIN_BATCH_SIZE,
        per_device_eval_batch_size=config.PER_DEVICE_EVAL_BATCH_SIZE,
        gradient_accumulation_steps=config.GRADIENT_ACCUMULATION_STEPS,

        logging_steps=config.LOGGING_STEPS,
        save_steps=config.SAVE_STEPS,
        save_total_limit=6,

        bf16=config.BF16,
        fp16=not config.BF16,

        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        remove_unused_columns=False,

        optim="paged_adamw_8bit" if config.USE_4BIT else "adamw_torch",
        warmup_ratio=0.03,
        lr_scheduler_type="cosine",

        dataloader_num_workers=config.DATALOADER_NUM_WORKERS,
        dataloader_pin_memory=config.DATALOADER_PIN_MEMORY,

        ddp_find_unused_parameters=config.DDP_FIND_UNUSED_PARAMETERS,
        save_on_each_node=False,
        log_on_each_node=False,

        report_to=config.REPORT_TO,
    )


def _build_callbacks(train_dataset, eval_datasets, processor, collator):
    callbacks = [
        DatasetWarmupCallback(train_dataset=train_dataset),
    ]

    if config.RUN_TRAIN_GENERATION:
        callbacks.append(
            GenerateFromTrainCallback(
                processor=processor,
                dataset=train_dataset,
                collator=collator,
                num_samples=3,
                every_n_steps=config.TRAIN_GEN_EVERY_N_STEPS,
                max_new_tokens=config.TRAIN_GEN_MAX_NEW_TOKENS,
                max_new_tokens_cap=config.TRAIN_GEN_MAX_NEW_TOKENS_CAP,
                sr=config.SR,
            )
        )

    if config.RUN_SINGLE_SPAN_TRAIN_EVAL:
        single_span_train_eval_dataset = SingleSpanTrainEvalDataset(
            train_dataset=train_dataset,
            name="single-span-train",
            max_samples=config.SINGLE_SPAN_TRAIN_EVAL_MAX_SAMPLES,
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
                    every_n_steps=config.SINGLE_SPAN_TRAIN_EVAL_EVERY_N_STEPS,
                    max_samples_per_dataset=None,
                    max_new_tokens=config.SINGLE_SPAN_TRAIN_EVAL_MAX_NEW_TOKENS,
                    max_new_tokens_cap=config.SINGLE_SPAN_TRAIN_EVAL_MAX_NEW_TOKENS_CAP,
                    eval_batch_size=config.PER_DEVICE_EVAL_BATCH_SIZE,
                    sr=config.SR,
                    output_dir=Path(config.SINGLE_SPAN_TRAIN_EVAL_OUTPUT_DIR),
                    print_first=config.SINGLE_SPAN_TRAIN_EVAL_PRINT_FIRST,
                    run_initial_eval=False,
                    save_best_checkpoint=False,
                )
            )

    if config.RUN_DEVSET_EVAL and eval_datasets:
        callbacks.append(
            JsonlGenerationEvalCallback(
                processor=processor,
                eval_datasets=eval_datasets,
                collator=collator,
                every_n_steps=config.EVAL_EVERY_N_STEPS,
                max_samples_per_dataset=config.EVAL_MAX_SAMPLES_PER_DATASET,
                max_new_tokens=config.EVAL_MAX_NEW_TOKENS,
                max_new_tokens_cap=config.EVAL_MAX_NEW_TOKENS_CAP,
                eval_batch_size=config.PER_DEVICE_EVAL_BATCH_SIZE,
                sr=config.SR,
                output_dir=Path(config.OUTPUT_DIR) / "devset_eval",
                print_first=config.EVAL_PRINT_FIRST,
                run_initial_eval=config.RUN_INITIAL_EVAL,
            )
        )

    return callbacks


def main():
    # Seed before timestamp-row initialization and LoRA adapter creation.
    set_seed(config.SEED)

    Path(config.OUTPUT_DIR).mkdir(parents=True, exist_ok=True)
    Path(config.CACHE_AUDIO_DIR).mkdir(parents=True, exist_ok=True)
    Path(config.CACHE_EVAL_AUDIO_DIR).mkdir(parents=True, exist_ok=True)
    Path(config.SINGLE_SPAN_TRAIN_EVAL_OUTPUT_DIR).mkdir(parents=True, exist_ok=True)

    if get_distributed_rank() == 0:
        _print_training_config()

    train_dataset, eval_datasets, lr_schedule_delay_epochs = _load_datasets()
    model, processor = load_model_and_processor(
        model_id=config.MODEL_ID,
        use_4bit=config.USE_4BIT,
        bf16=config.BF16,
    )

    collator = QwenAudioCollator(
        processor=processor,
        sr=config.SR,
        target_mode=config.TARGET_MODE,
    )

    args = _training_arguments()
    callbacks = _build_callbacks(train_dataset, eval_datasets, processor, collator)
    trainer = WeightedSFTTrainer(
        model=model,
        args=args,
        train_dataset=train_dataset,
        data_collator=collator,
        callbacks=callbacks,
        use_sft_loss=config.USE_SFT_LOSS,
        use_timestamp_loss=config.USE_TIMESTAMP_LOSS,
        use_emotion_loss=config.USE_EMOTION_LOSS,
        sft_loss_weight=config.SFT_LOSS_WEIGHT,
        start_timestamp_loss_weight=config.START_TIMESTAMP_LOSS_WEIGHT,
        end_timestamp_loss_weight=config.END_TIMESTAMP_LOSS_WEIGHT,
        emotion_loss_weight=config.EMOTION_LOSS_WEIGHT,
        timestamp_distance_coeff_enabled=config.TIMESTAMP_DISTANCE_COEFF_ENABLED,
        timestamp_distance_coeff_warmup_epochs=config.TIMESTAMP_DISTANCE_COEFF_WARMUP_EPOCHS,
        timestamp_distance_coeff_pivot_sec=config.TIMESTAMP_DISTANCE_COEFF_PIVOT_SEC,
        timestamp_distance_coeff_min=config.TIMESTAMP_DISTANCE_COEFF_MIN,
        timestamp_distance_coeff_max=config.TIMESTAMP_DISTANCE_COEFF_MAX,
        timestamp_token_id_to_value=collator.timestamp_id_to_value,
        emotion_token_ids=collator.emotion_first_token_ids,
        timestamp_loss_warmup_epochs=config.TIMESTAMP_LOSS_WARMUP_EPOCHS,
        emotion_loss_warmup_epochs=config.EMOTION_LOSS_WARMUP_EPOCHS,
        single_span_dataset_warmup_epochs=config.SINGLE_SPAN_DATASET_WARMUP_EPOCHS,
        emotion_single_span_initial_weight=config.EMOTION_SINGLE_SPAN_INITIAL_WEIGHT,
        multi_span_aux_loss_disabled_epochs=config.MULTI_SPAN_AUX_LOSS_DISABLED_EPOCHS,
        multi_span_aux_loss_ramp_epochs=config.MULTI_SPAN_AUX_LOSS_RAMP_EPOCHS,
        emotion_multi_span_initial_weight=config.EMOTION_MULTI_SPAN_INITIAL_WEIGHT,
        timestamp_multi_span_initial_weight=config.TIMESTAMP_MULTI_SPAN_INITIAL_WEIGHT,
        lr_schedule_delay_epochs=lr_schedule_delay_epochs,
        log_emotion_source_attention=config.LOG_EMOTION_SOURCE_ATTENTION,
        emotion_attention_log_every_n_steps=config.EMOTION_ATTENTION_LOG_EVERY_N_STEPS,
        modality_mask_probability=config.MODALITY_MASK_PROBABILITY,
        modality_mask_start_epoch=config.MODALITY_MASK_START_EPOCH,
        modality_mask_tone_only_probability=config.MODALITY_MASK_TONE_ONLY_PROBABILITY,
        modality_mask_tone_audio_probability=config.MODALITY_MASK_TONE_AUDIO_PROBABILITY,
        modality_mask_tone_speech_probability=config.MODALITY_MASK_TONE_SPEECH_PROBABILITY,
    )

    checkpoint = os.getenv("CHECKPOINT")
    trainer.train(resume_from_checkpoint=checkpoint if checkpoint else None)

    trainer.save_model(config.OUTPUT_DIR)
    processor.save_pretrained(config.OUTPUT_DIR)

    print(f"Saved model to {config.OUTPUT_DIR}")
