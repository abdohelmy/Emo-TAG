# eval_all_checkpoints_wandb.py

import copy
import json
import re
from pathlib import Path

import torch
import wandb
from peft import PeftModel
from transformers import (
    AutoProcessor,
    BitsAndBytesConfig,
    Qwen2AudioForConditionalGeneration,
)

# Import from your GRPO script.
# GRPO_multi.py should be in the same folder as this script.
from GRPO_multi import (
    cfg_get,
    load_yaml_config,
    set_seed,
    add_timestamp_tokens_to_processor,
    check_timestamp_tokens,
    load_eval_datasets,
    evaluate_one_dataset_grpo,
    QwenAudioPromptBuilder,
)


# ============================================================
# Hardcoded settings
# ============================================================

CONFIG_PATH = "GRPO_config.yaml"

# If None, uses model.output_dir from config.
CHECKPOINT_ROOT = None

# Usually False. Set True only if model.output_dir itself contains adapter_config.json.
INCLUDE_FINAL_OUTPUT_DIR = False

# WandB
WANDB_PROJECT = None      # None = use wandb.project from config
WANDB_ENTITY = None       # None = use wandb.entity from config
WANDB_RUN_NAME = None     # None = auto name
WANDB_MODE = None         # None = use wandb.mode from config; can be "online", "offline", or "disabled"

# Evaluation
# Keep this as None to evaluate the full dataset.
MAX_EVAL_SAMPLES_PER_DATASET = None

# Output JSON. If None, saves under eval.output_dir.
OUTPUT_JSON = None


# ============================================================
# Checkpoint discovery
# ============================================================

def find_checkpoint_dirs(output_dir, include_final=False):
    """
    Finds LoRA checkpoint folders matching:
    checkpoint-250, checkpoint-1750, checkpoint-3250, ...

    Pattern:
        step = 250 + 1500 * k
    """
    output_dir = Path(output_dir)

    START_STEP = 12250
    STEP_INTERVAL = 1500

    checkpoint_dirs = []

    for p in output_dir.glob("checkpoint-*"):
        if not p.is_dir():
            continue

        if not (p / "adapter_config.json").exists():
            continue

        m = re.search(r"checkpoint-(\d+)$", p.name)
        if m is None:
            continue

        step = int(m.group(1))

        # Keep only 250, 1750, 3250, ...
        if step < START_STEP:
            continue

        if (step - START_STEP) % STEP_INTERVAL != 0:
            continue

        checkpoint_dirs.append((step, p))

    checkpoint_dirs = sorted(checkpoint_dirs, key=lambda x: x[0])

    if include_final and (output_dir / "adapter_config.json").exists():
        final_step = checkpoint_dirs[-1][0] + STEP_INTERVAL if checkpoint_dirs else START_STEP
        checkpoint_dirs.append((final_step, output_dir))

    return checkpoint_dirs


# ============================================================
# Model loading
# ============================================================

def load_processor_for_checkpoint(cfg, checkpoint_dir):
    """
    Prefer tokenizer/processor saved inside the checkpoint.
    Fallback to model.processor_dir or model.base_model_id.
    """
    checkpoint_dir = Path(checkpoint_dir)

    tokenizer_markers = [
        "tokenizer_config.json",
        "tokenizer.json",
        "special_tokens_map.json",
    ]

    if any((checkpoint_dir / marker).exists() for marker in tokenizer_markers):
        processor_source = str(checkpoint_dir)
    else:
        processor_source = cfg_get(
            cfg,
            "model.processor_dir",
            cfg_get(cfg, "model.base_model_id"),
        )

    print(f"Loading processor from: {processor_source}")

    processor = AutoProcessor.from_pretrained(
        processor_source,
        trust_remote_code=True,
    )

    max_seconds = float(cfg_get(cfg, "data.max_seconds", 30.0))
    timestamp_step = float(cfg_get(cfg, "data.timestamp_step", 0.25))

    add_timestamp_tokens_to_processor(
        processor=processor,
        max_time=max_seconds,
        step=timestamp_step,
    )

    if processor.tokenizer.pad_token is None:
        processor.tokenizer.pad_token = processor.tokenizer.eos_token

    processor.tokenizer.padding_side = "left"

    check_timestamp_tokens(processor)

    return processor


def load_lora_checkpoint_for_eval(cfg, checkpoint_dir):
    """
    Loads:
    base Qwen2-Audio model
    + resized tokenizer embeddings
    + LoRA adapter checkpoint

    This is single-GPU evaluation.
    """
    checkpoint_dir = Path(checkpoint_dir)

    if not (checkpoint_dir / "adapter_config.json").exists():
        raise FileNotFoundError(
            f"Missing adapter_config.json in checkpoint: {checkpoint_dir}"
        )

    base_model_id = cfg_get(cfg, "model.base_model_id")
    if base_model_id is None:
        raise ValueError("Missing config value: model.base_model_id")

    use_4bit = bool(cfg_get(cfg, "model.use_4bit", False))
    bf16 = bool(cfg_get(cfg, "model.bf16", True))

    processor = load_processor_for_checkpoint(cfg, checkpoint_dir)

    quant_config = None
    if use_4bit:
        quant_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16 if bf16 else torch.float16,
            bnb_4bit_use_double_quant=True,
        )

    dtype = torch.bfloat16 if bf16 else torch.float16

    print(f"Loading base model: {base_model_id}")
    print(f"Loading LoRA adapter: {checkpoint_dir}")

    base_model = Qwen2AudioForConditionalGeneration.from_pretrained(
        base_model_id,
        torch_dtype=dtype,
        quantization_config=quant_config,
        trust_remote_code=True,
        device_map={"": 0} if torch.cuda.is_available() else None,
    )

    base_model.resize_token_embeddings(len(processor.tokenizer))
    base_model.config.use_cache = True

    model = PeftModel.from_pretrained(
        base_model,
        str(checkpoint_dir),
        is_trainable=False,
    )

    model.eval()

    if not torch.cuda.is_available():
        model.to(torch.device("cpu"))

    for p in model.parameters():
        p.requires_grad_(False)

    return model, processor


# ============================================================
# Evaluation
# ============================================================

def evaluate_checkpoint(
    cfg,
    checkpoint_dir,
    checkpoint_step,
    eval_datasets,
    prompt_builder,
):
    model, processor = load_lora_checkpoint_for_eval(
        cfg=cfg,
        checkpoint_dir=checkpoint_dir,
    )

    all_summaries = []

    try:
        for dataset in eval_datasets:
            print("\n" + "=" * 80)
            print(f"Evaluating checkpoint step {checkpoint_step}: {checkpoint_dir}")
            print(f"Dataset: {dataset.name}")
            print("=" * 80)

            summary = evaluate_one_dataset_grpo(
                model=model,
                processor=processor,
                prompt_builder=prompt_builder,
                dataset=dataset,
                cfg=cfg,
                global_step=checkpoint_step,
            )

            summary["checkpoint_dir"] = str(checkpoint_dir)
            summary["checkpoint_step"] = checkpoint_step

            all_summaries.append(summary)

    finally:
        del model
        del processor

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return all_summaries


def log_checkpoint_summaries_to_wandb(summaries, checkpoint_step):
    log_data = {
        "checkpoint/step": checkpoint_step,
    }

    for summary in summaries:
        prefix = f"eval/{summary['dataset']}"

        log_data[f"{prefix}/emotion_accuracy"] = summary["emotion_accuracy"]
        log_data[f"{prefix}/emotion_correct"] = summary["emotion_correct"]
        log_data[f"{prefix}/emotion_total"] = summary["emotion_total"]

        log_data[f"{prefix}/timestamp_start_accuracy"] = summary[
            "timestamp_start_accuracy"
        ]
        log_data[f"{prefix}/timestamp_end_accuracy"] = summary[
            "timestamp_end_accuracy"
        ]
        log_data[f"{prefix}/timestamp_span_accuracy"] = summary[
            "timestamp_span_accuracy"
        ]

        log_data[f"{prefix}/missing_spans"] = summary["missing_spans"]
        log_data[f"{prefix}/extra_spans"] = summary["extra_spans"]
        log_data[f"{prefix}/num_samples"] = summary["num_samples"]

        if summary["timestamp_start_mae_sec"] is not None:
            log_data[f"{prefix}/timestamp_start_mae_sec"] = summary[
                "timestamp_start_mae_sec"
            ]

        if summary["timestamp_end_mae_sec"] is not None:
            log_data[f"{prefix}/timestamp_end_mae_sec"] = summary[
                "timestamp_end_mae_sec"
            ]

        if summary["timestamp_span_mae_sec"] is not None:
            log_data[f"{prefix}/timestamp_span_mae_sec"] = summary[
                "timestamp_span_mae_sec"
            ]

    wandb.log(log_data, step=checkpoint_step)


def save_all_eval_summaries(all_results, output_path):
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)

    print(f"Saved all checkpoint eval summaries to: {output_path}")


# ============================================================
# Main
# ============================================================

def main():
    cfg = load_yaml_config(CONFIG_PATH)
    cfg = copy.deepcopy(cfg)

    seed = int(cfg_get(cfg, "training.seed", 42))
    set_seed(seed)

    # Force eval enabled for this script.
    cfg.setdefault("eval", {})
    cfg["eval"]["enabled"] = True

    # Run over the entire dataset.
    # Your evaluate_one_dataset_grpo currently uses n = len(dataset),
    # but this also prevents load_eval_datasets from truncating the dataset.
    cfg["eval"]["max_samples_per_dataset"] = None

    if MAX_EVAL_SAMPLES_PER_DATASET is not None:
        cfg["eval"]["max_samples_per_dataset"] = int(MAX_EVAL_SAMPLES_PER_DATASET)

    checkpoint_root = (
        Path(CHECKPOINT_ROOT)
        if CHECKPOINT_ROOT is not None
        else Path(cfg_get(cfg, "model.output_dir", "./qwen2_audio_manual_grpo"))
    )

    eval_output_dir = Path(
        cfg_get(
            cfg,
            "eval.output_dir",
            str(checkpoint_root / "checkpoint_eval_outputs"),
        )
    )

    cfg["eval"]["output_dir"] = str(eval_output_dir)

    checkpoint_dirs = find_checkpoint_dirs(
        output_dir=checkpoint_root,
        include_final=INCLUDE_FINAL_OUTPUT_DIR,
    )

    if not checkpoint_dirs:
        raise RuntimeError(
            f"No valid checkpoint-* folders found under: {checkpoint_root}"
        )

    print("\nFound checkpoints:")
    for step, ckpt in checkpoint_dirs:
        print(f"- step={step}: {ckpt}")

    eval_datasets = load_eval_datasets(cfg)

    if not eval_datasets:
        raise RuntimeError(
            "No eval datasets loaded. Check eval.config_path in GRPO_config.yaml."
        )

    print("\nLoaded eval datasets:")
    for ds in eval_datasets:
        print(f"- {ds.name}: {len(ds)} samples")

    prompt_builder = QwenAudioPromptBuilder()

    wandb_project = (
        WANDB_PROJECT
        or cfg_get(cfg, "wandb.project", "qwen2-audio-grpo-checkpoint-eval")
    )

    wandb_entity = WANDB_ENTITY or cfg_get(cfg, "wandb.entity", None)

    wandb_run_name = (
        WANDB_RUN_NAME
        or f"eval_all_checkpoints_{checkpoint_root.name}"
    )

    wandb_mode = WANDB_MODE or cfg_get(cfg, "wandb.mode", "online")

    wandb.init(
        project=wandb_project,
        entity=wandb_entity,
        name=wandb_run_name,
        config=cfg,
        mode=wandb_mode,
    )

    all_results = []

    try:
        for checkpoint_step, checkpoint_dir in checkpoint_dirs:
            summaries = evaluate_checkpoint(
                cfg=cfg,
                checkpoint_dir=checkpoint_dir,
                checkpoint_step=checkpoint_step,
                eval_datasets=eval_datasets,
                prompt_builder=prompt_builder,
            )

            log_checkpoint_summaries_to_wandb(
                summaries=summaries,
                checkpoint_step=checkpoint_step,
            )

            all_results.append(
                {
                    "checkpoint_step": checkpoint_step,
                    "checkpoint_dir": str(checkpoint_dir),
                    "summaries": summaries,
                }
            )

        output_json = (
            Path(OUTPUT_JSON)
            if OUTPUT_JSON is not None
            else eval_output_dir / "all_checkpoint_eval_summaries.json"
        )

        save_all_eval_summaries(
            all_results=all_results,
            output_path=output_json,
        )

    finally:
        wandb.finish()


if __name__ == "__main__":
    main()