"""GRPO configuration, LUMI overrides, and process-local device selection."""

import os
from datetime import timedelta
from pathlib import Path

import yaml
from accelerate import Accelerator, DistributedDataParallelKwargs

try:
    from accelerate.utils import InitProcessGroupKwargs
except ImportError:
    InitProcessGroupKwargs = None


# Only these job settings belong in the saved config. Keep credentials in the environment.
_JOB_OVERRIDES = {
    "GRPO_SFT_CHECKPOINT_DIR": ("model.sft_checkpoint_dir", str),
    "GRPO_PROCESSOR_DIR": ("model.processor_dir", str),
    "GRPO_OUTPUT_DIR": ("model.output_dir", str),
    "GRPO_TRAIN_CONFIG": ("data.train_config", str),
    "GRPO_EVAL_CONFIG": ("eval.config_path", str),
    "GRPO_SEED": ("training.seed", int),
    "GRPO_LEARNING_RATE": ("training.learning_rate", float),
    "GRPO_NUM_EPOCHS": ("training.num_epochs", int),
    "GRPO_GRAD_ACCUM_STEPS": ("training.grad_accum_steps", int),
    "GRPO_NUM_GENERATIONS_PER_GPU": ("training.num_generations_per_gpu", int),
    "GRPO_MAX_NEW_TOKENS": ("training.max_new_tokens", int),
    "GRPO_TEMPERATURE": ("training.temperature", float),
    "GRPO_TOP_P": ("training.top_p", float),
    "GRPO_KL_BETA": ("kl.beta", float),
    "GRPO_EVAL_EVERY_STEPS": ("eval.every_steps", int),
    "GRPO_SAVE_EVERY_STEPS": ("training.save_every_steps", int),
    "GRPO_LOG_EVERY_STEPS": ("training.log_every_steps", int),
    "GRPO_WANDB_LOG_EVERY_STEPS": ("wandb.log_every_steps", int),
    "GRPO_WANDB_LOG_COMPLETIONS_EVERY_STEPS": ("wandb.log_completions_every_steps", int),
    "WANDB_PROJECT": ("wandb.project", str),
    "WANDB_ENTITY": ("wandb.entity", str),
    "WANDB_RUN_NAME": ("wandb.run_name", str),
}


def load_yaml_config(path):
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    for name, (key, convert) in _JOB_OVERRIDES.items():
        value = os.getenv(name, "").strip()
        if value:
            try:
                cfg_set_nested(cfg, key, convert(value))
            except ValueError as exc:
                raise ValueError(f"{name} must be a valid {convert.__name__}") from exc
    return cfg


def cfg_get(cfg, path, default=None):
    cur = cfg
    for key in path.split("."):
        if not isinstance(cur, dict) or key not in cur:
            return default
        cur = cur[key]
    return cur


def cfg_setdefault_nested(cfg, path, value):
    cur = cfg
    keys = path.split(".")
    for key in keys[:-1]:
        cur = cur.setdefault(key, {})
    cur.setdefault(keys[-1], value)


def cfg_set_nested(cfg, path, value):
    cur = cfg
    keys = path.split(".")
    for key in keys[:-1]:
        cur = cur.setdefault(key, {})
    cur[keys[-1]] = value


def env_bool(name, default):
    value = os.environ.get(name)
    if value is None or str(value).strip() == "":
        return default
    return str(value).strip().lower() in {"1", "true", "yes", "y", "on"}


def expand_path(path, default=None):
    """Expand environment variables and home directories in YAML paths."""
    if path is None:
        path = default
    if path is None:
        return None
    return Path(os.path.expandvars(str(path))).expanduser()


def apply_lumi_runtime_overrides(cfg):
    """Set LUMI defaults and apply the configured DDP and ROCm overrides."""
    cfg = cfg or {}

    work = os.environ.get("WORK", None)
    if work:
        cfg_setdefault_nested(
            cfg, "model.output_dir", "$WORK/checkpoints/qwen2_audio_manual_grpo_lumi_adv"
        )
        cfg_setdefault_nested(cfg, "data.cache_dir", "$WORK/cached_audio_manual_grpo")
        cfg_setdefault_nested(cfg, "eval.cache_dir", "$WORK/cached_eval_audio_manual_grpo")

    cfg_setdefault_nested(cfg, "model.bf16", True)
    cfg_setdefault_nested(cfg, "model.use_4bit", False)
    cfg_setdefault_nested(cfg, "training.ddp_find_unused_parameters", False)
    cfg_setdefault_nested(cfg, "training.process_group_timeout_sec", 7200)
    cfg_setdefault_nested(cfg, "training.mixed_precision", "bf16")
    cfg_setdefault_nested(cfg, "training.ddp_static_graph", True)
    cfg_setdefault_nested(cfg, "model.gradient_checkpointing_use_reentrant", False)

    # DDP with LoRA and reentrant checkpointing can mark a parameter ready
    # twice. Use non-reentrant checkpointing and the DDP settings below
    # unless the job overrides them.
    if env_bool("LUMI_FORCE_DDP_READY_FIX", bool(cfg_get(cfg, "lumi.force_ddp_ready_fix", True))):
        if bool(cfg_get(cfg, "training.ddp_find_unused_parameters", False)):
            print(
                "[LUMI] training.ddp_find_unused_parameters=True can break "
                "DDP with LoRA + gradient checkpointing. Forcing it to False."
            )
        cfg_set_nested(cfg, "training.ddp_find_unused_parameters", False)
        cfg_set_nested(cfg, "training.ddp_static_graph", True)
        cfg_set_nested(cfg, "model.gradient_checkpointing_use_reentrant", False)

    cfg_setdefault_nested(cfg, "lumi.per_rank_cache", True)
    cfg_setdefault_nested(cfg, "lumi.empty_cache_every_steps", 20)
    cfg_setdefault_nested(cfg, "lumi.empty_cache_before_eval", True)

    # Allow longer generations for concatenated utterances.
    cfg_setdefault_nested(cfg, "generation.auto_scale_max_new_tokens_for_concat", True)
    cfg_setdefault_nested(cfg, "generation.tokens_per_target_segment", 90)
    cfg_setdefault_nested(cfg, "training.max_new_tokens_cap", 512)
    cfg_setdefault_nested(cfg, "eval.max_new_tokens_cap", 512)

    # Leave bitsandbytes 4-bit loading off on ROCm unless the job enables it.
    force_no_4bit = env_bool(
        "LUMI_FORCE_NO_4BIT",
        bool(cfg_get(cfg, "lumi.force_no_4bit", True)),
    )
    allow_4bit = env_bool(
        "LUMI_ALLOW_4BIT",
        bool(cfg_get(cfg, "lumi.allow_4bit", False)),
    )

    if force_no_4bit and not allow_4bit and bool(cfg_get(cfg, "model.use_4bit", False)):
        print(
            "[LUMI] model.use_4bit=True was requested, but ROCm bitsandbytes is not enabled. Forcing use_4bit=False."
        )
        cfg_set_nested(cfg, "model.use_4bit", False)

    return cfg


def create_lumi_accelerator(cfg):
    kwargs_handlers = []

    timeout_sec = int(cfg_get(cfg, "training.process_group_timeout_sec", 7200))
    if InitProcessGroupKwargs is not None:
        kwargs_handlers.append(InitProcessGroupKwargs(timeout=timedelta(seconds=timeout_sec)))

    find_unused = bool(cfg_get(cfg, "training.ddp_find_unused_parameters", False))
    static_graph = bool(cfg_get(cfg, "training.ddp_static_graph", True))

    ddp_kwargs = {"find_unused_parameters": find_unused}
    if static_graph:
        ddp_kwargs["static_graph"] = True

    try:
        kwargs_handlers.append(DistributedDataParallelKwargs(**ddp_kwargs))
    except TypeError:
        # Older Accelerate versions don't accept static_graph here.
        ddp_kwargs.pop("static_graph", None)
        kwargs_handlers.append(DistributedDataParallelKwargs(**ddp_kwargs))

    mixed_precision = cfg_get(cfg, "training.mixed_precision", None)
    if mixed_precision in {"no", "none", ""}:
        mixed_precision = None

    return Accelerator(
        mixed_precision=mixed_precision,
        kwargs_handlers=kwargs_handlers,
    )


def get_local_device_map(accelerator=None):
    """Keep each distributed replica on its own GPU. A single process can shard across GPUs."""
    if accelerator is not None and accelerator.num_processes > 1:
        return {"": accelerator.local_process_index}

    return "auto"
