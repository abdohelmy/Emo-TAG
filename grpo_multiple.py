
# import argparse
# import inspect
# import os
# from datetime import timedelta
# import hashlib
# import json
# import random
# import re
# import string
# import subprocess
# from pathlib import Path
# from collections import defaultdict

# import librosa
# import numpy as np
# import torch
# import torch.distributed as dist
# import torch.nn.functional as F
# import yaml
# try:
#     import wandb
# except Exception:
#     wandb = None
# from peft import PeftModel, prepare_model_for_kbit_training
# from sentence_transformers import SentenceTransformer
# from accelerate import Accelerator, DistributedDataParallelKwargs
# try:
#     from accelerate.utils import InitProcessGroupKwargs
# except Exception:
#     InitProcessGroupKwargs = None
# from torch.optim import AdamW
# from torch.utils.data import Dataset
# from transformers import (
#     AutoProcessor,
#     BitsAndBytesConfig,
#     Qwen2AudioForConditionalGeneration,
# )


# # ============================================================
# # Config
# # ============================================================

# def load_yaml_config(path):
#     with open(path, "r", encoding="utf-8") as f:
#         return yaml.safe_load(f)


# def cfg_get(cfg, path, default=None):
#     cur = cfg
#     for key in path.split("."):
#         if not isinstance(cur, dict) or key not in cur:
#             return default
#         cur = cur[key]
#     return cur


# GLOBAL_CFG_FOR_HELPERS = {}


# def env_bool(name, default):
#     value = os.environ.get(name)
#     if value is None or str(value).strip() == "":
#         return default
#     return str(value).strip().lower() in {"1", "true", "yes", "y", "on"}


# def env_int(name, default):
#     value = os.environ.get(name)
#     if value is None or str(value).strip() == "":
#         return default
#     return int(value)


# def expand_path(path, default=None):
#     """
#     Expand $WORK, $USER, ~, etc. in config paths.
#     This makes the same YAML file usable inside LUMI Slurm jobs.
#     """
#     if path is None:
#         path = default
#     if path is None:
#         return None
#     return Path(os.path.expandvars(str(path))).expanduser()


# def cfg_setdefault_nested(cfg, path, value):
#     cur = cfg
#     keys = path.split(".")
#     for key in keys[:-1]:
#         cur = cur.setdefault(key, {})
#     cur.setdefault(keys[-1], value)


# def cfg_set_nested(cfg, path, value):
#     cur = cfg
#     keys = path.split(".")
#     for key in keys[:-1]:
#         cur = cur.setdefault(key, {})
#     cur[keys[-1]] = value


# def apply_lumi_runtime_overrides(cfg):
#     """
#     LUMI-safe defaults. Explicit YAML values are preserved unless the setting is
#     risky on ROCm/LUMI, such as 4-bit bitsandbytes.
#     """
#     cfg = cfg or {}

#     work = os.environ.get("WORK", None)
#     if work:
#         cfg_setdefault_nested(cfg, "model.output_dir", "$WORK/checkpoints/qwen2_audio_manual_grpo_lumi_adv")
#         cfg_setdefault_nested(cfg, "data.cache_dir", "$WORK/cached_audio_manual_grpo")
#         cfg_setdefault_nested(cfg, "eval.cache_dir", "$WORK/cached_eval_audio_manual_grpo")
#         cfg_setdefault_nested(cfg, "wandb.dir", os.environ.get("WANDB_DIR", "$WORK/wandb"))

#     cfg_setdefault_nested(cfg, "model.bf16", True)
#     cfg_setdefault_nested(cfg, "model.use_4bit", False)
#     cfg_setdefault_nested(cfg, "training.ddp_find_unused_parameters", False)
#     cfg_setdefault_nested(cfg, "training.process_group_timeout_sec", 7200)
#     cfg_setdefault_nested(cfg, "training.mixed_precision", "bf16")
#     cfg_setdefault_nested(cfg, "training.ddp_static_graph", True)
#     cfg_setdefault_nested(cfg, "model.gradient_checkpointing_use_reentrant", False)

#     # Safety fix for DDP + LoRA + gradient checkpointing.
#     # The combination of find_unused_parameters=True and reentrant activation
#     # checkpointing commonly triggers:
#     #   RuntimeError: Expected to mark a variable ready only once
#     # on LoRA weights. We force the safe settings unless explicitly disabled.
#     if env_bool("LUMI_FORCE_DDP_READY_FIX", bool(cfg_get(cfg, "lumi.force_ddp_ready_fix", True))):
#         if bool(cfg_get(cfg, "training.ddp_find_unused_parameters", False)):
#             print(
#                 "[LUMI] training.ddp_find_unused_parameters=True can break "
#                 "DDP with LoRA + gradient checkpointing. Forcing it to False."
#             )
#         cfg_set_nested(cfg, "training.ddp_find_unused_parameters", False)
#         cfg_set_nested(cfg, "training.ddp_static_graph", True)
#         cfg_set_nested(cfg, "model.gradient_checkpointing_use_reentrant", False)

#     cfg_setdefault_nested(cfg, "lumi.per_rank_cache", True)
#     cfg_setdefault_nested(cfg, "lumi.empty_cache_every_steps", 20)
#     cfg_setdefault_nested(cfg, "lumi.empty_cache_before_eval", True)

#     # Concat/multi-utterance generation defaults. Prompts are intentionally unchanged.
#     cfg_setdefault_nested(cfg, "generation.auto_scale_max_new_tokens_for_concat", True)
#     cfg_setdefault_nested(cfg, "generation.tokens_per_target_segment", 90)
#     cfg_setdefault_nested(cfg, "training.max_new_tokens_cap", 512)
#     cfg_setdefault_nested(cfg, "eval.max_new_tokens_cap", 512)

#     # bitsandbytes 4-bit is CUDA-oriented and often problematic on ROCm/LUMI.
#     # Keep it off unless explicitly allowed.
#     force_no_4bit = env_bool(
#         "LUMI_FORCE_NO_4BIT",
#         bool(cfg_get(cfg, "lumi.force_no_4bit", True)),
#     )
#     allow_4bit = env_bool(
#         "LUMI_ALLOW_4BIT",
#         bool(cfg_get(cfg, "lumi.allow_4bit", False)),
#     )

#     if force_no_4bit and not allow_4bit and bool(cfg_get(cfg, "model.use_4bit", False)):
#         print("[LUMI] model.use_4bit=True was requested, but ROCm bitsandbytes is not enabled. Forcing use_4bit=False.")
#         cfg_set_nested(cfg, "model.use_4bit", False)

#     return cfg


# def create_lumi_accelerator(cfg):
#     kwargs_handlers = []

#     timeout_sec = int(cfg_get(cfg, "training.process_group_timeout_sec", 7200))
#     if InitProcessGroupKwargs is not None:
#         kwargs_handlers.append(
#             InitProcessGroupKwargs(timeout=timedelta(seconds=timeout_sec))
#         )

#     find_unused = bool(cfg_get(cfg, "training.ddp_find_unused_parameters", False))
#     static_graph = bool(cfg_get(cfg, "training.ddp_static_graph", True))

#     ddp_kwargs = {"find_unused_parameters": find_unused}
#     if static_graph:
#         ddp_kwargs["static_graph"] = True

#     try:
#         kwargs_handlers.append(DistributedDataParallelKwargs(**ddp_kwargs))
#     except TypeError:
#         # Older Accelerate versions may not expose static_graph in
#         # DistributedDataParallelKwargs. In that case we still keep
#         # find_unused_parameters=False and call _set_static_graph() after
#         # accelerator.prepare() when PyTorch DDP supports it.
#         ddp_kwargs.pop("static_graph", None)
#         kwargs_handlers.append(DistributedDataParallelKwargs(**ddp_kwargs))

#     mixed_precision = cfg_get(cfg, "training.mixed_precision", None)
#     if mixed_precision in {"no", "none", ""}:
#         mixed_precision = None

#     return Accelerator(
#         mixed_precision=mixed_precision,
#         kwargs_handlers=kwargs_handlers,
#     )


# def rank_cache_dir(path):
#     p = expand_path(path)
#     if p is None:
#         return p
#     if env_bool("LUMI_PER_RANK_CACHE", bool(cfg_get(GLOBAL_CFG_FOR_HELPERS, "lumi.per_rank_cache", True))):
#         return p / f"rank_{get_rank():03d}"
#     return p


# def safe_filename(text):
#     text = str(text)
#     text = re.sub(r"[^A-Za-z0-9_.-]+", "_", text)
#     return text.strip("_") or "dataset"


# def empty_gpu_cache():
#     if torch.cuda.is_available():
#         torch.cuda.empty_cache()

# def set_seed(seed):
#     random.seed(seed)
#     np.random.seed(seed)
#     torch.manual_seed(seed)

#     if torch.cuda.is_available():
#         torch.cuda.manual_seed_all(seed)


# # ============================================================
# # Distributed helpers
# # ============================================================

# def is_dist_initialized():
#     return dist.is_available() and dist.is_initialized()


# def get_rank():
#     if is_dist_initialized():
#         return dist.get_rank()
#     return 0


# def get_world_size():
#     if is_dist_initialized():
#         return dist.get_world_size()
#     return 1


# def is_main_process():
#     return get_rank() == 0


# def all_gather_object(obj):
#     """
#     Gather arbitrary Python objects from all ranks.

#     Each rank must call this function in the same order.
#     """
#     if not is_dist_initialized():
#         return [obj]

#     gathered = [None for _ in range(get_world_size())]
#     dist.all_gather_object(gathered, obj)
#     return gathered


# def flatten_list(xs):
#     out = []
#     for x in xs:
#         out.extend(x)
#     return out


# def stable_int_hash(text, modulo=2**31 - 1):
#     text = str(text).encode("utf-8")
#     return int(hashlib.sha1(text).hexdigest()[:12], 16) % modulo


# def seed_torch_for_ranked_generation(cfg, sample):
#     """
#     Keep dataset sampling/augmentation synchronized across ranks, but make
#     generation randomness different per rank.
#     """
#     base_seed = int(cfg_get(cfg, "training.seed", 42))
#     rank = get_rank()
#     step = int(sample.get("_global_step", 0))
#     sample_id = str(sample.get("id", ""))

#     seed = (
#         base_seed
#         + 1009 * rank
#         + 9176 * step
#         + stable_int_hash(sample_id)
#     ) % (2**31 - 1)

#     torch.manual_seed(seed)
#     if torch.cuda.is_available():
#         torch.cuda.manual_seed_all(seed)

#     return seed


# def get_local_device_map(accelerator=None):
#     """
#     In distributed GRPO, each process owns one model replica on one GPU.
#     Do not use device_map='auto' for multi-process training, because that
#     shards a single model across visible GPUs instead of giving each rank
#     its own model replica.
#     """
#     if accelerator is not None and accelerator.num_processes > 1:
#         return {"": accelerator.local_process_index}

#     return "auto"


# # ============================================================
# # WandB helpers
# # ============================================================

# def init_wandb(cfg):
#     use_wandb = bool(cfg_get(cfg, "wandb.enabled", False))

#     if not use_wandb:
#         print("WandB disabled.")
#         return None

#     if wandb is None:
#         print("WandB requested but the wandb package is not installed. Disable wandb or install it in the container venv.")
#         return None

#     project = cfg_get(cfg, "wandb.project", "qwen2-audio-grpo")
#     entity = cfg_get(cfg, "wandb.entity", None)
#     run_name = cfg_get(cfg, "wandb.run_name", None)
#     tags = cfg_get(cfg, "wandb.tags", None)
#     mode = os.environ.get("WANDB_MODE", cfg_get(cfg, "wandb.mode", "online"))
#     wandb_dir = cfg_get(cfg, "wandb.dir", os.environ.get("WANDB_DIR", None))

#     if wandb_dir:
#         wandb_dir = expand_path(wandb_dir)
#         wandb_dir.mkdir(parents=True, exist_ok=True)

#     run = wandb.init(
#         project=project,
#         entity=entity,
#         name=run_name,
#         tags=tags,
#         config=cfg,
#         mode=mode,
#         dir=str(wandb_dir) if wandb_dir else None,
#     )

#     print(f"WandB enabled: project={project}, run={run.name}")
#     return run

# def wandb_log_completion_table(global_step, sample, result):
#     if wandb is None or wandb.run is None:
#         return

#     table = wandb.Table(
#         columns=[
#             "global_step",
#             "sample_id",
#             "dataset",
#             "target_text",
#             "completion_index",
#             "completion",
#             "reward",
#             "advantage",
#             "format_reward",
#             "timestamp_reward",
#             "emotion_reward",
#             "speech_reward",
#             "tone_reward",
#             "final_reward",
#         ]
#     )

#     completions = result.get("completions", [])
#     rewards = result.get("rewards", [])
#     advantages = result.get("advantages", [])
#     reward_details = result.get("reward_details", [])

#     for i, completion in enumerate(completions):
#         details = reward_details[i] if i < len(reward_details) else {}

#         table.add_data(
#             global_step,
#             sample.get("id", ""),
#             sample.get("dataset", ""),
#             sample.get("target_text", ""),
#             i,
#             completion,
#             rewards[i] if i < len(rewards) else None,
#             advantages[i] if i < len(advantages) else None,
#             details.get("format"),
#             details.get("timestamp"),
#             details.get("emotion"),
#             details.get("speech"),
#             details.get("tone"),
#             details.get("final"),
#         )

#     wandb.log(
#         {
#             "samples/completions": table,
#         },
#         step=global_step,
#     )


# # ============================================================
# # Emotion helpers
# # ============================================================

# EMOTION_MAP = {
#     "neu": "neutral",
#     "fru": "frustration",
#     "ang": "anger",
#     "sad": "sadness",
#     "hap": "happiness",
#     "exc": "excitement",
#     "sur": "surprise",
#     "fea": "fear",
#     "dis": "disgust",
#     "oth": "other",
#     "xxx": "unknown",

#     "1": "happiness",
#     "2": "sadness",
#     "3": "neutral",
#     "4": "anger",
#     "5": "surprise",
#     "6": "disgust",
#     "7": "fear",

#     "neutral": "neutral",
#     "frustration": "frustration",
#     "anger": "anger",
#     "angry": "anger",
#     "sadness": "sadness",
#     "sad": "sadness",
#     "happiness": "happiness",
#     "happy": "happiness",
#     "joy": "happiness",
#     "excitement": "excitement",
#     "surprise": "surprise",
#     "fear": "fear",
#     "disgust": "disgust",
#     "other": "other",
#     "unknown": "unknown",
# }


# def normalize_emotion_label(label):
#     if label is None:
#         return "unknown"

#     key = str(label).strip().lower()
#     key = key.strip(".")
#     return EMOTION_MAP.get(key, key)


# def extract_emotions_from_text(text):
#     """Return all [emotion] labels in order.

#     Single-utterance rows become a one-item list. Concatenated rows become
#     one label per repeated target segment.
#     """
#     matches = re.findall(
#         r"\[emotion\]\s*([A-Za-z0-9_+-]+)",
#         str(text),
#         flags=re.IGNORECASE,
#     )

#     return [normalize_emotion_label(m) for m in matches]


# def extract_emotion_from_text(text):
#     """Backward-compatible single-label helper: use the last emotion label."""
#     emotions = extract_emotions_from_text(text)
#     if not emotions:
#         return "unknown"
#     return emotions[-1]


# def normalize_emotions_in_text(text):
#     def repl(m):
#         return f"[emotion] {normalize_emotion_label(m.group(1))}"

#     return re.sub(
#         r"\[emotion\]\s*([A-Za-z0-9_+-]+)",
#         repl,
#         str(text),
#     )


# def get_target_segment_count(text):
#     """Best-effort count of repeated target annotations.

#     It supports both normal one-utterance rows and concatenated targets where
#     [speech]...[tone]...[emotion] is repeated several times.
#     """
#     text = str(text or "")
#     counts = [
#         len(re.findall(r"\[speech\]", text, flags=re.IGNORECASE)),
#         len(re.findall(r"\[tone\]", text, flags=re.IGNORECASE)),
#         len(re.findall(r"\[emotion\]", text, flags=re.IGNORECASE)),
#         len(extract_timestamp_spans(text)) if "extract_timestamp_spans" in globals() else 0,
#     ]
#     return max([c for c in counts if c is not None] + [1])


# def split_target_segments(text):
#     """Split a target/prediction into repeated [speech] segments.

#     If no [speech] marker exists, return the whole text as one segment so the
#     old single-utterance parsing still works.
#     """
#     text = str(text or "").strip()
#     if not text:
#         return []

#     matches = list(re.finditer(r"\[speech\]", text, flags=re.IGNORECASE))
#     if not matches:
#         return [text]

#     segments = []
#     for i, m in enumerate(matches):
#         start = m.start()
#         end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
#         seg = text[start:end].strip()
#         if seg:
#             segments.append(seg)
#     return segments


# def sequence_emotion_metrics(gold_emotions, pred_emotions):
#     gold = [normalize_emotion_label(x) for x in (gold_emotions or [])]
#     pred = [normalize_emotion_label(x) for x in (pred_emotions or [])]
#     n = min(len(gold), len(pred))
#     correct = sum(int(gold[i] == pred[i]) for i in range(n))
#     total = len(gold)

#     return {
#         "sequence_correct": bool(gold == pred and total > 0),
#         "segment_correct": correct,
#         "segment_total": total,
#         "missing_emotions": max(0, len(gold) - len(pred)),
#         "extra_emotions": max(0, len(pred) - len(gold)),
#     }


# def get_target_text(record):
#     """
#     Return the target text used for training/evaluation.

#     Supports the same fields as the SFT script:
#     - final_target_text
#     - target_text
#     - pseudo_target
#     - text

#     Also checks event-level fields.
#     """
#     for key in ["final_target_text", "target_text", "pseudo_target", "text"]:
#         value = record.get(key)
#         if isinstance(value, str) and value.strip():
#             return value.strip()

#     for event in record.get("events", []):
#         if not isinstance(event, dict):
#             continue

#         for key in ["final_target_text", "target_text", "pseudo_target", "text"]:
#             value = event.get(key)
#             if isinstance(value, str) and value.strip():
#                 return value.strip()

#     return ""


# def get_gold_emotions(record):
#     """Return all gold emotions in target order.

#     Concatenated rows should have multiple [emotion] fields in target_text.
#     For older event-style records, this falls back to event emotions.
#     """
#     target = get_target_text(record)
#     emotions = extract_emotions_from_text(target)
#     emotions = [e for e in emotions if e != "unknown"]

#     if emotions:
#         return emotions

#     if record.get("emotion") is not None:
#         em = normalize_emotion_label(record.get("emotion"))
#         if em != "unknown":
#             return [em]

#     out = []
#     for event in record.get("events", []):
#         if isinstance(event, dict) and event.get("emotion") is not None:
#             em = normalize_emotion_label(event.get("emotion"))
#             if em != "unknown":
#                 out.append(em)

#     return out


# def get_gold_emotion(record):
#     """Backward-compatible single-label helper: use the last gold emotion."""
#     emotions = get_gold_emotions(record)
#     if emotions:
#         return emotions[-1]
#     return "unknown"


# def keep_sample(record):
#     bad_consistency = {"inconsistent", "unclear"}
#     bad_emotions = {"unknown", "xxx", "oth", "other", None}

#     values = [record.get("emotion_tone_consistency")]

#     for e in record.get("events", []):
#         if not isinstance(e, dict):
#             continue

#         values.append(e.get("emotion_tone_consistency"))

#         tv = e.get("tone_validation")
#         if isinstance(tv, dict):
#             values.append(tv.get("emotion_tone_consistency"))

#     for v in values:
#         if v is not None and str(v).strip().lower() in bad_consistency:
#             return False

#     if "emotion" in record:
#         em = normalize_emotion_label(record["emotion"])
#         if em in bad_emotions:
#             return False

#     for e in record.get("events", []):
#         if not isinstance(e, dict):
#             continue

#         em = normalize_emotion_label(e.get("emotion"))
#         if em in bad_emotions:
#             return False

#     return True


# # ============================================================
# # Timestamp helpers
# # ============================================================

# def build_timestamp_tokens(max_time=30.0, step=0.25):
#     n = int(round(max_time / step))
#     return [f"<|{i * step:.2f}|>" for i in range(n + 1)]


# def add_timestamp_tokens_to_processor(processor, max_time=30.0, step=0.25):
#     """
#     Timestamp tokens are added as SPECIAL TOKENS.

#     Important:
#     The order must match your SFT tokenizer creation:
#     <|0.00|>, <|0.25|>, ..., <|30.00|>
#     """
#     timestamp_tokens = build_timestamp_tokens(
#         max_time=max_time,
#         step=step,
#     )

#     vocab = processor.tokenizer.get_vocab()
#     missing_tokens = [tok for tok in timestamp_tokens if tok not in vocab]

#     if missing_tokens:
#         num_added = processor.tokenizer.add_special_tokens(
#             {
#                 "additional_special_tokens": missing_tokens,
#             }
#         )
#         print(f"Added {num_added} timestamp SPECIAL tokens to tokenizer.")
#     else:
#         print("All timestamp tokens already exist in tokenizer.")

#     return processor


# def quantize_timestamps(text, max_time=30.0, step=0.25):
#     def repl(m):
#         t = float(m.group(1))
#         t = max(0.0, min(t, max_time))
#         q = round(t / step) * step
#         q = max(0.0, min(q, max_time))
#         return f"<|{q:.2f}|>"

#     return re.sub(r"<\|(\d+(?:\.\d+)?)\|>", repl, str(text))


# def shift_timestamp_tokens(text, shift_sec, max_time=30.0, step=0.25):
#     def repl(m):
#         t = float(m.group(1))
#         t = t + shift_sec
#         t = max(0.0, min(t, max_time))
#         q = round(t / step) * step
#         q = max(0.0, min(q, max_time))
#         return f"<|{q:.2f}|>"

#     return re.sub(r"<\|(\d+(?:\.\d+)?)\|>", repl, str(text))




# def parse_ts_token(token):
#     match = re.match(r"<\|(\d+(?:\.\d+)?)\|>", str(token))
#     if not match:
#         return None
#     return float(match.group(1))


# def extract_timestamp_spans(text):
#     """
#     Primary expected format:
#         from <|0.00|>s to <|1.25|>s

#     Fallback:
#         pair consecutive timestamp tokens in order.
#     """
#     if not text:
#         return []

#     spans = []

#     pattern = re.compile(
#         r"from\s*<\|(\d+(?:\.\d+)?)\|>\s*s?\s*to\s*<\|(\d+(?:\.\d+)?)\|>\s*s?",
#         flags=re.IGNORECASE,
#     )

#     for match in pattern.finditer(str(text)):
#         start = float(match.group(1))
#         end = float(match.group(2))
#         spans.append((start, end))

#     if spans:
#         return spans

#     tokens = re.findall(r"<\|\d+(?:\.\d+)?\|>", str(text))
#     values = [parse_ts_token(tok) for tok in tokens]
#     values = [v for v in values if v is not None]

#     if len(values) < 2:
#         return []

#     fallback_spans = []
#     for i in range(0, len(values) - 1, 2):
#         fallback_spans.append((values[i], values[i + 1]))

#     return fallback_spans


# def get_gold_spans(record):
#     """
#     Prefer timestamps from target text. Fallback to event-level start/end.
#     """
#     target = get_target_text(record)
#     spans = extract_timestamp_spans(target)

#     if spans:
#         return spans

#     spans = []
#     for event in record.get("events", []):
#         if not isinstance(event, dict):
#             continue

#         start = event.get("start")
#         end = event.get("end")

#         if start is None:
#             start = event.get("start_sec")
#         if end is None:
#             end = event.get("end_sec")

#         if start is None or end is None:
#             continue

#         try:
#             spans.append((float(start), float(end)))
#         except Exception:
#             continue

#     return spans


# def keep_eval_sample(record):
#     """
#     Evaluation requires:
#     - at least one valid gold emotion
#     - at least one gold timestamp span

#     This works for both single-utterance and concatenated eval rows.
#     """
#     bad_emotions = {"unknown", "xxx", "oth", "other", None}

#     gold_emotions = get_gold_emotions(record)
#     if not gold_emotions:
#         return False
#     if any(em in bad_emotions for em in gold_emotions):
#         return False

#     gold_spans = get_gold_spans(record)
#     if len(gold_spans) == 0:
#         return False

#     return True


# def timestamp_metrics_for_sample(gold_spans, pred_spans, tol=0.25):
#     """
#     Ordered span alignment. A span is correct only when both start and end are
#     within tolerance.
#     """
#     n_gold = len(gold_spans)
#     n_pred = len(pred_spans)
#     n = min(n_gold, n_pred)

#     out = {
#         "n_gold_spans": n_gold,
#         "n_pred_spans": n_pred,
#         "n_matched_spans": n,
#         "missing_spans": max(0, n_gold - n_pred),
#         "extra_spans": max(0, n_pred - n_gold),
#         "start_correct": 0,
#         "end_correct": 0,
#         "span_correct": 0,
#         "start_abs_errors": [],
#         "end_abs_errors": [],
#         "span_abs_errors": [],
#     }

#     for i in range(n):
#         gold_start, gold_end = gold_spans[i]
#         pred_start, pred_end = pred_spans[i]

#         start_err = abs(pred_start - gold_start)
#         end_err = abs(pred_end - gold_end)

#         out["start_abs_errors"].append(start_err)
#         out["end_abs_errors"].append(end_err)
#         out["span_abs_errors"].append((start_err + end_err) / 2.0)

#         start_ok = start_err <= tol
#         end_ok = end_err <= tol

#         out["start_correct"] += int(start_ok)
#         out["end_correct"] += int(end_ok)
#         out["span_correct"] += int(start_ok and end_ok)

#     return out

# # ============================================================
# # Audio helpers
# # ============================================================

# def extract_audio(video_path, wav_path, sr=16000):
#     video_path = Path(video_path)
#     wav_path = Path(wav_path)
#     wav_path.parent.mkdir(parents=True, exist_ok=True)

#     if wav_path.exists():
#         return wav_path

#     subprocess.run(
#         [
#             "ffmpeg", "-y",
#             "-i", str(video_path),
#             "-ac", "1",
#             "-ar", str(sr),
#             str(wav_path),
#         ],
#         check=True,
#     )

#     return wav_path


# def load_audio(path, sr=16000, max_seconds=30.0):
#     audio, _ = librosa.load(path, sr=sr, mono=True)
#     audio = audio.astype(np.float32)

#     max_len = int(sr * max_seconds)
#     return audio[:max_len]


# def make_pad_audio(duration_sec, sr=16000, mode="silence", noise_std=0.003):
#     n = int(round(duration_sec * sr))

#     if n <= 0:
#         return np.zeros(0, dtype=np.float32)

#     if mode == "noise":
#         return np.random.normal(
#             loc=0.0,
#             scale=noise_std,
#             size=n,
#         ).astype(np.float32)

#     return np.zeros(n, dtype=np.float32)


# def add_random_start_end_padding(
#     audio,
#     target_text,
#     sr=16000,
#     max_seconds=30.0,
#     pad_min=0.5,
#     pad_max=2.0,
#     pad_modes=("silence", "noise"),
#     noise_std=0.003,
#     timestamp_step=0.25,
# ):
#     """
#     Add random start/end padding only when there is enough room to keep the
#     original speech intact. This avoids corrupting the target by shifting
#     timestamps while truncating real speech at max_seconds.
#     """
#     audio = np.asarray(audio, dtype=np.float32)

#     max_len = int(sr * max_seconds)
#     if max_len <= 0:
#         return audio, target_text

#     audio = audio[:max_len]
#     audio_sec = len(audio) / float(sr)
#     available_slack = max(0.0, float(max_seconds) - audio_sec)

#     # If adding padding would force truncation of real speech, skip augmentation.
#     if available_slack <= 0.0:
#         return audio, target_text

#     # If there is not enough slack for the configured minimum padding on both
#     # sides, skip rather than silently using tiny/odd padding values.
#     requested_min_total = max(0.0, float(pad_min)) * 2.0
#     if available_slack < requested_min_total:
#         return audio, target_text

#     start_pad_sec = random.uniform(float(pad_min), float(pad_max))
#     end_pad_sec = random.uniform(float(pad_min), float(pad_max))

#     total_pad_sec = start_pad_sec + end_pad_sec
#     if total_pad_sec > available_slack:
#         scale = available_slack / max(total_pad_sec, 1e-8)
#         start_pad_sec *= scale
#         end_pad_sec *= scale

#     # Integer sample rounding can still exceed max_len by a sample or two.
#     # Trim only padding, never the original audio.
#     start_pad_n = max(0, int(round(start_pad_sec * sr)))
#     end_pad_n = max(0, int(round(end_pad_sec * sr)))
#     overflow = start_pad_n + len(audio) + end_pad_n - max_len
#     if overflow > 0:
#         remove_from_end = min(overflow, end_pad_n)
#         end_pad_n -= remove_from_end
#         overflow -= remove_from_end
#     if overflow > 0:
#         start_pad_n = max(0, start_pad_n - overflow)

#     actual_start_pad_sec = start_pad_n / float(sr)
#     actual_end_pad_sec = end_pad_n / float(sr)

#     start_mode = random.choice(tuple(pad_modes))
#     end_mode = random.choice(tuple(pad_modes))

#     start_pad = make_pad_audio(
#         actual_start_pad_sec,
#         sr=sr,
#         mode=start_mode,
#         noise_std=noise_std,
#     )

#     end_pad = make_pad_audio(
#         actual_end_pad_sec,
#         sr=sr,
#         mode=end_mode,
#         noise_std=noise_std,
#     )

#     augmented_audio = np.concatenate(
#         [start_pad, audio, end_pad],
#         axis=0,
#     ).astype(np.float32)

#     # This is now a safety assertion/slice. It should never remove real speech.
#     augmented_audio = augmented_audio[:max_len]

#     shifted_target = shift_timestamp_tokens(
#         target_text,
#         shift_sec=actual_start_pad_sec,
#         max_time=max_seconds,
#         step=timestamp_step,
#     )

#     return augmented_audio, shifted_target




# def resolve_media_path(record, audio_root, video_root):
#     """
#     Choose the audio/video file for training/evaluation.

#     Priority matches the SFT code: use audio_path_used_for_target before
#     generic audio_path so timestamp evaluation uses the same target timeline.
#     """
#     audio_root = Path(audio_root)
#     video_root = Path(video_root)

#     audio_fields = [
#         "audio_path_used_for_target",
#         "audio_path",
#         "trimmed_wav",
#         "wide_whisper_audio_path",
#         "original_audio_path",
#         "source_wav",
#     ]

#     video_fields = [
#         "video_path",
#         "source_video",
#         "media_path",
#     ]

#     for key in audio_fields:
#         if record.get(key):
#             path = Path(record[key])
#             if path.is_absolute():
#                 return path, "audio"
#             return audio_root / path, "audio"

#     for key in video_fields:
#         if record.get(key):
#             path = Path(record[key])
#             if path.is_absolute():
#                 return path, "video"
#             return video_root / path, "video"

#     for event in record.get("events", []):
#         if not isinstance(event, dict):
#             continue

#         for key in audio_fields:
#             if event.get(key):
#                 path = Path(event[key])
#                 if path.is_absolute():
#                     return path, "audio"
#                 return audio_root / path, "audio"

#         for key in video_fields:
#             if event.get(key):
#                 path = Path(event[key])
#                 if path.is_absolute():
#                     return path, "video"
#                 return video_root / path, "video"

#     return None, None

# # ============================================================
# # Text parsing helpers
# # ============================================================

# def extract_speech(text):
#     text = str(text)

#     patterns = [
#         r"\[speech\]\s*[^:]*:\s*[\"“”'‘’](.*?)[\"“”'‘’]",
#         r"\[speech\]\s*[\"“”'‘’](.*?)[\"“”'‘’]",
#         r"\[speech\]\s*(.*?)\s+from\s+<\|",
#     ]

#     for pat in patterns:
#         m = re.search(
#             pat,
#             text,
#             flags=re.IGNORECASE | re.DOTALL,
#         )

#         if m:
#             return re.sub(r"\s+", " ", m.group(1)).strip()

#     return ""


# def extract_speeches(text):
#     """Return one speech string per target/predicted segment."""
#     segments = split_target_segments(text)
#     speeches = [extract_speech(seg) for seg in segments]
#     return [s for s in speeches if str(s).strip()]


# def extract_timestamps(text):
#     text = str(text)

#     m = re.search(
#         r"from\s+<\|(\d+(?:\.\d+)?)\|>s?\s+to\s+<\|(\d+(?:\.\d+)?)\|>s?",
#         text,
#         flags=re.IGNORECASE,
#     )

#     if m:
#         return float(m.group(1)), float(m.group(2))

#     toks = re.findall(r"<\|(\d+(?:\.\d+)?)\|>", text)

#     if len(toks) >= 2:
#         return float(toks[0]), float(toks[1])

#     return None, None


# def extract_tone(text):
#     text = str(text)

#     m = re.search(
#         r"\[tone\]\s*(.*?)(?:,\s*\[emotion\]|\s*\[emotion\]|$)",
#         text,
#         flags=re.IGNORECASE | re.DOTALL,
#     )

#     if not m:
#         return ""

#     tone = m.group(1)
#     tone = re.sub(r"\s+", " ", tone)
#     tone = tone.strip(" ,.")
#     return tone


# def extract_tones(text):
#     """Return one tone string per target/predicted segment."""
#     segments = split_target_segments(text)
#     tones = [extract_tone(seg) for seg in segments]
#     return [t for t in tones if str(t).strip()]


# def parse_target_text(target_text):
#     """Parse single or concatenated target text.

#     Backward-compatible scalar fields are preserved, but the list fields are the
#     source of truth for concat-aware rewards/evaluation.
#     """
#     spans = extract_timestamp_spans(target_text)
#     speeches = extract_speeches(target_text)
#     tones = extract_tones(target_text)
#     emotions = extract_emotions_from_text(target_text)

#     start, end = spans[0] if spans else (None, None)

#     return {
#         "gold_speech": speeches[0] if speeches else "",
#         "gold_speeches": speeches,
#         "gold_tone": tones[0] if tones else "",
#         "gold_tones": tones,
#         "gold_emotion": emotions[-1] if emotions else "unknown",
#         "gold_emotions": emotions,
#         "gold_start": start,
#         "gold_end": end,
#         "gold_spans": spans,
#         "target_segment_count": max(len(emotions), len(spans), len(speeches), len(tones), 1),
#     }


# # ============================================================
# # WER helpers
# # ============================================================

# def normalize_text_for_wer(text):
#     text = str(text).lower().strip()
#     text = text.translate(str.maketrans("", "", string.punctuation))
#     text = re.sub(r"\s+", " ", text)
#     return text


# def word_edit_distance(a_words, b_words):
#     n, m = len(a_words), len(b_words)

#     dp = [[0] * (m + 1) for _ in range(n + 1)]

#     for i in range(n + 1):
#         dp[i][0] = i

#     for j in range(m + 1):
#         dp[0][j] = j

#     for i in range(1, n + 1):
#         for j in range(1, m + 1):
#             cost = 0 if a_words[i - 1] == b_words[j - 1] else 1

#             dp[i][j] = min(
#                 dp[i - 1][j] + 1,
#                 dp[i][j - 1] + 1,
#                 dp[i - 1][j - 1] + cost,
#             )

#     return dp[n][m]


# def word_error_rate(pred, gold):
#     pred = normalize_text_for_wer(pred)
#     gold = normalize_text_for_wer(gold)

#     pred_words = pred.split()
#     gold_words = gold.split()

#     if len(gold_words) == 0:
#         return None

#     dist = word_edit_distance(pred_words, gold_words)
#     return dist / max(len(gold_words), 1)


# # ============================================================
# # Prompt builder
# # ============================================================

# class QwenAudioPromptBuilder:
#     def __init__(self):
#         self.system_prompt = (
#             "You are an affective audio annotation model for emotion recognition.\n\n"
#             "Your task is to analyze the input audio, first infer the speaker’s vocal tone "
#             "and delivery from audible evidence, and then produce the final emotion label.\n\n"
#             "Guidelines:\n"
#             "- Focus only on the audio.\n"
#             "- Infer tone before emotion.\n"
#             "- Describe tone using audible cues such as pitch, loudness, speaking rate, "
#             "pauses, hesitation, tension, shakiness, breathiness, emphasis, sighing, "
#             "confidence, uncertainty, or sarcasm when clearly supported.\n"
#             "- Do not invent details that are not supported by the audio.\n"
#             "- Use timestamp tokens exactly as provided.\n"
#             "- Follow the requested output format exactly."
#         )

#         self.user_prompt = (
#             "Analyze the input audio and generate one structured annotation for emotion recognition.\n\n"
#             "First determine the speaker’s vocal tone and delivery from the audio, "
#             "then output the final emotion label.\n\n"
#             "Output exactly in this format:\n"
#             "[speech] <speakerX>: \"transcript\" from <|0.00|>s to <|0.25|>s, "
#             "[tone] tone description, [emotion] emotion label.\n\n"
#             "Requirements:\n"
#             "- Use valid timestamp tokens such as <|0.00|>, <|0.25|>, <|0.50|>, and so on.\n"
#             "- The emotion label must be the final affective interpretation of the audio."
#         )

#     def build_prompt(self):
#         return [
#             {
#                 "role": "system",
#                 "content": [{"type": "text", "text": self.system_prompt}],
#             },
#             {
#                 "role": "user",
#                 "content": [
#                     {"type": "audio"},
#                     {"type": "text", "text": self.user_prompt},
#                 ],
#             },
#         ]


# # ============================================================
# # Dataset
# # ============================================================

# class AudioJsonlManualGrpoDataset(Dataset):
#     def __init__(self, cfg, prompt_builder):
#         self.cfg = cfg
#         self.sr = int(cfg_get(cfg, "data.sr", 16000))
#         self.max_seconds = float(cfg_get(cfg, "data.max_seconds", 30.0))
#         self.cache_dir = rank_cache_dir(cfg_get(cfg, "data.cache_dir", "./cached_audio_manual_grpo"))
#         self.augment_edge_audio = bool(cfg_get(cfg, "augmentation.augment_edge_audio", True))
#         self.prompt_builder = prompt_builder

#         self.pad_min = float(cfg_get(cfg, "augmentation.pad_min_seconds", 0.5))
#         self.pad_max = float(cfg_get(cfg, "augmentation.pad_max_seconds", 2.0))
#         self.pad_modes = tuple(cfg_get(cfg, "augmentation.pad_modes", ["silence", "noise"]))
#         self.noise_std = float(cfg_get(cfg, "augmentation.noise_std", 0.003))

#         self.samples = []
#         max_samples = cfg_get(cfg, "data.max_train_samples", None)

#         config_path = expand_path(cfg_get(cfg, "data.train_config"))

#         with open(config_path, "r", encoding="utf-8") as f:
#             dataset_configs = json.load(f)

#         for ds_cfg in dataset_configs:
#             name = ds_cfg["name"]
#             jsonl_path = expand_path(ds_cfg["jsonl_path"])

#             audio_root = (
#                 expand_path(ds_cfg["audio_root"])
#                 if ds_cfg.get("audio_root")
#                 else jsonl_path.parent
#             )

#             video_root = (
#                 expand_path(ds_cfg["video_root"])
#                 if ds_cfg.get("video_root")
#                 else jsonl_path.parent
#             )

#             with jsonl_path.open("r", encoding="utf-8") as f:
#                 for line in f:
#                     if not line.strip():
#                         continue

#                     r = json.loads(line)

#                     if not keep_sample(r):
#                         continue

#                     target = get_target_text(r)
#                     if not target:
#                         continue

#                     target = normalize_emotions_in_text(target)
#                     target = quantize_timestamps(
#                         target,
#                         max_time=self.max_seconds,
#                         step=float(cfg_get(cfg, "data.timestamp_step", 0.25)),
#                     )

#                     media_path, media_type = resolve_media_path(
#                         record=r,
#                         audio_root=audio_root,
#                         video_root=video_root,
#                     )

#                     if media_path is None:
#                         continue

#                     parsed = parse_target_text(target)

#                     self.samples.append({
#                         "id": r.get("id", media_path.stem),
#                         "dataset": r.get("dataset", name),
#                         "media_path": str(media_path),
#                         "media_type": media_type,
#                         "target_text": target,
#                         "gold_speech": parsed["gold_speech"],
#                         "gold_speeches": parsed["gold_speeches"],
#                         "gold_tone": parsed["gold_tone"],
#                         "gold_tones": parsed["gold_tones"],
#                         "gold_emotion": parsed["gold_emotion"],
#                         "gold_emotions": parsed["gold_emotions"],
#                         "gold_start": parsed["gold_start"],
#                         "gold_end": parsed["gold_end"],
#                         "gold_spans": parsed["gold_spans"],
#                         "target_segment_count": parsed["target_segment_count"],
#                     })

#                     if max_samples is not None and len(self.samples) >= int(max_samples):
#                         break

#             if max_samples is not None and len(self.samples) >= int(max_samples):
#                 break

#         print(f"Loaded {len(self.samples)} GRPO samples.")

#     def __len__(self):
#         return len(self.samples)

#     def _get_audio_path(self, sample):
#         path = Path(sample["media_path"])

#         if sample["media_type"] == "audio":
#             return path

#         safe_id = str(sample["id"]).replace("/", "_")
#         wav_path = self.cache_dir / sample["dataset"] / f"{safe_id}.wav"

#         return extract_audio(path, wav_path, sr=self.sr)

#     def __getitem__(self, idx):
#         sample = self.samples[idx]
#         audio_path = self._get_audio_path(sample)

#         audio = load_audio(
#             audio_path,
#             sr=self.sr,
#             max_seconds=self.max_seconds,
#         )

#         target_text = sample["target_text"]

#         if self.augment_edge_audio:
#             audio, target_text = add_random_start_end_padding(
#                 audio=audio,
#                 target_text=target_text,
#                 sr=self.sr,
#                 max_seconds=self.max_seconds,
#                 pad_min=self.pad_min,
#                 pad_max=self.pad_max,
#                 pad_modes=self.pad_modes,
#                 noise_std=self.noise_std,
#                 timestamp_step=float(cfg_get(self.cfg, "data.timestamp_step", 0.25)),
#             )

#             parsed = parse_target_text(target_text)
#         else:
#             parsed = {
#                 "gold_speech": sample["gold_speech"],
#                 "gold_speeches": sample.get("gold_speeches", [sample["gold_speech"]] if sample.get("gold_speech") else []),
#                 "gold_tone": sample["gold_tone"],
#                 "gold_tones": sample.get("gold_tones", [sample["gold_tone"]] if sample.get("gold_tone") else []),
#                 "gold_emotion": sample["gold_emotion"],
#                 "gold_emotions": sample.get("gold_emotions", [sample["gold_emotion"]] if sample.get("gold_emotion") else []),
#                 "gold_start": sample["gold_start"],
#                 "gold_end": sample["gold_end"],
#                 "gold_spans": sample.get("gold_spans", []),
#                 "target_segment_count": sample.get("target_segment_count", 1),
#             }

#         return {
#             "prompt": self.prompt_builder.build_prompt(),
#             "audio": audio,
#             "id": sample["id"],
#             "dataset": sample["dataset"],
#             "target_text": target_text,
#             "target_segment_count": parsed["target_segment_count"],
#             "gold_speech": parsed["gold_speech"],
#             "gold_speeches": parsed["gold_speeches"],
#             "gold_tone": parsed["gold_tone"],
#             "gold_tones": parsed["gold_tones"],
#             "gold_emotion": parsed["gold_emotion"],
#             "gold_emotions": parsed["gold_emotions"],
#             "gold_start": parsed["gold_start"],
#             "gold_end": parsed["gold_end"],
#             "gold_spans": parsed["gold_spans"],
#         }




# # ============================================================
# # Evaluation dataset and metrics
# # ============================================================

# class AudioJsonlEvalDataset(Dataset):
#     def __init__(
#         self,
#         name,
#         jsonl_path,
#         audio_root=None,
#         video_root=None,
#         sr=16000,
#         max_seconds=30.0,
#         timestamp_step=0.25,
#         cache_dir="./cached_eval_audio_manual_grpo",
#         max_samples=None,
#         skip_bad_samples=True,
#     ):
#         self.name = str(name)
#         self.jsonl_path = expand_path(jsonl_path)
#         self.audio_root = expand_path(audio_root) if audio_root else self.jsonl_path.parent
#         self.video_root = expand_path(video_root) if video_root else self.jsonl_path.parent
#         self.sr = sr
#         self.max_seconds = max_seconds
#         self.timestamp_step = timestamp_step
#         self.cache_dir = rank_cache_dir(cache_dir)
#         self.samples = []
#         self.skipped = 0

#         if not self.jsonl_path.exists():
#             raise FileNotFoundError(f"Eval JSONL not found: {self.jsonl_path}")

#         with self.jsonl_path.open("r", encoding="utf-8") as f:
#             for line_no, line in enumerate(f, start=1):
#                 if not line.strip():
#                     continue

#                 try:
#                     record = json.loads(line)

#                     if not keep_eval_sample(record):
#                         self.skipped += 1
#                         continue

#                     media_path, media_type = resolve_media_path(
#                         record=record,
#                         audio_root=self.audio_root,
#                         video_root=self.video_root,
#                     )

#                     if media_path is None or not Path(media_path).exists():
#                         self.skipped += 1
#                         if not skip_bad_samples:
#                             raise FileNotFoundError(
#                                 f"Missing eval media at {self.name}:{line_no}: {media_path}"
#                             )
#                         continue

#                     gold_text = get_target_text(record)
#                     gold_text = normalize_emotions_in_text(gold_text)
#                     gold_text = quantize_timestamps(
#                         gold_text,
#                         max_time=max_seconds,
#                         step=timestamp_step,
#                     )

#                     record_for_gold = dict(record)
#                     record_for_gold["final_target_text"] = gold_text

#                     self.samples.append({
#                         "id": record.get("id", media_path.stem),
#                         "dataset": record.get("dataset", self.name),
#                         "record": record_for_gold,
#                         "media_path": str(media_path),
#                         "media_type": media_type,
#                         "gold_text": gold_text,
#                         "gold_emotion": get_gold_emotion(record_for_gold),
#                         "gold_emotions": get_gold_emotions(record_for_gold),
#                         "gold_spans": get_gold_spans(record_for_gold),
#                         "target_segment_count": get_target_segment_count(gold_text),
#                     })

#                     if max_samples is not None and len(self.samples) >= int(max_samples):
#                         break

#                 except Exception as e:
#                     self.skipped += 1
#                     if not skip_bad_samples:
#                         raise
#                     if self.skipped <= 10 and is_main_process():
#                         print(f"[WARN] Skipping eval sample {self.name}:{line_no}: {e}")

#         print(f"[{self.name}] Loaded {len(self.samples)} eval samples. Skipped {self.skipped}.")

#     def __len__(self):
#         return len(self.samples)

#     def _get_audio_path(self, sample):
#         path = Path(sample["media_path"])

#         if sample["media_type"] == "audio":
#             return path

#         safe_id = str(sample["id"]).replace("/", "_")
#         wav_path = self.cache_dir / sample["dataset"] / f"{safe_id}.wav"
#         return extract_audio(path, wav_path, sr=self.sr)

#     def __getitem__(self, idx):
#         sample = self.samples[idx]
#         audio_path = self._get_audio_path(sample)

#         audio = load_audio(
#             audio_path,
#             sr=self.sr,
#             max_seconds=self.max_seconds,
#         )

#         return {
#             **sample,
#             "audio": audio,
#         }


# def load_eval_datasets(cfg):
#     eval_enabled = bool(cfg_get(cfg, "eval.enabled", False))
#     if not eval_enabled:
#         return []

#     config_path = cfg_get(cfg, "eval.config_path", None)
#     if config_path is None:
#         return []

#     config_path = expand_path(config_path)
#     strict = bool(cfg_get(cfg, "eval.strict_config", False))
#     skip_bad_samples = bool(cfg_get(cfg, "eval.skip_bad_samples", True))

#     if not config_path.exists():
#         msg = f"Eval config not found: {config_path}"
#         if strict:
#             raise FileNotFoundError(msg)
#         if is_main_process():
#             print(f"[WARN] {msg}. Continuing without eval.")
#         return []

#     sr = int(cfg_get(cfg, "data.sr", 16000))
#     max_seconds = float(cfg_get(cfg, "data.max_seconds", 30.0))
#     timestamp_step = float(cfg_get(cfg, "data.timestamp_step", 0.25))
#     cache_dir = cfg_get(cfg, "eval.cache_dir", "./cached_eval_audio_manual_grpo")
#     # Intentionally load all eval samples. Do not cap eval with eval.max_samples_per_dataset.
#     max_samples = None

#     with config_path.open("r", encoding="utf-8") as f:
#         dataset_configs = json.load(f)

#     eval_datasets = []
#     for ds_cfg in dataset_configs:
#         try:
#             ds = AudioJsonlEvalDataset(
#                 name=ds_cfg["name"],
#                 jsonl_path=ds_cfg["jsonl_path"],
#                 audio_root=ds_cfg.get("audio_root"),
#                 video_root=ds_cfg.get("video_root"),
#                 sr=sr,
#                 max_seconds=max_seconds,
#                 timestamp_step=timestamp_step,
#                 cache_dir=cache_dir,
#                 max_samples=max_samples,
#                 skip_bad_samples=skip_bad_samples,
#             )
#             if len(ds) > 0:
#                 eval_datasets.append(ds)
#             elif is_main_process():
#                 print(f"[WARN] Eval dataset {ds.name} has 0 valid samples; skipping it.")
#         except Exception as e:
#             if strict:
#                 raise
#             if is_main_process():
#                 print(f"[WARN] Skipping eval dataset {ds_cfg.get('name', '<unknown>')}: {e}")

#     return eval_datasets


# def resolve_scaled_max_new_tokens(cfg, base_tokens, target_text=None, segment_count=None, cap_path="training.max_new_tokens_cap"):
#     """Increase generation length for concatenated targets without changing prompts."""
#     base_tokens = int(base_tokens)
#     if not bool(cfg_get(cfg, "generation.auto_scale_max_new_tokens_for_concat", True)):
#         return base_tokens

#     if segment_count is None:
#         segment_count = get_target_segment_count(target_text)
#     segment_count = max(1, int(segment_count or 1))

#     per_segment = int(cfg_get(cfg, "generation.tokens_per_target_segment", 90))
#     cap = int(cfg_get(cfg, cap_path, max(base_tokens, 512)))
#     scaled = max(base_tokens, segment_count * per_segment)
#     return int(min(scaled, cap))


# @torch.no_grad()
# def generate_eval_prediction(
#     model,
#     processor,
#     prompt_builder,
#     audio,
#     sr=16000,
#     max_new_tokens=200,
# ):
#     model.eval()

#     prompt = prompt_builder.build_prompt()
#     text = processor.apply_chat_template(
#         prompt,
#         add_generation_prompt=True,
#         tokenize=False,
#     )

#     inputs = processor(
#         text=[text],
#         audio=[audio],
#         sampling_rate=sr,
#         return_tensors="pt",
#         padding=True,
#     )

#     inputs = move_to_model_device(inputs, model)
#     input_len = inputs["input_ids"].shape[1]

#     output_ids = model.generate(
#         **inputs,
#         max_new_tokens=max_new_tokens,
#         do_sample=False,
#         pad_token_id=processor.tokenizer.pad_token_id,
#         eos_token_id=processor.tokenizer.eos_token_id,
#         use_cache=True,
#     )

#     gen_ids = output_ids[:, input_len:]

#     pred = processor.batch_decode(
#         gen_ids,
#         skip_special_tokens=False,
#     )[0]

#     return clean_generated_completion(pred, processor.tokenizer)


# def summarize_eval_items(dataset_name, items, global_step, timestamp_tolerance, pred_path):
#     """
#     Build emotion/timestamp summary from gathered per-sample predictions.

#     Concat-aware emotion metrics:
#     - emotion_accuracy: exact ordered sequence accuracy, kept for compatibility
#     - emotion_segment_accuracy: per-segment ordered emotion accuracy
#     """
#     emotion_sequence_correct = 0
#     emotion_sequence_total = 0
#     emotion_segment_correct = 0
#     emotion_segment_total = 0
#     missing_emotions = 0
#     extra_emotions = 0

#     ts_total_gold_spans = 0
#     ts_total_pred_spans = 0
#     ts_total_matched_spans = 0

#     ts_start_correct = 0
#     ts_end_correct = 0
#     ts_span_correct = 0

#     all_start_errors = []
#     all_end_errors = []
#     all_span_errors = []

#     missing_spans = 0
#     extra_spans = 0

#     per_emotion = defaultdict(lambda: {"correct": 0, "total": 0})

#     for item in items:
#         gold_emotions = item.get("gold_emotions") or [item.get("gold_emotion", "unknown")]
#         pred_emotions = item.get("pred_emotions") or [item.get("pred_emotion", "unknown")]
#         gold_spans = item["gold_spans"]
#         pred_spans = item["pred_spans"]

#         em = sequence_emotion_metrics(gold_emotions, pred_emotions)
#         emotion_sequence_correct += int(em["sequence_correct"])
#         emotion_sequence_total += 1
#         emotion_segment_correct += int(em["segment_correct"])
#         emotion_segment_total += int(em["segment_total"])
#         missing_emotions += int(em["missing_emotions"])
#         extra_emotions += int(em["extra_emotions"])

#         n = min(len(gold_emotions), len(pred_emotions))
#         for j, gold_emotion in enumerate(gold_emotions):
#             ok = j < n and normalize_emotion_label(pred_emotions[j]) == normalize_emotion_label(gold_emotion)
#             per_emotion[gold_emotion]["correct"] += int(ok)
#             per_emotion[gold_emotion]["total"] += 1

#         ts = timestamp_metrics_for_sample(
#             gold_spans=gold_spans,
#             pred_spans=pred_spans,
#             tol=timestamp_tolerance,
#         )

#         ts_total_gold_spans += ts["n_gold_spans"]
#         ts_total_pred_spans += ts["n_pred_spans"]
#         ts_total_matched_spans += ts["n_matched_spans"]

#         missing_spans += ts["missing_spans"]
#         extra_spans += ts["extra_spans"]

#         ts_start_correct += ts["start_correct"]
#         ts_end_correct += ts["end_correct"]
#         ts_span_correct += ts["span_correct"]

#         all_start_errors.extend(ts["start_abs_errors"])
#         all_end_errors.extend(ts["end_abs_errors"])
#         all_span_errors.extend(ts["span_abs_errors"])

#     emotion_sequence_acc = emotion_sequence_correct / max(emotion_sequence_total, 1)
#     emotion_segment_acc = emotion_segment_correct / max(emotion_segment_total, 1)

#     start_acc = ts_start_correct / max(ts_total_matched_spans, 1)
#     end_acc = ts_end_correct / max(ts_total_matched_spans, 1)
#     span_acc = ts_span_correct / max(ts_total_matched_spans, 1)

#     mean_start_mae = float(np.mean(all_start_errors)) if all_start_errors else None
#     mean_end_mae = float(np.mean(all_end_errors)) if all_end_errors else None
#     mean_span_mae = float(np.mean(all_span_errors)) if all_span_errors else None

#     per_emotion_summary = {
#         em: {
#             "accuracy": values["correct"] / max(values["total"], 1),
#             "correct": values["correct"],
#             "total": values["total"],
#         }
#         for em, values in sorted(per_emotion.items())
#     }

#     return {
#         "dataset": dataset_name,
#         "step": global_step,
#         "num_samples": emotion_sequence_total,
#         "emotion_accuracy": emotion_sequence_acc,
#         "emotion_sequence_accuracy": emotion_sequence_acc,
#         "emotion_sequence_correct": emotion_sequence_correct,
#         "emotion_sequence_total": emotion_sequence_total,
#         "emotion_segment_accuracy": emotion_segment_acc,
#         "emotion_segment_correct": emotion_segment_correct,
#         "emotion_segment_total": emotion_segment_total,
#         "total_gold_emotions": emotion_segment_total,
#         "total_pred_emotions": sum(len(item.get("pred_emotions") or []) for item in items),
#         "missing_emotions": missing_emotions,
#         "extra_emotions": extra_emotions,
#         "timestamp_tolerance_sec": timestamp_tolerance,
#         "timestamp_start_accuracy": start_acc,
#         "timestamp_end_accuracy": end_acc,
#         "timestamp_span_accuracy": span_acc,
#         "timestamp_start_mae_sec": mean_start_mae,
#         "timestamp_end_mae_sec": mean_end_mae,
#         "timestamp_span_mae_sec": mean_span_mae,
#         "total_gold_spans": ts_total_gold_spans,
#         "total_pred_spans": ts_total_pred_spans,
#         "total_matched_spans": ts_total_matched_spans,
#         "missing_spans": missing_spans,
#         "extra_spans": extra_spans,
#         "per_emotion": per_emotion_summary,
#         "predictions_path": str(pred_path),
#     }


# def evaluate_one_dataset_grpo(
#     model,
#     processor,
#     prompt_builder,
#     dataset,
#     cfg,
#     global_step,
#     accelerator=None,
# ):
#     """
#     DDP-safe eval.

#     Every rank evaluates a non-overlapping shard:
#         rank 0 -> 0, world_size, 2*world_size, ...
#         rank 1 -> 1, 1+world_size, ...

#     Then all ranks gather Python prediction objects. Only rank 0 writes the
#     combined JSONL, computes the final summary, prints examples, and logs W&B.
#     This avoids the NCCL timeout caused by rank 0 doing all generation while
#     the other ranks wait.
#     """
#     sr = int(cfg_get(cfg, "data.sr", 16000))
#     max_new_tokens = int(cfg_get(cfg, "eval.max_new_tokens", 200))
#     timestamp_tolerance = float(cfg_get(cfg, "eval.timestamp_tolerance", 0.25))
#     print_first = int(cfg_get(cfg, "eval.print_first", 3))
#     output_dir = expand_path(cfg_get(cfg, "eval.output_dir", cfg_get(cfg, "model.output_dir", "./qwen2_audio_manual_grpo")))

#     rank = accelerator.process_index if accelerator is not None else get_rank()
#     world_size = accelerator.num_processes if accelerator is not None else get_world_size()
#     main_proc = accelerator is None or accelerator.is_main_process

#     # Intentionally evaluate all samples. Do not cap eval with eval.max_samples_per_dataset.
#     n = len(dataset)


#     model.eval()
#     local_items = []

#     if main_proc:
#         print(
#             f"[{dataset.name}] Distributed eval: "
#             f"{n} samples across {world_size} rank(s)."
#         )

#     if bool(cfg_get(cfg, "lumi.empty_cache_before_eval", True)):
#         empty_gpu_cache()

#     skip_bad_eval_samples = bool(cfg_get(cfg, "eval.skip_bad_samples", True))

#     for i in range(rank, n, world_size):
#         try:
#             ex = dataset[i]

#             sample_max_new_tokens = resolve_scaled_max_new_tokens(
#                 cfg=cfg,
#                 base_tokens=max_new_tokens,
#                 target_text=ex.get("gold_text", ""),
#                 segment_count=ex.get("target_segment_count"),
#                 cap_path="eval.max_new_tokens_cap",
#             )

#             pred_text = generate_eval_prediction(
#                 model=model,
#                 processor=processor,
#                 prompt_builder=prompt_builder,
#                 audio=ex["audio"],
#                 sr=sr,
#                 max_new_tokens=sample_max_new_tokens,
#             )

#             gold_emotions = ex.get("gold_emotions") or [ex["gold_emotion"]]
#             pred_emotions = extract_emotions_from_text(pred_text)
#             gold_emotion = gold_emotions[-1] if gold_emotions else "unknown"
#             pred_emotion = pred_emotions[-1] if pred_emotions else "unknown"

#             gold_spans = ex["gold_spans"]
#             pred_spans = extract_timestamp_spans(pred_text)

#             em_metrics = sequence_emotion_metrics(gold_emotions, pred_emotions)
#             is_emotion_correct = bool(em_metrics["sequence_correct"])

#             local_items.append({
#                 "sample_index": i,
#                 "rank": rank,
#                 "id": ex["id"],
#                 "dataset": ex["dataset"],
#                 "gold_emotion": gold_emotion,
#                 "pred_emotion": pred_emotion,
#                 "gold_emotions": gold_emotions,
#                 "pred_emotions": pred_emotions,
#                 "emotion_correct": is_emotion_correct,
#                 "emotion_sequence_correct": is_emotion_correct,
#                 "emotion_segment_correct": em_metrics["segment_correct"],
#                 "emotion_segment_total": em_metrics["segment_total"],
#                 "missing_emotions": em_metrics["missing_emotions"],
#                 "extra_emotions": em_metrics["extra_emotions"],
#                 "gold_spans": gold_spans,
#                 "pred_spans": pred_spans,
#                 "num_gold_spans": len(gold_spans),
#                 "num_pred_spans": len(pred_spans),
#                 "max_new_tokens": sample_max_new_tokens,
#                 "prediction": pred_text,
#                 "gold_text": ex["gold_text"],
#             })

#         except Exception as e:
#             if not skip_bad_eval_samples:
#                 raise
#             local_items.append({
#                 "sample_index": i,
#                 "rank": rank,
#                 "error": str(e),
#                 "id": getattr(dataset, "samples", [{}])[i].get("id", ""),
#             })
#             if len(local_items) <= 10:
#                 print(f"[rank {rank}] [WARN] Skipping eval item {dataset.name}[{i}]: {e}")

#     empty_gpu_cache()

#     gathered_items = all_gather_object(local_items)
#     all_items = flatten_list(gathered_items)
#     error_items = [x for x in all_items if "error" in x]
#     all_items = [x for x in all_items if "error" not in x]
#     all_items = sorted(all_items, key=lambda x: x["sample_index"])

#     if not main_proc:
#         return None

#     pred_dir = output_dir / "predictions"
#     pred_dir.mkdir(parents=True, exist_ok=True)
#     pred_path = pred_dir / f"{safe_filename(dataset.name)}_step_{global_step}.jsonl"

#     with pred_path.open("w", encoding="utf-8") as f_pred:
#         for item in all_items:
#             f_pred.write(json.dumps(item, ensure_ascii=False) + "\n")

#     if error_items and main_proc:
#         print(f"[WARN] {len(error_items)} eval item(s) failed and were skipped for {dataset.name}.")

#     for item in all_items[:print_first]:
#         print("\n" + "-" * 80)
#         print(f"[{dataset.name}] sample {item['sample_index']}: {item['id']} | rank={item['rank']}")
#         print("-" * 80)
#         print("GOLD EMOTIONS:", item.get("gold_emotions", [item.get("gold_emotion")]))
#         print("PRED EMOTIONS:", item.get("pred_emotions", [item.get("pred_emotion")]))
#         print("EMOTION SEQUENCE OK:", item["emotion_correct"])
#         print("GOLD SPANS:", item["gold_spans"])
#         print("PRED SPANS:", item["pred_spans"])
#         print("\nPRED TEXT:")
#         print(item["prediction"])
#         print("\nGOLD TEXT:")
#         print(item["gold_text"])

#     summary = summarize_eval_items(
#         dataset_name=dataset.name,
#         items=all_items,
#         global_step=global_step,
#         timestamp_tolerance=timestamp_tolerance,
#         pred_path=pred_path,
#     )

#     return summary


# def run_grpo_evaluation(
#     policy_model,
#     processor,
#     prompt_builder,
#     eval_datasets,
#     cfg,
#     global_step,
#     accelerator=None,
# ):
#     """
#     Run eval without disabling multi-GPU training.

#     Unlike the old version, this function is called by every rank. Every rank
#     generates predictions for its shard, then rank 0 merges/writes/logs.
#     """
#     if not eval_datasets:
#         return []

#     if accelerator is not None:
#         accelerator.wait_for_everyone()

#     main_proc = accelerator is None or accelerator.is_main_process

#     model_for_eval = (
#         accelerator.unwrap_model(policy_model)
#         if accelerator is not None
#         else policy_model
#     )

#     all_summaries = []

#     if main_proc:
#         print("\n" + "=" * 80)
#         print(f"JSONL devset emotion + timestamp distributed evaluation at step {global_step}")
#         print("=" * 80)

#     for dataset in eval_datasets:
#         if main_proc:
#             print("\n" + "#" * 80)
#             print(f"Evaluating: {dataset.name}")
#             print("#" * 80)

#         summary = evaluate_one_dataset_grpo(
#             model=model_for_eval,
#             processor=processor,
#             prompt_builder=prompt_builder,
#             dataset=dataset,
#             cfg=cfg,
#             global_step=global_step,
#             accelerator=accelerator,
#         )

#         if main_proc and summary is not None:
#             all_summaries.append(summary)

#             print("\n" + "#" * 80)
#             print(f"SUMMARY: {dataset.name}")
#             print("#" * 80)
#             print(json.dumps(summary, indent=2, ensure_ascii=False))

#     if main_proc:
#         output_dir = expand_path(cfg_get(cfg, "eval.output_dir", cfg_get(cfg, "model.output_dir", "./qwen2_audio_manual_grpo")))
#         summary_dir = output_dir / "summaries"
#         summary_dir.mkdir(parents=True, exist_ok=True)
#         summary_path = summary_dir / f"eval_step_{global_step}.json"

#         with summary_path.open("w", encoding="utf-8") as f:
#             json.dump(all_summaries, f, indent=2, ensure_ascii=False)

#         if wandb is not None and wandb.run is not None:
#             log_data = {}
#             for summary in all_summaries:
#                 prefix = summary["dataset"]
#                 log_data[f"{prefix}/emotion_accuracy"] = summary["emotion_accuracy"]
#                 log_data[f"{prefix}/emotion_sequence_accuracy"] = summary.get("emotion_sequence_accuracy", summary["emotion_accuracy"])
#                 log_data[f"{prefix}/emotion_segment_accuracy"] = summary.get("emotion_segment_accuracy", summary["emotion_accuracy"])
#                 log_data[f"{prefix}/missing_emotions"] = summary.get("missing_emotions", 0)
#                 log_data[f"{prefix}/extra_emotions"] = summary.get("extra_emotions", 0)
#                 log_data[f"{prefix}/timestamp_start_accuracy"] = summary["timestamp_start_accuracy"]
#                 log_data[f"{prefix}/timestamp_end_accuracy"] = summary["timestamp_end_accuracy"]
#                 log_data[f"{prefix}/timestamp_span_accuracy"] = summary["timestamp_span_accuracy"]

#                 if summary["timestamp_start_mae_sec"] is not None:
#                     log_data[f"{prefix}/timestamp_start_mae_sec"] = summary["timestamp_start_mae_sec"]
#                 if summary["timestamp_end_mae_sec"] is not None:
#                     log_data[f"{prefix}/timestamp_end_mae_sec"] = summary["timestamp_end_mae_sec"]
#                 if summary["timestamp_span_mae_sec"] is not None:
#                     log_data[f"{prefix}/timestamp_span_mae_sec"] = summary["timestamp_span_mae_sec"]

#                 log_data[f"{prefix}/missing_spans"] = summary["missing_spans"]
#                 log_data[f"{prefix}/extra_spans"] = summary["extra_spans"]
#                 log_data[f"{prefix}/num_samples"] = summary["num_samples"]

#             if log_data:
#                 wandb.log(log_data, step=global_step)

#     if accelerator is not None:
#         accelerator.wait_for_everyone()

#     policy_model.train()
#     return all_summaries


# # ============================================================
# # Rewards
# # ============================================================

# class RewardComputer:
#     def __init__(self, cfg, device):
#         self.cfg = cfg
#         self.device = device

#         self.max_seconds = float(cfg_get(cfg, "data.max_seconds", 30.0))
#         self.format_weight = float(cfg_get(cfg, "rewards.format_weight", 0.15))
#         self.timestamp_weight = float(cfg_get(cfg, "rewards.timestamp_weight", 0.20))
#         self.emotion_weight = float(cfg_get(cfg, "rewards.emotion_weight", 0.25))
#         self.speech_weight = float(cfg_get(cfg, "rewards.speech_weight", 0.20))
#         self.tone_weight = float(cfg_get(cfg, "rewards.tone_weight", 0.20))
#         self.max_allowed_wer = float(cfg_get(cfg, "rewards.max_allowed_wer", 0.15))
#         self.timestamp_tolerance = float(
#             cfg_get(cfg, "rewards.timestamp_total_error_tolerance_sec", 1.0)
#         )

#         tone_encoder_model = cfg_get(
#             cfg,
#             "rewards.tone_encoder_model",
#             "sentence-transformers/all-mpnet-base-v2",
#         )

#         tone_encoder_device = cfg_get(
#             cfg,
#             "rewards.tone_encoder_device",
#             "cpu",
#         )

#         self.tone_encoder = SentenceTransformer(
#             tone_encoder_model,
#             device=tone_encoder_device,
#         )

#     def format_reward_single(self, text, target_segment_count=1):
#         lower = str(text).lower()
#         target_segment_count = max(1, int(target_segment_count or 1))

#         speech_count = len(re.findall(r"\[speech\]", lower))
#         tone_count = len(re.findall(r"\[tone\]", lower))
#         emotion_count = len(re.findall(r"\[emotion\]", lower))

#         pred_spans = extract_timestamp_spans(text)
#         valid_spans = [
#             (s, e)
#             for s, e in pred_spans
#             if e > s and 0.0 <= s <= self.max_seconds and 0.0 <= e <= self.max_seconds
#         ]

#         speech_cov = min(speech_count / target_segment_count, 1.0)
#         tone_cov = min(tone_count / target_segment_count, 1.0)
#         emotion_cov = min(emotion_count / target_segment_count, 1.0)
#         time_cov = min(len(valid_spans) / target_segment_count, 1.0)

#         pred_segment_count = max(speech_count, tone_count, emotion_count, len(pred_spans), 0)
#         if pred_segment_count == target_segment_count:
#             count_score = 1.0
#         else:
#             count_score = max(0.0, 1.0 - abs(pred_segment_count - target_segment_count) / target_segment_count)

#         score = (
#             0.20 * speech_cov
#             + 0.20 * tone_cov
#             + 0.20 * emotion_cov
#             + 0.25 * time_cov
#             + 0.15 * count_score
#         )

#         return float(score)

#     def timestamp_reward_single(self, text, gold_start=None, gold_end=None, gold_spans=None):
#         if gold_spans is None:
#             if gold_start is None or gold_end is None:
#                 return 0.0
#             gold_spans = [(gold_start, gold_end)]

#         gold_spans = list(gold_spans or [])
#         pred_spans = extract_timestamp_spans(text)

#         if not gold_spans or not pred_spans:
#             return 0.0

#         total = 0.0
#         n = min(len(gold_spans), len(pred_spans))

#         for i in range(n):
#             pred_start, pred_end = pred_spans[i]
#             gold_start, gold_end = gold_spans[i]

#             if pred_start is None or pred_end is None or pred_end <= pred_start:
#                 continue

#             try:
#                 gold_start = float(gold_start)
#                 gold_end = float(gold_end)
#             except Exception:
#                 continue

#             err = abs(pred_start - gold_start) + abs(pred_end - gold_end)
#             total += max(0.0, 1.0 - err / self.timestamp_tolerance)

#         # Missing gold spans contribute zero, which matters for concat samples.
#         return float(total / max(len(gold_spans), 1))

#     def emotion_reward_single(self, text, gold_emotion=None, gold_emotions=None):
#         if gold_emotions is None:
#             gold_emotions = [gold_emotion] if gold_emotion is not None else []

#         gold_emotions = [normalize_emotion_label(e) for e in gold_emotions if e is not None]
#         pred_emotions = extract_emotions_from_text(text)

#         if not gold_emotions:
#             return 0.0

#         em = sequence_emotion_metrics(gold_emotions, pred_emotions)
#         return float(em["segment_correct"] / max(em["segment_total"], 1))

#     def speech_reward_single(self, text, gold_speech=None, gold_speeches=None):
#         if gold_speeches is None:
#             gold_speeches = [gold_speech] if gold_speech is not None else []

#         gold_speeches = [str(s) for s in gold_speeches if str(s).strip()]
#         if not gold_speeches:
#             return None

#         pred_speeches = extract_speeches(text)
#         if not pred_speeches:
#             return 0.0

#         total = 0.0
#         n = min(len(gold_speeches), len(pred_speeches))

#         for i in range(n):
#             wer = word_error_rate(pred_speeches[i], gold_speeches[i])
#             if wer is None:
#                 continue
#             if wer <= self.max_allowed_wer:
#                 total += 1.0
#             else:
#                 total += max(
#                     0.0,
#                     1.0 - ((wer - self.max_allowed_wer) / (1.0 - self.max_allowed_wer)),
#                 )

#         # Missing gold speech segments contribute zero.
#         return float(total / max(len(gold_speeches), 1))

#     def tone_rewards_batch(self, completions, gold_tone=None, gold_tones=None):
#         if gold_tones is None:
#             gold_tones = [gold_tone] if gold_tone is not None else []

#         gold_tones = [str(t) for t in gold_tones if str(t).strip()]
#         if not gold_tones:
#             return [None for _ in completions]

#         rewards = [0.0 for _ in completions]
#         pred_tones_for_encoding = []
#         gold_tones_for_encoding = []
#         pair_indices = []

#         for completion_idx, text in enumerate(completions):
#             pred_tones = extract_tones(text)
#             n = min(len(gold_tones), len(pred_tones))

#             for seg_idx in range(n):
#                 if not str(pred_tones[seg_idx]).strip():
#                     continue
#                 pred_tones_for_encoding.append(pred_tones[seg_idx])
#                 gold_tones_for_encoding.append(gold_tones[seg_idx])
#                 pair_indices.append(completion_idx)

#         if len(pair_indices) == 0:
#             return rewards

#         with torch.no_grad():
#             pred_emb = self.tone_encoder.encode(
#                 pred_tones_for_encoding,
#                 convert_to_tensor=True,
#                 normalize_embeddings=True,
#                 show_progress_bar=False,
#             )

#             gold_emb = self.tone_encoder.encode(
#                 gold_tones_for_encoding,
#                 convert_to_tensor=True,
#                 normalize_embeddings=True,
#                 show_progress_bar=False,
#             )

#             sims = (pred_emb * gold_emb).sum(dim=-1)
#             sims = ((sims + 1.0) / 2.0).detach().cpu().tolist()

#         for completion_idx, score in zip(pair_indices, sims):
#             rewards[completion_idx] += float(score) / max(len(gold_tones), 1)

#         return rewards

#     def score_completions(self, completions, sample):
#         gold_tones = sample.get("gold_tones", None)
#         if gold_tones is None:
#             gold_tones = [sample.get("gold_tone", "")] if sample.get("gold_tone", "") else []

#         tone_rewards = self.tone_rewards_batch(
#             completions=completions,
#             gold_tones=gold_tones,
#         )

#         all_scores = []
#         all_details = []

#         target_segment_count = int(sample.get("target_segment_count", 1) or 1)
#         gold_emotions = sample.get("gold_emotions", None)
#         if gold_emotions is None:
#             gold_emotions = [sample.get("gold_emotion", "unknown")]
#         gold_speeches = sample.get("gold_speeches", None)
#         if gold_speeches is None:
#             gold_speeches = [sample.get("gold_speech", "")] if sample.get("gold_speech", "") else []
#         gold_spans = sample.get("gold_spans", None)
#         if gold_spans is None:
#             gs = sample.get("gold_start")
#             ge = sample.get("gold_end")
#             gold_spans = [(gs, ge)] if gs is not None and ge is not None else []

#         for text, tone_score in zip(completions, tone_rewards):
#             fmt = self.format_reward_single(
#                 text,
#                 target_segment_count=target_segment_count,
#             )

#             ts = self.timestamp_reward_single(
#                 text,
#                 gold_spans=gold_spans,
#             )

#             emo = self.emotion_reward_single(
#                 text,
#                 gold_emotions=gold_emotions,
#             )

#             speech = self.speech_reward_single(
#                 text,
#                 gold_speeches=gold_speeches,
#             )

#             pred_emotions = extract_emotions_from_text(text)
#             em_metrics = sequence_emotion_metrics(gold_emotions, pred_emotions)

#             components = []
#             weights = []

#             components.append(fmt)
#             weights.append(self.format_weight)

#             components.append(ts)
#             weights.append(self.timestamp_weight)

#             components.append(emo)
#             weights.append(self.emotion_weight)

#             if speech is not None:
#                 components.append(speech)
#                 weights.append(self.speech_weight)

#             if tone_score is not None:
#                 components.append(tone_score)
#                 weights.append(self.tone_weight)

#             weight_sum = sum(weights)
#             weights = [w / weight_sum for w in weights]

#             final_reward = sum(w * c for w, c in zip(weights, components))

#             all_scores.append(float(final_reward))

#             all_details.append({
#                 "format": fmt,
#                 "timestamp": ts,
#                 "emotion": emo,
#                 "emotion_sequence_correct": em_metrics["sequence_correct"],
#                 "emotion_segment_correct": em_metrics["segment_correct"],
#                 "emotion_segment_total": em_metrics["segment_total"],
#                 "missing_emotions": em_metrics["missing_emotions"],
#                 "extra_emotions": em_metrics["extra_emotions"],
#                 "speech": speech,
#                 "tone": tone_score,
#                 "target_segment_count": target_segment_count,
#                 "pred_segment_count": get_target_segment_count(text),
#                 "final": float(final_reward),
#             })

#         return all_scores, all_details


# # ============================================================
# # Model helpers
# # ============================================================

# def check_timestamp_tokens(processor, max_seconds=30.0, step=0.25):
#     vocab = processor.tokenizer.get_vocab()

#     required_values = sorted({
#         0.0,
#         float(step),
#         min(1.0, float(max_seconds)),
#         float(max_seconds),
#     })
#     required = [f"<|{value:.2f}|>" for value in required_values]
#     missing = [tok for tok in required if tok not in vocab]

#     if missing:
#         raise ValueError(
#             "Missing timestamp tokens in tokenizer. "
#             f"Missing: {missing}. "
#             "The timestamp tokens must be added before loading/resizing the model."
#         )

#     print("Timestamp token check passed.")


# def validate_lora_dir(path):
#     path = expand_path(path)

#     if not (path / "adapter_config.json").exists():
#         raise FileNotFoundError(
#             f"Could not find adapter_config.json in: {path}\n\n"
#             "This is not a valid PEFT LoRA adapter directory.\n"
#             "Set model.sft_checkpoint_dir to the folder that directly contains:\n"
#             "- adapter_config.json\n"
#             "- adapter_model.safetensors or adapter_model.bin"
#         )

#     return str(path)


# def load_policy_model_and_processor(cfg, accelerator=None):
#     base_model_id = cfg_get(cfg, "model.base_model_id")
#     sft_checkpoint_dir = cfg_get(cfg, "model.sft_checkpoint_dir")
#     use_4bit = bool(cfg_get(cfg, "model.use_4bit", False))
#     bf16 = bool(cfg_get(cfg, "model.bf16", True))
#     gradient_checkpointing = bool(cfg_get(cfg, "model.gradient_checkpointing", True))

#     max_seconds = float(cfg_get(cfg, "data.max_seconds", 30.0))
#     timestamp_step = float(cfg_get(cfg, "data.timestamp_step", 0.25))

#     if base_model_id is None:
#         raise ValueError("Missing config value: model.base_model_id")

#     if sft_checkpoint_dir is None:
#         raise ValueError("Missing config value: model.sft_checkpoint_dir")

#     sft_checkpoint_dir = validate_lora_dir(sft_checkpoint_dir)

#     main_proc = accelerator is None or accelerator.is_main_process

#     processor_source = cfg_get(cfg, "model.processor_dir", None)
#     if processor_source is not None:
#         processor_source = str(expand_path(processor_source))

#     if processor_source is None:
#         sft_path = Path(sft_checkpoint_dir)
#         tokenizer_markers = [
#             "tokenizer_config.json",
#             "tokenizer.json",
#             "special_tokens_map.json",
#         ]

#         if any((sft_path / marker).exists() for marker in tokenizer_markers):
#             processor_source = str(sft_path)
#         else:
#             processor_source = base_model_id

#     if main_proc:
#         print(f"Loading processor/tokenizer from: {processor_source}")

#     processor = AutoProcessor.from_pretrained(
#         processor_source,
#         trust_remote_code=True,
#     )

#     add_timestamp_tokens_to_processor(
#         processor=processor,
#         max_time=max_seconds,
#         step=timestamp_step,
#     )

#     if processor.tokenizer.pad_token is None:
#         processor.tokenizer.pad_token = processor.tokenizer.eos_token

#     processor.tokenizer.padding_side = "left"

#     check_timestamp_tokens(
#         processor,
#         max_seconds=max_seconds,
#         step=timestamp_step,
#     )

#     quant_config = None

#     if use_4bit:
#         quant_config = BitsAndBytesConfig(
#             load_in_4bit=True,
#             bnb_4bit_quant_type="nf4",
#             bnb_4bit_compute_dtype=torch.bfloat16 if bf16 else torch.float16,
#             bnb_4bit_use_double_quant=True,
#         )

#     device_map = get_local_device_map(accelerator)

#     if main_proc:
#         print(f"Loading base model: {base_model_id}")
#         print(f"Using device_map={device_map}")

#     base_model = Qwen2AudioForConditionalGeneration.from_pretrained(
#         base_model_id,
#         device_map=device_map,
#         torch_dtype=torch.bfloat16 if bf16 else torch.float16,
#         quantization_config=quant_config,
#         trust_remote_code=True,
#     )

#     if main_proc:
#         print(f"Resizing token embeddings to {len(processor.tokenizer)}")

#     base_model.resize_token_embeddings(len(processor.tokenizer))
#     base_model.config.use_cache = False

#     if gradient_checkpointing:
#         use_reentrant = bool(cfg_get(cfg, "model.gradient_checkpointing_use_reentrant", False))
#         try:
#             base_model.gradient_checkpointing_enable(
#                 gradient_checkpointing_kwargs={"use_reentrant": use_reentrant}
#             )
#             if main_proc:
#                 print(f"Gradient checkpointing enabled with use_reentrant={use_reentrant}.")
#         except TypeError:
#             if use_reentrant:
#                 base_model.gradient_checkpointing_enable()
#                 if main_proc:
#                     print("Gradient checkpointing enabled with default reentrant mode.")
#             else:
#                 # Reentrant checkpointing is the common cause of DDP marking
#                 # LoRA parameters ready twice. If this Transformers version
#                 # cannot request non-reentrant checkpointing, it is safer to
#                 # disable checkpointing than to crash during backward.
#                 gradient_checkpointing = False
#                 if main_proc:
#                     print(
#                         "[WARN] This Transformers version does not support "
#                         "gradient_checkpointing_kwargs. Disabling gradient "
#                         "checkpointing to avoid DDP reentrant-backward errors."
#                     )

#         if gradient_checkpointing:
#             try:
#                 base_model.enable_input_require_grads()
#             except Exception:
#                 pass

#     if use_4bit:
#         base_model = prepare_model_for_kbit_training(base_model)

#     if main_proc:
#         print(f"Loading trainable LoRA adapter from: {sft_checkpoint_dir}")

#     model = PeftModel.from_pretrained(
#         base_model,
#         sft_checkpoint_dir,
#         is_trainable=True,
#     )

#     if main_proc:
#         model.print_trainable_parameters()

#     return model, processor


# def load_reference_model(cfg, tokenizer_len, accelerator=None):
#     base_model_id = cfg_get(cfg, "model.base_model_id")
#     sft_checkpoint_dir = cfg_get(cfg, "model.sft_checkpoint_dir")
#     use_4bit = bool(cfg_get(cfg, "model.use_4bit", False))
#     bf16 = bool(cfg_get(cfg, "model.bf16", True))

#     if base_model_id is None:
#         raise ValueError("Missing config value: model.base_model_id")

#     if sft_checkpoint_dir is None:
#         raise ValueError("Missing config value: model.sft_checkpoint_dir")

#     sft_checkpoint_dir = validate_lora_dir(sft_checkpoint_dir)

#     main_proc = accelerator is None or accelerator.is_main_process

#     quant_config = None

#     if use_4bit:
#         quant_config = BitsAndBytesConfig(
#             load_in_4bit=True,
#             bnb_4bit_quant_type="nf4",
#             bnb_4bit_compute_dtype=torch.bfloat16 if bf16 else torch.float16,
#             bnb_4bit_use_double_quant=True,
#         )

#     device_map = get_local_device_map(accelerator)

#     if main_proc:
#         print(f"Loading reference base model: {base_model_id}")
#         print(f"Using reference device_map={device_map}")

#     base_model = Qwen2AudioForConditionalGeneration.from_pretrained(
#         base_model_id,
#         device_map=device_map,
#         torch_dtype=torch.bfloat16 if bf16 else torch.float16,
#         quantization_config=quant_config,
#         trust_remote_code=True,
#     )

#     if main_proc:
#         print(f"Resizing reference token embeddings to {tokenizer_len}")

#     base_model.resize_token_embeddings(tokenizer_len)
#     base_model.config.use_cache = False

#     if main_proc:
#         print(f"Loading frozen reference LoRA adapter from: {sft_checkpoint_dir}")

#     ref_model = PeftModel.from_pretrained(
#         base_model,
#         sft_checkpoint_dir,
#         is_trainable=False,
#     )

#     ref_model.eval()

#     for p in ref_model.parameters():
#         p.requires_grad_(False)

#     if main_proc:
#         print("Loaded frozen SFT reference model for KL.")

#     return ref_model


# def get_model_device(model):
#     try:
#         return next(model.parameters()).device
#     except StopIteration:
#         return torch.device("cuda" if torch.cuda.is_available() else "cpu")


# def move_to_model_device(inputs, model):
#     device = get_model_device(model)

#     out = {}

#     for k, v in inputs.items():
#         if hasattr(v, "to"):
#             out[k] = v.to(device)
#         else:
#             out[k] = v

#     return out


# # ============================================================
# # Prompt / generation helpers
# # ============================================================

# def clean_generated_completion(text, tokenizer):
#     """
#     Timestamp tokens are special tokens, so we decode with skip_special_tokens=False.
#     This function removes chat/eos artifacts while preserving timestamp tokens like <|0.25|>.
#     """
#     text = str(text)

#     special_to_remove = []

#     for tok in [
#         tokenizer.eos_token,
#         tokenizer.pad_token,
#         "<|im_end|>",
#         "<|im_start|>",
#         "<|endoftext|>",
#         "<|end|>",
#     ]:
#         if tok is not None:
#             special_to_remove.append(tok)

#     # Stop at the first explicit end-of-message token.
#     for stop_tok in ["<|im_end|>", tokenizer.eos_token, "<|endoftext|>"]:
#         if stop_tok is not None and stop_tok in text:
#             text = text.split(stop_tok)[0]

#     for tok in special_to_remove:
#         if tok:
#             text = text.replace(tok, "")

#     text = re.sub(r"^\s*assistant\s*", "", text, count=1, flags=re.IGNORECASE).strip()
#     text = re.sub(r"\s+", " ", text).strip()

#     return text


# def build_generation_inputs(processor, prompt, audio, sr, model):
#     text = processor.apply_chat_template(
#         prompt,
#         add_generation_prompt=True,
#         tokenize=False,
#     )

#     inputs = processor(
#         text=[text],
#         audio=[audio],
#         sampling_rate=sr,
#         return_tensors="pt",
#         padding=True,
#     )

#     inputs = move_to_model_device(inputs, model)

#     return inputs, text


# def decode_generated_only(processor, output_ids, prompt_len):
#     gen_ids = output_ids[:, prompt_len:]

#     raw_texts = processor.batch_decode(
#         gen_ids,
#         skip_special_tokens=False,
#     )

#     texts = [
#         clean_generated_completion(t, processor.tokenizer)
#         for t in raw_texts
#     ]

#     return texts


# def generate_completions(model, processor, sample, cfg):
#     model.eval()

#     sr = int(cfg_get(cfg, "data.sr", 16000))
#     num_generations = int(
#         cfg_get(
#             cfg,
#             "training.num_generations_per_gpu",
#             cfg_get(cfg, "training.num_generations", 2),
#         )
#     )
#     base_max_new_tokens = int(cfg_get(cfg, "training.max_new_tokens", 180))
#     max_new_tokens = resolve_scaled_max_new_tokens(
#         cfg=cfg,
#         base_tokens=base_max_new_tokens,
#         target_text=sample.get("target_text", ""),
#         segment_count=sample.get("target_segment_count"),
#         cap_path="training.max_new_tokens_cap",
#     )
#     temperature = float(cfg_get(cfg, "training.temperature", 0.9))
#     top_p = float(cfg_get(cfg, "training.top_p", 0.95))

#     prompt = sample["prompt"]
#     audio = sample["audio"]

#     inputs, _ = build_generation_inputs(
#         processor=processor,
#         prompt=prompt,
#         audio=audio,
#         sr=sr,
#         model=model,
#     )

#     prompt_len = inputs["input_ids"].shape[1]

#     seed_torch_for_ranked_generation(cfg, sample)

#     with torch.inference_mode():
#         output_ids = model.generate(
#             **inputs,
#             max_new_tokens=max_new_tokens,
#             do_sample=True,
#             temperature=temperature,
#             top_p=top_p,
#             num_return_sequences=num_generations,
#             pad_token_id=processor.tokenizer.pad_token_id,
#             eos_token_id=processor.tokenizer.eos_token_id,
#             use_cache=True,
#         )

#     completions = decode_generated_only(
#         processor=processor,
#         output_ids=output_ids,
#         prompt_len=prompt_len,
#     )

#     return completions



# # ============================================================
# # Log-prob and KL computation
# # ============================================================

# def build_full_inputs_for_completion(processor, prompt, audio, completion_text, sr, model):
#     conversation = prompt + [
#         {
#             "role": "assistant",
#             "content": [{"type": "text", "text": completion_text}],
#         }
#     ]

#     full_text = processor.apply_chat_template(
#         conversation,
#         add_generation_prompt=False,
#         tokenize=False,
#     )

#     prompt_text = processor.apply_chat_template(
#         prompt,
#         add_generation_prompt=True,
#         tokenize=False,
#     )

#     full_inputs = processor(
#         text=[full_text],
#         audio=[audio],
#         sampling_rate=sr,
#         return_tensors="pt",
#         padding=True,
#     )

#     prompt_inputs = processor(
#         text=[prompt_text],
#         audio=[audio],
#         sampling_rate=sr,
#         return_tensors="pt",
#         padding=True,
#     )

#     prompt_len = prompt_inputs["input_ids"].shape[1]

#     full_inputs = move_to_model_device(full_inputs, model)

#     return full_inputs, prompt_len


# def token_logprobs_and_mask(model, processor, prompt, audio, completion_text, sr):
#     full_inputs, prompt_len = build_full_inputs_for_completion(
#         processor=processor,
#         prompt=prompt,
#         audio=audio,
#         completion_text=completion_text,
#         sr=sr,
#         model=model,
#     )

#     input_ids = full_inputs["input_ids"]
#     attention_mask = full_inputs.get("attention_mask", None)

#     outputs = model(**full_inputs)
#     logits = outputs.logits

#     shift_logits = logits[:, :-1, :]
#     shift_labels = input_ids[:, 1:]

#     log_probs = F.log_softmax(shift_logits, dim=-1)

#     selected_logprobs = log_probs.gather(
#         dim=-1,
#         index=shift_labels.unsqueeze(-1),
#     ).squeeze(-1)

#     completion_mask = torch.zeros_like(selected_logprobs, dtype=torch.float32)

#     # selected_logprobs[:, t] predicts input_ids[:, t + 1].
#     # prompt_len is the number of tokens in the prompt input.
#     # The first completion label is at input_ids[:, prompt_len],
#     # so its log-prob is at selected_logprobs[:, prompt_len - 1].
#     completion_start = max(prompt_len - 1, 0)
#     completion_mask[:, completion_start:] = 1.0

#     if attention_mask is not None:
#         shifted_attention = attention_mask[:, 1:].float()
#         completion_mask = completion_mask * shifted_attention

#     return selected_logprobs, completion_mask


# def sequence_mean_logprob_from_tokens(token_logprobs, completion_mask):
#     completion_len = completion_mask.sum().clamp(min=1.0)
#     return (token_logprobs * completion_mask).sum() / completion_len


# def token_kl_from_logprobs(policy_logprobs, ref_logprobs, completion_mask, use_non_negative_kl=True):
#     if use_non_negative_kl:
#         log_ratio = ref_logprobs - policy_logprobs
#         token_kl = torch.exp(log_ratio) - log_ratio - 1.0
#     else:
#         token_kl = policy_logprobs - ref_logprobs

#     completion_len = completion_mask.sum().clamp(min=1.0)
#     kl_mean = (token_kl * completion_mask).sum() / completion_len

#     return token_kl, kl_mean


# # ============================================================
# # GRPO
# # ============================================================

# def compute_group_advantages(
#     rewards,
#     device,
#     min_std=0.05,
#     min_reward_range=0.02,
#     adv_clip=None,
# ):
#     """
#     Compute group-relative GRPO advantages with guards against over-amplifying
#     tiny reward differences.

#     Why this is needed:
#     - Plain z-score normalization makes [0.701, 0.702] become [-1, +1]
#       when there are only two completions, even though the real reward gap is tiny.
#     - min_std keeps small reward variance from creating artificially sharp
#       advantages.
#     - min_reward_range treats near-tied completion groups as ties and returns
#       zero advantages, so noisy tiny differences do not create a training signal.

#     Args:
#         rewards: List/sequence of scalar rewards for one prompt group.
#         device: Device for the returned tensors.
#         min_std: Lower bound for the normalization denominator.
#                  For rewards in [0, 1], 0.05 is a reasonable starting point.
#         min_reward_range: If max(reward) - min(reward) is below this value,
#                           the group is considered a near tie.
#         adv_clip: Optional absolute clipping value for advantages.
#                   Set to None to disable clipping.

#     Returns:
#         rewards: Tensor of rewards.
#         advantages: Tensor of guarded advantages.
#     """
#     rewards = torch.tensor(
#         rewards,
#         dtype=torch.float32,
#         device=device,
#     )

#     if rewards.numel() == 0:
#         return rewards, torch.zeros_like(rewards)

#     if rewards.numel() < 2:
#         # GRPO needs at least two completions for a relative comparison.
#         # Returning zero avoids inventing a preference from a single sample.
#         return rewards, torch.zeros_like(rewards)

#     min_std = max(float(min_std), 1e-8)
#     min_reward_range = max(float(min_reward_range), 0.0)

#     mean = rewards.mean()
#     centered = rewards - mean
#     std = rewards.std(unbiased=False)
#     reward_range = rewards.max() - rewards.min()

#     # Fix 2: if all completions are effectively tied, do not train on tiny noise.
#     if reward_range.item() < min_reward_range:
#         advantages = torch.zeros_like(rewards)
#     else:
#         # Fix 1: do not let tiny std amplify tiny reward differences.
#         advantages = centered / std.clamp_min(min_std)

#         if adv_clip is not None:
#             advantages = advantages.clamp(
#                 -float(adv_clip),
#                 float(adv_clip),
#             )

#     return rewards, advantages


# def grpo_token_loss(
#     current_logprobs,
#     old_logprobs,
#     completion_mask,
#     advantage,
#     clip_epsilon=0.2,
# ):
#     """
#     Token-level clipped GRPO/PPO-style objective.

#     ratio_t = exp(log pi_current_t - log pi_old_t)
#     loss_t = -min(ratio_t * A, clipped_ratio_t * A)
#     """
#     log_ratio = current_logprobs - old_logprobs
#     ratio = torch.exp(log_ratio)

#     clipped_ratio = torch.clamp(
#         ratio,
#         1.0 - clip_epsilon,
#         1.0 + clip_epsilon,
#     )

#     adv = advantage.detach()

#     unclipped = ratio * adv
#     clipped = clipped_ratio * adv

#     token_objective = torch.minimum(unclipped, clipped)
#     token_loss = -token_objective

#     completion_len = completion_mask.sum().clamp(min=1.0)
#     loss = (token_loss * completion_mask).sum() / completion_len

#     approx_ratio = ((ratio * completion_mask).sum() / completion_len).detach()
#     clipped_fraction = (
#         (((ratio < 1.0 - clip_epsilon) | (ratio > 1.0 + clip_epsilon)).float() * completion_mask).sum()
#         / completion_len
#     ).detach()

#     return loss, approx_ratio, clipped_fraction


# def manual_grpo_step(
#     policy_model,
#     ref_model,
#     processor,
#     sample,
#     reward_computer,
#     cfg,
#     accelerator=None,
# ):
#     prompt = sample["prompt"]
#     audio = sample["audio"]
#     sr = int(cfg_get(cfg, "data.sr", 16000))

#     generation_model = (
#         accelerator.unwrap_model(policy_model)
#         if accelerator is not None
#         else policy_model
#     )

#     local_completions = generate_completions(
#         model=generation_model,
#         processor=processor,
#         sample=sample,
#         cfg=cfg,
#     )

#     local_reward_values, local_reward_details = reward_computer.score_completions(
#         completions=local_completions,
#         sample=sample,
#     )

#     local_payload = {
#         "rank": get_rank(),
#         "completions": local_completions,
#         "rewards": local_reward_values,
#         "reward_details": local_reward_details,
#     }

#     gathered_payloads = all_gather_object(local_payload)
#     gathered_payloads = sorted(gathered_payloads, key=lambda x: x["rank"])

#     all_completions = flatten_list([p["completions"] for p in gathered_payloads])
#     all_reward_values = flatten_list([p["rewards"] for p in gathered_payloads])
#     all_reward_details = flatten_list([p["reward_details"] for p in gathered_payloads])

#     device = get_model_device(policy_model)
#     rewards, advantages = compute_group_advantages(
#         all_reward_values,
#         device=device,
#         min_std=float(cfg_get(cfg, "grpo.min_advantage_std", 0.05)),
#         min_reward_range=float(cfg_get(cfg, "grpo.min_reward_range", 0.02)),
#         adv_clip=cfg_get(cfg, "grpo.advantage_clip", None),
#     )

#     local_rank = get_rank()
#     local_start = 0

#     for payload in gathered_payloads:
#         if payload["rank"] == local_rank:
#             break
#         local_start += len(payload["completions"])

#     local_end = local_start + len(local_completions)
#     local_advantages = advantages[local_start:local_end]

#     if advantages.abs().sum().item() == 0.0:
#         return {
#             "did_backward": False,
#             "loss": 0.0,
#             "policy_loss": 0.0,
#             "kl_loss": 0.0,
#             "reward_mean": rewards.mean().item(),
#             "reward_std": rewards.std(unbiased=False).item(),
#             "reward_range": (rewards.max() - rewards.min()).item() if rewards.numel() > 0 else 0.0,
#             "advantage_mean": advantages.mean().item() if advantages.numel() > 0 else 0.0,
#             "advantage_std": advantages.std(unbiased=False).item() if advantages.numel() > 0 else 0.0,
#             "ratio_mean": 1.0,
#             "clip_fraction": 0.0,
#             "rewards": all_reward_values,
#             "advantages": advantages.detach().cpu().tolist(),
#             "completions": all_completions,
#             "reward_details": all_reward_details,
#         }

#     policy_model.train()

#     use_kl_penalty = bool(cfg_get(cfg, "kl.use_kl_penalty", True))
#     use_non_negative_kl = bool(cfg_get(cfg, "kl.use_non_negative_kl", True))
#     kl_beta = float(cfg_get(cfg, "kl.beta", 0.01))

#     grad_accum_steps = int(cfg_get(cfg, "training.grad_accum_steps", 1))
#     clip_epsilon = float(cfg_get(cfg, "grpo.clip_epsilon", 0.2))

#     local_num_generations = max(len(local_completions), 1)

#     total_loss_value = 0.0
#     total_policy_loss_value = 0.0
#     total_kl_loss_value = 0.0
#     total_ratio_value = 0.0
#     total_clip_fraction_value = 0.0

#     for completion, advantage in zip(local_completions, local_advantages):
#         # Old log-probs are computed with the current policy before the update.
#         # In this manual implementation, clipping is still weak unless you add
#         # a rollout buffer / multiple update epochs.
#         policy_model.eval()
#         with torch.no_grad():
#             old_logprobs, old_mask = token_logprobs_and_mask(
#                 model=policy_model,
#                 processor=processor,
#                 prompt=prompt,
#                 audio=audio,
#                 completion_text=completion,
#                 sr=sr,
#             )
#             old_logprobs = old_logprobs.detach()
#             old_mask = old_mask.detach()

#         policy_model.train()

#         current_logprobs, completion_mask = token_logprobs_and_mask(
#             model=policy_model,
#             processor=processor,
#             prompt=prompt,
#             audio=audio,
#             completion_text=completion,
#             sr=sr,
#         )

#         policy_loss_i, ratio_mean_i, clip_fraction_i = grpo_token_loss(
#             current_logprobs=current_logprobs,
#             old_logprobs=old_logprobs,
#             completion_mask=completion_mask,
#             advantage=advantage,
#             clip_epsilon=clip_epsilon,
#         )

#         kl_mean = torch.zeros_like(policy_loss_i)

#         if use_kl_penalty and ref_model is not None:
#             ref_model.eval()
#             with torch.no_grad():
#                 ref_logprobs, _ = token_logprobs_and_mask(
#                     model=ref_model,
#                     processor=processor,
#                     prompt=prompt,
#                     audio=audio,
#                     completion_text=completion,
#                     sr=sr,
#                 )
#                 ref_logprobs = ref_logprobs.detach()

#             _, kl_mean = token_kl_from_logprobs(
#                 policy_logprobs=current_logprobs,
#                 ref_logprobs=ref_logprobs,
#                 completion_mask=completion_mask,
#                 use_non_negative_kl=use_non_negative_kl,
#             )

#         loss_i = (
#             policy_loss_i + kl_beta * kl_mean
#             if use_kl_penalty
#             else policy_loss_i
#         )

#         # Each rank averages over its local completions.
#         # DDP/Accelerate then averages gradients across ranks.
#         scaled_loss_i = loss_i / grad_accum_steps / local_num_generations

#         if accelerator is not None:
#             accelerator.backward(scaled_loss_i)
#         else:
#             scaled_loss_i.backward()

#         total_loss_value += float(loss_i.detach().cpu().item())
#         total_policy_loss_value += float(policy_loss_i.detach().cpu().item())
#         total_kl_loss_value += float(kl_mean.detach().cpu().item())
#         total_ratio_value += float(ratio_mean_i.detach().cpu().item())
#         total_clip_fraction_value += float(clip_fraction_i.detach().cpu().item())

#         del old_logprobs
#         del old_mask
#         del current_logprobs
#         del completion_mask
#         del policy_loss_i
#         del kl_mean
#         del loss_i
#         del scaled_loss_i

#     return {
#         "did_backward": True,
#         "loss": total_loss_value / local_num_generations,
#         "policy_loss": total_policy_loss_value / local_num_generations,
#         "kl_loss": total_kl_loss_value / local_num_generations,
#         "reward_mean": rewards.mean().item(),
#         "reward_std": rewards.std(unbiased=False).item(),
#         "reward_range": (rewards.max() - rewards.min()).item() if rewards.numel() > 0 else 0.0,
#         "advantage_mean": advantages.mean().item() if advantages.numel() > 0 else 0.0,
#         "advantage_std": advantages.std(unbiased=False).item() if advantages.numel() > 0 else 0.0,
#         "ratio_mean": total_ratio_value / local_num_generations,
#         "clip_fraction": total_clip_fraction_value / local_num_generations,
#         "rewards": all_reward_values,
#         "advantages": advantages.detach().cpu().tolist(),
#         "completions": all_completions,
#         "reward_details": all_reward_details,
#     }



# # ============================================================
# # Saving
# # ============================================================

# def save_checkpoint(model, processor, save_dir, accelerator=None):
#     save_dir = Path(save_dir)

#     if accelerator is not None:
#         accelerator.wait_for_everyone()

#         if accelerator.is_main_process:
#             model_to_save = accelerator.unwrap_model(model)
#             save_dir.mkdir(parents=True, exist_ok=True)
#             model_to_save.save_pretrained(save_dir)
#             processor.save_pretrained(save_dir)
#             print(f"Saved checkpoint to {save_dir}")

#         accelerator.wait_for_everyone()
#         return

#     save_dir.mkdir(parents=True, exist_ok=True)
#     model.save_pretrained(save_dir)
#     processor.save_pretrained(save_dir)
#     print(f"Saved checkpoint to {save_dir}")



# # ============================================================
# # Training loop
# # ============================================================

# def train_manual_grpo(
#     policy_model,
#     ref_model,
#     processor,
#     train_dataset,
#     reward_computer,
#     cfg,
#     wandb_run=None,
#     accelerator=None,
#     prompt_builder=None,
#     eval_datasets=None,
# ):
#     output_dir = str(expand_path(cfg_get(cfg, "model.output_dir", "./qwen2_audio_grpo")))

#     learning_rate = float(cfg_get(cfg, "training.learning_rate", 1e-6))
#     num_epochs = int(cfg_get(cfg, "training.num_epochs", 1))
#     grad_accum_steps = int(cfg_get(cfg, "training.grad_accum_steps", 8))
#     max_grad_norm = float(cfg_get(cfg, "training.max_grad_norm", 1.0))
#     log_every_steps = int(cfg_get(cfg, "training.log_every_steps", 10))
#     save_every_steps = int(cfg_get(cfg, "training.save_every_steps", 250))
#     seed = int(cfg_get(cfg, "training.seed", 42))

#     main_proc = accelerator is None or accelerator.is_main_process
#     use_wandb = wandb_run is not None and main_proc

#     wandb_log_every_steps = int(cfg_get(cfg, "wandb.log_every_steps", log_every_steps))
#     wandb_log_completions_every_steps = int(
#         cfg_get(cfg, "wandb.log_completions_every_steps", save_every_steps)
#     )

#     optimizer = AdamW(
#         [p for p in policy_model.parameters() if p.requires_grad],
#         lr=learning_rate,
#     )

#     if accelerator is not None:
#         policy_model, optimizer = accelerator.prepare(policy_model, optimizer)

#         # DDP + LoRA + gradient checkpointing can otherwise throw:
#         # "Expected to mark a variable ready only once".
#         # static_graph is valid here because the same LoRA modules are used
#         # on every GRPO training iteration.
#         if bool(cfg_get(cfg, "training.ddp_static_graph", True)):
#             try:
#                 if hasattr(policy_model, "_set_static_graph"):
#                     policy_model._set_static_graph()
#                     if accelerator.is_main_process:
#                         print("Enabled DDP static graph on policy model.")
#             except Exception as e:
#                 if accelerator.is_main_process:
#                     print(f"[WARN] Could not enable DDP static graph: {e}")

#     global_step = 0
#     update_step = 0
#     backward_since_update = 0

#     policy_model.train()
#     optimizer.zero_grad(set_to_none=True)

#     eval_datasets = eval_datasets or []
#     eval_enabled = bool(cfg_get(cfg, "eval.enabled", False)) and len(eval_datasets) > 0
#     eval_every_steps = int(cfg_get(cfg, "eval.every_steps", 0))
#     run_initial_eval = bool(cfg_get(cfg, "eval.initial_eval", False))

#     if eval_enabled and run_initial_eval and prompt_builder is not None:
#         run_grpo_evaluation(
#             policy_model=policy_model,
#             processor=processor,
#             prompt_builder=prompt_builder,
#             eval_datasets=eval_datasets,
#             cfg=cfg,
#             global_step=global_step,
#             accelerator=accelerator,
#         )

#     for epoch in range(num_epochs):
#         indices = list(range(len(train_dataset)))

#         # All ranks must see the same sample order so that gathered completions
#         # belong to the same audio/target group.
#         epoch_rng = random.Random(seed + epoch)
#         epoch_rng.shuffle(indices)

#         for _, idx in enumerate(indices):
#             sample = train_dataset[idx]
#             sample["_global_step"] = global_step

#             result = manual_grpo_step(
#                 policy_model=policy_model,
#                 ref_model=ref_model,
#                 processor=processor,
#                 sample=sample,
#                 reward_computer=reward_computer,
#                 cfg=cfg,
#                 accelerator=accelerator,
#             )

#             global_step += 1

#             if result["did_backward"]:
#                 backward_since_update += 1

#             if backward_since_update >= grad_accum_steps:
#                 if accelerator is not None:
#                     accelerator.clip_grad_norm_(
#                         policy_model.parameters(),
#                         max_grad_norm,
#                     )
#                 else:
#                     torch.nn.utils.clip_grad_norm_(
#                         policy_model.parameters(),
#                         max_grad_norm,
#                     )

#                 optimizer.step()
#                 optimizer.zero_grad(set_to_none=True)

#                 update_step += 1
#                 backward_since_update = 0

#             if use_wandb and global_step % wandb_log_every_steps == 0:
#                 log_dict = {
#                     "train/global_step": global_step,
#                     "train/update_step": update_step,
#                     "train/epoch": epoch,
#                     "train/loss": result["loss"],
#                     "train/policy_loss": result["policy_loss"],
#                     "train/kl_loss": result["kl_loss"],
#                     "train/reward_mean": result["reward_mean"],
#                     "train/reward_std": result["reward_std"],
#                     "train/reward_range": result.get("reward_range", 0.0),
#                     "train/advantage_mean": result.get("advantage_mean", 0.0),
#                     "train/advantage_std": result.get("advantage_std", 0.0),
#                     "grpo/min_advantage_std": float(cfg_get(cfg, "grpo.min_advantage_std", 0.05)),
#                     "grpo/min_reward_range": float(cfg_get(cfg, "grpo.min_reward_range", 0.02)),
#                     "train/ratio_mean": result["ratio_mean"],
#                     "train/clip_fraction": result["clip_fraction"],
#                     "train/did_backward": int(result["did_backward"]),
#                     "train/backward_since_update": backward_since_update,
#                     "train/learning_rate": optimizer.param_groups[0]["lr"],
#                     "distributed/world_size": get_world_size(),
#                     "distributed/completions_per_gpu": int(
#                         cfg_get(
#                             cfg,
#                             "training.num_generations_per_gpu",
#                             cfg_get(cfg, "training.num_generations", 2),
#                         )
#                     ),
#                     "distributed/effective_group_size": len(result.get("rewards", [])),
#                 }

#                 rewards_list = result.get("rewards", [])
#                 advantages_list = result.get("advantages", [])

#                 if len(rewards_list) > 0:
#                     log_dict["train/reward_min"] = float(min(rewards_list))
#                     log_dict["train/reward_max"] = float(max(rewards_list))

#                 if len(advantages_list) > 0:
#                     log_dict["train/advantage_min"] = float(min(advantages_list))
#                     log_dict["train/advantage_max"] = float(max(advantages_list))

#                 if len(result.get("reward_details", [])) > 0:
#                     detail0 = result["reward_details"][0]

#                     log_dict.update({
#                         "reward_components/format": detail0.get("format"),
#                         "reward_components/timestamp": detail0.get("timestamp"),
#                         "reward_components/emotion": detail0.get("emotion"),
#                         "reward_components/emotion_sequence_correct": int(bool(detail0.get("emotion_sequence_correct", False))),
#                         "reward_components/emotion_segment_correct": detail0.get("emotion_segment_correct"),
#                         "reward_components/emotion_segment_total": detail0.get("emotion_segment_total"),
#                         "reward_components/speech": detail0.get("speech"),
#                         "reward_components/tone": detail0.get("tone"),
#                         "reward_components/final": detail0.get("final"),
#                     })

#                 wandb.log(log_dict, step=global_step)

#             if use_wandb and global_step % wandb_log_completions_every_steps == 0:
#                 wandb_log_completion_table(
#                     global_step=global_step,
#                     sample=sample,
#                     result=result,
#                 )

#             if main_proc and global_step % log_every_steps == 0:
#                 print("\n" + "=" * 100)
#                 print(f"epoch={epoch} global_step={global_step} update_step={update_step}")
#                 print(f"world_size={get_world_size()}")
#                 print(f"effective_group_size={len(result.get('rewards', []))}")
#                 print(f"loss={result['loss']:.6f}")
#                 print(f"policy_loss={result['policy_loss']:.6f}")
#                 print(f"kl_loss={result['kl_loss']:.6f}")
#                 print(f"reward_mean={result['reward_mean']:.6f}")
#                 print(f"reward_std={result['reward_std']:.6f}")
#                 print(f"reward_range={result.get('reward_range', 0.0):.6f}")
#                 print(f"advantage_mean={result.get('advantage_mean', 0.0):.6f}")
#                 print(f"advantage_std={result.get('advantage_std', 0.0):.6f}")
#                 print(f"min_advantage_std={float(cfg_get(cfg, 'grpo.min_advantage_std', 0.05)):.6f}")
#                 print(f"min_reward_range={float(cfg_get(cfg, 'grpo.min_reward_range', 0.02)):.6f}")
#                 print(f"ratio_mean={result['ratio_mean']:.6f}")
#                 print(f"clip_fraction={result['clip_fraction']:.6f}")
#                 print(f"rewards={result['rewards']}")
#                 print(f"advantages={result['advantages']}")

#                 # if len(result["reward_details"]) > 0:
#                 #     print("\nReward details for completion 0:")
#                 #     print(json.dumps(result["reward_details"][0], indent=2))

#                 if len(result["completions"]) > 0:
#                     print("\nTarget:")
#                     print(sample["target_text"])

#                     print("\nAll completions:")
#                     completions_per_gpu = int(
#                         cfg_get(
#                             cfg,
#                             "training.num_generations_per_gpu",
#                             cfg_get(cfg, "training.num_generations", 2),
#                         )
#                     )

#                     for ci, completion in enumerate(result["completions"]):
#                         source_rank = ci // completions_per_gpu
#                         local_ci = ci % completions_per_gpu

#                         print("\n" + "-" * 80)
#                         print(
#                             f"Completion global={ci} "
#                             f"| source_gpu/rank={source_rank} "
#                             f"| local_completion={local_ci}"
#                         )

#                         if ci < len(result.get("rewards", [])):
#                             print(f"Reward: {result['rewards'][ci]}")

#                         if ci < len(result.get("advantages", [])):
#                             print(f"Advantage: {result['advantages'][ci]}")

#                         if ci < len(result.get("reward_details", [])):
#                             print("Reward details:")
#                             print(json.dumps(result["reward_details"][ci], indent=2))

#                         print("\nText:")
#                         print(completion)

#                 print("=" * 100)

#             if (
#                 eval_enabled
#                 and eval_every_steps > 0
#                 and global_step % eval_every_steps == 0
#                 and prompt_builder is not None
#             ):
#                 run_grpo_evaluation(
#                     policy_model=policy_model,
#                     processor=processor,
#                     prompt_builder=prompt_builder,
#                     eval_datasets=eval_datasets,
#                     cfg=cfg,
#                     global_step=global_step,
#                     accelerator=accelerator,
#                 )

#             if global_step % save_every_steps == 0:
#                 save_dir = Path(output_dir) / f"checkpoint-{global_step}"
#                 save_checkpoint(
#                     policy_model,
#                     processor,
#                     save_dir,
#                     accelerator=accelerator,
#                 )

#                 if use_wandb:
#                     wandb.log(
#                         {
#                             "checkpoint/global_step": global_step,
#                             "checkpoint/path": str(save_dir),
#                         },
#                         step=global_step,
#                     )

#             empty_cache_every = int(cfg_get(cfg, "lumi.empty_cache_every_steps", 20))
#             if empty_cache_every > 0 and global_step % empty_cache_every == 0:
#                 empty_gpu_cache()

#     if backward_since_update > 0:
#         if accelerator is not None:
#             accelerator.clip_grad_norm_(
#                 policy_model.parameters(),
#                 max_grad_norm,
#             )
#         else:
#             torch.nn.utils.clip_grad_norm_(
#                 policy_model.parameters(),
#                 max_grad_norm,
#             )

#         optimizer.step()
#         optimizer.zero_grad(set_to_none=True)
#         update_step += 1

#     save_checkpoint(
#         policy_model,
#         processor,
#         output_dir,
#         accelerator=accelerator,
#     )

#     if use_wandb:
#         wandb.log(
#             {
#                 "checkpoint/final_path": str(output_dir),
#                 "train/final_global_step": global_step,
#                 "train/final_update_step": update_step,
#             },
#             step=global_step,
#         )

#     if main_proc:
#         print(f"Saved final GRPO model to {output_dir}")



# # ============================================================
# # Main
# # ============================================================

# def main():
#     parser = argparse.ArgumentParser()
#     parser.add_argument(
#         "--config",
#         type=str,
#         default="GRPO_config.yaml",
#         help="Path to YAML config file.",
#     )
#     args = parser.parse_args()

#     cfg = load_yaml_config(args.config)
#     cfg = apply_lumi_runtime_overrides(cfg)

#     global GLOBAL_CFG_FOR_HELPERS
#     GLOBAL_CFG_FOR_HELPERS = cfg

#     accelerator = create_lumi_accelerator(cfg)

#     seed = int(cfg_get(cfg, "training.seed", 42))

#     # Keep Python/NumPy randomness synchronized across ranks so __getitem__
#     # augmentation produces the same audio/target pair on every GPU.
#     # Generation randomness is made rank-specific inside generate_completions().
#     set_seed(seed)

#     wandb_run = None
#     if accelerator.is_main_process:
#         wandb_run = init_wandb(cfg)

#     device = accelerator.device

#     if accelerator.is_main_process:
#         print("Loading policy model from base model + SFT LoRA adapter...")
#         print(f"WORK={os.environ.get('WORK', '<unset>')}")
#         print(f"Output dir={cfg_get(cfg, 'model.output_dir', None)}")
#         print(f"4-bit enabled={cfg_get(cfg, 'model.use_4bit', False)}")
#         print(f"Distributed processes: {accelerator.num_processes}")
#         print(
#             "Effective GRPO completions per sample = "
#             f"{accelerator.num_processes} × "
#             f"{cfg_get(cfg, 'training.num_generations_per_gpu', cfg_get(cfg, 'training.num_generations', 2))}"
#         )

#     policy_model, processor = load_policy_model_and_processor(
#         cfg,
#         accelerator=accelerator,
#     )

#     use_kl_penalty = bool(cfg_get(cfg, "kl.use_kl_penalty", True))

#     if use_kl_penalty:
#         if accelerator.is_main_process:
#             print("Loading frozen reference model for KL penalty...")

#         ref_model = load_reference_model(
#             cfg=cfg,
#             tokenizer_len=len(processor.tokenizer),
#             accelerator=accelerator,
#         )
#     else:
#         ref_model = None
#         if accelerator.is_main_process:
#             print("KL penalty disabled.")

#     prompt_builder = QwenAudioPromptBuilder()

#     train_dataset = AudioJsonlManualGrpoDataset(
#         cfg=cfg,
#         prompt_builder=prompt_builder,
#     )

#     if len(train_dataset) == 0:
#         raise RuntimeError("No training samples loaded.")

#     eval_datasets = load_eval_datasets(cfg)

#     if accelerator.is_main_process:
#         print("Building reward computer...")

#     reward_computer = RewardComputer(
#         cfg=cfg,
#         device=str(device),
#     )

#     if accelerator.is_main_process:
#         print("\nExample sample:")
#         ex = train_dataset[0]
#         print("id:", ex["id"])
#         print("dataset:", ex["dataset"])
#         print("target_text:", ex["target_text"])
#         print("gold_speech:", ex["gold_speech"])
#         print("gold_tone:", ex["gold_tone"])
#         print("gold_emotion:", ex["gold_emotion"])
#         print("gold_emotions:", ex.get("gold_emotions"))
#         print("target_segment_count:", ex.get("target_segment_count"))
#         print("gold_start:", ex["gold_start"])
#         print("gold_end:", ex["gold_end"])
#         print("gold_spans:", ex.get("gold_spans"))

#         if eval_datasets:
#             print("\nLoaded eval datasets:")
#             for ds in eval_datasets:
#                 print(f"- {ds.name}: {len(ds)} samples")

#         print("\nStarting distributed GRPO training...")

#     try:
#         train_manual_grpo(
#             policy_model=policy_model,
#             ref_model=ref_model,
#             processor=processor,
#             train_dataset=train_dataset,
#             reward_computer=reward_computer,
#             cfg=cfg,
#             wandb_run=wandb_run,
#             accelerator=accelerator,
#             prompt_builder=prompt_builder,
#             eval_datasets=eval_datasets,
#         )
#     finally:
#         if accelerator.is_main_process and wandb_run is not None and wandb is not None:
#             wandb.finish()


# if __name__ == "__main__":
#     main()


import argparse
import os
from datetime import timedelta
import hashlib
import json
import random
import re
import string
import subprocess
from pathlib import Path
from collections import defaultdict

import librosa
import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
import yaml
try:
    import wandb
except Exception:
    wandb = None
from peft import PeftModel, prepare_model_for_kbit_training
from sentence_transformers import SentenceTransformer
from accelerate import Accelerator, DistributedDataParallelKwargs
try:
    from accelerate.utils import InitProcessGroupKwargs
except Exception:
    InitProcessGroupKwargs = None
from torch.optim import AdamW
from torch.utils.data import Dataset
from transformers import (
    AutoProcessor,
    BitsAndBytesConfig,
    Qwen2AudioForConditionalGeneration,
)


# ============================================================
# Config
# ============================================================

def load_yaml_config(path):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def cfg_get(cfg, path, default=None):
    cur = cfg
    for key in path.split("."):
        if not isinstance(cur, dict) or key not in cur:
            return default
        cur = cur[key]
    return cur


GLOBAL_CFG_FOR_HELPERS = {}


def env_bool(name, default):
    value = os.environ.get(name)
    if value is None or str(value).strip() == "":
        return default
    return str(value).strip().lower() in {"1", "true", "yes", "y", "on"}


def expand_path(path, default=None):
    """
    Expand $WORK, $USER, ~, etc. in config paths.
    This makes the same YAML file usable inside LUMI Slurm jobs.
    """
    if path is None:
        path = default
    if path is None:
        return None
    return Path(os.path.expandvars(str(path))).expanduser()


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


def apply_lumi_runtime_overrides(cfg):
    """
    LUMI-safe defaults. Explicit YAML values are preserved unless the setting is
    risky on ROCm/LUMI, such as 4-bit bitsandbytes.
    """
    cfg = cfg or {}

    work = os.environ.get("WORK", None)
    if work:
        cfg_setdefault_nested(cfg, "model.output_dir", "$WORK/checkpoints/qwen2_audio_manual_grpo_lumi_adv")
        cfg_setdefault_nested(cfg, "data.cache_dir", "$WORK/cached_audio_manual_grpo")
        cfg_setdefault_nested(cfg, "eval.cache_dir", "$WORK/cached_eval_audio_manual_grpo")
        cfg_setdefault_nested(cfg, "wandb.dir", os.environ.get("WANDB_DIR", "$WORK/wandb"))

    cfg_setdefault_nested(cfg, "model.bf16", True)
    cfg_setdefault_nested(cfg, "model.use_4bit", False)
    cfg_setdefault_nested(cfg, "training.ddp_find_unused_parameters", False)
    cfg_setdefault_nested(cfg, "training.process_group_timeout_sec", 7200)
    cfg_setdefault_nested(cfg, "training.mixed_precision", "bf16")
    cfg_setdefault_nested(cfg, "training.ddp_static_graph", True)
    cfg_setdefault_nested(cfg, "model.gradient_checkpointing_use_reentrant", False)

    # Safety fix for DDP + LoRA + gradient checkpointing.
    # The combination of find_unused_parameters=True and reentrant activation
    # checkpointing commonly triggers:
    #   RuntimeError: Expected to mark a variable ready only once
    # on LoRA weights. We force the safe settings unless explicitly disabled.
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

    # Concat/multi-utterance generation defaults. Prompts are intentionally unchanged.
    cfg_setdefault_nested(cfg, "generation.auto_scale_max_new_tokens_for_concat", True)
    cfg_setdefault_nested(cfg, "generation.tokens_per_target_segment", 90)
    cfg_setdefault_nested(cfg, "training.max_new_tokens_cap", 512)
    cfg_setdefault_nested(cfg, "eval.max_new_tokens_cap", 512)

    # bitsandbytes 4-bit is CUDA-oriented and often problematic on ROCm/LUMI.
    # Keep it off unless explicitly allowed.
    force_no_4bit = env_bool(
        "LUMI_FORCE_NO_4BIT",
        bool(cfg_get(cfg, "lumi.force_no_4bit", True)),
    )
    allow_4bit = env_bool(
        "LUMI_ALLOW_4BIT",
        bool(cfg_get(cfg, "lumi.allow_4bit", False)),
    )

    if force_no_4bit and not allow_4bit and bool(cfg_get(cfg, "model.use_4bit", False)):
        print("[LUMI] model.use_4bit=True was requested, but ROCm bitsandbytes is not enabled. Forcing use_4bit=False.")
        cfg_set_nested(cfg, "model.use_4bit", False)

    return cfg


def create_lumi_accelerator(cfg):
    kwargs_handlers = []

    timeout_sec = int(cfg_get(cfg, "training.process_group_timeout_sec", 7200))
    if InitProcessGroupKwargs is not None:
        kwargs_handlers.append(
            InitProcessGroupKwargs(timeout=timedelta(seconds=timeout_sec))
        )

    find_unused = bool(cfg_get(cfg, "training.ddp_find_unused_parameters", False))
    static_graph = bool(cfg_get(cfg, "training.ddp_static_graph", True))

    ddp_kwargs = {"find_unused_parameters": find_unused}
    if static_graph:
        ddp_kwargs["static_graph"] = True

    try:
        kwargs_handlers.append(DistributedDataParallelKwargs(**ddp_kwargs))
    except TypeError:
        # Older Accelerate versions may not expose static_graph in
        # DistributedDataParallelKwargs. In that case we still keep
        # find_unused_parameters=False and call _set_static_graph() after
        # accelerator.prepare() when PyTorch DDP supports it.
        ddp_kwargs.pop("static_graph", None)
        kwargs_handlers.append(DistributedDataParallelKwargs(**ddp_kwargs))

    mixed_precision = cfg_get(cfg, "training.mixed_precision", None)
    if mixed_precision in {"no", "none", ""}:
        mixed_precision = None

    return Accelerator(
        mixed_precision=mixed_precision,
        kwargs_handlers=kwargs_handlers,
    )


def rank_cache_dir(path):
    p = expand_path(path)
    if p is None:
        return p
    if env_bool("LUMI_PER_RANK_CACHE", bool(cfg_get(GLOBAL_CFG_FOR_HELPERS, "lumi.per_rank_cache", True))):
        return p / f"rank_{get_rank():03d}"
    return p


def safe_filename(text):
    text = str(text)
    text = re.sub(r"[^A-Za-z0-9_.-]+", "_", text)
    return text.strip("_") or "dataset"


def empty_gpu_cache():
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


# ============================================================
# Distributed helpers
# ============================================================

def is_dist_initialized():
    return dist.is_available() and dist.is_initialized()


def get_rank():
    if is_dist_initialized():
        return dist.get_rank()
    return 0


def get_world_size():
    if is_dist_initialized():
        return dist.get_world_size()
    return 1


def is_main_process():
    return get_rank() == 0


def all_gather_object(obj):
    """
    Gather arbitrary Python objects from all ranks.

    Each rank must call this function in the same order.
    """
    if not is_dist_initialized():
        return [obj]

    gathered = [None for _ in range(get_world_size())]
    dist.all_gather_object(gathered, obj)
    return gathered


def flatten_list(xs):
    out = []
    for x in xs:
        out.extend(x)
    return out


def stable_int_hash(text, modulo=2**31 - 1):
    text = str(text).encode("utf-8")
    return int(hashlib.sha1(text).hexdigest()[:12], 16) % modulo


def seed_torch_for_ranked_generation(cfg, sample):
    """
    Keep dataset sampling/augmentation synchronized across ranks, but make
    generation randomness different per rank.
    """
    base_seed = int(cfg_get(cfg, "training.seed", 42))
    rank = get_rank()
    step = int(sample.get("_global_step", 0))
    sample_id = str(sample.get("id", ""))

    seed = (
        base_seed
        + 1009 * rank
        + 9176 * step
        + stable_int_hash(sample_id)
    ) % (2**31 - 1)

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    return seed


def get_local_device_map(accelerator=None):
    """
    In distributed GRPO, each process owns one model replica on one GPU.
    Do not use device_map='auto' for multi-process training, because that
    shards a single model across visible GPUs instead of giving each rank
    its own model replica.
    """
    if accelerator is not None and accelerator.num_processes > 1:
        return {"": accelerator.local_process_index}

    return "auto"


# ============================================================
# WandB helpers
# ============================================================

def init_wandb(cfg):
    use_wandb = bool(cfg_get(cfg, "wandb.enabled", False))

    if not use_wandb:
        print("WandB disabled.")
        return None

    if wandb is None:
        print("WandB requested but the wandb package is not installed. Disable wandb or install it in the container venv.")
        return None

    project = cfg_get(cfg, "wandb.project", "qwen2-audio-grpo")
    entity = cfg_get(cfg, "wandb.entity", None)
    run_name = cfg_get(cfg, "wandb.run_name", None)
    tags = cfg_get(cfg, "wandb.tags", None)
    mode = os.environ.get("WANDB_MODE", cfg_get(cfg, "wandb.mode", "online"))
    wandb_dir = cfg_get(cfg, "wandb.dir", os.environ.get("WANDB_DIR", None))

    if wandb_dir:
        wandb_dir = expand_path(wandb_dir)
        wandb_dir.mkdir(parents=True, exist_ok=True)

    run = wandb.init(
        project=project,
        entity=entity,
        name=run_name,
        tags=tags,
        config=cfg,
        mode=mode,
        dir=str(wandb_dir) if wandb_dir else None,
    )

    print(f"WandB enabled: project={project}, run={run.name}")
    return run

def wandb_log_completion_table(global_step, sample, result):
    if wandb is None or wandb.run is None:
        return

    table = wandb.Table(
        columns=[
            "global_step",
            "sample_id",
            "dataset",
            "target_text",
            "completion_index",
            "completion",
            "reward",
            "advantage",
            "format_reward",
            "timestamp_reward",
            "emotion_reward",
            "speech_reward",
            "tone_reward",
            "final_reward",
        ]
    )

    completions = result.get("completions", [])
    rewards = result.get("rewards", [])
    advantages = result.get("advantages", [])
    reward_details = result.get("reward_details", [])

    for i, completion in enumerate(completions):
        details = reward_details[i] if i < len(reward_details) else {}

        table.add_data(
            global_step,
            sample.get("id", ""),
            sample.get("dataset", ""),
            sample.get("target_text", ""),
            i,
            completion,
            rewards[i] if i < len(rewards) else None,
            advantages[i] if i < len(advantages) else None,
            details.get("format"),
            details.get("timestamp"),
            details.get("emotion"),
            details.get("speech"),
            details.get("tone"),
            details.get("final"),
        )

    wandb.log(
        {
            "samples/completions": table,
        },
        step=global_step,
    )


# ============================================================
# Emotion helpers
# ============================================================

EMOTION_MAP = {
    "neu": "neutral",
    "fru": "anger",
    "ang": "anger",
    "sad": "sadness",
    "hap": "happiness",
    "exc": "happiness",
    "sur": "surprise",
    "fea": "fear",
    "dis": "disgust",
    "oth": "other",
    "xxx": "unknown",
    "sleepy": "other",

    "1": "happiness",
    "2": "sadness",
    "3": "neutral",
    "4": "anger",
    "5": "surprise",
    "6": "disgust",
    "7": "fear",

    "neutral": "neutral",
    "frustration": "anger",
    "anger": "anger",
    "angry": "anger",
    "sadness": "sadness",
    "sad": "sadness",
    "happiness": "happiness",
    "happy": "happiness",
    "joy": "happiness",
    "excitement": "happiness",
    "surprise": "surprise",
    "fear": "fear",
    "disgust": "disgust",
    "other": "other",
    "unknown": "unknown",
}


def normalize_emotion_label(label):
    if label is None:
        return "unknown"

    key = str(label).strip().lower()
    key = key.strip(".")
    return EMOTION_MAP.get(key, key)


def extract_emotions_from_text(text):
    """Return all [emotion] labels in order.

    Single-utterance rows become a one-item list. Concatenated rows become
    one label per repeated target segment.
    """
    matches = re.findall(
        r"\[emotion\]\s*([A-Za-z0-9_+-]+)",
        str(text),
        flags=re.IGNORECASE,
    )

    return [normalize_emotion_label(m) for m in matches]


def normalize_emotions_in_text(text):
    def repl(m):
        return f"[emotion] {normalize_emotion_label(m.group(1))}"

    return re.sub(
        r"\[emotion\]\s*([A-Za-z0-9_+-]+)",
        repl,
        str(text),
    )


def get_target_segment_count(text):
    """Best-effort count of repeated target annotations.

    It supports both normal one-utterance rows and concatenated targets where
    [speech]...[tone]...[emotion] is repeated several times.
    """
    text = str(text or "")
    counts = [
        len(re.findall(r"\[speech\]", text, flags=re.IGNORECASE)),
        len(re.findall(r"\[tone\]", text, flags=re.IGNORECASE)),
        len(re.findall(r"\[emotion\]", text, flags=re.IGNORECASE)),
        len(extract_timestamp_spans(text)) if "extract_timestamp_spans" in globals() else 0,
    ]
    return max([c for c in counts if c is not None] + [1])


def split_target_segments(text):
    """Split a target/prediction into repeated [speech] segments.

    If no [speech] marker exists, return the whole text as one segment so the
    old single-utterance parsing still works.
    """
    text = str(text or "").strip()
    if not text:
        return []

    matches = list(re.finditer(r"\[speech\]", text, flags=re.IGNORECASE))
    if not matches:
        return [text]

    segments = []
    for i, m in enumerate(matches):
        start = m.start()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        seg = text[start:end].strip()
        if seg:
            segments.append(seg)
    return segments


def sequence_emotion_metrics(gold_emotions, pred_emotions):
    gold = [normalize_emotion_label(x) for x in (gold_emotions or [])]
    pred = [normalize_emotion_label(x) for x in (pred_emotions or [])]
    n = min(len(gold), len(pred))
    correct = sum(int(gold[i] == pred[i]) for i in range(n))
    total = len(gold)

    return {
        "sequence_correct": bool(gold == pred and total > 0),
        "segment_correct": correct,
        "segment_total": total,
        "missing_emotions": max(0, len(gold) - len(pred)),
        "extra_emotions": max(0, len(pred) - len(gold)),
    }


def get_target_text(record):
    """
    Return the target text used for training/evaluation.

    Supports the same fields as the SFT script:
    - final_target_text
    - target_text
    - pseudo_target
    - text

    Also checks event-level fields.
    """
    for key in ["final_target_text", "target_text", "pseudo_target", "text"]:
        value = record.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()

    for event in record.get("events", []):
        if not isinstance(event, dict):
            continue

        for key in ["final_target_text", "target_text", "pseudo_target", "text"]:
            value = event.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()

    return ""


def get_gold_emotions(record):
    """Return all gold emotions in target order.

    Concatenated rows should have multiple [emotion] fields in target_text.
    For older event-style records, this falls back to event emotions.
    """
    target = get_target_text(record)
    emotions = extract_emotions_from_text(target)
    emotions = [e for e in emotions if e != "unknown"]

    if emotions:
        return emotions

    if record.get("emotion") is not None:
        em = normalize_emotion_label(record.get("emotion"))
        if em != "unknown":
            return [em]

    out = []
    for event in record.get("events", []):
        if isinstance(event, dict) and event.get("emotion") is not None:
            em = normalize_emotion_label(event.get("emotion"))
            if em != "unknown":
                out.append(em)

    return out


def get_gold_emotion(record):
    """Backward-compatible single-label helper: use the last gold emotion."""
    emotions = get_gold_emotions(record)
    if emotions:
        return emotions[-1]
    return "unknown"


def keep_sample(record):
    bad_consistency = {"inconsistent", "unclear"}
    bad_emotions = {"unknown", "xxx", "oth", "other", None}

    values = [record.get("emotion_tone_consistency")]

    for e in record.get("events", []):
        if not isinstance(e, dict):
            continue

        values.append(e.get("emotion_tone_consistency"))

        tv = e.get("tone_validation")
        if isinstance(tv, dict):
            values.append(tv.get("emotion_tone_consistency"))

    for v in values:
        if v is not None and str(v).strip().lower() in bad_consistency:
            return False

    if "emotion" in record:
        em = normalize_emotion_label(record["emotion"])
        if em in bad_emotions:
            return False

    for e in record.get("events", []):
        if not isinstance(e, dict):
            continue

        if "emotion" in e:
            em = normalize_emotion_label(e["emotion"])
            if em in bad_emotions:
                return False

    target_emotions = extract_emotions_from_text(get_target_text(record))
    if any(em in bad_emotions for em in target_emotions):
        return False

    return True


# ============================================================
# Timestamp helpers
# ============================================================

def build_timestamp_tokens(max_time=30.0, step=0.25):
    n = int(round(max_time / step))
    return [f"<|{i * step:.2f}|>" for i in range(n + 1)]


def add_timestamp_tokens_to_processor(processor, max_time=30.0, step=0.25):
    """
    Timestamp tokens are added as SPECIAL TOKENS.

    Important:
    The order must match your SFT tokenizer creation:
    <|0.00|>, <|0.25|>, ..., <|30.00|>
    """
    timestamp_tokens = build_timestamp_tokens(
        max_time=max_time,
        step=step,
    )

    vocab = processor.tokenizer.get_vocab()
    missing_tokens = [tok for tok in timestamp_tokens if tok not in vocab]

    if missing_tokens:
        num_added = processor.tokenizer.add_special_tokens(
            {
                "additional_special_tokens": missing_tokens,
            }
        )
        print(f"Added {num_added} timestamp SPECIAL tokens to tokenizer.")
    else:
        print("All timestamp tokens already exist in tokenizer.")

    return processor


def quantize_timestamps(text, max_time=30.0, step=0.25):
    def repl(m):
        t = float(m.group(1))
        t = max(0.0, min(t, max_time))
        q = round(t / step) * step
        q = max(0.0, min(q, max_time))
        return f"<|{q:.2f}|>"

    return re.sub(r"<\|(\d+(?:\.\d+)?)\|>", repl, str(text))


def shift_timestamp_tokens(text, shift_sec, max_time=30.0, step=0.25):
    def repl(m):
        t = float(m.group(1))
        t = t + shift_sec
        t = max(0.0, min(t, max_time))
        q = round(t / step) * step
        q = max(0.0, min(q, max_time))
        return f"<|{q:.2f}|>"

    return re.sub(r"<\|(\d+(?:\.\d+)?)\|>", repl, str(text))




def parse_ts_token(token):
    match = re.match(r"<\|(\d+(?:\.\d+)?)\|>", str(token))
    if not match:
        return None
    return float(match.group(1))


def extract_timestamp_spans(text):
    """
    Primary expected format:
        from <|0.00|>s to <|1.25|>s

    Fallback:
        pair consecutive timestamp tokens in order.
    """
    if not text:
        return []

    spans = []

    pattern = re.compile(
        r"from\s*<\|(\d+(?:\.\d+)?)\|>\s*s?\s*to\s*<\|(\d+(?:\.\d+)?)\|>\s*s?",
        flags=re.IGNORECASE,
    )

    for match in pattern.finditer(str(text)):
        start = float(match.group(1))
        end = float(match.group(2))
        spans.append((start, end))

    if spans:
        return spans

    tokens = re.findall(r"<\|\d+(?:\.\d+)?\|>", str(text))
    values = [parse_ts_token(tok) for tok in tokens]
    values = [v for v in values if v is not None]

    if len(values) < 2:
        return []

    fallback_spans = []
    for i in range(0, len(values) - 1, 2):
        fallback_spans.append((values[i], values[i + 1]))

    return fallback_spans


def get_gold_spans(record):
    """
    Prefer timestamps from target text. Fallback to event-level start/end.
    """
    target = get_target_text(record)
    spans = extract_timestamp_spans(target)

    if spans:
        return spans

    spans = []
    for event in record.get("events", []):
        if not isinstance(event, dict):
            continue

        start = event.get("start")
        end = event.get("end")

        if start is None:
            start = event.get("start_sec")
        if end is None:
            end = event.get("end_sec")

        if start is None or end is None:
            continue

        try:
            spans.append((float(start), float(end)))
        except Exception:
            continue

    return spans


def keep_eval_sample(record):
    """
    Evaluation requires:
    - at least one valid gold emotion
    - at least one gold timestamp span

    This works for both single-utterance and concatenated eval rows.
    """
    bad_emotions = {"unknown", "xxx", "oth", "other", None}

    gold_emotions = get_gold_emotions(record)
    if not gold_emotions:
        return False
    if any(em in bad_emotions for em in gold_emotions):
        return False

    gold_spans = get_gold_spans(record)
    if len(gold_spans) == 0:
        return False

    return True


def precision_recall_f1_from_counts(tp, fp, fn):
    tp = float(tp)
    fp = float(fp)
    fn = float(fn)
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (
        2.0 * precision * recall / (precision + recall)
        if (precision + recall) > 0
        else 0.0
    )
    return precision, recall, f1


def clean_span(span):
    if span is None or len(span) != 2:
        return None
    try:
        start = float(span[0])
        end = float(span[1])
    except Exception:
        return None
    if not np.isfinite(start) or not np.isfinite(end) or end <= start:
        return None
    return start, end


def build_segments(emotions, spans):
    emotions = list(emotions or [])
    spans = list(spans or [])
    segments = []
    for i in range(max(len(emotions), len(spans))):
        segments.append({
            "index": i,
            "emotion": (
                normalize_emotion_label(emotions[i])
                if i < len(emotions)
                else "unknown"
            ),
            "span": clean_span(spans[i]) if i < len(spans) else None,
        })
    return segments


def span_overlap_and_iou(span_a, span_b):
    a_start, a_end = span_a
    b_start, b_end = span_b
    overlap = max(0.0, min(a_end, b_end) - max(a_start, b_start))
    union = max(a_end, b_end) - min(a_start, b_start)
    return overlap, overlap / union if union > 0 else 0.0


def effective_span_tolerance(
    gold_span,
    nominal_tolerance,
    max_fraction,
    min_tolerance,
):
    duration = max(0.0, float(gold_span[1]) - float(gold_span[0]))
    return min(
        float(nominal_tolerance),
        max(float(min_tolerance), float(max_fraction) * duration),
    )


def match_segments_by_time(
    gold_segments,
    pred_segments,
    span_tolerances,
    tolerance_max_fraction,
    tolerance_min_sec,
):
    """Monotonic one-to-one matching based on time, never emotion."""
    gold_entries = [
        (segment["index"], segment["span"])
        for segment in gold_segments
        if segment["span"] is not None
    ]
    pred_entries = [
        (segment["index"], segment["span"])
        for segment in pred_segments
        if segment["span"] is not None
    ]
    gold_entries.sort(key=lambda item: (item[1][0], item[1][1], item[0]))
    pred_entries.sort(key=lambda item: (item[1][0], item[1][1], item[0]))
    largest_tolerance = max(float(value) for value in span_tolerances)
    memo = {}

    def better(left, right):
        if left[0] != right[0]:
            return left if left[0] > right[0] else right
        return left if left[1] >= right[1] else right

    def solve(gold_pos, pred_pos):
        key = gold_pos, pred_pos
        if key in memo:
            return memo[key]
        if gold_pos >= len(gold_entries) or pred_pos >= len(pred_entries):
            result = (0, 0.0, ())
            memo[key] = result
            return result

        best = better(
            solve(gold_pos + 1, pred_pos),
            solve(gold_pos, pred_pos + 1),
        )
        gold_idx, gold_span = gold_entries[gold_pos]
        pred_idx, pred_span = pred_entries[pred_pos]
        overlap, iou = span_overlap_and_iou(gold_span, pred_span)
        start_error = abs(pred_span[0] - gold_span[0])
        end_error = abs(pred_span[1] - gold_span[1])
        allowed_tolerance = effective_span_tolerance(
            gold_span,
            largest_tolerance,
            tolerance_max_fraction,
            tolerance_min_sec,
        )

        if (
            overlap > 0.0
            or (
                start_error <= allowed_tolerance
                and end_error <= allowed_tolerance
            )
        ):
            next_matches, next_score, next_pairs = solve(
                gold_pos + 1,
                pred_pos + 1,
            )
            temporal_score = (
                2.0 * iou
                + (1.0 if overlap > 0.0 else 0.0)
                - 0.001 * (start_error + end_error)
            )
            best = better(
                best,
                (
                    next_matches + 1,
                    next_score + temporal_score,
                    ((gold_idx, pred_idx),) + next_pairs,
                ),
            )

        memo[key] = best
        return best

    return list(solve(0, 0)[2])


def frame_label_sets(segments, frame_step, max_time, is_gold):
    max_frames = int(np.ceil(float(max_time) / float(frame_step)))
    frame_to_labels = defaultdict(set)
    for segment in segments:
        span = segment["span"]
        if span is None:
            continue
        start = max(0.0, min(span[0], float(max_time)))
        end = max(0.0, min(span[1], float(max_time)))
        if end <= start:
            continue
        emotion = normalize_emotion_label(segment["emotion"])
        if emotion == "unknown":
            if is_gold:
                continue
            emotion = "__invalid_or_missing_emotion__"
        first_frame = max(0, int(np.floor(start / frame_step + 1e-9)))
        end_frame = min(
            max_frames,
            int(np.ceil(end / frame_step - 1e-9)),
        )
        for frame_index in range(first_frame, end_frame):
            frame_to_labels[frame_index].add(emotion)
    return frame_to_labels


def framewise_duration_counts(
    gold_segments,
    pred_segments,
    frame_step,
    max_time,
):
    gold_frames = frame_label_sets(
        gold_segments,
        frame_step=frame_step,
        max_time=max_time,
        is_gold=True,
    )
    pred_frames = frame_label_sets(
        pred_segments,
        frame_step=frame_step,
        max_time=max_time,
        is_gold=False,
    )
    tp = fp = fn = 0
    for frame_index in set(gold_frames) | set(pred_frames):
        gold_labels = gold_frames.get(frame_index, set())
        pred_labels = pred_frames.get(frame_index, set())
        tp += len(gold_labels & pred_labels)
        fp += len(pred_labels - gold_labels)
        fn += len(gold_labels - pred_labels)
    return {"tp": tp, "fp": fp, "fn": fn}


def evaluation_metrics_for_sample(
    gold_emotions,
    gold_spans,
    pred_emotions,
    pred_spans,
    frame_step,
    max_time,
    span_tolerances,
    tolerance_max_fraction,
    tolerance_min_sec,
    legacy_tolerance,
):
    gold_emotions = [
        normalize_emotion_label(value)
        for value in (gold_emotions or [])
    ]
    pred_emotions = [
        normalize_emotion_label(value)
        for value in (pred_emotions or [])
    ]
    gold_spans = list(gold_spans or [])
    pred_spans = list(pred_spans or [])
    gold_segments = build_segments(gold_emotions, gold_spans)
    pred_segments = build_segments(pred_emotions, pred_spans)
    matched_pairs = match_segments_by_time(
        gold_segments,
        pred_segments,
        span_tolerances=span_tolerances,
        tolerance_max_fraction=tolerance_max_fraction,
        tolerance_min_sec=tolerance_min_sec,
    )
    gold_by_index = {segment["index"]: segment for segment in gold_segments}
    pred_by_index = {segment["index"]: segment for segment in pred_segments}

    duration_counts = framewise_duration_counts(
        gold_segments,
        pred_segments,
        frame_step=frame_step,
        max_time=max_time,
    )
    duration_precision, duration_recall, duration_f1 = (
        precision_recall_f1_from_counts(
            duration_counts["tp"],
            duration_counts["fp"],
            duration_counts["fn"],
        )
    )

    span_metrics = {}
    start_correct = end_correct = span_correct = 0
    start_errors = []
    end_errors = []
    center_errors = []
    for gold_idx, pred_idx in matched_pairs:
        gold_span = gold_by_index[gold_idx]["span"]
        pred_span = pred_by_index[pred_idx]["span"]
        start_error = abs(pred_span[0] - gold_span[0])
        end_error = abs(pred_span[1] - gold_span[1])
        center_error = abs(
            (pred_span[0] + pred_span[1]) / 2.0
            - (gold_span[0] + gold_span[1]) / 2.0
        )
        start_errors.append(start_error)
        end_errors.append(end_error)
        center_errors.append(center_error)
        start_ok = start_error <= legacy_tolerance
        end_ok = end_error <= legacy_tolerance
        start_correct += int(start_ok)
        end_correct += int(end_ok)
        span_correct += int(start_ok and end_ok)

    for nominal_tolerance in span_tolerances:
        correct = 0
        for gold_idx, pred_idx in matched_pairs:
            gold_span = gold_by_index[gold_idx]["span"]
            pred_span = pred_by_index[pred_idx]["span"]
            tolerance = effective_span_tolerance(
                gold_span,
                nominal_tolerance,
                tolerance_max_fraction,
                tolerance_min_sec,
            )
            correct += int(
                abs(pred_span[0] - gold_span[0]) <= tolerance
                and abs(pred_span[1] - gold_span[1]) <= tolerance
            )
        precision, recall, f1 = precision_recall_f1_from_counts(
            correct,
            len(pred_spans) - correct,
            len(gold_spans) - correct,
        )
        span_metrics[f"{float(nominal_tolerance):.2f}"] = {
            "correct": int(correct),
            "gold": len(gold_spans),
            "pred": len(pred_spans),
            "precision": precision,
            "recall": recall,
            "f1": f1,
        }

    output = {
        "sample_type": (
            "single_span" if len(gold_spans) == 1 else "multi_span"
        ),
        "matched_segment_pairs": matched_pairs,
        "duration_tp": duration_counts["tp"],
        "duration_fp": duration_counts["fp"],
        "duration_fn": duration_counts["fn"],
        "duration_precision": duration_precision,
        "duration_recall": duration_recall,
        "duration_f1": duration_f1,
        "span_metrics": span_metrics,
        "n_gold_spans": len(gold_spans),
        "n_pred_spans": len(pred_spans),
        "n_matched_spans": len(matched_pairs),
        "start_correct": start_correct,
        "end_correct": end_correct,
        "span_correct": span_correct,
        "start_abs_errors": start_errors,
        "end_abs_errors": end_errors,
        "center_abs_errors": center_errors,
    }

    if len(gold_spans) == 1:
        gold_emotion = gold_emotions[0] if gold_emotions else "unknown"
        primary_prediction = pred_emotions[0] if pred_emotions else "unknown"
        output["emotion_correct"] = int(primary_prediction == gold_emotion)
        output["emotion_hit_correct"] = int(gold_emotion in pred_emotions)
    else:
        emotion_tp = 0
        for gold_idx, pred_idx in matched_pairs:
            gold_emotion = gold_by_index[gold_idx]["emotion"]
            pred_emotion = pred_by_index[pred_idx]["emotion"]
            emotion_tp += int(
                gold_emotion != "unknown"
                and gold_emotion == pred_emotion
            )
        emotion_gold = len(gold_segments)
        emotion_pred = len(pred_segments)
        emotion_precision, emotion_recall, emotion_f1 = (
            precision_recall_f1_from_counts(
                emotion_tp,
                emotion_pred - emotion_tp,
                emotion_gold - emotion_tp,
            )
        )
        output.update({
            "emotion_tp": emotion_tp,
            "emotion_gold": emotion_gold,
            "emotion_pred": emotion_pred,
            "emotion_segment_precision": emotion_precision,
            "emotion_segment_recall": emotion_recall,
            "emotion_segment_f1": emotion_f1,
        })

    return output

# ============================================================
# Audio helpers
# ============================================================

def extract_audio(video_path, wav_path, sr=16000):
    video_path = Path(video_path)
    wav_path = Path(wav_path)
    wav_path.parent.mkdir(parents=True, exist_ok=True)

    if wav_path.exists():
        return wav_path

    subprocess.run(
        [
            "ffmpeg", "-y",
            "-i", str(video_path),
            "-ac", "1",
            "-ar", str(sr),
            str(wav_path),
        ],
        check=True,
    )

    return wav_path


def load_audio(path, sr=16000, max_seconds=30.0):
    audio, _ = librosa.load(path, sr=sr, mono=True)
    audio = audio.astype(np.float32)

    max_len = int(sr * max_seconds)
    return audio[:max_len]


def make_pad_audio(
    duration_sec,
    sr=16000,
    mode="silence",
    noise_std=0.003,
    np_rng=None,
):
    n = int(round(duration_sec * sr))

    if n <= 0:
        return np.zeros(0, dtype=np.float32)

    if mode == "noise":
        np_rng = np_rng if np_rng is not None else np.random.default_rng()
        return np_rng.normal(
            loc=0.0,
            scale=noise_std,
            size=n,
        ).astype(np.float32)

    return np.zeros(n, dtype=np.float32)


def add_random_start_end_padding(
    audio,
    target_text,
    sr=16000,
    max_seconds=30.0,
    pad_min=0.5,
    pad_max=2.0,
    pad_modes=("silence", "noise"),
    noise_std=0.003,
    timestamp_step=0.25,
    py_rng=None,
    np_rng=None,
):
    """
    Add random start/end padding only when there is enough room to keep the
    original speech intact. This avoids corrupting the target by shifting
    timestamps while truncating real speech at max_seconds.
    """
    audio = np.asarray(audio, dtype=np.float32)
    py_rng = py_rng if py_rng is not None else random.Random()
    np_rng = np_rng if np_rng is not None else np.random.default_rng()

    max_len = int(sr * max_seconds)
    if max_len <= 0:
        return audio, target_text

    audio = audio[:max_len]
    audio_sec = len(audio) / float(sr)
    available_slack = max(0.0, float(max_seconds) - audio_sec)

    # If adding padding would force truncation of real speech, skip augmentation.
    if available_slack <= 0.0:
        return audio, target_text

    # If there is not enough slack for the configured minimum padding on both
    # sides, skip rather than silently using tiny/odd padding values.
    requested_min_total = max(0.0, float(pad_min)) * 2.0
    if available_slack < requested_min_total:
        return audio, target_text

    start_pad_sec = py_rng.uniform(float(pad_min), float(pad_max))
    end_pad_sec = py_rng.uniform(float(pad_min), float(pad_max))

    total_pad_sec = start_pad_sec + end_pad_sec
    if total_pad_sec > available_slack:
        scale = available_slack / max(total_pad_sec, 1e-8)
        start_pad_sec *= scale
        end_pad_sec *= scale

    # Integer sample rounding can still exceed max_len by a sample or two.
    # Trim only padding, never the original audio.
    start_pad_n = max(0, int(round(start_pad_sec * sr)))
    end_pad_n = max(0, int(round(end_pad_sec * sr)))
    overflow = start_pad_n + len(audio) + end_pad_n - max_len
    if overflow > 0:
        remove_from_end = min(overflow, end_pad_n)
        end_pad_n -= remove_from_end
        overflow -= remove_from_end
    if overflow > 0:
        start_pad_n = max(0, start_pad_n - overflow)

    actual_start_pad_sec = start_pad_n / float(sr)
    actual_end_pad_sec = end_pad_n / float(sr)

    start_mode = py_rng.choice(tuple(pad_modes))
    end_mode = py_rng.choice(tuple(pad_modes))

    start_pad = make_pad_audio(
        actual_start_pad_sec,
        sr=sr,
        mode=start_mode,
        noise_std=noise_std,
        np_rng=np_rng,
    )

    end_pad = make_pad_audio(
        actual_end_pad_sec,
        sr=sr,
        mode=end_mode,
        noise_std=noise_std,
        np_rng=np_rng,
    )

    augmented_audio = np.concatenate(
        [start_pad, audio, end_pad],
        axis=0,
    ).astype(np.float32)

    # This is now a safety assertion/slice. It should never remove real speech.
    augmented_audio = augmented_audio[:max_len]

    shifted_target = shift_timestamp_tokens(
        target_text,
        shift_sec=actual_start_pad_sec,
        max_time=max_seconds,
        step=timestamp_step,
    )

    return augmented_audio, shifted_target




def resolve_media_path(record, audio_root, video_root):
    """
    Choose the audio/video file for training/evaluation.

    Priority matches the SFT code: use audio_path_used_for_target before
    generic audio_path so timestamp evaluation uses the same target timeline.
    """
    audio_root = Path(audio_root)
    video_root = Path(video_root)

    audio_fields = [
        "audio_path_used_for_target",
        "audio_path",
        "trimmed_wav",
        "wide_whisper_audio_path",
        "original_audio_path",
        "source_wav",
    ]

    video_fields = [
        "video_path",
        "source_video",
        "media_path",
    ]

    sources = [record] + [
        event
        for event in record.get("events", [])
        if isinstance(event, dict)
    ]

    for source in sources:
        for key in audio_fields:
            if source.get(key):
                path = Path(source[key])
                candidate = path if path.is_absolute() else audio_root / path
                if candidate.exists():
                    return candidate, "audio"

        for key in video_fields:
            if source.get(key):
                path = Path(source[key])
                candidate = path if path.is_absolute() else video_root / path
                if candidate.exists():
                    return candidate, "video"

    return None, None

# ============================================================
# Text parsing helpers
# ============================================================

STRUCTURED_SEGMENT_PATTERN = re.compile(
    r"\[speech\]\s*<speaker[^>\r\n]+>\s*:\s*"
    r"[\"“”'‘’](?P<speech>.*?)[\"“”'‘’]\s*"
    r"from\s*<\|(?P<start>\d+(?:\.\d+)?)\|>\s*s?\s*"
    r"to\s*<\|(?P<end>\d+(?:\.\d+)?)\|>\s*s?\s*,\s*"
    r"\[tone\]\s*(?P<tone>.*?)\s*,\s*"
    r"\[emotion\]\s*(?P<emotion>[A-Za-z0-9_+-]+)\s*\.?",
    flags=re.IGNORECASE | re.DOTALL,
)


def parse_structured_output_segments(text):
    """Parse only complete annotations that follow the requested schema."""
    segments = []
    for match in STRUCTURED_SEGMENT_PATTERN.finditer(str(text or "")):
        segments.append({
            "speech": re.sub(r"\s+", " ", match.group("speech")).strip(),
            "tone": re.sub(r"\s+", " ", match.group("tone")).strip(" ,."),
            "emotion": normalize_emotion_label(match.group("emotion")),
            "span": (float(match.group("start")), float(match.group("end"))),
            "match_span": match.span(),
        })
    return segments


def extract_speech(text):
    text = str(text)

    patterns = [
        r"\[speech\]\s*[^:]*:\s*[\"“”'‘’](.*?)[\"“”'‘’]",
        r"\[speech\]\s*[\"“”'‘’](.*?)[\"“”'‘’]",
        r"\[speech\]\s*(.*?)\s+from\s+<\|",
    ]

    for pat in patterns:
        m = re.search(
            pat,
            text,
            flags=re.IGNORECASE | re.DOTALL,
        )

        if m:
            return re.sub(r"\s+", " ", m.group(1)).strip()

    return ""


def extract_speeches(text):
    """Return one speech string per target/predicted segment."""
    segments = split_target_segments(text)
    return [extract_speech(seg) for seg in segments]


def extract_tone(text):
    text = str(text)

    m = re.search(
        r"\[tone\]\s*(.*?)(?:,\s*\[emotion\]|\s*\[emotion\]|$)",
        text,
        flags=re.IGNORECASE | re.DOTALL,
    )

    if not m:
        return ""

    tone = m.group(1)
    tone = re.sub(r"\s+", " ", tone)
    tone = tone.strip(" ,.")
    return tone


def extract_tones(text):
    """Return one tone string per target/predicted segment."""
    segments = split_target_segments(text)
    return [extract_tone(seg) for seg in segments]


def parse_target_text(target_text):
    """Parse single or concatenated target text.

    Backward-compatible scalar fields are preserved, but the list fields are the
    source of truth for concat-aware rewards/evaluation.
    """
    spans = extract_timestamp_spans(target_text)
    speeches = extract_speeches(target_text)
    tones = extract_tones(target_text)
    emotions = extract_emotions_from_text(target_text)

    start, end = spans[0] if spans else (None, None)

    return {
        "gold_speech": speeches[0] if speeches else "",
        "gold_speeches": speeches,
        "gold_tone": tones[0] if tones else "",
        "gold_tones": tones,
        "gold_emotion": emotions[-1] if emotions else "unknown",
        "gold_emotions": emotions,
        "gold_start": start,
        "gold_end": end,
        "gold_spans": spans,
        "target_segment_count": max(len(emotions), len(spans), len(speeches), len(tones), 1),
    }


# ============================================================
# WER helpers
# ============================================================

def normalize_text_for_wer(text):
    text = str(text).lower().strip()
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = re.sub(r"\s+", " ", text)
    return text


def word_edit_distance(a_words, b_words):
    n, m = len(a_words), len(b_words)

    dp = [[0] * (m + 1) for _ in range(n + 1)]

    for i in range(n + 1):
        dp[i][0] = i

    for j in range(m + 1):
        dp[0][j] = j

    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = 0 if a_words[i - 1] == b_words[j - 1] else 1

            dp[i][j] = min(
                dp[i - 1][j] + 1,
                dp[i][j - 1] + 1,
                dp[i - 1][j - 1] + cost,
            )

    return dp[n][m]


def word_error_rate(pred, gold):
    pred = normalize_text_for_wer(pred)
    gold = normalize_text_for_wer(gold)

    pred_words = pred.split()
    gold_words = gold.split()

    if len(gold_words) == 0:
        return None

    dist = word_edit_distance(pred_words, gold_words)
    return dist / max(len(gold_words), 1)


# ============================================================
# Prompt builder
# ============================================================

class QwenAudioPromptBuilder:
    def __init__(self):
        self.system_prompt = (
            "You are an affective audio annotation model for emotion recognition.\n\n"
            "Your task is to analyze the input audio, first infer the speaker’s vocal tone "
            "and delivery from audible evidence, and then produce the final emotion label.\n\n"
            "Guidelines:\n"
            "- Focus only on the audio.\n"
            "- Infer tone before emotion.\n"
            "- Describe tone using audible cues such as pitch, loudness, speaking rate, "
            "pauses, hesitation, tension, shakiness, breathiness, emphasis, sighing, "
            "confidence, uncertainty, or sarcasm when clearly supported.\n"
            "- Do not invent details that are not supported by the audio.\n"
            "- Use timestamp tokens exactly as provided.\n"
            "- Follow the requested output format exactly."
        )

        self.user_prompt = (
            "Analyze the input audio and generate one or more structured annotations for emotion recognition. "
            "Produce exactly one annotation for each distinct temporal segment in chronological order.\n\n"
            "First determine the speaker’s vocal tone and delivery from the audio, "
            "then output the final emotion label.\n\n"
            "Output every annotation exactly in this format, repeating the complete line for each segment:\n"
            "[speech] <speakerX>: \"transcript\" from <|0.00|>s to <|0.25|>s, "
            "[tone] tone description, [emotion] emotion label.\n\n"
            "Requirements:\n"
            "- Use valid timestamp tokens such as <|0.00|>, <|0.25|>, <|0.50|>, and so on.\n"
            "- Keep annotations in chronological order and do not merge distinct segments.\n"
            "- The emotion label must be the final affective interpretation of the audio."
        )

    def build_prompt(self):
        return [
            {
                "role": "system",
                "content": [{"type": "text", "text": self.system_prompt}],
            },
            {
                "role": "user",
                "content": [
                    {"type": "audio"},
                    {"type": "text", "text": self.user_prompt},
                ],
            },
        ]


# ============================================================
# Dataset
# ============================================================

class AudioJsonlManualGrpoDataset(Dataset):
    def __init__(self, cfg, prompt_builder):
        self.cfg = cfg
        self.base_seed = int(cfg_get(cfg, "training.seed", 42))
        self.current_epoch = 0
        self.sr = int(cfg_get(cfg, "data.sr", 16000))
        self.max_seconds = float(cfg_get(cfg, "data.max_seconds", 30.0))
        self.cache_dir = rank_cache_dir(cfg_get(cfg, "data.cache_dir", "./cached_audio_manual_grpo"))
        self.augment_edge_audio = bool(cfg_get(cfg, "augmentation.augment_edge_audio", True))
        self.prompt_builder = prompt_builder

        self.pad_min = float(cfg_get(cfg, "augmentation.pad_min_seconds", 0.5))
        self.pad_max = float(cfg_get(cfg, "augmentation.pad_max_seconds", 2.0))
        self.pad_modes = tuple(cfg_get(cfg, "augmentation.pad_modes", ["silence", "noise"]))
        self.noise_std = float(cfg_get(cfg, "augmentation.noise_std", 0.003))

        if self.pad_min < 0.0 or self.pad_max < self.pad_min:
            raise ValueError(
                "augmentation padding requires 0 <= pad_min_seconds <= "
                "pad_max_seconds."
            )
        if self.noise_std < 0.0:
            raise ValueError("augmentation.noise_std must be non-negative.")
        if not self.pad_modes:
            raise ValueError("augmentation.pad_modes must contain at least one mode.")
        invalid_pad_modes = sorted(set(self.pad_modes) - {"silence", "noise"})
        if invalid_pad_modes:
            raise ValueError(
                "augmentation.pad_modes contains unsupported values: "
                f"{invalid_pad_modes}. Supported modes are silence and noise."
            )

        self.samples = []
        max_samples = cfg_get(cfg, "data.max_train_samples", None)

        config_path = expand_path(cfg_get(cfg, "data.train_config"))

        with open(config_path, "r", encoding="utf-8") as f:
            dataset_configs = json.load(f)

        for ds_cfg in dataset_configs:
            name = ds_cfg["name"]
            jsonl_path = expand_path(ds_cfg["jsonl_path"])

            audio_root = (
                expand_path(ds_cfg["audio_root"])
                if ds_cfg.get("audio_root")
                else jsonl_path.parent
            )

            video_root = (
                expand_path(ds_cfg["video_root"])
                if ds_cfg.get("video_root")
                else jsonl_path.parent
            )

            with jsonl_path.open("r", encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue

                    r = json.loads(line)

                    if not keep_sample(r):
                        continue

                    target = get_target_text(r)
                    if not target:
                        continue

                    target = normalize_emotions_in_text(target)
                    target = quantize_timestamps(
                        target,
                        max_time=self.max_seconds,
                        step=float(cfg_get(cfg, "data.timestamp_step", 0.25)),
                    )

                    media_path, media_type = resolve_media_path(
                        record=r,
                        audio_root=audio_root,
                        video_root=video_root,
                    )

                    if media_path is None:
                        continue

                    parsed = parse_target_text(target)

                    self.samples.append({
                        "id": r.get("id", media_path.stem),
                        "dataset": r.get("dataset", name),
                        "media_path": str(media_path),
                        "media_type": media_type,
                        "target_text": target,
                        "gold_speech": parsed["gold_speech"],
                        "gold_speeches": parsed["gold_speeches"],
                        "gold_tone": parsed["gold_tone"],
                        "gold_tones": parsed["gold_tones"],
                        "gold_emotion": parsed["gold_emotion"],
                        "gold_emotions": parsed["gold_emotions"],
                        "gold_start": parsed["gold_start"],
                        "gold_end": parsed["gold_end"],
                        "gold_spans": parsed["gold_spans"],
                        "target_segment_count": parsed["target_segment_count"],
                    })

                    if max_samples is not None and len(self.samples) >= int(max_samples):
                        break

            if max_samples is not None and len(self.samples) >= int(max_samples):
                break

        print(f"Loaded {len(self.samples)} GRPO samples.")

    def __len__(self):
        return len(self.samples)

    def set_epoch(self, epoch):
        self.current_epoch = int(epoch)

    def _get_audio_path(self, sample):
        path = Path(sample["media_path"])

        if sample["media_type"] == "audio":
            return path

        safe_id = str(sample["id"]).replace("/", "_")
        wav_path = self.cache_dir / sample["dataset"] / f"{safe_id}.wav"

        return extract_audio(path, wav_path, sr=self.sr)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        audio_path = self._get_audio_path(sample)

        audio = load_audio(
            audio_path,
            sr=self.sr,
            max_seconds=self.max_seconds,
        )

        target_text = sample["target_text"]

        if self.augment_edge_audio:
            augmentation_seed = (
                self.base_seed
                + 1_000_003 * self.current_epoch
                + stable_int_hash(f"{sample['id']}:{idx}")
            ) % (2**32)
            py_rng = random.Random(augmentation_seed)
            np_rng = np.random.default_rng(augmentation_seed)

            audio, target_text = add_random_start_end_padding(
                audio=audio,
                target_text=target_text,
                sr=self.sr,
                max_seconds=self.max_seconds,
                pad_min=self.pad_min,
                pad_max=self.pad_max,
                pad_modes=self.pad_modes,
                noise_std=self.noise_std,
                timestamp_step=float(cfg_get(self.cfg, "data.timestamp_step", 0.25)),
                py_rng=py_rng,
                np_rng=np_rng,
            )

            parsed = parse_target_text(target_text)
        else:
            parsed = {
                "gold_speech": sample["gold_speech"],
                "gold_speeches": sample.get("gold_speeches", [sample["gold_speech"]] if sample.get("gold_speech") else []),
                "gold_tone": sample["gold_tone"],
                "gold_tones": sample.get("gold_tones", [sample["gold_tone"]] if sample.get("gold_tone") else []),
                "gold_emotion": sample["gold_emotion"],
                "gold_emotions": sample.get("gold_emotions", [sample["gold_emotion"]] if sample.get("gold_emotion") else []),
                "gold_start": sample["gold_start"],
                "gold_end": sample["gold_end"],
                "gold_spans": sample.get("gold_spans", []),
                "target_segment_count": sample.get("target_segment_count", 1),
            }

        return {
            "prompt": self.prompt_builder.build_prompt(),
            "audio": audio,
            "id": sample["id"],
            "dataset": sample["dataset"],
            "target_text": target_text,
            "target_segment_count": parsed["target_segment_count"],
            "gold_speech": parsed["gold_speech"],
            "gold_speeches": parsed["gold_speeches"],
            "gold_tone": parsed["gold_tone"],
            "gold_tones": parsed["gold_tones"],
            "gold_emotion": parsed["gold_emotion"],
            "gold_emotions": parsed["gold_emotions"],
            "gold_start": parsed["gold_start"],
            "gold_end": parsed["gold_end"],
            "gold_spans": parsed["gold_spans"],
        }




# ============================================================
# Evaluation dataset and metrics
# ============================================================

class AudioJsonlEvalDataset(Dataset):
    def __init__(
        self,
        name,
        jsonl_path,
        audio_root=None,
        video_root=None,
        sr=16000,
        max_seconds=30.0,
        timestamp_step=0.25,
        cache_dir="./cached_eval_audio_manual_grpo",
        max_samples=None,
        skip_bad_samples=True,
    ):
        self.name = str(name)
        self.jsonl_path = expand_path(jsonl_path)
        self.audio_root = expand_path(audio_root) if audio_root else self.jsonl_path.parent
        self.video_root = expand_path(video_root) if video_root else self.jsonl_path.parent
        self.sr = sr
        self.max_seconds = max_seconds
        self.timestamp_step = timestamp_step
        self.cache_dir = rank_cache_dir(cache_dir)
        self.samples = []
        self.skipped = 0

        if not self.jsonl_path.exists():
            raise FileNotFoundError(f"Eval JSONL not found: {self.jsonl_path}")

        with self.jsonl_path.open("r", encoding="utf-8") as f:
            for line_no, line in enumerate(f, start=1):
                if not line.strip():
                    continue

                try:
                    record = json.loads(line)

                    if not keep_eval_sample(record):
                        self.skipped += 1
                        continue

                    media_path, media_type = resolve_media_path(
                        record=record,
                        audio_root=self.audio_root,
                        video_root=self.video_root,
                    )

                    if media_path is None or not Path(media_path).exists():
                        self.skipped += 1
                        if not skip_bad_samples:
                            raise FileNotFoundError(
                                f"Missing eval media at {self.name}:{line_no}: {media_path}"
                            )
                        continue

                    gold_text = get_target_text(record)
                    gold_text = normalize_emotions_in_text(gold_text)
                    gold_text = quantize_timestamps(
                        gold_text,
                        max_time=max_seconds,
                        step=timestamp_step,
                    )

                    record_for_gold = dict(record)
                    record_for_gold["final_target_text"] = gold_text

                    self.samples.append({
                        "id": record.get("id", media_path.stem),
                        "dataset": record.get("dataset", self.name),
                        "record": record_for_gold,
                        "media_path": str(media_path),
                        "media_type": media_type,
                        "gold_text": gold_text,
                        "gold_emotion": get_gold_emotion(record_for_gold),
                        "gold_emotions": get_gold_emotions(record_for_gold),
                        "gold_spans": get_gold_spans(record_for_gold),
                        "target_segment_count": get_target_segment_count(gold_text),
                    })

                    if max_samples is not None and len(self.samples) >= int(max_samples):
                        break

                except Exception as e:
                    self.skipped += 1
                    if not skip_bad_samples:
                        raise
                    if self.skipped <= 10 and is_main_process():
                        print(f"[WARN] Skipping eval sample {self.name}:{line_no}: {e}")

        print(f"[{self.name}] Loaded {len(self.samples)} eval samples. Skipped {self.skipped}.")

    def __len__(self):
        return len(self.samples)

    def _get_audio_path(self, sample):
        path = Path(sample["media_path"])

        if sample["media_type"] == "audio":
            return path

        safe_id = str(sample["id"]).replace("/", "_")
        wav_path = self.cache_dir / sample["dataset"] / f"{safe_id}.wav"
        return extract_audio(path, wav_path, sr=self.sr)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        audio_path = self._get_audio_path(sample)

        audio = load_audio(
            audio_path,
            sr=self.sr,
            max_seconds=self.max_seconds,
        )

        return {
            **sample,
            "audio": audio,
        }


def load_eval_datasets(cfg):
    eval_enabled = bool(cfg_get(cfg, "eval.enabled", False))
    if not eval_enabled:
        return []

    config_path = cfg_get(cfg, "eval.config_path", None)
    if config_path is None:
        return []

    config_path = expand_path(config_path)
    strict = bool(cfg_get(cfg, "eval.strict_config", False))
    skip_bad_samples = bool(cfg_get(cfg, "eval.skip_bad_samples", True))

    if not config_path.exists():
        msg = f"Eval config not found: {config_path}"
        if strict:
            raise FileNotFoundError(msg)
        if is_main_process():
            print(f"[WARN] {msg}. Continuing without eval.")
        return []

    sr = int(cfg_get(cfg, "data.sr", 16000))
    max_seconds = float(cfg_get(cfg, "data.max_seconds", 30.0))
    timestamp_step = float(cfg_get(cfg, "data.timestamp_step", 0.25))
    cache_dir = cfg_get(cfg, "eval.cache_dir", "./cached_eval_audio_manual_grpo")
    max_samples = cfg_get(cfg, "eval.max_samples_per_dataset", None)

    with config_path.open("r", encoding="utf-8") as f:
        dataset_configs = json.load(f)

    eval_datasets = []
    for ds_cfg in dataset_configs:
        try:
            ds = AudioJsonlEvalDataset(
                name=ds_cfg["name"],
                jsonl_path=ds_cfg["jsonl_path"],
                audio_root=ds_cfg.get("audio_root"),
                video_root=ds_cfg.get("video_root"),
                sr=sr,
                max_seconds=max_seconds,
                timestamp_step=timestamp_step,
                cache_dir=cache_dir,
                max_samples=ds_cfg.get("max_samples", max_samples),
                skip_bad_samples=skip_bad_samples,
            )
            if len(ds) > 0:
                eval_datasets.append(ds)
            elif is_main_process():
                print(f"[WARN] Eval dataset {ds.name} has 0 valid samples; skipping it.")
        except Exception as e:
            if strict:
                raise
            if is_main_process():
                print(f"[WARN] Skipping eval dataset {ds_cfg.get('name', '<unknown>')}: {e}")

    return eval_datasets


def resolve_scaled_max_new_tokens(cfg, base_tokens, target_text=None, segment_count=None, cap_path="training.max_new_tokens_cap"):
    """Increase generation length for concatenated targets without changing prompts."""
    base_tokens = int(base_tokens)
    if not bool(cfg_get(cfg, "generation.auto_scale_max_new_tokens_for_concat", True)):
        return base_tokens

    if segment_count is None:
        segment_count = get_target_segment_count(target_text)
    segment_count = max(1, int(segment_count or 1))

    per_segment = int(cfg_get(cfg, "generation.tokens_per_target_segment", 90))
    scaled = max(base_tokens, segment_count * per_segment)
    cap = cfg_get(cfg, cap_path, None)
    if cap is None:
        return int(scaled)
    return int(min(scaled, int(cap)))


@torch.no_grad()
def generate_eval_prediction(
    model,
    processor,
    prompt_builder,
    audio,
    sr=16000,
    max_new_tokens=200,
):
    model.eval()

    prompt = prompt_builder.build_prompt()
    text = processor.apply_chat_template(
        prompt,
        add_generation_prompt=True,
        tokenize=False,
    )

    inputs = processor(
        text=[text],
        audio=[audio],
        sampling_rate=sr,
        return_tensors="pt",
        padding=True,
    )

    inputs = move_to_model_device(inputs, model)
    input_len = inputs["input_ids"].shape[1]

    output_ids = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        pad_token_id=processor.tokenizer.pad_token_id,
        eos_token_id=processor.tokenizer.eos_token_id,
        use_cache=True,
    )

    gen_ids = output_ids[:, input_len:]

    pred = processor.batch_decode(
        gen_ids,
        skip_special_tokens=False,
    )[0]

    return clean_generated_completion(pred, processor.tokenizer)


def summarize_eval_items(dataset_name, items, global_step, timestamp_tolerance, pred_path):
    """Aggregate the per-sample metrics computed during generation."""
    single = {
        "samples": 0,
        "emotion_correct": 0,
        "emotion_hit_correct": 0,
        "duration_tp": 0,
        "duration_fp": 0,
        "duration_fn": 0,
        "span": defaultdict(lambda: {"correct": 0, "gold": 0, "pred": 0}),
    }
    multi = {
        "samples": 0,
        "emotion_tp": 0,
        "emotion_gold": 0,
        "emotion_pred": 0,
        "duration_tp": 0,
        "duration_fp": 0,
        "duration_fn": 0,
        "span": defaultdict(lambda: {"correct": 0, "gold": 0, "pred": 0}),
    }
    sequence_correct = segment_correct = segment_total = 0
    missing_emotions = extra_emotions = 0
    total_gold_spans = total_pred_spans = total_matched_spans = 0
    start_correct = end_correct = span_correct = 0
    start_errors = []
    end_errors = []
    center_errors = []
    eval_errors = 0

    for item in items:
        metrics = item["eval_metrics"]
        emotion_metrics = item["emotion_metrics"]
        sequence_correct += int(emotion_metrics["sequence_correct"])
        segment_correct += int(emotion_metrics["segment_correct"])
        segment_total += int(emotion_metrics["segment_total"])
        missing_emotions += int(emotion_metrics["missing_emotions"])
        extra_emotions += int(emotion_metrics["extra_emotions"])
        eval_errors += int(bool(item.get("eval_error")))

        total_gold_spans += metrics["n_gold_spans"]
        total_pred_spans += metrics["n_pred_spans"]
        total_matched_spans += metrics["n_matched_spans"]
        start_correct += metrics["start_correct"]
        end_correct += metrics["end_correct"]
        span_correct += metrics["span_correct"]
        start_errors.extend(metrics["start_abs_errors"])
        end_errors.extend(metrics["end_abs_errors"])
        center_errors.extend(metrics["center_abs_errors"])

        target = single if metrics["sample_type"] == "single_span" else multi
        target["samples"] += 1
        target["duration_tp"] += metrics["duration_tp"]
        target["duration_fp"] += metrics["duration_fp"]
        target["duration_fn"] += metrics["duration_fn"]
        for tolerance_key, counts in metrics["span_metrics"].items():
            target["span"][tolerance_key]["correct"] += counts["correct"]
            target["span"][tolerance_key]["gold"] += counts["gold"]
            target["span"][tolerance_key]["pred"] += counts["pred"]

        if metrics["sample_type"] == "single_span":
            single["emotion_correct"] += metrics["emotion_correct"]
            single["emotion_hit_correct"] += metrics["emotion_hit_correct"]
        else:
            multi["emotion_tp"] += metrics["emotion_tp"]
            multi["emotion_gold"] += metrics["emotion_gold"]
            multi["emotion_pred"] += metrics["emotion_pred"]

    num_samples = len(items)
    summary = {
        "dataset": dataset_name,
        "step": global_step,
        "num_samples": num_samples,
        "num_successful_generations": num_samples - eval_errors,
        "eval_errors": eval_errors,
        "emotion_accuracy": sequence_correct / max(num_samples, 1),
        "emotion_sequence_accuracy": sequence_correct / max(num_samples, 1),
        "emotion_sequence_correct": sequence_correct,
        "emotion_sequence_total": num_samples,
        "emotion_segment_accuracy": segment_correct / max(segment_total, 1),
        "emotion_segment_correct": segment_correct,
        "emotion_segment_total": segment_total,
        "total_gold_emotions": segment_total,
        "total_pred_emotions": sum(len(item["pred_emotions"]) for item in items),
        "missing_emotions": missing_emotions,
        "extra_emotions": extra_emotions,
        "timestamp_tolerance_sec": timestamp_tolerance,
        # Denominators include missed gold spans, so missing predictions cannot
        # make timestamp accuracy look artificially perfect.
        "timestamp_start_accuracy": start_correct / max(total_gold_spans, 1),
        "timestamp_end_accuracy": end_correct / max(total_gold_spans, 1),
        "timestamp_span_accuracy": span_correct / max(total_gold_spans, 1),
        "timestamp_start_mae_sec": (
            float(np.mean(start_errors)) if start_errors else None
        ),
        "timestamp_end_mae_sec": (
            float(np.mean(end_errors)) if end_errors else None
        ),
        "timestamp_center_mae_sec": (
            float(np.mean(center_errors)) if center_errors else None
        ),
        "timestamp_span_mae_sec": (
            float(np.mean(center_errors)) if center_errors else None
        ),
        "total_gold_spans": total_gold_spans,
        "total_pred_spans": total_pred_spans,
        "total_matched_spans": total_matched_spans,
        "missing_spans": max(0, total_gold_spans - total_matched_spans),
        "extra_spans": max(0, total_pred_spans - total_matched_spans),
        "single_span_num_samples": single["samples"],
        "multi_span_num_samples": multi["samples"],
        "predictions_path": str(pred_path),
    }

    if single["samples"] > 0:
        summary["single_span_emotion_accuracy"] = (
            single["emotion_correct"] / single["samples"]
        )
        summary["single_span_emotion_hit_accuracy"] = (
            single["emotion_hit_correct"] / single["samples"]
        )
        precision, recall, f1 = precision_recall_f1_from_counts(
            single["duration_tp"],
            single["duration_fp"],
            single["duration_fn"],
        )
        summary["single_span_duration_precision"] = precision
        summary["single_span_duration_recall"] = recall
        summary["single_span_duration_f1"] = f1
        for tolerance_key, counts in single["span"].items():
            precision, recall, f1 = precision_recall_f1_from_counts(
                counts["correct"],
                counts["pred"] - counts["correct"],
                counts["gold"] - counts["correct"],
            )
            summary[f"single_span_span_precision_at_{tolerance_key}"] = precision
            summary[f"single_span_span_recall_at_{tolerance_key}"] = recall
            summary[f"single_span_span_f1_at_{tolerance_key}"] = f1

    if multi["samples"] > 0:
        precision, recall, f1 = precision_recall_f1_from_counts(
            multi["emotion_tp"],
            multi["emotion_pred"] - multi["emotion_tp"],
            multi["emotion_gold"] - multi["emotion_tp"],
        )
        summary["multi_span_emotion_segment_precision"] = precision
        summary["multi_span_emotion_segment_recall"] = recall
        summary["multi_span_emotion_segment_f1"] = f1
        precision, recall, f1 = precision_recall_f1_from_counts(
            multi["duration_tp"],
            multi["duration_fp"],
            multi["duration_fn"],
        )
        summary["multi_span_duration_precision"] = precision
        summary["multi_span_duration_recall"] = recall
        summary["multi_span_duration_f1"] = f1
        for tolerance_key, counts in multi["span"].items():
            precision, recall, f1 = precision_recall_f1_from_counts(
                counts["correct"],
                counts["pred"] - counts["correct"],
                counts["gold"] - counts["correct"],
            )
            summary[f"multi_span_span_precision_at_{tolerance_key}"] = precision
            summary[f"multi_span_span_recall_at_{tolerance_key}"] = recall
            summary[f"multi_span_span_f1_at_{tolerance_key}"] = f1

    return summary


def evaluate_one_dataset_grpo(
    model,
    processor,
    prompt_builder,
    dataset,
    cfg,
    global_step,
    accelerator=None,
):
    """
    DDP-safe eval.

    Every rank evaluates a non-overlapping shard:
        rank 0 -> 0, world_size, 2*world_size, ...
        rank 1 -> 1, 1+world_size, ...

    Then all ranks gather Python prediction objects. Only rank 0 writes the
    combined JSONL, computes the final summary, prints examples, and logs W&B.
    This avoids the NCCL timeout caused by rank 0 doing all generation while
    the other ranks wait.
    """
    sr = int(cfg_get(cfg, "data.sr", 16000))
    max_new_tokens = int(cfg_get(cfg, "eval.max_new_tokens", 200))
    timestamp_tolerance = float(cfg_get(cfg, "eval.timestamp_tolerance", 0.25))
    frame_step = float(
        cfg_get(
            cfg,
            "eval.frame_step",
            cfg_get(cfg, "data.timestamp_step", 0.25),
        )
    )
    span_tolerances = tuple(
        float(value)
        for value in cfg_get(cfg, "eval.span_tolerances", [0.25, 0.50])
    )
    tolerance_max_fraction = float(
        cfg_get(cfg, "eval.span_tolerance_max_fraction", 0.25)
    )
    tolerance_min_sec = float(
        cfg_get(
            cfg,
            "eval.span_tolerance_min_sec",
            cfg_get(cfg, "data.timestamp_step", 0.25),
        )
    )
    if timestamp_tolerance <= 0.0 or frame_step <= 0.0:
        raise ValueError("Evaluation timestamp tolerance and frame step must be positive.")
    if not span_tolerances or any(value <= 0.0 for value in span_tolerances):
        raise ValueError("eval.span_tolerances must contain positive values.")
    if tolerance_max_fraction < 0.0 or tolerance_min_sec < 0.0:
        raise ValueError("Evaluation span tolerance controls must be non-negative.")
    print_first = int(cfg_get(cfg, "eval.print_first", 3))
    output_dir = expand_path(cfg_get(cfg, "eval.output_dir", cfg_get(cfg, "model.output_dir", "./qwen2_audio_manual_grpo")))

    rank = accelerator.process_index if accelerator is not None else get_rank()
    world_size = accelerator.num_processes if accelerator is not None else get_world_size()
    main_proc = accelerator is None or accelerator.is_main_process

    n = len(dataset)


    model.eval()
    local_items = []

    if main_proc:
        print(
            f"[{dataset.name}] Distributed eval: "
            f"{n} samples across {world_size} rank(s)."
        )

    if bool(cfg_get(cfg, "lumi.empty_cache_before_eval", True)):
        empty_gpu_cache()

    skip_bad_eval_samples = bool(cfg_get(cfg, "eval.skip_bad_samples", True))

    for i in range(rank, n, world_size):
        stored = dataset.samples[i]
        gold_emotions = stored.get("gold_emotions") or [
            stored.get("gold_emotion", "unknown")
        ]
        gold_spans = stored.get("gold_spans") or []
        pred_text = ""
        sample_max_new_tokens = None
        eval_error = None

        try:
            ex = dataset[i]

            sample_max_new_tokens = resolve_scaled_max_new_tokens(
                cfg=cfg,
                base_tokens=max_new_tokens,
                target_text=ex.get("gold_text", ""),
                segment_count=ex.get("target_segment_count"),
                cap_path="eval.max_new_tokens_cap",
            )

            pred_text = generate_eval_prediction(
                model=model,
                processor=processor,
                prompt_builder=prompt_builder,
                audio=ex["audio"],
                sr=sr,
                max_new_tokens=sample_max_new_tokens,
            )

        except Exception as e:
            if not skip_bad_eval_samples:
                raise
            eval_error = str(e)
            if len(local_items) <= 10:
                print(
                    f"[rank {rank}] [WARN] Eval item {dataset.name}[{i}] "
                    f"failed and will count as an empty prediction: {e}"
                )

        pred_emotions = extract_emotions_from_text(pred_text)
        pred_spans = extract_timestamp_spans(pred_text)
        emotion_metrics = sequence_emotion_metrics(
            gold_emotions,
            pred_emotions,
        )
        eval_metrics = evaluation_metrics_for_sample(
            gold_emotions=gold_emotions,
            gold_spans=gold_spans,
            pred_emotions=pred_emotions,
            pred_spans=pred_spans,
            frame_step=frame_step,
            max_time=float(cfg_get(cfg, "data.max_seconds", 30.0)),
            span_tolerances=span_tolerances,
            tolerance_max_fraction=tolerance_max_fraction,
            tolerance_min_sec=tolerance_min_sec,
            legacy_tolerance=timestamp_tolerance,
        )
        item = {
            "sample_index": i,
            "rank": rank,
            "id": stored["id"],
            "dataset": stored["dataset"],
            "gold_emotion": (
                gold_emotions[-1] if gold_emotions else "unknown"
            ),
            "pred_emotion": (
                pred_emotions[-1] if pred_emotions else "unknown"
            ),
            "gold_emotions": gold_emotions,
            "pred_emotions": pred_emotions,
            "emotion_correct": bool(emotion_metrics["sequence_correct"]),
            "emotion_metrics": emotion_metrics,
            "gold_spans": gold_spans,
            "pred_spans": pred_spans,
            "num_gold_spans": len(gold_spans),
            "num_pred_spans": len(pred_spans),
            "max_new_tokens": sample_max_new_tokens,
            "eval_metrics": eval_metrics,
            "prediction": pred_text,
            "gold_text": stored["gold_text"],
        }
        if eval_error is not None:
            item["eval_error"] = eval_error
        local_items.append(item)

    empty_gpu_cache()

    gathered_items = all_gather_object(local_items)
    all_items = flatten_list(gathered_items)
    all_items = sorted(all_items, key=lambda x: x["sample_index"])

    if not main_proc:
        return None

    pred_dir = output_dir / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)
    pred_path = pred_dir / f"{safe_filename(dataset.name)}_step_{global_step}.jsonl"

    with pred_path.open("w", encoding="utf-8") as f_pred:
        for item in all_items:
            f_pred.write(json.dumps(item, ensure_ascii=False) + "\n")

    error_count = sum(int(bool(item.get("eval_error"))) for item in all_items)
    if error_count and main_proc:
        print(
            f"[WARN] {error_count} eval item(s) failed for {dataset.name}; "
            "they count as empty predictions."
        )

    for item in all_items[:print_first]:
        print("\n" + "-" * 80)
        print(f"[{dataset.name}] sample {item['sample_index']}: {item['id']} | rank={item['rank']}")
        print("-" * 80)
        print("GOLD EMOTIONS:", item.get("gold_emotions", [item.get("gold_emotion")]))
        print("PRED EMOTIONS:", item.get("pred_emotions", [item.get("pred_emotion")]))
        print("EMOTION SEQUENCE OK:", item["emotion_correct"])
        print("GOLD SPANS:", item["gold_spans"])
        print("PRED SPANS:", item["pred_spans"])
        print("\nPRED TEXT:")
        print(item["prediction"])
        print("\nGOLD TEXT:")
        print(item["gold_text"])

    summary = summarize_eval_items(
        dataset_name=dataset.name,
        items=all_items,
        global_step=global_step,
        timestamp_tolerance=timestamp_tolerance,
        pred_path=pred_path,
    )

    return summary


def run_grpo_evaluation(
    policy_model,
    processor,
    prompt_builder,
    eval_datasets,
    cfg,
    global_step,
    accelerator=None,
):
    """
    Run eval without disabling multi-GPU training.

    Unlike the old version, this function is called by every rank. Every rank
    generates predictions for its shard, then rank 0 merges/writes/logs.
    """
    if not eval_datasets:
        return []

    if accelerator is not None:
        accelerator.wait_for_everyone()

    main_proc = accelerator is None or accelerator.is_main_process

    model_for_eval = (
        accelerator.unwrap_model(policy_model)
        if accelerator is not None
        else policy_model
    )

    all_summaries = []

    if main_proc:
        print("\n" + "=" * 80)
        print(f"JSONL devset emotion + timestamp distributed evaluation at step {global_step}")
        print("=" * 80)

    for dataset in eval_datasets:
        if main_proc:
            print("\n" + "#" * 80)
            print(f"Evaluating: {dataset.name}")
            print("#" * 80)

        summary = evaluate_one_dataset_grpo(
            model=model_for_eval,
            processor=processor,
            prompt_builder=prompt_builder,
            dataset=dataset,
            cfg=cfg,
            global_step=global_step,
            accelerator=accelerator,
        )

        if main_proc and summary is not None:
            all_summaries.append(summary)

            print("\n" + "#" * 80)
            print(f"SUMMARY: {dataset.name}")
            print("#" * 80)
            print(json.dumps(summary, indent=2, ensure_ascii=False))

    if main_proc:
        output_dir = expand_path(cfg_get(cfg, "eval.output_dir", cfg_get(cfg, "model.output_dir", "./qwen2_audio_manual_grpo")))
        summary_dir = output_dir / "summaries"
        summary_dir.mkdir(parents=True, exist_ok=True)
        summary_path = summary_dir / f"eval_step_{global_step}.json"

        with summary_path.open("w", encoding="utf-8") as f:
            json.dump(all_summaries, f, indent=2, ensure_ascii=False)

        if wandb is not None and wandb.run is not None:
            log_data = {}
            for summary in all_summaries:
                prefix = summary["dataset"]
                for key, value in summary.items():
                    if isinstance(value, (int, float)) and value is not None:
                        log_data[f"{prefix}/{key}"] = value

            if log_data:
                wandb.log(log_data, step=global_step)

    if accelerator is not None:
        accelerator.wait_for_everyone()

    policy_model.eval()
    return all_summaries


# ============================================================
# Rewards
# ============================================================

class RewardComputer:
    def __init__(self, cfg, device):
        self.cfg = cfg
        self.device = device

        self.max_seconds = float(cfg_get(cfg, "data.max_seconds", 30.0))
        self.format_weight = float(cfg_get(cfg, "rewards.format_weight", 0.15))
        self.timestamp_weight = float(cfg_get(cfg, "rewards.timestamp_weight", 0.20))
        self.emotion_weight = float(cfg_get(cfg, "rewards.emotion_weight", 0.25))
        self.speech_weight = float(cfg_get(cfg, "rewards.speech_weight", 0.20))
        self.tone_weight = float(cfg_get(cfg, "rewards.tone_weight", 0.20))
        self.max_allowed_wer = float(cfg_get(cfg, "rewards.max_allowed_wer", 0.15))
        self.timestamp_tolerance = float(
            cfg_get(cfg, "rewards.timestamp_total_error_tolerance_sec", 1.0)
        )

        reward_weights = {
            "format_weight": self.format_weight,
            "timestamp_weight": self.timestamp_weight,
            "emotion_weight": self.emotion_weight,
            "speech_weight": self.speech_weight,
            "tone_weight": self.tone_weight,
        }
        negative_weights = {
            name: value
            for name, value in reward_weights.items()
            if value < 0.0
        }
        if negative_weights:
            raise ValueError(f"Reward weights must be non-negative: {negative_weights}")
        if sum(reward_weights.values()) <= 0.0:
            raise ValueError("At least one reward weight must be greater than zero.")
        if self.timestamp_tolerance <= 0.0:
            raise ValueError(
                "rewards.timestamp_total_error_tolerance_sec must be greater than zero."
            )
        if not 0.0 <= self.max_allowed_wer < 1.0:
            raise ValueError("rewards.max_allowed_wer must be in [0, 1).")

        tone_encoder_model = cfg_get(
            cfg,
            "rewards.tone_encoder_model",
            "sentence-transformers/all-mpnet-base-v2",
        )

        tone_encoder_device = cfg_get(
            cfg,
            "rewards.tone_encoder_device",
            "cpu",
        )

        self.tone_encoder = SentenceTransformer(
            tone_encoder_model,
            device=tone_encoder_device,
        )

    def format_reward_single(self, text, target_segment_count=1):
        target_segment_count = max(1, int(target_segment_count or 1))
        parsed_segments = parse_structured_output_segments(text)
        valid_segments = [
            segment
            for segment in parsed_segments
            if (
                segment["speech"]
                and segment["tone"]
                and segment["emotion"] not in {"unknown", "other"}
                and 0.0 <= segment["span"][0] < segment["span"][1] <= self.max_seconds
            )
        ]

        pred_count = len(parsed_segments)
        valid_coverage = (
            min(len(valid_segments), target_segment_count)
            / max(pred_count, target_segment_count)
        )
        count_score = (
            min(pred_count, target_segment_count) / max(pred_count, target_segment_count)
            if pred_count > 0
            else 0.0
        )

        residual = STRUCTURED_SEGMENT_PATTERN.sub("", str(text or ""))
        residual = re.sub(r"[\s,.;]+", "", residual)
        no_extra_text = 1.0 if parsed_segments and not residual else 0.0

        return float(
            0.70 * valid_coverage
            + 0.20 * count_score
            + 0.10 * no_extra_text
        )

    def timestamp_reward_single(self, text, gold_start=None, gold_end=None, gold_spans=None):
        if gold_spans is None:
            if gold_start is None or gold_end is None:
                return 0.0
            gold_spans = [(gold_start, gold_end)]

        gold_spans = list(gold_spans or [])
        pred_spans = [
            segment["span"]
            for segment in parse_structured_output_segments(text)
        ]

        if not gold_spans or not pred_spans:
            return 0.0

        total = 0.0
        n = min(len(gold_spans), len(pred_spans))

        for i in range(n):
            pred_start, pred_end = pred_spans[i]
            gold_start, gold_end = gold_spans[i]

            if pred_start is None or pred_end is None or pred_end <= pred_start:
                continue

            try:
                gold_start = float(gold_start)
                gold_end = float(gold_end)
            except Exception:
                continue

            err = abs(pred_start - gold_start) + abs(pred_end - gold_end)
            total += max(0.0, 1.0 - err / self.timestamp_tolerance)

        # Missing and extra spans both reduce the reward.
        return float(total / max(len(gold_spans), len(pred_spans), 1))

    def emotion_reward_single(self, text, gold_emotion=None, gold_emotions=None):
        if gold_emotions is None:
            gold_emotions = [gold_emotion] if gold_emotion is not None else []

        gold_emotions = [normalize_emotion_label(e) for e in gold_emotions if e is not None]
        pred_emotions = extract_emotions_from_text(text)

        if not gold_emotions:
            return 0.0

        em = sequence_emotion_metrics(gold_emotions, pred_emotions)
        return float(em["segment_correct"] / max(em["segment_total"], 1))

    def speech_reward_single(self, text, gold_speech=None, gold_speeches=None):
        if gold_speeches is None:
            gold_speeches = [gold_speech] if gold_speech is not None else []

        gold_speeches = [str(s) for s in gold_speeches]
        valid_gold_indices = [
            i for i, speech in enumerate(gold_speeches)
            if speech.strip()
        ]
        if not valid_gold_indices:
            return None

        pred_speeches = extract_speeches(text)

        total = 0.0
        for i in valid_gold_indices:
            if i >= len(pred_speeches) or not pred_speeches[i].strip():
                continue
            wer = word_error_rate(pred_speeches[i], gold_speeches[i])
            if wer is None:
                continue
            if wer <= self.max_allowed_wer:
                total += 1.0
            else:
                total += max(
                    0.0,
                    1.0 - ((wer - self.max_allowed_wer) / (1.0 - self.max_allowed_wer)),
                )

        return float(total / len(valid_gold_indices))

    def tone_rewards_batch(self, completions, gold_tone=None, gold_tones=None):
        if gold_tones is None:
            gold_tones = [gold_tone] if gold_tone is not None else []

        gold_tones = [str(t) for t in gold_tones]
        valid_gold_indices = [
            i for i, tone in enumerate(gold_tones)
            if tone.strip()
        ]
        if not valid_gold_indices:
            return [None for _ in completions]

        rewards = [0.0 for _ in completions]
        pred_tones_for_encoding = []
        gold_tones_for_encoding = []
        pair_indices = []

        for completion_idx, text in enumerate(completions):
            pred_tones = extract_tones(text)
            for seg_idx in valid_gold_indices:
                if (
                    seg_idx >= len(pred_tones)
                    or not str(pred_tones[seg_idx]).strip()
                ):
                    continue
                pred_tones_for_encoding.append(pred_tones[seg_idx])
                gold_tones_for_encoding.append(gold_tones[seg_idx])
                pair_indices.append(completion_idx)

        if len(pair_indices) == 0:
            return rewards

        with torch.no_grad():
            pred_emb = self.tone_encoder.encode(
                pred_tones_for_encoding,
                convert_to_tensor=True,
                normalize_embeddings=True,
                show_progress_bar=False,
            )

            gold_emb = self.tone_encoder.encode(
                gold_tones_for_encoding,
                convert_to_tensor=True,
                normalize_embeddings=True,
                show_progress_bar=False,
            )

            sims = (pred_emb * gold_emb).sum(dim=-1)
            sims = ((sims + 1.0) / 2.0).detach().cpu().tolist()

        for completion_idx, score in zip(pair_indices, sims):
            rewards[completion_idx] += float(score) / len(valid_gold_indices)

        return rewards

    def score_completions(self, completions, sample):
        gold_tones = sample.get("gold_tones", None)
        if gold_tones is None:
            gold_tones = [sample.get("gold_tone", "")] if sample.get("gold_tone", "") else []

        tone_rewards = self.tone_rewards_batch(
            completions=completions,
            gold_tones=gold_tones,
        )

        all_scores = []
        all_details = []

        target_segment_count = int(sample.get("target_segment_count", 1) or 1)
        gold_emotions = sample.get("gold_emotions", None)
        if gold_emotions is None:
            gold_emotions = [sample.get("gold_emotion", "unknown")]
        gold_speeches = sample.get("gold_speeches", None)
        if gold_speeches is None:
            gold_speeches = [sample.get("gold_speech", "")] if sample.get("gold_speech", "") else []
        gold_spans = sample.get("gold_spans", None)
        if gold_spans is None:
            gs = sample.get("gold_start")
            ge = sample.get("gold_end")
            gold_spans = [(gs, ge)] if gs is not None and ge is not None else []

        for text, tone_score in zip(completions, tone_rewards):
            fmt = self.format_reward_single(
                text,
                target_segment_count=target_segment_count,
            )

            ts = self.timestamp_reward_single(
                text,
                gold_spans=gold_spans,
            )

            emo = self.emotion_reward_single(
                text,
                gold_emotions=gold_emotions,
            )

            speech = self.speech_reward_single(
                text,
                gold_speeches=gold_speeches,
            )

            pred_emotions = extract_emotions_from_text(text)
            em_metrics = sequence_emotion_metrics(gold_emotions, pred_emotions)

            components = []
            weights = []

            components.append(fmt)
            weights.append(self.format_weight)

            components.append(ts)
            weights.append(self.timestamp_weight)

            components.append(emo)
            weights.append(self.emotion_weight)

            if speech is not None:
                components.append(speech)
                weights.append(self.speech_weight)

            if tone_score is not None:
                components.append(tone_score)
                weights.append(self.tone_weight)

            weight_sum = sum(weights)
            if weight_sum <= 0.0:
                raise ValueError(
                    "The available reward components have zero total weight for "
                    f"sample {sample.get('id', '<unknown>')}."
                )
            weights = [w / weight_sum for w in weights]

            final_reward = sum(w * c for w, c in zip(weights, components))

            all_scores.append(float(final_reward))

            all_details.append({
                "format": fmt,
                "timestamp": ts,
                "emotion": emo,
                "emotion_sequence_correct": em_metrics["sequence_correct"],
                "emotion_segment_correct": em_metrics["segment_correct"],
                "emotion_segment_total": em_metrics["segment_total"],
                "missing_emotions": em_metrics["missing_emotions"],
                "extra_emotions": em_metrics["extra_emotions"],
                "speech": speech,
                "tone": tone_score,
                "target_segment_count": target_segment_count,
                "pred_segment_count": get_target_segment_count(text),
                "final": float(final_reward),
            })

        return all_scores, all_details


# ============================================================
# Model helpers
# ============================================================

def check_timestamp_tokens(processor, max_seconds=30.0, step=0.25):
    vocab = processor.tokenizer.get_vocab()

    required_values = sorted({
        0.0,
        float(step),
        min(1.0, float(max_seconds)),
        float(max_seconds),
    })
    required = [f"<|{value:.2f}|>" for value in required_values]
    missing = [tok for tok in required if tok not in vocab]

    if missing:
        raise ValueError(
            "Missing timestamp tokens in tokenizer. "
            f"Missing: {missing}. "
            "The timestamp tokens must be added before loading/resizing the model."
        )

    print("Timestamp token check passed.")


def validate_lora_dir(path):
    path = expand_path(path)

    if not (path / "adapter_config.json").exists():
        raise FileNotFoundError(
            f"Could not find adapter_config.json in: {path}\n\n"
            "This is not a valid PEFT LoRA adapter directory.\n"
            "Set model.sft_checkpoint_dir to the folder that directly contains:\n"
            "- adapter_config.json\n"
            "- adapter_model.safetensors or adapter_model.bin"
        )

    return str(path)


def resolve_resume_checkpoint(cfg):
    value = cfg_get(
        cfg,
        "training.resume_from_checkpoint",
        cfg_get(cfg, "model.resume_from_checkpoint", None),
    )
    if value is None or value is False or str(value).strip() == "":
        return None

    if str(value).strip().lower() == "latest":
        output_dir = expand_path(cfg_get(cfg, "model.output_dir"))
        candidates = []
        if output_dir is not None and output_dir.exists():
            candidates.extend(output_dir.glob("checkpoint-*"))
            if (output_dir / "training_state.pt").exists():
                candidates.append(output_dir)

        candidates = [
            path
            for path in candidates
            if (path / "training_state.pt").exists()
        ]
        if not candidates:
            raise FileNotFoundError(
                "training.resume_from_checkpoint=latest, but no resumable "
                f"checkpoint was found under {output_dir}."
            )
        return max(
            candidates,
            key=lambda path: (path / "training_state.pt").stat().st_mtime,
        )

    checkpoint_dir = expand_path(value)
    if not checkpoint_dir.exists():
        raise FileNotFoundError(f"Resume checkpoint not found: {checkpoint_dir}")
    return checkpoint_dir


def load_policy_model_and_processor(cfg, accelerator=None):
    base_model_id = cfg_get(cfg, "model.base_model_id")
    sft_checkpoint_dir = cfg_get(cfg, "model.sft_checkpoint_dir")
    use_4bit = bool(cfg_get(cfg, "model.use_4bit", False))
    bf16 = bool(cfg_get(cfg, "model.bf16", True))
    gradient_checkpointing = bool(cfg_get(cfg, "model.gradient_checkpointing", True))

    max_seconds = float(cfg_get(cfg, "data.max_seconds", 30.0))
    timestamp_step = float(cfg_get(cfg, "data.timestamp_step", 0.25))

    if base_model_id is None:
        raise ValueError("Missing config value: model.base_model_id")

    if sft_checkpoint_dir is None:
        raise ValueError("Missing config value: model.sft_checkpoint_dir")

    sft_checkpoint_dir = validate_lora_dir(sft_checkpoint_dir)
    resume_checkpoint_dir = resolve_resume_checkpoint(cfg)
    policy_checkpoint_dir = (
        validate_lora_dir(resume_checkpoint_dir)
        if resume_checkpoint_dir is not None
        else sft_checkpoint_dir
    )

    main_proc = accelerator is None or accelerator.is_main_process

    processor_source = cfg_get(cfg, "model.processor_dir", None)
    if processor_source is not None:
        processor_source = str(expand_path(processor_source))

    if processor_source is None:
        sft_path = Path(policy_checkpoint_dir)
        tokenizer_markers = [
            "tokenizer_config.json",
            "tokenizer.json",
            "special_tokens_map.json",
        ]

        if any((sft_path / marker).exists() for marker in tokenizer_markers):
            processor_source = str(sft_path)
        else:
            processor_source = base_model_id

    if main_proc:
        print(f"Loading processor/tokenizer from: {processor_source}")

    processor = AutoProcessor.from_pretrained(
        processor_source,
        trust_remote_code=True,
    )

    add_timestamp_tokens_to_processor(
        processor=processor,
        max_time=max_seconds,
        step=timestamp_step,
    )

    if processor.tokenizer.pad_token is None:
        processor.tokenizer.pad_token = processor.tokenizer.eos_token

    processor.tokenizer.padding_side = "left"

    check_timestamp_tokens(
        processor,
        max_seconds=max_seconds,
        step=timestamp_step,
    )

    quant_config = None

    if use_4bit:
        quant_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16 if bf16 else torch.float16,
            bnb_4bit_use_double_quant=True,
        )

    device_map = get_local_device_map(accelerator)

    if main_proc:
        print(f"Loading base model: {base_model_id}")
        print(f"Using device_map={device_map}")

    base_model = Qwen2AudioForConditionalGeneration.from_pretrained(
        base_model_id,
        device_map=device_map,
        torch_dtype=torch.bfloat16 if bf16 else torch.float16,
        quantization_config=quant_config,
        trust_remote_code=True,
    )

    if main_proc:
        print(f"Resizing token embeddings to {len(processor.tokenizer)}")

    base_model.resize_token_embeddings(len(processor.tokenizer))
    base_model.config.use_cache = False

    if gradient_checkpointing:
        use_reentrant = bool(cfg_get(cfg, "model.gradient_checkpointing_use_reentrant", False))
        try:
            base_model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": use_reentrant}
            )
            if main_proc:
                print(f"Gradient checkpointing enabled with use_reentrant={use_reentrant}.")
        except TypeError:
            if use_reentrant:
                base_model.gradient_checkpointing_enable()
                if main_proc:
                    print("Gradient checkpointing enabled with default reentrant mode.")
            else:
                # Reentrant checkpointing is the common cause of DDP marking
                # LoRA parameters ready twice. If this Transformers version
                # cannot request non-reentrant checkpointing, it is safer to
                # disable checkpointing than to crash during backward.
                gradient_checkpointing = False
                if main_proc:
                    print(
                        "[WARN] This Transformers version does not support "
                        "gradient_checkpointing_kwargs. Disabling gradient "
                        "checkpointing to avoid DDP reentrant-backward errors."
                    )

        if gradient_checkpointing:
            try:
                base_model.enable_input_require_grads()
            except Exception:
                pass

    if use_4bit:
        base_model = prepare_model_for_kbit_training(base_model)

    if main_proc:
        print(f"Loading trainable LoRA adapter from: {policy_checkpoint_dir}")

    model = PeftModel.from_pretrained(
        base_model,
        policy_checkpoint_dir,
        is_trainable=True,
    )

    if main_proc:
        model.print_trainable_parameters()

    return model, processor


def load_reference_model(cfg, tokenizer_len, accelerator=None):
    base_model_id = cfg_get(cfg, "model.base_model_id")
    sft_checkpoint_dir = cfg_get(cfg, "model.sft_checkpoint_dir")
    use_4bit = bool(cfg_get(cfg, "model.use_4bit", False))
    bf16 = bool(cfg_get(cfg, "model.bf16", True))

    if base_model_id is None:
        raise ValueError("Missing config value: model.base_model_id")

    if sft_checkpoint_dir is None:
        raise ValueError("Missing config value: model.sft_checkpoint_dir")

    sft_checkpoint_dir = validate_lora_dir(sft_checkpoint_dir)

    main_proc = accelerator is None or accelerator.is_main_process

    quant_config = None

    if use_4bit:
        quant_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16 if bf16 else torch.float16,
            bnb_4bit_use_double_quant=True,
        )

    device_map = get_local_device_map(accelerator)

    if main_proc:
        print(f"Loading reference base model: {base_model_id}")
        print(f"Using reference device_map={device_map}")

    base_model = Qwen2AudioForConditionalGeneration.from_pretrained(
        base_model_id,
        device_map=device_map,
        torch_dtype=torch.bfloat16 if bf16 else torch.float16,
        quantization_config=quant_config,
        trust_remote_code=True,
    )

    if main_proc:
        print(f"Resizing reference token embeddings to {tokenizer_len}")

    base_model.resize_token_embeddings(tokenizer_len)
    base_model.config.use_cache = False

    if main_proc:
        print(f"Loading frozen reference LoRA adapter from: {sft_checkpoint_dir}")

    ref_model = PeftModel.from_pretrained(
        base_model,
        sft_checkpoint_dir,
        is_trainable=False,
    )

    ref_model.eval()

    for p in ref_model.parameters():
        p.requires_grad_(False)

    if main_proc:
        print("Loaded frozen SFT reference model for KL.")

    return ref_model


def get_model_device(model):
    try:
        return next(model.parameters()).device
    except StopIteration:
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def move_to_model_device(inputs, model):
    device = get_model_device(model)

    out = {}

    for k, v in inputs.items():
        if hasattr(v, "to"):
            out[k] = v.to(device)
        else:
            out[k] = v

    return out


# ============================================================
# Prompt / generation helpers
# ============================================================

def clean_generated_completion(text, tokenizer):
    """
    Timestamp tokens are special tokens, so we decode with skip_special_tokens=False.
    This function removes chat/eos artifacts while preserving timestamp tokens like <|0.25|>.
    """
    text = str(text)

    special_to_remove = []

    for tok in [
        tokenizer.eos_token,
        tokenizer.pad_token,
        "<|im_end|>",
        "<|im_start|>",
        "<|endoftext|>",
        "<|end|>",
    ]:
        if tok is not None:
            special_to_remove.append(tok)

    # Stop at the first explicit end-of-message token.
    for stop_tok in ["<|im_end|>", tokenizer.eos_token, "<|endoftext|>"]:
        if stop_tok is not None and stop_tok in text:
            text = text.split(stop_tok)[0]

    for tok in special_to_remove:
        if tok:
            text = text.replace(tok, "")

    text = re.sub(r"^\s*assistant\s*", "", text, count=1, flags=re.IGNORECASE).strip()
    text = re.sub(r"\s+", " ", text).strip()

    return text


def build_generation_inputs(processor, prompt, audio, sr, model):
    text = processor.apply_chat_template(
        prompt,
        add_generation_prompt=True,
        tokenize=False,
    )

    inputs = processor(
        text=[text],
        audio=[audio],
        sampling_rate=sr,
        return_tensors="pt",
        padding=True,
    )

    inputs = move_to_model_device(inputs, model)

    return inputs, text


def trim_generated_token_ids(token_ids, eos_token_id=None, pad_token_id=None):
    """Keep exactly the sampled completion, including its first EOS token."""
    ids = [int(token_id) for token_id in token_ids]

    if eos_token_id is not None and int(eos_token_id) in ids:
        eos_index = ids.index(int(eos_token_id))
        ids = ids[:eos_index + 1]
    elif pad_token_id is not None and pad_token_id != eos_token_id:
        while ids and ids[-1] == int(pad_token_id):
            ids.pop()

    return torch.tensor(ids, dtype=torch.long)


def decode_generated_tokens(processor, completion_token_ids):
    raw_texts = processor.batch_decode(
        [token_ids.tolist() for token_ids in completion_token_ids],
        skip_special_tokens=False,
    )
    return [
        clean_generated_completion(text, processor.tokenizer)
        for text in raw_texts
    ]


def generate_completions(model, processor, sample, cfg):
    model.eval()

    sr = int(cfg_get(cfg, "data.sr", 16000))
    num_generations = int(
        cfg_get(
            cfg,
            "training.num_generations_per_gpu",
            cfg_get(cfg, "training.num_generations", 2),
        )
    )
    if num_generations < 1:
        raise ValueError("training.num_generations_per_gpu must be at least 1.")
    base_max_new_tokens = int(cfg_get(cfg, "training.max_new_tokens", 180))
    max_new_tokens = resolve_scaled_max_new_tokens(
        cfg=cfg,
        base_tokens=base_max_new_tokens,
        target_text=sample.get("target_text", ""),
        segment_count=sample.get("target_segment_count"),
        cap_path="training.max_new_tokens_cap",
    )
    temperature = float(cfg_get(cfg, "training.temperature", 0.9))
    top_p = float(cfg_get(cfg, "training.top_p", 0.95))
    if temperature <= 0.0:
        raise ValueError("training.temperature must be greater than zero.")
    if not 0.0 < top_p <= 1.0:
        raise ValueError("training.top_p must be in (0, 1].")

    prompt = sample["prompt"]
    audio = sample["audio"]

    inputs, _ = build_generation_inputs(
        processor=processor,
        prompt=prompt,
        audio=audio,
        sr=sr,
        model=model,
    )

    prompt_len = inputs["input_ids"].shape[1]

    seed_torch_for_ranked_generation(cfg, sample)

    with torch.inference_mode():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=temperature,
            top_p=top_p,
            num_return_sequences=num_generations,
            pad_token_id=processor.tokenizer.pad_token_id,
            eos_token_id=processor.tokenizer.eos_token_id,
            use_cache=True,
        )

    expected_prompt = inputs["input_ids"].expand(output_ids.shape[0], -1)
    if not torch.equal(output_ids[:, :prompt_len], expected_prompt):
        raise RuntimeError(
            "Generated sequences do not preserve the processed multimodal prompt "
            "as an exact token prefix."
        )

    generated_ids = output_ids[:, prompt_len:].detach().cpu()
    completion_token_ids = [
        trim_generated_token_ids(
            token_ids=row.tolist(),
            eos_token_id=processor.tokenizer.eos_token_id,
            pad_token_id=processor.tokenizer.pad_token_id,
        )
        for row in generated_ids
    ]
    completions = decode_generated_tokens(
        processor=processor,
        completion_token_ids=completion_token_ids,
    )

    return completions, completion_token_ids, inputs



# ============================================================
# Log-prob and KL computation
# ============================================================

def build_full_inputs_from_generated(
    prompt_inputs,
    completion_token_ids,
    model,
):
    """Append exact sampled IDs to the already processed audio prompt."""
    full_inputs = {
        key: value
        for key, value in prompt_inputs.items()
    }
    prompt_input_ids = full_inputs["input_ids"]
    if prompt_input_ids.shape[0] != 1:
        raise ValueError("GRPO expects one prompt sample per generation step.")

    completion_ids = torch.as_tensor(
        completion_token_ids,
        dtype=prompt_input_ids.dtype,
        device=prompt_input_ids.device,
    ).reshape(1, -1)
    full_inputs["input_ids"] = torch.cat(
        [prompt_input_ids, completion_ids],
        dim=1,
    )

    prompt_attention = full_inputs.get("attention_mask")
    if prompt_attention is None:
        prompt_attention = torch.ones_like(prompt_input_ids)
    completion_attention = torch.ones_like(completion_ids)
    full_inputs["attention_mask"] = torch.cat(
        [prompt_attention, completion_attention],
        dim=1,
    )

    return move_to_model_device(full_inputs, model)


def token_logprobs_and_mask(
    model,
    full_inputs,
    prompt_len,
    completion_token_count,
):

    input_ids = full_inputs["input_ids"]
    attention_mask = full_inputs.get("attention_mask", None)

    outputs = model(**full_inputs)
    logits = outputs.logits

    shift_logits = logits[:, :-1, :]
    shift_labels = input_ids[:, 1:]

    log_probs = F.log_softmax(shift_logits, dim=-1)

    selected_logprobs = log_probs.gather(
        dim=-1,
        index=shift_labels.unsqueeze(-1),
    ).squeeze(-1)

    completion_mask = torch.zeros_like(selected_logprobs, dtype=torch.float32)

    # selected_logprobs[:, t] predicts input_ids[:, t + 1].
    # prompt_len is the number of tokens in the prompt input.
    # The first completion label is at input_ids[:, prompt_len],
    # so its log-prob is at selected_logprobs[:, prompt_len - 1].
    completion_start = max(int(prompt_len) - 1, 0)
    completion_end = min(
        completion_start + int(completion_token_count),
        completion_mask.shape[1],
    )
    completion_mask[:, completion_start:completion_end] = 1.0

    if attention_mask is not None:
        completion_mask = completion_mask * attention_mask[:, 1:].float()

    return selected_logprobs, completion_mask


def token_kl_from_logprobs(policy_logprobs, ref_logprobs, completion_mask, use_non_negative_kl=True):
    if use_non_negative_kl:
        log_ratio = ref_logprobs - policy_logprobs
        token_kl = torch.exp(log_ratio) - log_ratio - 1.0
    else:
        token_kl = policy_logprobs - ref_logprobs

    completion_len = completion_mask.sum().clamp(min=1.0)
    kl_mean = (token_kl * completion_mask).sum() / completion_len

    return token_kl, kl_mean


# ============================================================
# GRPO
# ============================================================

def compute_group_advantages(
    rewards,
    device,
    min_std=0.05,
    min_reward_range=0.02,
    adv_clip=None,
):
    """
    Compute group-relative GRPO advantages with guards against over-amplifying
    tiny reward differences.

    Why this is needed:
    - Plain z-score normalization makes [0.701, 0.702] become [-1, +1]
      when there are only two completions, even though the real reward gap is tiny.
    - min_std keeps small reward variance from creating artificially sharp
      advantages.
    - min_reward_range treats near-tied completion groups as ties and returns
      zero advantages, so noisy tiny differences do not create a training signal.

    Args:
        rewards: List/sequence of scalar rewards for one prompt group.
        device: Device for the returned tensors.
        min_std: Lower bound for the normalization denominator.
                 For rewards in [0, 1], 0.05 is a reasonable starting point.
        min_reward_range: If max(reward) - min(reward) is below this value,
                          the group is considered a near tie.
        adv_clip: Optional absolute clipping value for advantages.
                  Set to None to disable clipping.

    Returns:
        rewards: Tensor of rewards.
        advantages: Tensor of guarded advantages.
    """
    rewards = torch.tensor(
        rewards,
        dtype=torch.float32,
        device=device,
    )

    if rewards.numel() == 0:
        return rewards, torch.zeros_like(rewards)

    if rewards.numel() < 2:
        # GRPO needs at least two completions for a relative comparison.
        # Returning zero avoids inventing a preference from a single sample.
        return rewards, torch.zeros_like(rewards)

    min_std = max(float(min_std), 1e-8)
    min_reward_range = max(float(min_reward_range), 0.0)
    if adv_clip is not None and float(adv_clip) < 0.0:
        raise ValueError("grpo.advantage_clip must be non-negative.")

    mean = rewards.mean()
    centered = rewards - mean
    std = rewards.std(unbiased=False)
    reward_range = rewards.max() - rewards.min()

    # Fix 2: if all completions are effectively tied, do not train on tiny noise.
    if reward_range.item() < min_reward_range:
        advantages = torch.zeros_like(rewards)
    else:
        # Fix 1: do not let tiny std amplify tiny reward differences.
        advantages = centered / std.clamp_min(min_std)

        if adv_clip is not None:
            advantages = advantages.clamp(
                -float(adv_clip),
                float(adv_clip),
            )

    return rewards, advantages


def grpo_token_loss(
    current_logprobs,
    old_logprobs,
    completion_mask,
    advantage,
    clip_epsilon=0.2,
):
    """
    Token-level clipped GRPO/PPO-style objective.

    ratio_t = exp(log pi_current_t - log pi_old_t)
    loss_t = -min(ratio_t * A, clipped_ratio_t * A)
    """
    log_ratio = current_logprobs - old_logprobs
    ratio = torch.exp(log_ratio)

    clipped_ratio = torch.clamp(
        ratio,
        1.0 - clip_epsilon,
        1.0 + clip_epsilon,
    )

    adv = advantage.detach()

    unclipped = ratio * adv
    clipped = clipped_ratio * adv

    token_objective = torch.minimum(unclipped, clipped)
    token_loss = -token_objective

    completion_len = completion_mask.sum().clamp(min=1.0)
    loss = (token_loss * completion_mask).sum() / completion_len

    approx_ratio = ((ratio * completion_mask).sum() / completion_len).detach()
    clipped_fraction = (
        (((ratio < 1.0 - clip_epsilon) | (ratio > 1.0 + clip_epsilon)).float() * completion_mask).sum()
        / completion_len
    ).detach()

    return loss, approx_ratio, clipped_fraction


def manual_grpo_step(
    policy_model,
    ref_model,
    processor,
    sample,
    reward_computer,
    cfg,
    accelerator=None,
):
    generation_model = (
        accelerator.unwrap_model(policy_model)
        if accelerator is not None
        else policy_model
    )

    (
        local_completions,
        local_completion_token_ids,
        prompt_inputs,
    ) = generate_completions(
        model=generation_model,
        processor=processor,
        sample=sample,
        cfg=cfg,
    )

    local_reward_values, local_reward_details = reward_computer.score_completions(
        completions=local_completions,
        sample=sample,
    )

    local_payload = {
        "rank": get_rank(),
        "sample_key": (
            str(sample.get("id", "")),
            stable_int_hash(sample.get("target_text", "")),
            int(len(sample.get("audio", []))),
        ),
        "completions": local_completions,
        "rewards": local_reward_values,
        "reward_details": local_reward_details,
    }

    gathered_payloads = all_gather_object(local_payload)
    gathered_payloads = sorted(gathered_payloads, key=lambda x: x["rank"])
    sample_keys = {payload["sample_key"] for payload in gathered_payloads}
    if len(sample_keys) != 1:
        raise RuntimeError(
            "GRPO ranks loaded different audio/target samples for the same "
            f"group: {sorted(sample_keys)}"
        )

    all_completions = flatten_list([p["completions"] for p in gathered_payloads])
    all_reward_values = flatten_list([p["rewards"] for p in gathered_payloads])
    all_reward_details = flatten_list([p["reward_details"] for p in gathered_payloads])

    device = get_model_device(policy_model)
    rewards, advantages = compute_group_advantages(
        all_reward_values,
        device=device,
        min_std=float(cfg_get(cfg, "grpo.min_advantage_std", 0.05)),
        min_reward_range=float(cfg_get(cfg, "grpo.min_reward_range", 0.02)),
        adv_clip=cfg_get(cfg, "grpo.advantage_clip", None),
    )

    local_rank = get_rank()
    local_start = 0

    for payload in gathered_payloads:
        if payload["rank"] == local_rank:
            break
        local_start += len(payload["completions"])

    local_end = local_start + len(local_completions)
    local_advantages = advantages[local_start:local_end]

    use_kl_penalty = bool(cfg_get(cfg, "kl.use_kl_penalty", True))
    use_non_negative_kl = bool(cfg_get(cfg, "kl.use_non_negative_kl", True))
    kl_beta = float(cfg_get(cfg, "kl.beta", 0.01))
    if kl_beta < 0.0:
        raise ValueError("kl.beta must be non-negative.")

    if (
        advantages.abs().sum().item() == 0.0
        and not (use_kl_penalty and ref_model is not None and kl_beta > 0.0)
    ):
        return {
            "did_backward": False,
            "loss": 0.0,
            "policy_loss": 0.0,
            "kl_loss": 0.0,
            "reward_mean": rewards.mean().item(),
            "reward_std": rewards.std(unbiased=False).item(),
            "reward_range": (rewards.max() - rewards.min()).item() if rewards.numel() > 0 else 0.0,
            "advantage_mean": advantages.mean().item() if advantages.numel() > 0 else 0.0,
            "advantage_std": advantages.std(unbiased=False).item() if advantages.numel() > 0 else 0.0,
            "ratio_mean": 1.0,
            "clip_fraction": 0.0,
            "rewards": all_reward_values,
            "advantages": advantages.detach().cpu().tolist(),
            "completions": all_completions,
            "reward_details": all_reward_details,
        }

    # Gradients are valid in eval mode. Keeping eval mode here disables dropout
    # so the sampled-policy and current-policy probabilities are consistent.
    policy_model.eval()
    clip_epsilon = float(cfg_get(cfg, "grpo.clip_epsilon", 0.2))
    if not 0.0 <= clip_epsilon < 1.0:
        raise ValueError("grpo.clip_epsilon must be in [0, 1).")

    local_num_generations = max(len(local_completions), 1)

    total_loss_value = 0.0
    total_policy_loss_value = 0.0
    total_kl_loss_value = 0.0
    total_ratio_value = 0.0
    total_clip_fraction_value = 0.0

    for completion_token_ids, advantage in zip(
        local_completion_token_ids,
        local_advantages,
    ):
        full_inputs = build_full_inputs_from_generated(
            prompt_inputs=prompt_inputs,
            completion_token_ids=completion_token_ids,
            model=policy_model,
        )
        prompt_len = prompt_inputs["input_ids"].shape[1]
        current_logprobs, completion_mask = token_logprobs_and_mask(
            model=policy_model,
            full_inputs=full_inputs,
            prompt_len=prompt_len,
            completion_token_count=len(completion_token_ids),
        )
        old_logprobs = current_logprobs.detach()

        policy_loss_i, ratio_mean_i, clip_fraction_i = grpo_token_loss(
            current_logprobs=current_logprobs,
            old_logprobs=old_logprobs,
            completion_mask=completion_mask,
            advantage=advantage,
            clip_epsilon=clip_epsilon,
        )

        kl_mean = torch.zeros_like(policy_loss_i)

        if use_kl_penalty and ref_model is not None:
            ref_model.eval()
            with torch.no_grad():
                ref_logprobs, _ = token_logprobs_and_mask(
                    model=ref_model,
                    full_inputs=full_inputs,
                    prompt_len=prompt_len,
                    completion_token_count=len(completion_token_ids),
                )
                ref_logprobs = ref_logprobs.detach()

            _, kl_mean = token_kl_from_logprobs(
                policy_logprobs=current_logprobs,
                ref_logprobs=ref_logprobs,
                completion_mask=completion_mask,
                use_non_negative_kl=use_non_negative_kl,
            )

        loss_i = (
            policy_loss_i + kl_beta * kl_mean
            if use_kl_penalty
            else policy_loss_i
        )

        # Each rank averages over its local completions.
        # DDP/Accelerate then averages gradients across ranks.
        scaled_loss_i = loss_i / local_num_generations

        if accelerator is not None:
            accelerator.backward(scaled_loss_i)
        else:
            scaled_loss_i.backward()

        total_loss_value += float(loss_i.detach().cpu().item())
        total_policy_loss_value += float(policy_loss_i.detach().cpu().item())
        total_kl_loss_value += float(kl_mean.detach().cpu().item())
        total_ratio_value += float(ratio_mean_i.detach().cpu().item())
        total_clip_fraction_value += float(clip_fraction_i.detach().cpu().item())

        del old_logprobs
        del current_logprobs
        del completion_mask
        del full_inputs
        del policy_loss_i
        del kl_mean
        del loss_i
        del scaled_loss_i

    return {
        "did_backward": True,
        "loss": total_loss_value / local_num_generations,
        "policy_loss": total_policy_loss_value / local_num_generations,
        "kl_loss": total_kl_loss_value / local_num_generations,
        "reward_mean": rewards.mean().item(),
        "reward_std": rewards.std(unbiased=False).item(),
        "reward_range": (rewards.max() - rewards.min()).item() if rewards.numel() > 0 else 0.0,
        "advantage_mean": advantages.mean().item() if advantages.numel() > 0 else 0.0,
        "advantage_std": advantages.std(unbiased=False).item() if advantages.numel() > 0 else 0.0,
        "ratio_mean": total_ratio_value / local_num_generations,
        "clip_fraction": total_clip_fraction_value / local_num_generations,
        "rewards": all_reward_values,
        "advantages": advantages.detach().cpu().tolist(),
        "completions": all_completions,
        "reward_details": all_reward_details,
    }



# ============================================================
# Saving
# ============================================================

def capture_rng_state():
    state = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["torch_cuda"] = torch.cuda.get_rng_state_all()
    return state


def restore_rng_state(state):
    if not state:
        return
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch_cpu"])
    if torch.cuda.is_available() and state.get("torch_cuda") is not None:
        torch.cuda.set_rng_state_all(state["torch_cuda"])


def save_checkpoint(
    model,
    processor,
    save_dir,
    optimizer=None,
    training_state=None,
    accelerator=None,
):
    save_dir = Path(save_dir)

    if accelerator is not None:
        accelerator.wait_for_everyone()

        if accelerator.is_main_process:
            model_to_save = accelerator.unwrap_model(model)
            save_dir.mkdir(parents=True, exist_ok=True)
            model_to_save.save_pretrained(save_dir)
            processor.save_pretrained(save_dir)
            if optimizer is not None and training_state is not None:
                torch.save(
                    {
                        "optimizer_state": optimizer.state_dict(),
                        "training_state": dict(training_state),
                        "rng_state": capture_rng_state(),
                    },
                    save_dir / "training_state.pt",
                )
            print(f"Saved checkpoint to {save_dir}")

        accelerator.wait_for_everyone()
        return

    save_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(save_dir)
    processor.save_pretrained(save_dir)
    if optimizer is not None and training_state is not None:
        torch.save(
            {
                "optimizer_state": optimizer.state_dict(),
                "training_state": dict(training_state),
                "rng_state": capture_rng_state(),
            },
            save_dir / "training_state.pt",
        )
    print(f"Saved checkpoint to {save_dir}")


def load_training_state(checkpoint_dir, optimizer):
    state_path = Path(checkpoint_dir) / "training_state.pt"
    if not state_path.exists():
        raise FileNotFoundError(
            f"Resume checkpoint is missing training_state.pt: {checkpoint_dir}"
        )
    try:
        payload = torch.load(
            state_path,
            map_location="cpu",
            weights_only=False,
        )
    except TypeError:
        payload = torch.load(state_path, map_location="cpu")

    optimizer.load_state_dict(payload["optimizer_state"])
    restore_rng_state(payload.get("rng_state"))
    return dict(payload["training_state"])


def average_accumulated_gradients(model, accumulation_count):
    if accumulation_count <= 0:
        return
    scale = float(accumulation_count)
    for parameter in model.parameters():
        if parameter.grad is not None:
            parameter.grad.div_(scale)



# ============================================================
# Training loop
# ============================================================

def train_manual_grpo(
    policy_model,
    ref_model,
    processor,
    train_dataset,
    reward_computer,
    cfg,
    wandb_run=None,
    accelerator=None,
    prompt_builder=None,
    eval_datasets=None,
):
    output_dir = str(expand_path(cfg_get(cfg, "model.output_dir", "./qwen2_audio_grpo")))

    learning_rate = float(cfg_get(cfg, "training.learning_rate", 1e-6))
    num_epochs = int(cfg_get(cfg, "training.num_epochs", 1))
    grad_accum_steps = int(cfg_get(cfg, "training.grad_accum_steps", 8))
    max_grad_norm = float(cfg_get(cfg, "training.max_grad_norm", 1.0))
    log_every_steps = int(cfg_get(cfg, "training.log_every_steps", 10))
    save_every_steps = int(cfg_get(cfg, "training.save_every_steps", 250))
    seed = int(cfg_get(cfg, "training.seed", 42))
    if learning_rate <= 0.0:
        raise ValueError("training.learning_rate must be greater than zero.")
    if num_epochs < 1:
        raise ValueError("training.num_epochs must be at least 1.")
    if max_grad_norm <= 0.0:
        raise ValueError("training.max_grad_norm must be greater than zero.")
    if grad_accum_steps < 1:
        raise ValueError("training.grad_accum_steps must be at least 1.")
    if log_every_steps < 1:
        raise ValueError("training.log_every_steps must be at least 1.")
    if save_every_steps < 0:
        raise ValueError("training.save_every_steps cannot be negative.")

    main_proc = accelerator is None or accelerator.is_main_process
    use_wandb = wandb_run is not None and main_proc

    wandb_log_every_steps = int(cfg_get(cfg, "wandb.log_every_steps", log_every_steps))
    wandb_log_completions_every_steps = int(
        cfg_get(
            cfg,
            "wandb.log_completions_every_steps",
            save_every_steps if save_every_steps > 0 else log_every_steps,
        )
    )
    if wandb_log_every_steps < 1 or wandb_log_completions_every_steps < 1:
        raise ValueError("WandB logging intervals must be at least 1.")

    optimizer = AdamW(
        [p for p in policy_model.parameters() if p.requires_grad],
        lr=learning_rate,
    )

    if accelerator is not None:
        policy_model, optimizer = accelerator.prepare(policy_model, optimizer)

        # DDP + LoRA + gradient checkpointing can otherwise throw:
        # "Expected to mark a variable ready only once".
        # static_graph is valid here because the same LoRA modules are used
        # on every GRPO training iteration.
        if bool(cfg_get(cfg, "training.ddp_static_graph", True)):
            try:
                if hasattr(policy_model, "_set_static_graph"):
                    policy_model._set_static_graph()
                    if accelerator.is_main_process:
                        print("Enabled DDP static graph on policy model.")
            except Exception as e:
                if accelerator.is_main_process:
                    print(f"[WARN] Could not enable DDP static graph: {e}")

    global_step = 0
    update_step = 0
    start_epoch = 0
    start_position = 0
    backward_since_update = 0
    pending_checkpoint = False

    resume_checkpoint_dir = resolve_resume_checkpoint(cfg)
    if resume_checkpoint_dir is not None:
        restored = load_training_state(
            checkpoint_dir=resume_checkpoint_dir,
            optimizer=optimizer,
        )
        global_step = int(restored.get("global_step", 0))
        update_step = int(restored.get("update_step", 0))
        start_epoch = int(restored.get("epoch", 0))
        start_position = int(restored.get("position_in_epoch", 0))
        saved_seed = int(restored.get("seed", seed))
        if saved_seed != seed:
            raise ValueError(
                "The configured training.seed does not match the resumed "
                f"checkpoint ({seed} != {saved_seed})."
            )
        if main_proc:
            print(
                f"Resumed optimizer/training state from {resume_checkpoint_dir}: "
                f"global_step={global_step}, update_step={update_step}, "
                f"epoch={start_epoch}, position={start_position}."
            )

    last_next_epoch = start_epoch
    last_next_position = start_position
    policy_model.eval()
    optimizer.zero_grad(set_to_none=True)

    eval_datasets = eval_datasets or []
    eval_enabled = bool(cfg_get(cfg, "eval.enabled", False)) and len(eval_datasets) > 0
    eval_every_steps = int(cfg_get(cfg, "eval.every_steps", 0))
    run_initial_eval = bool(cfg_get(cfg, "eval.initial_eval", False))

    if eval_enabled and run_initial_eval and prompt_builder is not None:
        run_grpo_evaluation(
            policy_model=policy_model,
            processor=processor,
            prompt_builder=prompt_builder,
            eval_datasets=eval_datasets,
            cfg=cfg,
            global_step=global_step,
            accelerator=accelerator,
        )

    for epoch in range(start_epoch, num_epochs):
        train_dataset.set_epoch(epoch)
        indices = list(range(len(train_dataset)))

        # All ranks must see the same sample order so that gathered completions
        # belong to the same audio/target group.
        epoch_rng = random.Random(seed + epoch)
        epoch_rng.shuffle(indices)

        for position_in_epoch, idx in enumerate(indices):
            if epoch == start_epoch and position_in_epoch < start_position:
                continue

            sample = train_dataset[idx]
            sample["_global_step"] = global_step

            result = manual_grpo_step(
                policy_model=policy_model,
                ref_model=ref_model,
                processor=processor,
                sample=sample,
                reward_computer=reward_computer,
                cfg=cfg,
                accelerator=accelerator,
            )

            global_step += 1
            next_epoch = epoch
            next_position = position_in_epoch + 1
            if next_position >= len(indices):
                next_epoch = epoch + 1
                next_position = 0
            last_next_epoch = next_epoch
            last_next_position = next_position

            if result["did_backward"]:
                backward_since_update += 1

            if backward_since_update >= grad_accum_steps:
                average_accumulated_gradients(
                    policy_model,
                    backward_since_update,
                )
                if accelerator is not None:
                    accelerator.clip_grad_norm_(
                        policy_model.parameters(),
                        max_grad_norm,
                    )
                else:
                    torch.nn.utils.clip_grad_norm_(
                        policy_model.parameters(),
                        max_grad_norm,
                    )

                optimizer.step()
                optimizer.zero_grad(set_to_none=True)

                update_step += 1
                backward_since_update = 0

            if (
                save_every_steps > 0
                and global_step % save_every_steps == 0
            ):
                pending_checkpoint = True

            if use_wandb and global_step % wandb_log_every_steps == 0:
                log_dict = {
                    "train/global_step": global_step,
                    "train/update_step": update_step,
                    "train/epoch": epoch,
                    "train/loss": result["loss"],
                    "train/policy_loss": result["policy_loss"],
                    "train/kl_loss": result["kl_loss"],
                    "train/reward_mean": result["reward_mean"],
                    "train/reward_std": result["reward_std"],
                    "train/reward_range": result.get("reward_range", 0.0),
                    "train/advantage_mean": result.get("advantage_mean", 0.0),
                    "train/advantage_std": result.get("advantage_std", 0.0),
                    "grpo/min_advantage_std": float(cfg_get(cfg, "grpo.min_advantage_std", 0.05)),
                    "grpo/min_reward_range": float(cfg_get(cfg, "grpo.min_reward_range", 0.02)),
                    "train/ratio_mean": result["ratio_mean"],
                    "train/clip_fraction": result["clip_fraction"],
                    "train/did_backward": int(result["did_backward"]),
                    "train/backward_since_update": backward_since_update,
                    "train/learning_rate": optimizer.param_groups[0]["lr"],
                    "distributed/world_size": get_world_size(),
                    "distributed/completions_per_gpu": int(
                        cfg_get(
                            cfg,
                            "training.num_generations_per_gpu",
                            cfg_get(cfg, "training.num_generations", 2),
                        )
                    ),
                    "distributed/effective_group_size": len(result.get("rewards", [])),
                }

                rewards_list = result.get("rewards", [])
                advantages_list = result.get("advantages", [])

                if len(rewards_list) > 0:
                    log_dict["train/reward_min"] = float(min(rewards_list))
                    log_dict["train/reward_max"] = float(max(rewards_list))

                if len(advantages_list) > 0:
                    log_dict["train/advantage_min"] = float(min(advantages_list))
                    log_dict["train/advantage_max"] = float(max(advantages_list))

                if len(result.get("reward_details", [])) > 0:
                    details = result["reward_details"]
                    for key in [
                        "format",
                        "timestamp",
                        "emotion",
                        "emotion_segment_correct",
                        "emotion_segment_total",
                        "speech",
                        "tone",
                        "final",
                    ]:
                        values = [
                            float(detail[key])
                            for detail in details
                            if detail.get(key) is not None
                        ]
                        if values:
                            log_dict[f"reward_components/{key}"] = (
                                sum(values) / len(values)
                            )
                    log_dict["reward_components/emotion_sequence_correct"] = (
                        sum(
                            int(bool(detail.get("emotion_sequence_correct", False)))
                            for detail in details
                        )
                        / len(details)
                    )

                wandb.log(log_dict, step=global_step)

            if use_wandb and global_step % wandb_log_completions_every_steps == 0:
                wandb_log_completion_table(
                    global_step=global_step,
                    sample=sample,
                    result=result,
                )

            if main_proc and global_step % log_every_steps == 0:
                print("\n" + "=" * 100)
                print(f"epoch={epoch} global_step={global_step} update_step={update_step}")
                print(f"world_size={get_world_size()}")
                print(f"effective_group_size={len(result.get('rewards', []))}")
                print(f"loss={result['loss']:.6f}")
                print(f"policy_loss={result['policy_loss']:.6f}")
                print(f"kl_loss={result['kl_loss']:.6f}")
                print(f"reward_mean={result['reward_mean']:.6f}")
                print(f"reward_std={result['reward_std']:.6f}")
                print(f"reward_range={result.get('reward_range', 0.0):.6f}")
                print(f"advantage_mean={result.get('advantage_mean', 0.0):.6f}")
                print(f"advantage_std={result.get('advantage_std', 0.0):.6f}")
                print(f"min_advantage_std={float(cfg_get(cfg, 'grpo.min_advantage_std', 0.05)):.6f}")
                print(f"min_reward_range={float(cfg_get(cfg, 'grpo.min_reward_range', 0.02)):.6f}")
                print(f"ratio_mean={result['ratio_mean']:.6f}")
                print(f"clip_fraction={result['clip_fraction']:.6f}")
                print(f"rewards={result['rewards']}")
                print(f"advantages={result['advantages']}")

                # if len(result["reward_details"]) > 0:
                #     print("\nReward details for completion 0:")
                #     print(json.dumps(result["reward_details"][0], indent=2))

                if len(result["completions"]) > 0:
                    print("\nTarget:")
                    print(sample["target_text"])

                    print("\nAll completions:")
                    completions_per_gpu = int(
                        cfg_get(
                            cfg,
                            "training.num_generations_per_gpu",
                            cfg_get(cfg, "training.num_generations", 2),
                        )
                    )

                    for ci, completion in enumerate(result["completions"]):
                        source_rank = ci // completions_per_gpu
                        local_ci = ci % completions_per_gpu

                        print("\n" + "-" * 80)
                        print(
                            f"Completion global={ci} "
                            f"| source_gpu/rank={source_rank} "
                            f"| local_completion={local_ci}"
                        )

                        if ci < len(result.get("rewards", [])):
                            print(f"Reward: {result['rewards'][ci]}")

                        if ci < len(result.get("advantages", [])):
                            print(f"Advantage: {result['advantages'][ci]}")

                        if ci < len(result.get("reward_details", [])):
                            print("Reward details:")
                            print(json.dumps(result["reward_details"][ci], indent=2))

                        print("\nText:")
                        print(completion)

                print("=" * 100)

            if (
                eval_enabled
                and eval_every_steps > 0
                and global_step % eval_every_steps == 0
                and prompt_builder is not None
            ):
                run_grpo_evaluation(
                    policy_model=policy_model,
                    processor=processor,
                    prompt_builder=prompt_builder,
                    eval_datasets=eval_datasets,
                    cfg=cfg,
                    global_step=global_step,
                    accelerator=accelerator,
                )

            if pending_checkpoint and backward_since_update == 0:
                save_dir = Path(output_dir) / f"checkpoint-{global_step}"
                save_checkpoint(
                    policy_model,
                    processor,
                    save_dir,
                    optimizer=optimizer,
                    training_state={
                        "global_step": global_step,
                        "update_step": update_step,
                        "epoch": next_epoch,
                        "position_in_epoch": next_position,
                        "seed": seed,
                    },
                    accelerator=accelerator,
                )
                pending_checkpoint = False

                if use_wandb:
                    wandb.log(
                        {
                            "checkpoint/global_step": global_step,
                            "checkpoint/path": str(save_dir),
                        },
                        step=global_step,
                    )

            empty_cache_every = int(cfg_get(cfg, "lumi.empty_cache_every_steps", 20))
            if empty_cache_every > 0 and global_step % empty_cache_every == 0:
                empty_gpu_cache()

    if backward_since_update > 0:
        average_accumulated_gradients(
            policy_model,
            backward_since_update,
        )
        if accelerator is not None:
            accelerator.clip_grad_norm_(
                policy_model.parameters(),
                max_grad_norm,
            )
        else:
            torch.nn.utils.clip_grad_norm_(
                policy_model.parameters(),
                max_grad_norm,
            )

        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        update_step += 1
        backward_since_update = 0

    final_training_state = {
        "global_step": global_step,
        "update_step": update_step,
        "epoch": last_next_epoch,
        "position_in_epoch": last_next_position,
        "seed": seed,
    }

    if pending_checkpoint:
        save_checkpoint(
            policy_model,
            processor,
            Path(output_dir) / f"checkpoint-{global_step}",
            optimizer=optimizer,
            training_state=final_training_state,
            accelerator=accelerator,
        )

    save_checkpoint(
        policy_model,
        processor,
        output_dir,
        optimizer=optimizer,
        training_state=final_training_state,
        accelerator=accelerator,
    )

    if use_wandb:
        wandb.log(
            {
                "checkpoint/final_path": str(output_dir),
                "train/final_global_step": global_step,
                "train/final_update_step": update_step,
            },
            step=global_step,
        )

    if main_proc:
        print(f"Saved final GRPO model to {output_dir}")



# ============================================================
# Main
# ============================================================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        type=str,
        default="GRPO_config.yaml",
        help="Path to YAML config file.",
    )
    args = parser.parse_args()

    cfg = load_yaml_config(args.config)
    cfg = apply_lumi_runtime_overrides(cfg)

    global GLOBAL_CFG_FOR_HELPERS
    GLOBAL_CFG_FOR_HELPERS = cfg

    accelerator = create_lumi_accelerator(cfg)

    seed = int(cfg_get(cfg, "training.seed", 42))

    # Keep Python/NumPy randomness synchronized across ranks so __getitem__
    # augmentation produces the same audio/target pair on every GPU.
    # Generation randomness is made rank-specific inside generate_completions().
    set_seed(seed)

    wandb_run = None
    if accelerator.is_main_process:
        wandb_run = init_wandb(cfg)

    device = accelerator.device

    if accelerator.is_main_process:
        print("Loading policy model from base model + SFT LoRA adapter...")
        print(f"WORK={os.environ.get('WORK', '<unset>')}")
        print(f"Output dir={cfg_get(cfg, 'model.output_dir', None)}")
        print(f"4-bit enabled={cfg_get(cfg, 'model.use_4bit', False)}")
        print(f"Distributed processes: {accelerator.num_processes}")
        print(
            "Effective GRPO completions per sample = "
            f"{accelerator.num_processes} × "
            f"{cfg_get(cfg, 'training.num_generations_per_gpu', cfg_get(cfg, 'training.num_generations', 2))}"
        )

    policy_model, processor = load_policy_model_and_processor(
        cfg,
        accelerator=accelerator,
    )

    use_kl_penalty = bool(cfg_get(cfg, "kl.use_kl_penalty", True))

    if use_kl_penalty:
        if accelerator.is_main_process:
            print("Loading frozen reference model for KL penalty...")

        ref_model = load_reference_model(
            cfg=cfg,
            tokenizer_len=len(processor.tokenizer),
            accelerator=accelerator,
        )
    else:
        ref_model = None
        if accelerator.is_main_process:
            print("KL penalty disabled.")

    prompt_builder = QwenAudioPromptBuilder()

    train_dataset = AudioJsonlManualGrpoDataset(
        cfg=cfg,
        prompt_builder=prompt_builder,
    )

    if len(train_dataset) == 0:
        raise RuntimeError("No training samples loaded.")

    eval_datasets = load_eval_datasets(cfg)

    if accelerator.is_main_process:
        print("Building reward computer...")

    reward_computer = RewardComputer(
        cfg=cfg,
        device=str(device),
    )

    if accelerator.is_main_process:
        print("\nExample sample:")
        # Use stored metadata so rank 0 does not perform an extra audio load or
        # augmentation before distributed training begins.
        ex = train_dataset.samples[0]
        print("id:", ex["id"])
        print("dataset:", ex["dataset"])
        print("target_text:", ex["target_text"])
        print("gold_speech:", ex["gold_speech"])
        print("gold_tone:", ex["gold_tone"])
        print("gold_emotion:", ex["gold_emotion"])
        print("gold_emotions:", ex.get("gold_emotions"))
        print("target_segment_count:", ex.get("target_segment_count"))
        print("gold_start:", ex["gold_start"])
        print("gold_end:", ex["gold_end"])
        print("gold_spans:", ex.get("gold_spans"))

        if eval_datasets:
            print("\nLoaded eval datasets:")
            for ds in eval_datasets:
                print(f"- {ds.name}: {len(ds)} samples")

        print("\nStarting distributed GRPO training...")

    try:
        train_manual_grpo(
            policy_model=policy_model,
            ref_model=ref_model,
            processor=processor,
            train_dataset=train_dataset,
            reward_computer=reward_computer,
            cfg=cfg,
            wandb_run=wandb_run,
            accelerator=accelerator,
            prompt_builder=prompt_builder,
            eval_datasets=eval_datasets,
        )
    finally:
        if accelerator.is_main_process and wandb_run is not None and wandb is not None:
            wandb.finish()


if __name__ == "__main__":
    main()
