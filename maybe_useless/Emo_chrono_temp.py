
import json
import math
import os
import re
import random
import subprocess
from pathlib import Path
from collections import defaultdict

import numpy as np
import librosa
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

from transformers import (
    AutoProcessor,
    Qwen2AudioForConditionalGeneration,
    TrainingArguments,
    Trainer,
    BitsAndBytesConfig,
    TrainerCallback,
    set_seed,
)

from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training


# ============================================================
# Config
# ============================================================

def env_bool(name, default):
    value = os.environ.get(name)
    if value is None:
        return default
    return str(value).strip().lower() in {"1", "true", "yes", "y", "on"}


def env_int(name, default):
    value = os.environ.get(name)
    if value is None or str(value).strip() == "":
        return default
    return int(value)


def env_float(name, default):
    value = os.environ.get(name)
    if value is None or str(value).strip() == "":
        return default
    return float(value)


def env_optional_int(name, default=None):
    value = os.environ.get(name)
    if value is None or str(value).strip().lower() in {"", "none", "null"}:
        return default
    return int(value)


# LUMI/Slurm-safe path handling.
# Set WORK in your job script, e.g. /scratch/project_465002706/$USER.
WORK = Path(os.environ.get("WORK", ".")).expanduser()

MODEL_ID = os.environ.get("MODEL_ID", "Qwen/Qwen2-Audio-7B-Instruct")

TRAIN_CONFIG = os.environ.get(
    "TRAIN_CONFIG",
    str(WORK / "code" / "emote" / "train_datasets.json"),
)

# Example eval_datasets.json:
# [
#   {
#     "name": "MELD-dev",
#     "jsonl_path": "/scratch/project_465002706/abdelram/data/devsets/meld_dev.jsonl",
#     "audio_root": "/scratch/project_465002706/abdelram/data",
#     "video_root": "/scratch/project_465002706/abdelram/data"
#   }
# ]
EVAL_CONFIG = os.environ.get(
    "EVAL_CONFIG",
    str(WORK / "code" / "emote" / "eval_datasets.json"),
)

OUTPUT_DIR = os.environ.get(
    "OUTPUT_DIR",
    str(WORK / "checkpoints" / "qwen2_lora_multiple"),
)

CACHE_AUDIO_DIR = os.environ.get("CACHE_AUDIO_DIR", str(WORK / "cached_audio"))
CACHE_EVAL_AUDIO_DIR = os.environ.get("CACHE_EVAL_AUDIO_DIR", str(WORK / "cached_eval_audio"))

SR = env_int("SR", 16000)
MAX_SECONDS = env_float("MAX_SECONDS", 30.0)
TIMESTAMP_STEP = env_float("TIMESTAMP_STEP", 0.25)

# Evaluation uses 0.25-second frame bins and reports span metrics at both
# 0.25-second and 0.50-second nominal boundary tolerances. The effective
# tolerance is capped at 25% of the gold segment duration, with a minimum of
# one timestamp token so short quantized segments are not evaluated below the
# model's timestamp resolution.
EVAL_FRAME_STEP = env_float("EVAL_FRAME_STEP", 0.25)
SPAN_TOLERANCE_025 = env_float("SPAN_TOLERANCE_025", 0.25)
SPAN_TOLERANCE_050 = env_float("SPAN_TOLERANCE_050", 0.50)
SPAN_TOLERANCE_MAX_FRACTION = env_float("SPAN_TOLERANCE_MAX_FRACTION", 0.25)
SPAN_TOLERANCE_MIN_SEC = env_float("SPAN_TOLERANCE_MIN_SEC", TIMESTAMP_STEP)
SPAN_EVAL_TOLERANCES = (SPAN_TOLERANCE_025, SPAN_TOLERANCE_050)

# Keep this False on LUMI unless you have explicitly installed/tested ROCm-compatible bitsandbytes.
USE_4BIT = env_bool("USE_4BIT", False)
BF16 = env_bool("BF16", True)

WANDB_PROJECT = os.environ.get("WANDB_PROJECT", "qwen2_audio_sft_lumi")
WANDB_RUN_NAME = os.environ.get("WANDB_RUN_NAME", "qwen2_lora_only_multiple_triple")
os.environ.setdefault("WANDB_PROJECT", WANDB_PROJECT)

# Safe defaults for the first LUMI multi-GPU run. Increase after the first successful job.
NUM_TRAIN_EPOCHS = env_float("NUM_TRAIN_EPOCHS", 40)
LEARNING_RATE = env_float("LEARNING_RATE", 1e-4)
SEED = env_int("SEED", 42)
PER_DEVICE_TRAIN_BATCH_SIZE = env_int("PER_DEVICE_TRAIN_BATCH_SIZE", 1)
GRADIENT_ACCUMULATION_STEPS = env_int("GRADIENT_ACCUMULATION_STEPS", 4)
DATALOADER_NUM_WORKERS = env_int("DATALOADER_NUM_WORKERS", 0)
DATALOADER_PIN_MEMORY = env_bool("DATALOADER_PIN_MEMORY", False)
SAVE_STEPS = env_int("SAVE_STEPS", 1000)
LOGGING_STEPS = env_int("LOGGING_STEPS", 10)
EVAL_EVERY_N_STEPS = env_int("EVAL_EVERY_N_STEPS", 500)
# None evaluates the complete dev dataset; an integer caps each dataset.
EVAL_MAX_SAMPLES_PER_DATASET = env_optional_int("EVAL_MAX_SAMPLES_PER_DATASET", None)
RUN_INITIAL_EVAL = env_bool("RUN_INITIAL_EVAL", False)
# Master switch: when False, devset JSONL evaluation is not loaded and no eval callback is registered.
# Default is True in this eval-safe version, but the Slurm script can still override it.
RUN_DEVSET_EVAL = env_bool("RUN_DEVSET_EVAL", True)
# Safer eval behavior for cluster runs.
STRICT_EVAL_CONFIG = env_bool("STRICT_EVAL_CONFIG", False)
SKIP_BAD_EVAL_SAMPLES = env_bool("SKIP_BAD_EVAL_SAMPLES", True)
EVAL_PRINT_FIRST = env_int("EVAL_PRINT_FIRST", 0)
# Keep eval/generation conservative by default on LUMI to avoid eval-only OOMs.
EVAL_MAX_NEW_TOKENS = env_int("EVAL_MAX_NEW_TOKENS", 120)

# Compute teacher-forced CE on the same examples used by generation eval.
# This adds one forward pass per evaluated sample but is necessary to separate
# overfitting from full-vocabulary competition and autoregressive generation
# errors.
LOG_EVAL_TEACHER_FORCED_CE = env_bool(
    "LOG_EVAL_TEACHER_FORCED_CE",
    True,
)


# Concatenated utterances can require more generated tokens than a single utterance.
# This does not change the prompts; it only prevents generation from being cut off
# when gold/predicted targets contain multiple [speech]/[tone]/[emotion] segments.
AUTO_SCALE_MAX_NEW_TOKENS_FOR_CONCAT = env_bool("AUTO_SCALE_MAX_NEW_TOKENS_FOR_CONCAT", True)
GEN_TOKENS_PER_TARGET_SEGMENT = env_int("GEN_TOKENS_PER_TARGET_SEGMENT", 90)
EVAL_MAX_NEW_TOKENS_CAP = env_int("EVAL_MAX_NEW_TOKENS_CAP", 512)

# Optional generation-based evaluation on single-span training samples.
# This is for monitoring training-set outputs only; it does not affect training loss
# and it does not update the best checkpoint.
RUN_SINGLE_SPAN_TRAIN_EVAL = env_bool("RUN_SINGLE_SPAN_TRAIN_EVAL", True)
SINGLE_SPAN_TRAIN_EVAL_EVERY_N_STEPS = env_int("SINGLE_SPAN_TRAIN_EVAL_EVERY_N_STEPS", 5000)
# None evaluates every available single-span training sample.
SINGLE_SPAN_TRAIN_EVAL_MAX_SAMPLES = env_optional_int("SINGLE_SPAN_TRAIN_EVAL_MAX_SAMPLES", None)
SINGLE_SPAN_TRAIN_EVAL_PRINT_FIRST = env_int("SINGLE_SPAN_TRAIN_EVAL_PRINT_FIRST", 0)
SINGLE_SPAN_TRAIN_EVAL_MAX_NEW_TOKENS = env_int("SINGLE_SPAN_TRAIN_EVAL_MAX_NEW_TOKENS", 120)
SINGLE_SPAN_TRAIN_EVAL_MAX_NEW_TOKENS_CAP = env_int("SINGLE_SPAN_TRAIN_EVAL_MAX_NEW_TOKENS_CAP", 512)
SINGLE_SPAN_TRAIN_EVAL_OUTPUT_DIR = os.environ.get(
    "SINGLE_SPAN_TRAIN_EVAL_OUTPUT_DIR",
    str(Path(OUTPUT_DIR) / "single_span_train_eval"),
)

EMPTY_CACHE_DURING_EVAL = env_bool("EMPTY_CACHE_DURING_EVAL", True)
REPORT_TO = os.environ.get("REPORT_TO", "wandb")

# ============================================================
# Weighted SFT objective + curriculum controls
# ============================================================
# Total loss after the corresponding auxiliary warmup stages:
#   SFT_LOSS_WEIGHT             * CE over all assistant target tokens
# + START_TIMESTAMP_LOSS_WEIGHT * per-sample sum of start timestamp CE
# + END_TIMESTAMP_LOSS_WEIGHT   * per-sample sum of end timestamp CE
# + EMOTION_LOSS_WEIGHT         * per-sample sum of restricted emotion CE
#
# Auxiliary reduction:
#   For each sample, CE is summed across all of its spans. The resulting
#   per-sample sums are averaged across the batch. Therefore a four-span sample
#   contributes four start, four end, and four emotion terms instead of those
#   terms being diluted by a mean across spans. Gradient accumulation continues
#   to average microbatch losses in the normal Trainer flow.
#
# Optional timestamp-distance coefficient:
#   When active, start/end timestamp CE tokens are multiplied by a detached
#   distance coefficient based on how far the predicted timestamp is from gold.
#   This is not a separate additive loss term.
#
# Loss warmup:
#   Timestamp and emotion auxiliary losses have independent warmup schedules.
#   This allows emotion CE to be active during the initial single-span dataset
#   stage while start/end timestamp CE remains disabled.
#
# Tone masking:
#   After TONE_MASK_START_EPOCH, each eligible sample is selected with
#   TONE_MASK_PROBABILITY. A second forward hides its tone-description key
#   positions. Only the first-emotion-token full-vocabulary SFT CE and
#   restricted emotion CE are taken from that forward. Speech, tone,
#   timestamps, later emotion subtokens, and all other targets retain logits
#   from the ordinary forward.
#
# Dataset warmup:
#   For the first SINGLE_SPAN_DATASET_WARMUP_EPOCHS epochs, draw training
#   examples only from samples that contain exactly one timestamp span.
#   At epoch >= SINGLE_SPAN_DATASET_WARMUP_EPOCHS, draw from the full mixture
#   of one-, two-, three-, and four-span samples.
#
# Set any auxiliary weight to 0.0 to disable that term without changing code.
SFT_LOSS_WEIGHT = env_float("SFT_LOSS_WEIGHT", 1.0)

# Backward-compatible fallback: if START/END weights are not set, they use
# TIMESTAMP_LOSS_WEIGHT. Existing job scripts therefore keep the same behavior
# except that start and end timestamp CE are logged and weighted separately.
TIMESTAMP_LOSS_WEIGHT = env_float("TIMESTAMP_LOSS_WEIGHT", 1.0)
START_TIMESTAMP_LOSS_WEIGHT = env_float("START_TIMESTAMP_LOSS_WEIGHT", TIMESTAMP_LOSS_WEIGHT)
END_TIMESTAMP_LOSS_WEIGHT = env_float("END_TIMESTAMP_LOSS_WEIGHT", TIMESTAMP_LOSS_WEIGHT)

EMOTION_LOSS_WEIGHT = env_float("EMOTION_LOSS_WEIGHT", 1.0)

# Optional distance coefficient for timestamp CE.
# It activates only after both TIMESTAMP_LOSS_WARMUP_EPOCHS and
# TIMESTAMP_DISTANCE_COEFF_WARMUP_EPOCHS have passed.
#
# Policy at a timestamp target token:
#   1) take the full-vocabulary argmax;
#   2) if it is not a timestamp token, use TIMESTAMP_DISTANCE_COEFF_MAX;
#   3) otherwise compute the absolute timestamp error;
#   4) errors <= the pivot receive a coefficient below 1, while errors above
#      the pivot receive a coefficient above 1.
#
# With the default 0.75-second pivot and 0.25-second timestamp grid:
#   0.00 -> 0.25, 0.25 -> 0.25, 0.50 -> 0.50, 0.75 -> 0.75,
#   1.00 -> 1.33, with larger errors capped by the configured maximum.
TIMESTAMP_DISTANCE_COEFF_ENABLED = env_bool("TIMESTAMP_DISTANCE_COEFF_ENABLED", False)
TIMESTAMP_DISTANCE_COEFF_WARMUP_EPOCHS = env_float("TIMESTAMP_DISTANCE_COEFF_WARMUP_EPOCHS", 0.0)
TIMESTAMP_DISTANCE_COEFF_PIVOT_SEC = env_float("TIMESTAMP_DISTANCE_COEFF_PIVOT_SEC", 0.75)
TIMESTAMP_DISTANCE_COEFF_MIN = env_float("TIMESTAMP_DISTANCE_COEFF_MIN", 0.25)
TIMESTAMP_DISTANCE_COEFF_MAX = env_float("TIMESTAMP_DISTANCE_COEFF_MAX", 4.0)

# VANILLA_SFT_WARMUP_EPOCHS is retained only as a backward-compatible fallback
# for existing job scripts. Emotion loss is independent and active immediately
# by default.
VANILLA_SFT_WARMUP_EPOCHS = env_float("VANILLA_SFT_WARMUP_EPOCHS", 0.0)
TIMESTAMP_LOSS_WARMUP_EPOCHS = env_float(
    "TIMESTAMP_LOSS_WARMUP_EPOCHS",
    VANILLA_SFT_WARMUP_EPOCHS,
)
EMOTION_LOSS_WARMUP_EPOCHS = env_float("EMOTION_LOSS_WARMUP_EPOCHS", 0.0)
SINGLE_SPAN_DATASET_WARMUP_EPOCHS = env_float("SINGLE_SPAN_DATASET_WARMUP_EPOCHS", 0.0)

# Attention diagnostics are sampled from one microbatch immediately before each
# normal Trainer logging step. They reconstruct only the final decoder layer's
# emotion-query rows, so they do not request full per-layer attention tensors.
LOG_EMOTION_SOURCE_ATTENTION = env_bool(
    "LOG_EMOTION_SOURCE_ATTENTION",
    True,
)
EMOTION_ATTENTION_LOG_EVERY_N_STEPS = env_int(
    "EMOTION_ATTENTION_LOG_EVERY_N_STEPS",
    LOGGING_STEPS,
)

# On selected training samples, hide the gold tone-description tokens from the
# forward pass used only for the first emotion-label token. The ordinary
# forward remains responsible for every other SFT and auxiliary target.
#
# TONE_MASK_PROBABILITY=0 disables this feature. TONE_MASK_START_EPOCH allows
# the model to learn the structured output format before tone masking starts.
TONE_MASK_PROBABILITY = env_float("TONE_MASK_PROBABILITY", 0.20)
TONE_MASK_START_EPOCH = env_float("TONE_MASK_START_EPOCH", 0.0)
if not 0.0 <= TONE_MASK_PROBABILITY <= 1.0:
    raise ValueError(
        "TONE_MASK_PROBABILITY must be between 0.0 and 1.0, "
        f"got {TONE_MASK_PROBABILITY}."
    )
if TONE_MASK_START_EPOCH < 0.0:
    raise ValueError(
        "TONE_MASK_START_EPOCH must be non-negative, "
        f"got {TONE_MASK_START_EPOCH}."
    )

# ============================================================
# Best-checkpoint saving for custom generation eval
# ============================================================
# This does not replace normal checkpoint-* saving controlled by SAVE_STEPS.
# It writes one separate directory whenever the selected custom dev metric improves.
SAVE_BEST_CHECKPOINT = env_bool("SAVE_BEST_CHECKPOINT", True)
BEST_CHECKPOINT_DIR = os.environ.get(
    "BEST_CHECKPOINT_DIR",
    str(Path(OUTPUT_DIR) / "best_checkpoint"),
)
# Supported values include any scalar summary key produced by the evaluator,
# such as single_span_emotion_accuracy, multi_span_emotion_segment_f1,
# single_span_duration_f1, or multi_span_span_f1_at_0.50.
# The default custom metric averages:
#   1) the applicable emotion metric
#      - single-span vanilla emotion accuracy
#      - multi-span emotion-segment F1
#   2) the applicable framewise duration F1
BEST_CHECKPOINT_METRIC = os.environ.get(
    "BEST_CHECKPOINT_METRIC",
    "combined_emotion_duration_f1",
)
BEST_CHECKPOINT_MODE = os.environ.get("BEST_CHECKPOINT_MODE", "max").strip().lower()
BEST_CHECKPOINT_MIN_DELTA = env_float("BEST_CHECKPOINT_MIN_DELTA", 0.0)

# DDP safety for multimodal/conditional modules.
# Qwen2-Audio can have trainable parameters that are not used on every rank/iteration
# (for example the audio projector), so this should be True unless you are certain
# every trainable parameter always participates in the loss.
DDP_FIND_UNUSED_PARAMETERS = env_bool("DDP_FIND_UNUSED_PARAMETERS", True)

# Fine-tune and save the full audio/text multimodal projector in addition to LoRA.
# With PEFT, modules_to_save wraps this module. The active saved copy should be
# trainable, while the unused original_module copy must stay frozen to avoid DDP
# unused-gradient errors.
TRAIN_MULTI_MODAL_PROJECTOR = env_bool("TRAIN_MULTI_MODAL_PROJECTOR", True)

# Optional escape hatch: freeze the projector completely. This overrides
# TRAIN_MULTI_MODAL_PROJECTOR and trains LoRA only.
FREEZE_MULTI_MODAL_PROJECTOR = env_bool("FREEZE_MULTI_MODAL_PROJECTOR", False)


# ============================================================
# Random start/end padding
# ============================================================

AUGMENT_EDGE_AUDIO = env_bool("AUGMENT_EDGE_AUDIO", True)

PAD_MIN_SECONDS = env_float("PAD_MIN_SECONDS", 0.5)
PAD_MAX_SECONDS = env_float("PAD_MAX_SECONDS", 2.0)

PAD_MODES = ("silence", "noise")
NOISE_STD = env_float("NOISE_STD", 0.003)


# ============================================================
# Emotion helpers
# ============================================================

EMOTION_MAP = {
    "neu": "neutral",
    "fru": "frustration",

    "ang": "anger",
    "sad": "sadness",
    "hap": "happiness",
    "exc": "excitement",

    "sur": "surprise",
    "fea": "fear",
    "dis": "disgust",
    "oth": "other",
    "xxx": "unknown",

    "1": "happiness",
    "2": "sadness",
    "3": "neutral",
    "4": "anger",
    "5": "surprise",
    "6": "disgust",
    "7": "fear",

    "neutral": "neutral",
    "frustration": "frustration",

    "anger": "anger",
    "angry": "anger",
    "sadness": "sadness",
    "sad": "sadness",
    "happiness": "happiness",
    "happy": "happiness",
    "joy": "happiness",
    "amused": "happiness",
    "excitement": "excitement",

    "surprise": "surprise",
    "fear": "fear",
    
    "disgusted": "disgust",

    "disgust": "disgust",
    "other": "other",
    "sleepy": "other",
    "unknown": "unknown",
}

# Valid classes used by the restricted auxiliary emotion loss. ``other`` and
# ``unknown`` are excluded because training samples with those labels are
# filtered as invalid.
EMOTION_AUXILIARY_LABELS = tuple(
    sorted(set(EMOTION_MAP.values()) - {"other", "unknown"})
)


def normalize_emotion_label(label):
    if label is None:
        return "unknown"

    key = str(label).strip().lower()
    key = key.strip(".")
    return EMOTION_MAP.get(key, key)


def extract_emotions_from_text(text):
    """Return all [emotion] labels in order.

    This is important for concatenated utterances, where a single target can
    contain multiple ordered affective events:
        [speech] ..., [tone] ..., [emotion] neutral.
        [speech] ..., [tone] ..., [emotion] anger.
    """
    if not text:
        return []

    matches = re.findall(
        r"\[emotion\]\s*([A-Za-z0-9_+-]+)",
        text,
        flags=re.IGNORECASE,
    )

    return [normalize_emotion_label(m) for m in matches]


def find_emotion_label_char_spans(text):
    """Return character spans for every emotion label in target order.

    This handles single and concatenated targets, e.g. one, two, three, or four
    spans/segments. Each returned span covers only the label text after an
    [emotion] marker, not the marker itself.
    """
    if not text:
        return []

    matches = re.finditer(
        r"\[emotion\]\s*([A-Za-z0-9_+-]+)",
        text,
        flags=re.IGNORECASE,
    )
    return [m.span(1) for m in matches]


def _trim_char_span(text, start, end, strip_chars=" \t\r\n,"):
    """Trim delimiters while preserving absolute character offsets."""
    while start < end and text[start] in strip_chars:
        start += 1
    while end > start and text[end - 1] in strip_chars:
        end -= 1
    return start, end


def find_speech_token_char_spans(text):
    """Return transcript-only spans from each structured [speech] section.

    The quoted transcript is used when present. A conservative fallback keeps
    the text before the timestamp clause for legacy samples without quotes.
    Speaker labels, timestamp tokens, punctuation, and the [speech] marker are
    deliberately excluded so this diagnostic measures lexical speech context.
    """
    if not text:
        return []

    spans = []
    section_pattern = re.compile(
        r"\[speech\](.*?)(?=\[tone\])",
        flags=re.IGNORECASE | re.DOTALL,
    )

    for section_match in section_pattern.finditer(text):
        section_start, section_end = section_match.span(1)
        section_text = text[section_start:section_end]
        quoted = re.search(r'"([^"]*)"', section_text, flags=re.DOTALL)

        if quoted is not None:
            start = section_start + quoted.start(1)
            end = section_start + quoted.end(1)
        else:
            timestamp_clause = re.search(
                r"\bfrom\s*<\|",
                section_text,
                flags=re.IGNORECASE,
            )
            fallback_end = (
                timestamp_clause.start()
                if timestamp_clause is not None
                else len(section_text)
            )
            colon = section_text.find(":")
            fallback_start = colon + 1 if 0 <= colon < fallback_end else 0
            start = section_start + fallback_start
            end = section_start + fallback_end

        start, end = _trim_char_span(text, start, end)
        if end > start:
            spans.append((start, end))

    return spans


def find_tone_token_char_spans(text):
    """Return tone-description spans between [tone] and [emotion] markers."""
    if not text:
        return []

    spans = []
    pattern = re.compile(
        r"\[tone\](.*?)(?=\[emotion\])",
        flags=re.IGNORECASE | re.DOTALL,
    )
    for match in pattern.finditer(text):
        start, end = _trim_char_span(text, *match.span(1))
        if end > start:
            spans.append((start, end))
    return spans


def find_timestamp_start_end_char_spans(text):
    """Return character spans for start and end timestamp tokens in order.

    Primary format:
        from <|0.00|>s to <|1.25|>s

    Fallback:
        pair consecutive timestamp tokens as start/end.
    """
    if not text:
        return [], []

    start_spans = []
    end_spans = []

    pattern = re.compile(
        r"from\s*(<\|\d+(?:\.\d+)?\|>)\s*s?\s*to\s*(<\|\d+(?:\.\d+)?\|>)\s*s?",
        flags=re.IGNORECASE,
    )

    for m in pattern.finditer(text):
        start_spans.append(m.span(1))
        end_spans.append(m.span(2))

    if start_spans or end_spans:
        return start_spans, end_spans

    token_matches = list(re.finditer(r"<\|\d+(?:\.\d+)?\|>", text))
    for i in range(0, len(token_matches) - 1, 2):
        start_spans.append(token_matches[i].span())
        end_spans.append(token_matches[i + 1].span())

    return start_spans, end_spans


def normalize_emotions_in_text(text):
    if not text:
        return text

    def repl(m):
        return f"[emotion] {normalize_emotion_label(m.group(1))}"

    return re.sub(
        r"\[emotion\]\s*([A-Za-z0-9_+-]+)",
        repl,
        text,
        flags=re.IGNORECASE,
    )


def get_target_text(record):
    """
    Return the target text used for training/evaluation.

    Supports:
    - final_target_text
    - target_text
    - pseudo_target
    - text

    Also checks event-level fields because your MELD row stores text/pseudo_target
    inside the event as well as target_text at the record level.
    """
    for key in ["final_target_text", "target_text", "pseudo_target", "text"]:
        value = record.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()

    events = record.get("events", [])

    for e in events:
        if not isinstance(e, dict):
            continue

        for key in ["final_target_text", "target_text", "pseudo_target", "text"]:
            value = e.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()

    return ""


def get_gold_emotions(record):
    """Return all gold emotion labels in target order.

    For normal single-utterance rows this returns one label.
    For concatenated rows it returns one label per segment, e.g.
        ["neutral", "anger", "sadness"]
    Fallbacks support records that store source_emotions or event-level emotions.
    """
    target = get_target_text(record)
    emotions = extract_emotions_from_text(target)
    emotions = [e for e in emotions if e != "unknown"]

    if emotions:
        return emotions

    source_emotions = record.get("source_emotions")
    if isinstance(source_emotions, list):
        emotions = [normalize_emotion_label(e) for e in source_emotions]
        emotions = [e for e in emotions if e != "unknown"]
        if emotions:
            return emotions

    if record.get("emotion") is not None:
        em = normalize_emotion_label(record.get("emotion"))
        if em != "unknown":
            return [em]

    events = record.get("events", [])
    emotions = []
    for e in events:
        if isinstance(e, dict) and e.get("emotion") is not None:
            em = normalize_emotion_label(e.get("emotion"))
            if em != "unknown":
                emotions.append(em)

    return emotions


def keep_sample(record):
    bad_consistency = {"inconsistent", "unclear"}
    bad_emotions = {"unknown", "xxx", "oth", "other", None}

    values = []
    values.append(record.get("emotion_tone_consistency"))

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

        em = normalize_emotion_label(e.get("emotion"))
        if em in bad_emotions:
            return False

    return True


def keep_eval_sample(record):
    """
    Evaluation requires:
    - at least one valid gold emotion
    - at least one gold timestamp span

    Concatenated rows are valid when they contain multiple [emotion] labels and
    multiple timestamp spans in the same target_text.
    """
    bad_emotions = {"unknown", "xxx", "oth", "other", None}

    gold_emotions = get_gold_emotions(record)

    if not gold_emotions or all(em in bad_emotions for em in gold_emotions):
        return False

    gold_spans = get_gold_spans(record)

    if len(gold_spans) == 0:
        return False

    return True


# ============================================================
# Timestamp tokens and timestamp metrics
# ============================================================

def make_timestamp_tokens(max_time=30.0, step=0.25):
    return [f"<|{i * step:.2f}|>" for i in range(int(max_time / step) + 1)]


def quantize_timestamps(text, max_time=30.0, step=0.25):
    if not text:
        return text

    def repl(m):
        t = float(m.group(1))
        t = max(0.0, min(t, max_time))
        q = round(t / step) * step
        q = max(0.0, min(q, max_time))
        return f"<|{q:.2f}|>"

    return re.sub(r"<\|(\d+(?:\.\d+)?)\|>", repl, text)


def shift_timestamp_tokens(text, shift_sec, max_time=30.0, step=0.25):
    if not text:
        return text

    def repl(m):
        t = float(m.group(1))
        t = t + shift_sec
        t = max(0.0, min(t, max_time))
        q = round(t / step) * step
        q = max(0.0, min(q, max_time))
        return f"<|{q:.2f}|>"

    return re.sub(r"<\|(\d+(?:\.\d+)?)\|>", repl, text)


def parse_ts_token(token):
    m = re.match(r"<\|(\d+(?:\.\d+)?)\|>", token)

    if not m:
        return None

    return float(m.group(1))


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

    for m in pattern.finditer(text):
        start = float(m.group(1))
        end = float(m.group(2))
        spans.append((start, end))

    if spans:
        return spans

    tokens = re.findall(r"<\|\d+(?:\.\d+)?\|>", text)
    values = [parse_ts_token(t) for t in tokens]
    values = [v for v in values if v is not None]

    if len(values) < 2:
        return []

    fallback_spans = []

    for i in range(0, len(values) - 1, 2):
        start = values[i]
        end = values[i + 1]
        fallback_spans.append((start, end))

    return fallback_spans


def get_gold_spans(record):
    """
    Prefer timestamps from target text.

    For your MELD example, this correctly returns:
        [(0.00, 0.50)]

    instead of falling back to:
        start=0.0, end=0.504
    """
    target = get_target_text(record)
    spans = extract_timestamp_spans(target)

    if spans:
        return spans

    spans = []

    for e in record.get("events", []):
        if not isinstance(e, dict):
            continue

        start = e.get("start")
        end = e.get("end")

        if start is None:
            start = e.get("start_sec")
        if end is None:
            end = e.get("end_sec")

        if start is None or end is None:
            continue

        try:
            spans.append((float(start), float(end)))
        except Exception:
            continue

    return spans


def precision_recall_f1_from_counts(tp, fp, fn):
    """Return precision, recall, and F1 from non-negative counts."""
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
    """Convert a parsed span to floats; return None if it is unusable."""
    if span is None or len(span) != 2:
        return None

    try:
        start = float(span[0])
        end = float(span[1])
    except Exception:
        return None

    if not np.isfinite(start) or not np.isfinite(end):
        return None
    if end <= start:
        return None

    return (start, end)


def build_segments(emotions, spans):
    """Pair ordered emotion labels and spans without silently dropping extras.

    The returned list length is max(number of emotions, number of spans). A
    missing emotion becomes ``unknown`` and a missing/invalid span becomes None.
    This lets extra malformed output segments be penalized by segment precision.
    """
    emotions = list(emotions or [])
    spans = list(spans or [])
    n = max(len(emotions), len(spans))

    segments = []
    for i in range(n):
        emotion = (
            normalize_emotion_label(emotions[i])
            if i < len(emotions)
            else "unknown"
        )
        span = clean_span(spans[i]) if i < len(spans) else None
        segments.append({
            "index": i,
            "emotion": emotion,
            "span": span,
        })

    return segments


def span_overlap_and_iou(span_a, span_b):
    a_start, a_end = span_a
    b_start, b_end = span_b

    overlap = max(0.0, min(a_end, b_end) - max(a_start, b_start))
    union = max(a_end, b_end) - min(a_start, b_start)
    iou = overlap / union if union > 0 else 0.0
    return overlap, iou


def effective_span_tolerance(gold_span, nominal_tolerance):
    """Adaptive boundary tolerance for one gold segment.

    effective tolerance = min(
        nominal tolerance,
        max(one timestamp step, 25% of gold duration),
    )
    """
    gold_start, gold_end = gold_span
    duration = max(0.0, float(gold_end) - float(gold_start))
    duration_based = SPAN_TOLERANCE_MAX_FRACTION * duration
    return min(
        float(nominal_tolerance),
        max(float(SPAN_TOLERANCE_MIN_SEC), duration_based),
    )


def match_segments_by_time(gold_segments, pred_segments):
    """Gold-anchored, monotonic, one-to-one maximum-overlap matching.

    Matching is based only on timestamps, never emotion labels. A predicted
    segment is eligible for a gold segment only when their intersection has
    positive duration. Dynamic programming selects a chronological one-to-one
    assignment that maximizes the total duration of gold spans covered by the
    selected predictions.

    Tie-breaking is deterministic:
      1) larger total intersection duration
      2) more matched gold spans
      3) larger total IoU
      4) smaller total start/end boundary error

    Predicted segments that are not selected are intentionally excluded from
    the primary emotion, duration, and span metrics. They are returned through
    per-sample diagnostics as unmatched predictions so noisy, incompletely
    annotated audio does not create false penalties.

    Returns pairs of original segment indices: [(gold_idx, pred_idx), ...].
    """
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

    memo = {}

    def better(a, b):
        # total_overlap, num_matches, total_iou, total_boundary_error, pairs
        if abs(a[0] - b[0]) > 1e-12:
            return a if a[0] > b[0] else b
        if a[1] != b[1]:
            return a if a[1] > b[1] else b
        if abs(a[2] - b[2]) > 1e-12:
            return a if a[2] > b[2] else b
        if abs(a[3] - b[3]) > 1e-12:
            return a if a[3] < b[3] else b
        return a

    def solve(gold_pos, pred_pos):
        key = (gold_pos, pred_pos)
        if key in memo:
            return memo[key]

        if gold_pos >= len(gold_entries) or pred_pos >= len(pred_entries):
            result = (0.0, 0, 0.0, 0.0, ())
            memo[key] = result
            return result

        best = solve(gold_pos + 1, pred_pos)
        best = better(best, solve(gold_pos, pred_pos + 1))

        gold_idx, gold_span = gold_entries[gold_pos]
        pred_idx, pred_span = pred_entries[pred_pos]

        overlap, iou = span_overlap_and_iou(gold_span, pred_span)
        start_error = abs(pred_span[0] - gold_span[0])
        end_error = abs(pred_span[1] - gold_span[1])

        if overlap > 0.0:
            (
                next_overlap,
                next_matches,
                next_iou,
                next_boundary_error,
                next_pairs,
            ) = solve(
                gold_pos + 1,
                pred_pos + 1,
            )
            matched = (
                next_overlap + overlap,
                next_matches + 1,
                next_iou + iou,
                next_boundary_error + start_error + end_error,
                ((gold_idx, pred_idx),) + next_pairs,
            )
            best = better(best, matched)

        memo[key] = best
        return best

    return list(solve(0, 0)[4])


def frame_label_sets(segments, frame_step=0.25, max_time=30.0, is_gold=False):
    """Map each 0.25-second frame to the set of active emotion labels."""
    frame_step = float(frame_step)
    max_time = float(max_time)
    max_frames = int(np.ceil(max_time / frame_step))
    frame_to_labels = defaultdict(set)

    for segment in segments:
        span = segment.get("span")
        if span is None:
            continue

        start = max(0.0, min(float(span[0]), max_time))
        end = max(0.0, min(float(span[1]), max_time))
        if end <= start:
            continue

        emotion = normalize_emotion_label(segment.get("emotion"))
        if emotion == "unknown":
            if is_gold:
                # Evaluation gold is filtered before this point, but do not create
                # an artificial gold class if malformed data slips through.
                continue
            emotion = "__invalid_or_missing_emotion__"

        first_frame = max(0, int(np.floor(start / frame_step + 1e-9)))
        end_frame_exclusive = min(
            max_frames,
            int(np.ceil(end / frame_step - 1e-9)),
        )

        for frame_idx in range(first_frame, end_frame_exclusive):
            frame_to_labels[frame_idx].add(emotion)

    return frame_to_labels


def framewise_duration_counts(
    gold_segments,
    pred_segments,
    frame_step=0.25,
    max_time=30.0,
):
    """Framewise emotion-duration TP/FP/FN using label sets per frame."""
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

    tp = 0
    fp = 0
    fn = 0

    all_frame_indices = set(gold_frames) | set(pred_frames)
    for frame_idx in all_frame_indices:
        gold_labels = gold_frames.get(frame_idx, set())
        pred_labels = pred_frames.get(frame_idx, set())

        tp += len(gold_labels & pred_labels)
        fp += len(pred_labels - gold_labels)
        fn += len(gold_labels - pred_labels)

    return {"tp": tp, "fp": fp, "fn": fn}


def span_detection_counts(
    gold_segments,
    pred_segments,
    matched_pairs,
    nominal_tolerance,
    raw_gold_span_count,
    evaluated_pred_span_count,
):
    """Count correct spans after gold-anchored prediction selection."""
    gold_by_index = {segment["index"]: segment for segment in gold_segments}
    pred_by_index = {segment["index"]: segment for segment in pred_segments}

    correct = 0
    for gold_idx, pred_idx in matched_pairs:
        gold_span = gold_by_index[gold_idx].get("span")
        pred_span = pred_by_index[pred_idx].get("span")
        if gold_span is None or pred_span is None:
            continue

        tolerance = effective_span_tolerance(gold_span, nominal_tolerance)
        start_ok = abs(pred_span[0] - gold_span[0]) <= tolerance
        end_ok = abs(pred_span[1] - gold_span[1]) <= tolerance
        correct += int(start_ok and end_ok)

    return {
        "correct": int(correct),
        "gold": int(raw_gold_span_count),
        "pred": int(evaluated_pred_span_count),
    }


def evaluation_metrics_for_sample(
    gold_emotions,
    gold_spans,
    pred_emotions,
    pred_spans,
    frame_step=0.25,
    max_time=30.0,
):
    """Compute only the agreed single-span or multi-span evaluation metrics."""
    gold_emotions = [
        normalize_emotion_label(emotion)
        for emotion in (gold_emotions or [])
    ]
    pred_emotions = [
        normalize_emotion_label(emotion)
        for emotion in (pred_emotions or [])
    ]
    gold_spans = list(gold_spans or [])
    pred_spans = list(pred_spans or [])

    gold_segments = build_segments(gold_emotions, gold_spans)
    pred_segments = build_segments(pred_emotions, pred_spans)
    matched_pairs = match_segments_by_time(gold_segments, pred_segments)

    selected_pred_indices = {
        pred_idx
        for _, pred_idx in matched_pairs
    }
    selected_pred_segments = [
        segment
        for segment in pred_segments
        if segment["index"] in selected_pred_indices
    ]
    unmatched_pred_segment_indices = [
        segment["index"]
        for segment in pred_segments
        if segment["index"] not in selected_pred_indices
    ]

    # Only the prediction selected by maximum temporal overlap for each gold
    # span contributes to the primary metrics. The selected prediction keeps
    # its original boundaries; it is never cropped to the gold interval.
    duration_counts = framewise_duration_counts(
        gold_segments,
        selected_pred_segments,
        frame_step=frame_step,
        max_time=max_time,
    )
    duration_precision, duration_recall, duration_f1 = precision_recall_f1_from_counts(
        duration_counts["tp"],
        duration_counts["fp"],
        duration_counts["fn"],
    )

    span_metrics = {}
    for nominal_tolerance in SPAN_EVAL_TOLERANCES:
        counts = span_detection_counts(
            gold_segments=gold_segments,
            pred_segments=pred_segments,
            matched_pairs=matched_pairs,
            nominal_tolerance=nominal_tolerance,
            raw_gold_span_count=len(gold_spans),
            evaluated_pred_span_count=len(selected_pred_segments),
        )
        precision, recall, f1 = precision_recall_f1_from_counts(
            counts["correct"],
            counts["pred"] - counts["correct"],
            counts["gold"] - counts["correct"],
        )
        key = f"{nominal_tolerance:.2f}"
        span_metrics[key] = {
            **counts,
            "precision": precision,
            "recall": recall,
            "f1": f1,
        }

    is_single_span = len(gold_spans) == 1
    output = {
        "sample_type": "single_span" if is_single_span else "multi_span",
        "matching_policy": "gold_anchored_maximum_overlap",
        "matched_segment_pairs": matched_pairs,
        "selected_pred_segment_indices": sorted(selected_pred_indices),
        "unmatched_pred_segment_indices": unmatched_pred_segment_indices,
        "total_predicted_segments": len(pred_segments),
        "selected_predicted_segments": len(selected_pred_segments),
        "unmatched_predicted_segments": len(unmatched_pred_segment_indices),
        "duration_tp": duration_counts["tp"],
        "duration_fp": duration_counts["fp"],
        "duration_fn": duration_counts["fn"],
        "duration_precision": duration_precision,
        "duration_recall": duration_recall,
        "duration_f1": duration_f1,
        "span_metrics": span_metrics,
    }

    if is_single_span:
        gold_emotion = gold_emotions[0] if gold_emotions else "unknown"
        matched_pred_idx = next(
            (
                pred_idx
                for gold_idx, pred_idx in matched_pairs
                if gold_idx == 0
            ),
            None,
        )
        primary_prediction = (
            pred_segments[matched_pred_idx]["emotion"]
            if matched_pred_idx is not None
            else "unknown"
        )
        emotion_correct = int(primary_prediction == gold_emotion)
        output.update({
            "gold_emotion": gold_emotion,
            "primary_pred_emotion": primary_prediction,
            "emotion_correct": emotion_correct,
            # Retain the existing output key for compatibility. Under the new
            # gold-anchored policy, only the maximum-overlap prediction is
            # eligible, so hit accuracy equals primary emotion accuracy.
            "emotion_hit_correct": emotion_correct,
        })
    else:
        gold_by_index = {segment["index"]: segment for segment in gold_segments}
        pred_by_index = {segment["index"]: segment for segment in pred_segments}

        emotion_tp = 0
        for gold_idx, pred_idx in matched_pairs:
            gold_emotion = gold_by_index[gold_idx]["emotion"]
            pred_emotion = pred_by_index[pred_idx]["emotion"]
            emotion_tp += int(
                gold_emotion != "unknown"
                and gold_emotion == pred_emotion
            )

        emotion_gold = len(gold_segments)
        # Unmatched predictions are reported separately but are not false
        # positives in the gold-anchored primary emotion metric.
        emotion_pred = len(selected_pred_segments)
        emotion_precision, emotion_recall, emotion_f1 = precision_recall_f1_from_counts(
            emotion_tp,
            emotion_pred - emotion_tp,
            emotion_gold - emotion_tp,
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


def eval_metadata_without_audio(dataset, index):
    """Read gold metadata without loading audio, used when generation fails."""
    try:
        if hasattr(dataset, "samples"):
            sample = dataset.samples[index]
            return {
                "id": sample.get("id", str(index)),
                "dataset": sample.get("dataset", getattr(dataset, "name", "eval")),
                "gold_text": sample.get("gold_text", ""),
                "gold_emotions": sample.get("gold_emotions") or [],
                "gold_spans": sample.get("gold_spans") or [],
            }

        if hasattr(dataset, "indices") and hasattr(dataset, "train_dataset"):
            source_idx = dataset.indices[index]
            sample = dataset.train_dataset.samples[source_idx]
            gold_text = sample.get("final_target_text", "")
            record = {"final_target_text": gold_text}
            return {
                "id": sample.get("id", str(index)),
                "dataset": sample.get("dataset", getattr(dataset, "name", "eval")),
                "gold_text": gold_text,
                "gold_emotions": get_gold_emotions(record),
                "gold_spans": get_gold_spans(record),
            }
    except Exception:
        pass

    return {
        "id": str(index),
        "dataset": getattr(dataset, "name", "eval"),
        "gold_text": "",
        "gold_emotions": [],
        "gold_spans": [],
    }


def count_target_segments(text):
    """Estimate the number of output segments in a gold/predicted target."""
    if not text:
        return 1

    return max(
        1,
        len(re.findall(r"\[speech\]", text, flags=re.IGNORECASE)),
        len(re.findall(r"\[emotion\]", text, flags=re.IGNORECASE)),
        len(extract_timestamp_spans(text)),
    )


def scaled_max_new_tokens_for_target(base_max_new_tokens, target_text=None, cap=None):
    """Increase generation length for concatenated targets without changing prompts."""
    if not AUTO_SCALE_MAX_NEW_TOKENS_FOR_CONCAT:
        return base_max_new_tokens

    n_segments = count_target_segments(target_text)
    scaled = max(base_max_new_tokens, n_segments * GEN_TOKENS_PER_TARGET_SEGMENT)

    if cap is not None:
        scaled = min(scaled, cap)

    return int(scaled)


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


def make_pad_audio(duration_sec, sr=16000, mode="silence", noise_std=0.003):
    n = int(round(duration_sec * sr))

    if n <= 0:
        return np.zeros(0, dtype=np.float32)

    if mode == "noise":
        return np.random.normal(
            loc=0.0,
            scale=noise_std,
            size=n,
        ).astype(np.float32)

    return np.zeros(n, dtype=np.float32)


def add_random_start_end_padding(
    audio,
    final_target_text,
    sr=16000,
    max_seconds=30.0,
    pad_min=0.5,
    pad_max=2.0,
    pad_modes=("silence", "noise"),
    noise_std=0.003,
):
    audio = np.asarray(audio, dtype=np.float32)

    # Concatenated examples can already be close to MAX_SECONDS.
    # Do not add padding that would force truncation and make target timestamps
    # describe audio that has been cut off.
    max_len = int(sr * max_seconds)
    if len(audio) >= max_len:
        return audio[:max_len], final_target_text

    available_sec = max(0.0, (max_len - len(audio)) / float(sr))
    if available_sec <= 1.0 / float(sr):
        return audio, final_target_text

    if available_sec >= 2.0 * pad_min:
        start_upper = min(pad_max, available_sec - pad_min)
        start_pad_sec = random.uniform(pad_min, max(pad_min, start_upper))

        remaining_after_start = max(0.0, available_sec - start_pad_sec)
        end_upper = min(pad_max, remaining_after_start)
        if end_upper >= pad_min:
            end_pad_sec = random.uniform(pad_min, end_upper)
        else:
            end_pad_sec = random.uniform(0.0, end_upper) if end_upper > 0 else 0.0
    else:
        # Too little remaining room for normal per-edge minimums. Split a small
        # safe amount across the two edges instead of truncating the utterance.
        total_pad_sec = random.uniform(0.0, available_sec)
        start_pad_sec = random.uniform(0.0, total_pad_sec)
        end_pad_sec = max(0.0, total_pad_sec - start_pad_sec)

    start_mode = random.choice(pad_modes)
    end_mode = random.choice(pad_modes)

    start_pad = make_pad_audio(
        start_pad_sec,
        sr=sr,
        mode=start_mode,
        noise_std=noise_std,
    )

    end_pad = make_pad_audio(
        end_pad_sec,
        sr=sr,
        mode=end_mode,
        noise_std=noise_std,
    )

    augmented_audio = np.concatenate(
        [start_pad, audio, end_pad],
        axis=0,
    ).astype(np.float32)

    if len(augmented_audio) > max_len:
        # Numerical/sample-rounding safety only; this should rarely happen.
        augmented_audio = augmented_audio[:max_len]

    shifted_target = shift_timestamp_tokens(
        final_target_text,
        shift_sec=start_pad_sec,
        max_time=max_seconds,
        step=TIMESTAMP_STEP,
    )

    return augmented_audio, shifted_target


def resolve_media_path(record, audio_root, video_root):
    """
    Chooses the audio/video file for training/evaluation.

    For timestamp evaluation, the audio should match the target timeline.
    Your MELD row has:
        target_timeline = cropped_audio
        audio_path_used_for_target = meld_devset/hybrid_cleaned_speech/...
        audio_path = meld_devset/hybrid_cleaned_speech/...

    So this function will correctly choose audio_path first.
    """
    audio_root = Path(audio_root)
    video_root = Path(video_root)

    # Highest priority: explicit target audio path if present.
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

    for key in audio_fields:
        if record.get(key):
            p = Path(record[key])

            if p.is_absolute():
                return p, "audio"

            return audio_root / p, "audio"

    for key in video_fields:
        if record.get(key):
            p = Path(record[key])

            if p.is_absolute():
                return p, "video"

            return video_root / p, "video"

    events = record.get("events", [])

    for e in events:
        if not isinstance(e, dict):
            continue

        for key in audio_fields:
            if e.get(key):
                p = Path(e[key])

                if p.is_absolute():
                    return p, "audio"

                return audio_root / p, "audio"

        for key in video_fields:
            if e.get(key):
                p = Path(e[key])

                if p.is_absolute():
                    return p, "video"

                return video_root / p, "video"

    return None, None


# ============================================================
# Training dataset
# ============================================================

class AudioJsonlDataset(Dataset):
    def __init__(
        self,
        config_path,
        sr=16000,
        max_seconds=30.0,
        cache_dir=CACHE_AUDIO_DIR,
        augment_edge_audio=True,
        single_span_dataset_warmup_epochs=0.0,
    ):
        self.sr = sr
        self.max_seconds = max_seconds
        self.cache_dir = Path(cache_dir)
        self.augment_edge_audio = augment_edge_audio
        self.single_span_dataset_warmup_epochs = max(0.0, float(single_span_dataset_warmup_epochs))
        self.current_epoch = 0.0
        self.samples = []

        with open(config_path, "r", encoding="utf-8") as f:
            dataset_configs = json.load(f)

        for cfg in dataset_configs:
            name = cfg["name"]
            jsonl_path = Path(cfg["jsonl_path"])
            audio_root = Path(cfg["audio_root"]) if cfg.get("audio_root") else jsonl_path.parent
            video_root = Path(cfg["video_root"]) if cfg.get("video_root") else jsonl_path.parent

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
                        max_time=max_seconds,
                        step=TIMESTAMP_STEP,
                    )

                    # The dataset curriculum is based on the number of gold
                    # timestamp spans. This directly supports one-, two-, three-,
                    # and four-span concatenated examples.
                    num_spans = len(extract_timestamp_spans(target))
                    if num_spans <= 0:
                        num_spans = count_target_segments(target)

                    media_path, media_type = resolve_media_path(
                        record=r,
                        audio_root=audio_root,
                        video_root=video_root,
                    )

                    if media_path is None:
                        continue

                    self.samples.append({
                        "id": r.get("id", media_path.stem),
                        "dataset": r.get("dataset", name),
                        "media_path": str(media_path),
                        "media_type": media_type,
                        "final_target_text": target,
                        "num_spans": int(num_spans),
                    })

        self.single_span_indices = [
            i for i, s in enumerate(self.samples)
            if int(s.get("num_spans", 0)) == 1
        ]

        span_hist = defaultdict(int)
        for s in self.samples:
            span_hist[int(s.get("num_spans", 0))] += 1

        print(f"Loaded {len(self.samples)} training samples.")
        print(f"Training span-count histogram: {dict(sorted(span_hist.items()))}")
        print(
            "Single-span dataset warmup: "
            f"epochs={self.single_span_dataset_warmup_epochs}, "
            f"single_span_samples={len(self.single_span_indices)}, "
            f"full_mixture_samples={len(self.samples)}"
        )

        if self.single_span_dataset_warmup_epochs > 0.0 and not self.single_span_indices:
            print(
                "[WARN] SINGLE_SPAN_DATASET_WARMUP_EPOCHS > 0, but no single-span "
                "training samples were found. Dataset warmup will fall back to the full mixture."
            )

    def set_epoch(self, epoch):
        try:
            self.current_epoch = float(epoch) if epoch is not None else 0.0
        except Exception:
            self.current_epoch = 0.0

    def using_single_span_dataset_warmup(self):
        return (
            self.single_span_dataset_warmup_epochs > 0.0
            and self.current_epoch < self.single_span_dataset_warmup_epochs
            and len(self.single_span_indices) > 0
        )

    def _resolve_sample_index(self, idx):
        if self.using_single_span_dataset_warmup():
            return self.single_span_indices[idx % len(self.single_span_indices)]
        return idx

    def __len__(self):
        # Keep the length fixed to the full mixture size. During single-span
        # warmup, indices are remapped to the single-span subset, so the number
        # of optimizer steps per epoch and LR schedule remain stable.
        return len(self.samples)

    def _get_audio_path(self, sample):
        path = Path(sample["media_path"])

        if sample["media_type"] == "audio":
            return path

        safe_id = str(sample["id"]).replace("/", "_")
        wav_path = self.cache_dir / sample["dataset"] / f"{safe_id}.wav"
        return extract_audio(path, wav_path, sr=self.sr)

    def __getitem__(self, idx):
        sample = self.samples[self._resolve_sample_index(idx)]
        audio_path = self._get_audio_path(sample)

        audio = load_audio(
            audio_path,
            sr=self.sr,
            max_seconds=self.max_seconds,
        )

        final_target_text = sample["final_target_text"]

        if self.augment_edge_audio:
            audio, final_target_text = add_random_start_end_padding(
                audio=audio,
                final_target_text=final_target_text,
                sr=self.sr,
                max_seconds=self.max_seconds,
                pad_min=PAD_MIN_SECONDS,
                pad_max=PAD_MAX_SECONDS,
                pad_modes=PAD_MODES,
                noise_std=NOISE_STD,
            )

        return {
            "audio": audio,
            "final_target_text": final_target_text,
        }


class SingleSpanTrainEvalDataset(Dataset):
    """Eval-style view over single-span training samples.

    This is used only for periodic generation monitoring on the training set.
    It intentionally does not apply random edge augmentation, so predictions are
    saved against the stable, unshifted gold target text just like devset eval.
    """

    def __init__(
        self,
        train_dataset,
        name="single-span-train",
        max_samples=None,
    ):
        self.train_dataset = train_dataset
        self.name = name

        indices = list(getattr(train_dataset, "single_span_indices", []))
        if max_samples is not None:
            indices = indices[:max(0, int(max_samples))]

        self.indices = indices

        print(
            f"[{self.name}] Loaded {len(self.indices)} single-span training samples "
            f"for periodic generation eval."
        )

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        source_idx = self.indices[idx]
        sample = self.train_dataset.samples[source_idx]
        audio_path = self.train_dataset._get_audio_path(sample)

        audio = load_audio(
            audio_path,
            sr=self.train_dataset.sr,
            max_seconds=self.train_dataset.max_seconds,
        )

        gold_text = sample["final_target_text"]
        record_for_gold = {"final_target_text": gold_text}

        return {
            "id": sample.get("id", Path(sample["media_path"]).stem),
            "dataset": sample.get("dataset", self.name),
            "gold_text": gold_text,
            "gold_emotions": get_gold_emotions(record_for_gold),
            "gold_spans": get_gold_spans(record_for_gold),
            "audio": audio,
        }


# ============================================================
# Eval safety helpers
# ============================================================

def safe_name_for_file(name):
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(name)).strip("_") or "dataset"


def warn_or_raise(message, strict=False):
    if strict:
        raise RuntimeError(message)
    print(f"[WARN] {message}")


def is_fatal_eval_exception(exc):
    msg = str(exc).lower()
    fatal_terms = [
        "out of memory",
        "hip out of memory",
        "cuda out of memory",
        "nccl",
        "rccl",
        "collective",
        "distributed",
    ]
    return any(term in msg for term in fatal_terms)


# ============================================================
# Generic JSONL devset for MELD and IEMOCAP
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
        cache_dir=CACHE_EVAL_AUDIO_DIR,
        strict_config=STRICT_EVAL_CONFIG,
        skip_bad_samples=SKIP_BAD_EVAL_SAMPLES,
    ):
        self.name = name
        self.jsonl_path = Path(jsonl_path)
        self.audio_root = Path(audio_root) if audio_root else self.jsonl_path.parent
        self.video_root = Path(video_root) if video_root else self.jsonl_path.parent
        self.sr = sr
        self.max_seconds = max_seconds
        self.cache_dir = Path(cache_dir)
        self.samples = []

        skipped = defaultdict(int)
        warned_missing_media = 0
        warned_bad_line = 0

        if not self.jsonl_path.exists():
            warn_or_raise(
                f"[{self.name}] Eval JSONL does not exist: {self.jsonl_path}",
                strict=strict_config,
            )
            return

        with self.jsonl_path.open("r", encoding="utf-8") as f:
            for line_idx, line in enumerate(f, start=1):
                if not line.strip():
                    continue

                try:
                    record = json.loads(line)
                except Exception as e:
                    skipped["bad_json"] += 1
                    if warned_bad_line < 5:
                        print(f"[WARN] [{self.name}] Bad JSON at line {line_idx}: {e}")
                        warned_bad_line += 1
                    if not skip_bad_samples:
                        raise
                    continue

                try:
                    if not keep_eval_sample(record):
                        skipped["invalid_gold"] += 1
                        continue

                    media_path, media_type = resolve_media_path(
                        record=record,
                        audio_root=self.audio_root,
                        video_root=self.video_root,
                    )

                    if media_path is None:
                        skipped["missing_media_field"] += 1
                        continue

                    media_path = Path(media_path)
                    if not media_path.exists():
                        skipped["missing_media_file"] += 1
                        if warned_missing_media < 10:
                            print(f"[WARN] [{self.name}] Missing eval media file: {media_path}")
                            warned_missing_media += 1
                        continue

                    gold_text = get_target_text(record)
                    if not gold_text:
                        skipped["empty_gold_text"] += 1
                        continue

                    gold_text = normalize_emotions_in_text(gold_text)
                    gold_text = quantize_timestamps(
                        gold_text,
                        max_time=max_seconds,
                        step=TIMESTAMP_STEP,
                    )

                    record_for_gold = dict(record)
                    record_for_gold["final_target_text"] = gold_text

                    self.samples.append({
                        "id": record.get("id", media_path.stem),
                        "dataset": record.get("dataset", name),
                        "media_path": str(media_path),
                        "media_type": media_type,
                        "gold_text": gold_text,
                        "gold_emotions": get_gold_emotions(record_for_gold),
                        "gold_spans": get_gold_spans(record_for_gold),
                    })

                except Exception as e:
                    skipped["other_load_error"] += 1
                    print(f"[WARN] [{self.name}] Skipping eval line {line_idx} due to error: {repr(e)}")
                    if not skip_bad_samples:
                        raise
                    continue

        print(f"[{self.name}] Loaded {len(self.samples)} eval samples.")
        if skipped:
            print(f"[{self.name}] Skipped eval samples: {dict(skipped)}")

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


def load_eval_datasets(
    config_path,
    sr=16000,
    max_seconds=30.0,
    cache_dir="./cached_eval_audio",
    strict_config=STRICT_EVAL_CONFIG,
    skip_bad_samples=SKIP_BAD_EVAL_SAMPLES,
):
    config_path = Path(config_path)

    if not config_path.exists():
        warn_or_raise(
            f"Eval config does not exist: {config_path}. Devset evaluation will be skipped.",
            strict=strict_config,
        )
        return []

    with config_path.open("r", encoding="utf-8") as f:
        dataset_configs = json.load(f)

    if not isinstance(dataset_configs, list):
        warn_or_raise(
            f"Eval config must be a list of dataset configs, got {type(dataset_configs).__name__}.",
            strict=strict_config,
        )
        return []

    datasets = []

    for cfg_idx, cfg in enumerate(dataset_configs):
        if not isinstance(cfg, dict):
            warn_or_raise(
                f"Eval config item {cfg_idx} is not an object/dict; skipping it.",
                strict=strict_config,
            )
            continue

        if "name" not in cfg or "jsonl_path" not in cfg:
            warn_or_raise(
                f"Eval config item {cfg_idx} must contain at least 'name' and 'jsonl_path'; skipping it. Item={cfg}",
                strict=strict_config,
            )
            continue

        ds = AudioJsonlEvalDataset(
            name=cfg["name"],
            jsonl_path=cfg["jsonl_path"],
            audio_root=cfg.get("audio_root"),
            video_root=cfg.get("video_root"),
            sr=sr,
            max_seconds=max_seconds,
            cache_dir=cache_dir,
            strict_config=strict_config,
            skip_bad_samples=skip_bad_samples,
        )

        if len(ds) == 0:
            warn_or_raise(
                f"Eval dataset '{cfg['name']}' loaded 0 valid samples; skipping callback for this dataset.",
                strict=False,
            )
            continue

        datasets.append(ds)

    return datasets


# ============================================================
# Collator
# ============================================================

class QwenAudioCollator:
    def __init__(self, processor, sr=16000):
        self.processor = processor
        self.sr = sr

        timestamp_tokens = make_timestamp_tokens(
            max_time=MAX_SECONDS,
            step=TIMESTAMP_STEP,
        )
        timestamp_ids = self.processor.tokenizer.convert_tokens_to_ids(timestamp_tokens)
        if not isinstance(timestamp_ids, list):
            timestamp_ids = [timestamp_ids]

        self.timestamp_id_to_value = {}
        for token, tid in zip(timestamp_tokens, timestamp_ids):
            if tid is None:
                continue
            tid = int(tid)
            if tid < 0:
                continue
            value = parse_ts_token(token)
            if value is None:
                continue
            self.timestamp_id_to_value[tid] = float(value)

        # The auxiliary emotion objective is a classification CE over the valid
        # emotion candidates, using the first tokenizer token of each label.
        # Tokenize in the same "[emotion] label" context used by the targets so
        # leading-space tokenization is handled correctly.
        self.emotion_label_to_first_token_id = {}
        for label in EMOTION_AUXILIARY_LABELS:
            probe_text = f"[emotion] {label}"
            label_start = len("[emotion] ")
            encoding = self.processor.tokenizer(
                probe_text,
                add_special_tokens=False,
                return_offsets_mapping=True,
            )
            offsets = encoding.get("offset_mapping")
            token_ids = encoding["input_ids"]

            if offsets is None or len(offsets) != len(token_ids):
                raise ValueError(
                    "Restricted emotion loss requires tokenizer offset mappings."
                )

            label_token_positions = [
                token_idx
                for token_idx, (start, end) in enumerate(offsets)
                if end > label_start and start < len(probe_text)
            ]
            if not label_token_positions:
                raise ValueError(
                    f"Could not tokenize auxiliary emotion label: {label!r}."
                )

            self.emotion_label_to_first_token_id[label] = int(
                token_ids[label_token_positions[0]]
            )

        token_id_to_labels = defaultdict(list)
        for label, token_id in self.emotion_label_to_first_token_id.items():
            token_id_to_labels[token_id].append(label)

        collisions = {
            token_id: labels
            for token_id, labels in token_id_to_labels.items()
            if len(labels) > 1
        }
        if collisions:
            raise ValueError(
                "Restricted first-token emotion loss cannot distinguish labels "
                f"that share a first token ID: {collisions}."
            )

        self.emotion_first_token_ids = tuple(
            self.emotion_label_to_first_token_id[label]
            for label in EMOTION_AUXILIARY_LABELS
        )
        self.emotion_first_token_id_set = set(self.emotion_first_token_ids)

        self.system_prompt = (
            "You are an affective audio expert in emotion recognition.\n\n"
            "Guidelines:\n"
            "- Focus only on the audio.\n"
            "- Infer tone and speech before emotion.\n"
            "- Describe tone using audible cues such as pitch, loudness, speaking rate, "
            "pauses, hesitation, tension, shakiness, breathiness, emphasis, sighing, "
            "confidence, uncertainty, or sarcasm when clearly supported.\n"
            "- Use the acoustic evidence to support the emotion label.\n"
            "- Do not invent details that are not supported by the audio.\n"
            "- Use timestamp tokens exactly as provided.\n"
            "- Follow the requested output format exactly."
        )

        self.user_prompt = (
            "Analyze the input audio and generate one structured annotation for emotion recognition.\n\n"
            "First determine the speaker’s vocal tone and delivery from the audio, "
            "then output the final emotion label.\n\n"
            "Output exactly in this format:\n"
            "[speech] <speakerX>: \"transcript\" from <|0.00|>s to <|0.25|>s, "
            "[tone] tone description, [emotion] emotion label.\n\n"
            "Requirements:\n"
            "- Use valid timestamp tokens such as <|0.00|>, <|0.25|>, <|0.50|>, and so on.\n"
            "- The emotion label must be the final affective interpretation of the audio."
        )

    def _char_span_to_token_mask(
        self,
        offsets,
        text,
        char_start,
        char_end,
        seq_len,
    ):
        """
        Convert a rendered-text character span to tokenizer-only positions.

        The normal path reuses the one offset mapping already calculated for the
        sample. Prefix tokenization is retained only as a compatibility fallback
        for tokenizers that do not provide offsets.
        """
        mask = torch.zeros(seq_len, dtype=torch.bool)

        if char_start is None or char_end is None or char_end <= char_start:
            return mask

        if offsets is not None:
            for token_idx, (start, end) in enumerate(offsets):
                if token_idx >= seq_len:
                    break

                if end > char_start and start < char_end:
                    mask[token_idx] = True
            return mask

        # Fallback: map span boundaries by tokenized prefix lengths.
        try:
            start_ids = self.processor.tokenizer(
                text[:char_start],
                add_special_tokens=False,
            )["input_ids"]
            end_ids = self.processor.tokenizer(
                text[:char_end],
                add_special_tokens=False,
            )["input_ids"]

            start_idx = min(len(start_ids), seq_len)
            end_idx = min(len(end_ids), seq_len)

            if end_idx > start_idx:
                mask[start_idx:end_idx] = True
        except Exception:
            pass

        return mask

    @staticmethod
    def _align_unexpanded_to_processed(
        unexpanded_ids,
        processed_ids,
        processed_positions,
        audio_token_id,
    ):
        """
        Map tokenizer-only positions to the processor's final input positions.

        Qwen2AudioProcessor can replace one <|AUDIO|> placeholder with many
        consecutive audio-token IDs. All text tokens retain their order, so the
        only permitted difference is repetition of that audio token.
        """
        mapping = {}
        source_idx = 0
        processed_idx = 0

        while source_idx < len(unexpanded_ids):
            if processed_idx >= len(processed_ids):
                raise ValueError(
                    "Processed input ended before the tokenizer-only sequence "
                    "could be aligned."
                )

            source_id = int(unexpanded_ids[source_idx])
            processed_id = int(processed_ids[processed_idx])

            if source_id != processed_id:
                raise ValueError(
                    "Tokenizer-only and processor input IDs differ outside the "
                    f"audio expansion at source index {source_idx}: "
                    f"{source_id} != {processed_id}."
                )

            mapping[source_idx] = int(processed_positions[processed_idx])

            if audio_token_id is not None and source_id == audio_token_id:
                # One tokenizer placeholder may become a run of audio tokens.
                while (
                    processed_idx + 1 < len(processed_ids)
                    and int(processed_ids[processed_idx + 1]) == audio_token_id
                ):
                    processed_idx += 1

            source_idx += 1
            processed_idx += 1

        if processed_idx != len(processed_ids):
            raise ValueError(
                "Processed input contains unmatched tokens after aligning the "
                "tokenizer-only sequence."
            )

        return mapping

    def build_prompt_only(self):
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

    def __call__(self, batch):
        texts = []
        audios = []
        target_texts = []

        for ex in batch:
            conversation = self.build_prompt_only() + [
                {
                    "role": "assistant",
                    "content": [{"type": "text", "text": ex["final_target_text"]}],
                }
            ]

            text = self.processor.apply_chat_template(
                conversation,
                add_generation_prompt=False,
                tokenize=False,
            )

            texts.append(text)
            audios.append(ex["audio"])
            target_texts.append(ex["final_target_text"])

        batch = self.processor(
            text=texts,
            audio=audios,
            sampling_rate=self.sr,
            padding=True,
            return_tensors="pt",
        )

        labels = batch["input_ids"].clone()
        attention_mask = batch.get("attention_mask")

        if attention_mask is not None:
            labels[attention_mask == 0] = -100
        elif self.processor.tokenizer.pad_token_id is not None:
            labels[labels == self.processor.tokenizer.pad_token_id] = -100

        audio_token_id = self.processor.tokenizer.convert_tokens_to_ids("<|AUDIO|>")
        if audio_token_id is not None:
            audio_token_id = int(audio_token_id)

        token_position_maps = []
        unexpanded_lengths = []
        unexpanded_offsets = []
        assistant_starts = []
        target_starts = []

        for i, text in enumerate(texts):
            target_start = text.rfind(target_texts[i])
            if target_start < 0:
                raise ValueError("Could not locate target text in rendered conversation.")
            target_end = target_start + len(target_texts[i])

            offsets = None
            try:
                unexpanded_encoding = self.processor.tokenizer(
                    text,
                    add_special_tokens=False,
                    return_offsets_mapping=True,
                )
                unexpanded_ids = unexpanded_encoding["input_ids"]
                offsets = unexpanded_encoding.get("offset_mapping")
                if offsets is None or len(offsets) != len(unexpanded_ids):
                    offsets = None
            except Exception:
                unexpanded_encoding = self.processor.tokenizer(
                    text,
                    add_special_tokens=False,
                )
                unexpanded_ids = unexpanded_encoding["input_ids"]

            if offsets is not None:
                target_token_indices = [
                    token_idx
                    for token_idx, (start, end) in enumerate(offsets)
                    if end > start and end > target_start and start < target_end
                ]
                if not target_token_indices:
                    raise ValueError(
                        "Could not derive the assistant-target boundary from "
                        "the tokenizer offset mapping."
                    )
                assistant_source_idx = target_token_indices[0]
            else:
                prefix_ids = self.processor.tokenizer(
                    text[:target_start],
                    add_special_tokens=False,
                )["input_ids"]
                prefix_len = len(prefix_ids)
                if unexpanded_ids[:prefix_len] != prefix_ids:
                    raise ValueError(
                        "Assistant-prefix tokenization is not a prefix of the "
                        "full rendered conversation."
                    )
                assistant_source_idx = prefix_len

            if (
                assistant_source_idx < 0
                or assistant_source_idx >= len(unexpanded_ids)
            ):
                raise ValueError("Invalid assistant-target token boundary.")

            if attention_mask is None:
                valid_positions = torch.arange(
                    batch["input_ids"].shape[1],
                    device=batch["input_ids"].device,
                )
            else:
                valid_positions = torch.nonzero(
                    attention_mask[i].bool(),
                    as_tuple=False,
                ).squeeze(-1)

            processed_ids = batch["input_ids"][i, valid_positions].tolist()
            mapping = self._align_unexpanded_to_processed(
                unexpanded_ids=unexpanded_ids,
                processed_ids=processed_ids,
                processed_positions=valid_positions.tolist(),
                audio_token_id=audio_token_id,
            )

            assistant_start = mapping[assistant_source_idx]
            labels[i, :assistant_start] = -100

            token_position_maps.append(mapping)
            unexpanded_lengths.append(len(unexpanded_ids))
            unexpanded_offsets.append(offsets)
            assistant_starts.append(assistant_start)
            target_starts.append(target_start)

        # Auxiliary timestamp target masks. Start and end timestamp tokens are
        # separated so their CE terms can be weighted independently. This still
        # supports one, two, three, or four spans because every parsed span
        # contributes one start-token mask and one end-token mask.
        start_timestamp_label_mask = torch.zeros_like(labels, dtype=torch.bool)
        end_timestamp_label_mask = torch.zeros_like(labels, dtype=torch.bool)

        # Auxiliary emotion target mask: select only the first tokenizer token
        # of every ground-truth emotion label after each [emotion] marker.
        # Remaining emotion subtokens are still supervised by the normal SFT loss.
        emotion_label_mask = torch.zeros_like(labels, dtype=torch.bool)

        # Source-token groups used only by the final-layer attention diagnostic.
        # Speech means the quoted transcript text, while tone means the
        # description between [tone] and [emotion]. Structural markers,
        # speaker labels, timestamps, and prompt examples are excluded.
        if audio_token_id is None:
            audio_source_mask = torch.zeros_like(labels, dtype=torch.bool)
        else:
            audio_source_mask = batch["input_ids"].eq(audio_token_id)
        if attention_mask is not None:
            audio_source_mask &= attention_mask.bool()

        speech_source_mask = torch.zeros_like(labels, dtype=torch.bool)
        tone_source_mask = torch.zeros_like(labels, dtype=torch.bool)

        for i, (rendered_text, target_text, target_start) in enumerate(
            zip(texts, target_texts, target_starts)
        ):
            mapping = token_position_maps[i]
            unexpanded_len = unexpanded_lengths[i]
            offsets = unexpanded_offsets[i]

            def map_unexpanded_mask(unexpanded_mask):
                processed_mask = torch.zeros_like(labels[i], dtype=torch.bool)
                for source_idx in torch.nonzero(
                    unexpanded_mask,
                    as_tuple=False,
                ).squeeze(-1).tolist():
                    processed_idx = mapping.get(int(source_idx))
                    if processed_idx is None:
                        raise ValueError(
                            f"Missing processed position for token index {source_idx}."
                        )
                    processed_mask[processed_idx] = True
                return processed_mask

            for span_start, span_end in find_speech_token_char_spans(target_text):
                unexpanded_mask = self._char_span_to_token_mask(
                    offsets=offsets,
                    text=rendered_text,
                    char_start=target_start + span_start,
                    char_end=target_start + span_end,
                    seq_len=unexpanded_len,
                )
                speech_source_mask[i] |= map_unexpanded_mask(unexpanded_mask)

            for span_start, span_end in find_tone_token_char_spans(target_text):
                unexpanded_mask = self._char_span_to_token_mask(
                    offsets=offsets,
                    text=rendered_text,
                    char_start=target_start + span_start,
                    char_end=target_start + span_end,
                    seq_len=unexpanded_len,
                )
                tone_source_mask[i] |= map_unexpanded_mask(unexpanded_mask)

            start_ts_spans, end_ts_spans = find_timestamp_start_end_char_spans(target_text)

            for span_start, span_end in start_ts_spans:
                char_start = target_start + span_start
                char_end = target_start + span_end
                unexpanded_mask = self._char_span_to_token_mask(
                    offsets=offsets,
                    text=rendered_text,
                    char_start=char_start,
                    char_end=char_end,
                    seq_len=unexpanded_len,
                )
                start_timestamp_label_mask[i] |= map_unexpanded_mask(unexpanded_mask)

            for span_start, span_end in end_ts_spans:
                char_start = target_start + span_start
                char_end = target_start + span_end
                unexpanded_mask = self._char_span_to_token_mask(
                    offsets=offsets,
                    text=rendered_text,
                    char_start=char_start,
                    char_end=char_end,
                    seq_len=unexpanded_len,
                )
                end_timestamp_label_mask[i] |= map_unexpanded_mask(unexpanded_mask)

            emotion_spans = find_emotion_label_char_spans(target_text)
            for span_start, span_end in emotion_spans:
                char_start = target_start + span_start
                char_end = target_start + span_end
                unexpanded_mask = self._char_span_to_token_mask(
                    offsets=offsets,
                    text=rendered_text,
                    char_start=char_start,
                    char_end=char_end,
                    seq_len=unexpanded_len,
                )
                processed_emotion_mask = map_unexpanded_mask(unexpanded_mask)
                emotion_token_positions = torch.nonzero(
                    processed_emotion_mask,
                    as_tuple=False,
                ).squeeze(-1)

                if emotion_token_positions.numel() == 0:
                    raise ValueError(
                        "Could not align the first token of an emotion label."
                    )

                first_emotion_position = int(emotion_token_positions[0].item())
                first_emotion_token_id = int(
                    batch["input_ids"][i, first_emotion_position].item()
                )
                if first_emotion_token_id not in self.emotion_first_token_id_set:
                    emotion_label = target_text[span_start:span_end]
                    raise ValueError(
                        "Emotion first token is not in the restricted emotion "
                        f"candidate set: label={emotion_label!r}, "
                        f"token_id={first_emotion_token_id}."
                    )

                emotion_label_mask[i, first_emotion_position] = True

            expected_timestamps = len(start_ts_spans)
            actual_start_timestamps = int(start_timestamp_label_mask[i].sum().item())
            actual_end_timestamps = int(end_timestamp_label_mask[i].sum().item())

            if (
                actual_start_timestamps != expected_timestamps
                or actual_end_timestamps != expected_timestamps
            ):
                raise ValueError(
                    "Timestamp auxiliary-mask alignment failed: "
                    f"expected {expected_timestamps} start/end tokens, got "
                    f"{actual_start_timestamps}/{actual_end_timestamps}."
                )

            expected_emotion_tokens = len(emotion_spans)
            actual_emotion_tokens = int(emotion_label_mask[i].sum().item())

            if actual_emotion_tokens != expected_emotion_tokens:
                raise ValueError(
                    "Emotion first-token mask alignment failed: "
                    f"expected {expected_emotion_tokens} emotion tokens, "
                    f"got {actual_emotion_tokens}."
                )

            if (
                start_timestamp_label_mask[i, :assistant_starts[i]].any()
                or end_timestamp_label_mask[i, :assistant_starts[i]].any()
                or emotion_label_mask[i, :assistant_starts[i]].any()
                or speech_source_mask[i, :assistant_starts[i]].any()
                or tone_source_mask[i, :assistant_starts[i]].any()
            ):
                raise ValueError("An assistant-target mask points into the prompt.")

            if (speech_source_mask[i] & tone_source_mask[i]).any():
                raise ValueError("Speech and tone source masks overlap.")

        start_timestamp_label_mask = start_timestamp_label_mask & (labels != -100)
        end_timestamp_label_mask = end_timestamp_label_mask & (labels != -100)
        emotion_label_mask = emotion_label_mask & (labels != -100)
        speech_source_mask &= labels != -100
        tone_source_mask &= labels != -100

        batch["labels"] = labels
        batch["start_timestamp_label_mask"] = start_timestamp_label_mask
        batch["end_timestamp_label_mask"] = end_timestamp_label_mask
        batch["emotion_label_mask"] = emotion_label_mask
        batch["audio_source_mask"] = audio_source_mask
        batch["speech_source_mask"] = speech_source_mask
        batch["tone_source_mask"] = tone_source_mask

        return batch


# ============================================================
# Distributed helpers
# ============================================================

def is_distributed():
    return torch.distributed.is_available() and torch.distributed.is_initialized()


def distributed_barrier():
    if is_distributed():
        torch.distributed.barrier()


def get_distributed_rank():
    if is_distributed():
        return torch.distributed.get_rank()
    return int(os.environ.get("RANK", "0"))


def get_distributed_world_size():
    if is_distributed():
        return torch.distributed.get_world_size()
    return int(os.environ.get("WORLD_SIZE", "1"))


def gather_object_from_all_ranks(obj):
    if not is_distributed():
        return [obj]
    gathered = [None for _ in range(torch.distributed.get_world_size())]
    torch.distributed.all_gather_object(gathered, obj)
    return gathered


def unwrap_model_for_generation(model):
    # DDP/FSDP wrappers do not always expose .generate directly.
    return model.module if hasattr(model, "module") else model


def get_model_device(model):
    try:
        return next(model.parameters()).device
    except StopIteration:
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def clear_gpu_cache():
    """Release cached GPU memory between eval generation calls.

    On ROCm, PyTorch still exposes this through torch.cuda.*.
    This does not reduce model memory, but it can reduce fragmentation after generation.
    """
    if torch.cuda.is_available():
        try:
            torch.cuda.empty_cache()
        except Exception as e:
            print(f"[WARN] torch.cuda.empty_cache() failed: {repr(e)}")


def weighted_available_metric(summary, single_key, multi_key):
    """Combine single- and multi-span metrics by their sample counts."""
    weighted_sum = 0.0
    total_weight = 0.0

    single_value = summary.get(single_key)
    single_weight = float(summary.get("single_span_num_samples", 0) or 0)
    if single_value is not None and single_weight > 0:
        weighted_sum += float(single_value) * single_weight
        total_weight += single_weight

    multi_value = summary.get(multi_key)
    multi_weight = float(summary.get("multi_span_num_samples", 0) or 0)
    if multi_value is not None and multi_weight > 0:
        weighted_sum += float(multi_value) * multi_weight
        total_weight += multi_weight

    if total_weight <= 0:
        return None
    return weighted_sum / total_weight


def metric_value_from_summary(summary, metric_name):
    """Return the scalar value used to select the best checkpoint."""
    if metric_name == "combined_emotion_duration_f1":
        emotion_value = weighted_available_metric(
            summary,
            single_key="single_span_emotion_accuracy",
            multi_key="multi_span_emotion_segment_f1",
        )
        duration_value = weighted_available_metric(
            summary,
            single_key="single_span_duration_f1",
            multi_key="multi_span_duration_f1",
        )

        available = [
            value
            for value in (emotion_value, duration_value)
            if value is not None
        ]
        if not available:
            return None
        return sum(available) / len(available)

    value = summary.get(metric_name)
    if value is None:
        return None

    try:
        return float(value)
    except Exception:
        return None


def aggregate_best_metric(all_summaries, metric_name):
    """Aggregate a chosen metric across eval datasets, weighted by sample count."""
    weighted_sum = 0.0
    total_weight = 0.0

    for summary in all_summaries:
        value = metric_value_from_summary(summary, metric_name)
        if value is None:
            continue

        weight = float(max(summary.get("num_samples", 1), 1))
        weighted_sum += value * weight
        total_weight += weight

    if total_weight <= 0.0:
        return None

    return weighted_sum / total_weight


def aggregate_single_span_emotion_classification(
    all_summaries,
    step,
    scope_name,
):
    """Pool per-class single-span counts across every summary.

    Precision and recall are calculated from pooled TP/prediction/support
    counts, not by averaging dataset-level percentages. This gives each
    single-span example equal weight regardless of which eval dataset contains
    it.
    """
    totals = {
        label: {
            "true_positive": 0,
            "predicted": 0,
            "support": 0,
        }
        for label in EMOTION_AUXILIARY_LABELS
    }
    contributing_datasets = 0

    for summary in all_summaries:
        if int(summary.get("single_span_num_samples", 0) or 0) > 0:
            contributing_datasets += 1

        dataset_counts = summary.get(
            "single_span_emotion_per_class_counts",
            {},
        )
        for label, counts in dataset_counts.items():
            if label not in totals:
                totals[label] = {
                    "true_positive": 0,
                    "predicted": 0,
                    "support": 0,
                }
            totals[label]["true_positive"] += int(
                counts.get("true_positive", 0) or 0
            )
            totals[label]["predicted"] += int(
                counts.get("predicted", 0) or 0
            )
            totals[label]["support"] += int(
                counts.get("support", 0) or 0
            )

    per_emotion = {}
    observed_precisions = []
    observed_recalls = []
    total_true_positive = 0
    total_support = 0

    output_labels = sorted(
        label
        for label, counts in totals.items()
        if (
            label in EMOTION_AUXILIARY_LABELS
            or counts["support"] > 0
        )
    )

    for label in output_labels:
        true_positive = totals[label]["true_positive"]
        predicted = totals[label]["predicted"]
        support = totals[label]["support"]
        false_positive = max(0, predicted - true_positive)
        false_negative = max(0, support - true_positive)

        precision = (
            true_positive / predicted
            if predicted > 0
            else 0.0
        )
        recall = (
            true_positive / support
            if support > 0
            else 0.0
        )

        per_emotion[label] = {
            "precision": precision,
            "recall": recall,
            "support": support,
            "true_positive": true_positive,
            "false_positive": false_positive,
            "false_negative": false_negative,
            "predicted": predicted,
        }

        if support > 0:
            observed_precisions.append(precision)
            observed_recalls.append(recall)
            total_true_positive += true_positive
            total_support += support

    return {
        "scope": scope_name,
        "step": int(step),
        "num_contributing_datasets": contributing_datasets,
        "total_support": total_support,
        "accuracy": (
            total_true_positive / total_support
            if total_support > 0
            else 0.0
        ),
        "macro_precision": (
            sum(observed_precisions) / len(observed_precisions)
            if observed_precisions
            else 0.0
        ),
        "macro_recall": (
            sum(observed_recalls) / len(observed_recalls)
            if observed_recalls
            else 0.0
        ),
        "per_emotion": per_emotion,
    }


def is_better_metric(new_value, best_value, mode="max", min_delta=0.0):
    """Return True if new_value improves over best_value."""
    if best_value is None:
        return True

    if mode == "min":
        return new_value < best_value - min_delta

    return new_value > best_value + min_delta


def save_best_checkpoint(model, processor, best_dir, metadata):
    """Save the current model/adapter and processor as the best checkpoint."""
    best_dir = Path(best_dir)
    best_dir.mkdir(parents=True, exist_ok=True)

    model_to_save = unwrap_model_for_generation(model)
    model_to_save.save_pretrained(best_dir)
    processor.save_pretrained(best_dir)

    metadata_path = best_dir / "best_checkpoint_metrics.json"
    with metadata_path.open("w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)


def load_existing_best_metric(best_dir, metric_name):
    """Allow resumed runs to keep comparing against an existing best checkpoint."""
    metadata_path = Path(best_dir) / "best_checkpoint_metrics.json"
    if not metadata_path.exists():
        return None, None

    try:
        with metadata_path.open("r", encoding="utf-8") as f:
            metadata = json.load(f)
    except Exception as e:
        print(f"[WARN] Could not read existing best-checkpoint metadata: {repr(e)}")
        return None, None

    if metadata.get("metric") != metric_name:
        return None, None

    value = metadata.get("metric_value")
    step = metadata.get("step")

    try:
        value = float(value)
    except Exception:
        return None, None

    return value, step


# ============================================================
# Teacher-forced evaluation loss helpers
# ============================================================

TEACHER_FORCED_EVAL_COUNT_KEYS = (
    "num_samples",
    "sft_ce_sum",
    "sft_tokens",
    "emotion_restricted_ce_sum",
    "emotion_full_vocab_ce_sum",
    "emotion_tokens",
    "emotion_samples",
    "emotion_restricted_correct",
    "emotion_global_correct",
    "emotion_candidate_probability_mass_sum",
    "emotion_global_prediction_is_candidate",
)


def empty_teacher_forced_eval_counts():
    return {
        key: 0.0
        for key in TEACHER_FORCED_EVAL_COUNT_KEYS
    }


def add_teacher_forced_eval_counts(target, values):
    if not values:
        return
    for key in TEACHER_FORCED_EVAL_COUNT_KEYS:
        target[key] += float(values.get(key, 0.0) or 0.0)


def summarize_teacher_forced_eval_counts(counts):
    """Convert additive teacher-forced counts into interpretable metrics."""
    sft_tokens = float(counts.get("sft_tokens", 0.0) or 0.0)
    emotion_tokens = float(counts.get("emotion_tokens", 0.0) or 0.0)
    emotion_samples = float(counts.get("emotion_samples", 0.0) or 0.0)

    return {
        "num_samples": int(counts.get("num_samples", 0.0) or 0.0),
        "sft_ce_per_token": (
            float(counts.get("sft_ce_sum", 0.0)) / sft_tokens
            if sft_tokens > 0.0
            else 0.0
        ),
        # Direct comparison with train/emotion_ce_per_span.
        "emotion_restricted_ce_per_span": (
            float(counts.get("emotion_restricted_ce_sum", 0.0))
            / emotion_tokens
            if emotion_tokens > 0.0
            else 0.0
        ),
        # Direct comparison with the span-summed train/emotion_ce.
        "emotion_restricted_span_sum_loss": (
            float(counts.get("emotion_restricted_ce_sum", 0.0))
            / emotion_samples
            if emotion_samples > 0.0
            else 0.0
        ),
        "emotion_full_vocab_ce_per_span": (
            float(counts.get("emotion_full_vocab_ce_sum", 0.0))
            / emotion_tokens
            if emotion_tokens > 0.0
            else 0.0
        ),
        "emotion_restricted_accuracy": (
            float(counts.get("emotion_restricted_correct", 0.0))
            / emotion_tokens
            if emotion_tokens > 0.0
            else 0.0
        ),
        "emotion_global_accuracy": (
            float(counts.get("emotion_global_correct", 0.0))
            / emotion_tokens
            if emotion_tokens > 0.0
            else 0.0
        ),
        "emotion_candidate_probability_mass": (
            float(
                counts.get(
                    "emotion_candidate_probability_mass_sum",
                    0.0,
                )
            )
            / emotion_tokens
            if emotion_tokens > 0.0
            else 0.0
        ),
        "emotion_global_top1_is_candidate_rate": (
            float(
                counts.get(
                    "emotion_global_prediction_is_candidate",
                    0.0,
                )
            )
            / emotion_tokens
            if emotion_tokens > 0.0
            else 0.0
        ),
        "sft_tokens": int(sft_tokens),
        "emotion_tokens": int(emotion_tokens),
        "emotion_samples": int(emotion_samples),
    }


@torch.no_grad()
def compute_teacher_forced_eval_counts(
    model,
    collator,
    audio,
    gold_text,
):
    """Compute detached CE statistics using the gold assistant sequence.

    The restricted emotion calculation is identical to the training candidate
    softmax, but all metrics here are evaluation-only and never affect
    gradients or checkpoint selection.
    """
    prepared = collator([
        {
            "audio": audio,
            "final_target_text": gold_text,
        }
    ])

    labels = prepared.pop("labels")
    prepared.pop("start_timestamp_label_mask", None)
    prepared.pop("end_timestamp_label_mask", None)
    emotion_label_mask = prepared.pop("emotion_label_mask", None)
    prepared.pop("audio_source_mask", None)
    prepared.pop("speech_source_mask", None)
    prepared.pop("tone_source_mask", None)

    eval_model = unwrap_model_for_generation(model)
    device = get_model_device(eval_model)
    model_inputs = {
        key: value.to(device) if hasattr(value, "to") else value
        for key, value in prepared.items()
    }
    labels = labels.to(device)
    if emotion_label_mask is not None:
        emotion_label_mask = emotion_label_mask.to(device)

    outputs = eval_model(**model_inputs)
    shift_logits = outputs.logits[..., :-1, :].contiguous()
    shift_labels = labels[..., 1:].contiguous()

    token_ce = F.cross_entropy(
        shift_logits.reshape(-1, shift_logits.size(-1)),
        shift_labels.reshape(-1),
        reduction="none",
        ignore_index=-100,
    ).view_as(shift_labels)
    valid_sft_mask = shift_labels != -100
    sft_tokens = int(valid_sft_mask.sum().detach().cpu().item())
    sft_ce_sum = (
        float(token_ce[valid_sft_mask].detach().float().sum().cpu())
        if sft_tokens > 0
        else 0.0
    )

    if emotion_label_mask is None:
        shifted_emotion_mask = torch.zeros_like(
            shift_labels,
            dtype=torch.bool,
        )
    else:
        shifted_emotion_mask = (
            emotion_label_mask[..., 1:].contiguous().bool()
            & (shift_labels != -100)
        )

    emotion_tokens = int(
        shifted_emotion_mask.sum().detach().cpu().item()
    )
    emotion_samples = int(
        shifted_emotion_mask.any(dim=-1).sum().detach().cpu().item()
    )

    counts = {
        "num_samples": 1.0,
        "sft_ce_sum": sft_ce_sum,
        "sft_tokens": float(sft_tokens),
        "emotion_restricted_ce_sum": 0.0,
        "emotion_full_vocab_ce_sum": 0.0,
        "emotion_tokens": float(emotion_tokens),
        "emotion_samples": float(emotion_samples),
        "emotion_restricted_correct": 0.0,
        "emotion_global_correct": 0.0,
        "emotion_candidate_probability_mass_sum": 0.0,
        "emotion_global_prediction_is_candidate": 0.0,
    }

    if emotion_tokens == 0:
        return counts

    candidate_token_ids = torch.tensor(
        collator.emotion_first_token_ids,
        device=shift_logits.device,
        dtype=torch.long,
    )
    full_emotion_logits = shift_logits[shifted_emotion_mask].float()
    gold_token_ids = shift_labels[shifted_emotion_mask]
    candidate_logits = full_emotion_logits.index_select(
        dim=-1,
        index=candidate_token_ids,
    )
    gold_candidate_matches = (
        gold_token_ids.unsqueeze(-1)
        == candidate_token_ids.unsqueeze(0)
    )

    if (gold_candidate_matches.sum(dim=-1) != 1).any():
        invalid_ids = torch.unique(
            gold_token_ids[
                gold_candidate_matches.sum(dim=-1) != 1
            ]
        ).tolist()
        raise ValueError(
            "Teacher-forced eval emotion mask points outside the restricted "
            f"candidate set: {invalid_ids}."
        )

    gold_candidate_indices = gold_candidate_matches.to(
        dtype=torch.long
    ).argmax(dim=-1)
    restricted_ce = F.cross_entropy(
        candidate_logits,
        gold_candidate_indices,
        reduction="none",
    )
    full_vocab_ce = F.cross_entropy(
        full_emotion_logits,
        gold_token_ids,
        reduction="none",
    )

    restricted_predictions = candidate_logits.argmax(dim=-1)
    global_predictions = full_emotion_logits.argmax(dim=-1)
    global_prediction_is_candidate = (
        global_predictions.unsqueeze(-1)
        == candidate_token_ids.unsqueeze(0)
    ).any(dim=-1)
    log_candidate_probability_mass = (
        torch.logsumexp(candidate_logits, dim=-1)
        - torch.logsumexp(full_emotion_logits, dim=-1)
    )
    candidate_probability_mass = torch.exp(
        torch.clamp(log_candidate_probability_mass, max=0.0)
    ).clamp(min=0.0, max=1.0)

    counts.update({
        "emotion_restricted_ce_sum": float(
            restricted_ce.detach().sum().cpu()
        ),
        "emotion_full_vocab_ce_sum": float(
            full_vocab_ce.detach().sum().cpu()
        ),
        "emotion_restricted_correct": float(
            (
                restricted_predictions == gold_candidate_indices
            ).sum().detach().cpu()
        ),
        "emotion_global_correct": float(
            (
                global_predictions == gold_token_ids
            ).sum().detach().cpu()
        ),
        "emotion_candidate_probability_mass_sum": float(
            candidate_probability_mass.detach().sum().cpu()
        ),
        "emotion_global_prediction_is_candidate": float(
            global_prediction_is_candidate.sum().detach().cpu()
        ),
    })
    return counts


# ============================================================
# Generation helper
# ============================================================

@torch.no_grad()
def generate_prediction(
    model,
    processor,
    collator,
    audio,
    sr=16000,
    max_new_tokens=200,
):
    text = processor.apply_chat_template(
        collator.build_prompt_only(),
        add_generation_prompt=True,
        tokenize=False,
    )

    inputs = processor(
        text=text,
        audio=[audio],
        sampling_rate=sr,
        return_tensors="pt",
        padding=True,
    )

    gen_model = unwrap_model_for_generation(model)
    device = get_model_device(gen_model)

    inputs = {
        k: v.to(device) if hasattr(v, "to") else v
        for k, v in inputs.items()
    }

    input_len = inputs["input_ids"].shape[1]

    output_ids = gen_model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=False,
    )

    # Important:
    # Decode only new generated tokens.
    # If you decode the full sequence, the prompt example timestamps
    # <|0.00|> and <|0.25|> can pollute timestamp parsing.
    gen_ids = output_ids[:, input_len:]

    pred = processor.batch_decode(
        gen_ids,
        skip_special_tokens=False,
    )[0]

    return pred.strip()


class JsonlEmotionTimestampEvalCallback(TrainerCallback):
    """Generation-based JSONL devset evaluation that is safe for DDP/LUMI.

    Important design choice:
    - All ranks participate in evaluation.
    - Each rank evaluates only indices where i % world_size == rank.
    - When enabled, each example receives one teacher-forced forward pass for
      CE diagnostics in addition to autoregressive generation.
    - At the end of each dataset, ranks briefly all_gather Python objects.
    - Only rank 0 writes prediction/summary files and logs W&B metrics.

    This avoids the unsafe pattern where rank 0 spends a long time generating
    while every other rank sits in a barrier and can hit a process-group timeout.
    """

    def __init__(
        self,
        processor,
        eval_datasets,
        collator,
        every_n_steps=500,
        max_samples_per_dataset=None,
        max_new_tokens=200,
        max_new_tokens_cap=None,
        sr=16000,
        output_dir="./eval_outputs",
        print_first=3,
        run_initial_eval=True,
        save_best_checkpoint=None,
        aggregate_log_prefix="all_single_span_eval",
        log_teacher_forced_ce=LOG_EVAL_TEACHER_FORCED_CE,
        log_per_emotion_metrics=True,
    ):
        self.processor = processor
        self.eval_datasets = eval_datasets
        self.collator = collator
        self.every_n_steps = every_n_steps
        self.max_samples_per_dataset = max_samples_per_dataset
        self.max_new_tokens = max_new_tokens
        self.max_new_tokens_cap = max_new_tokens_cap
        self.sr = sr
        self.output_dir = Path(output_dir)
        self.print_first = print_first
        self.run_initial_eval = run_initial_eval
        self.aggregate_log_prefix = safe_name_for_file(
            aggregate_log_prefix
        )
        self.log_teacher_forced_ce = bool(log_teacher_forced_ce)
        self.log_per_emotion_metrics = bool(log_per_emotion_metrics)

        self.save_best_checkpoint = SAVE_BEST_CHECKPOINT if save_best_checkpoint is None else bool(save_best_checkpoint)
        self.best_checkpoint_dir = None
        self.best_checkpoint_metric = None
        self.best_checkpoint_mode = None
        self.best_checkpoint_min_delta = 0.0
        self.best_metric_value = None
        self.best_metric_step = None

        if self.save_best_checkpoint:
            self.best_checkpoint_dir = Path(BEST_CHECKPOINT_DIR)
            self.best_checkpoint_metric = BEST_CHECKPOINT_METRIC
            self.best_checkpoint_mode = BEST_CHECKPOINT_MODE
            self.best_checkpoint_min_delta = BEST_CHECKPOINT_MIN_DELTA
            self.best_metric_value, self.best_metric_step = load_existing_best_metric(
                self.best_checkpoint_dir,
                self.best_checkpoint_metric,
            )

            if self.best_checkpoint_mode not in {"max", "min"}:
                print(
                    f"[WARN] Invalid BEST_CHECKPOINT_MODE={self.best_checkpoint_mode!r}; "
                    "falling back to 'max'."
                )
                self.best_checkpoint_mode = "max"

    def _maybe_save_best_checkpoint(self, state, model, all_summaries):
        if not self.save_best_checkpoint:
            return

        current_value = aggregate_best_metric(
            all_summaries,
            self.best_checkpoint_metric,
        )

        if current_value is None:
            print(
                f"[WARN] Could not compute best-checkpoint metric "
                f"{self.best_checkpoint_metric!r}; best checkpoint not updated."
            )
            return

        if not is_better_metric(
            new_value=current_value,
            best_value=self.best_metric_value,
            mode=self.best_checkpoint_mode,
            min_delta=self.best_checkpoint_min_delta,
        ):
            print(
                f"Best checkpoint unchanged: "
                f"{self.best_checkpoint_metric}={current_value:.6f}; "
                f"best={self.best_metric_value:.6f} at step {self.best_metric_step}."
            )
            return

        previous_best = self.best_metric_value
        self.best_metric_value = current_value
        self.best_metric_step = state.global_step

        metadata = {
            "step": state.global_step,
            "metric": self.best_checkpoint_metric,
            "metric_value": current_value,
            "previous_best": previous_best,
            "mode": self.best_checkpoint_mode,
            "min_delta": self.best_checkpoint_min_delta,
            "summaries": all_summaries,
        }

        print("\n" + "*" * 80)
        print(
            f"New best checkpoint at step {state.global_step}: "
            f"{self.best_checkpoint_metric}={current_value:.6f}"
        )
        print(f"Saving best checkpoint to: {self.best_checkpoint_dir}")
        print("*" * 80)

        save_best_checkpoint(
            model=model,
            processor=self.processor,
            best_dir=self.best_checkpoint_dir,
            metadata=metadata,
        )

    def _num_eval_items(self, dataset):
        if self.max_samples_per_dataset is None:
            return len(dataset)
        return min(max(0, int(self.max_samples_per_dataset)), len(dataset))

    def _local_eval_records(self, dataset, model, n, rank, world_size):
        records = []

        # Shard by modulo so every rank gets approximately the same number of
        # generation calls. This keeps the final all_gather wait short.
        for i in range(rank, n, world_size):
            metadata = eval_metadata_without_audio(dataset, i)
            pred_text = ""
            eval_error = None
            teacher_forced_eval_counts = None
            teacher_forced_eval_error = None
            ex = None

            try:
                ex = dataset[i]
                metadata = {
                    "id": ex["id"],
                    "dataset": ex["dataset"],
                    "gold_text": ex["gold_text"],
                    "gold_emotions": ex.get("gold_emotions") or [],
                    "gold_spans": ex["gold_spans"],
                }
            except Exception as e:
                if is_fatal_eval_exception(e):
                    raise
                eval_error = repr(e)
                print(
                    f"[WARN] rank {rank} [{dataset.name}] eval index {i} "
                    f"could not be loaded and will count as an empty "
                    f"prediction: {eval_error}"
                )

            if ex is not None and self.log_teacher_forced_ce:
                try:
                    teacher_forced_eval_counts = (
                        compute_teacher_forced_eval_counts(
                            model=model,
                            collator=self.collator,
                            audio=ex["audio"],
                            gold_text=metadata["gold_text"],
                        )
                    )
                except Exception as e:
                    if is_fatal_eval_exception(e):
                        raise
                    teacher_forced_eval_error = repr(e)
                    print(
                        f"[WARN] rank {rank} [{dataset.name}] eval index {i} "
                        "teacher-forced CE failed but generation will "
                        f"continue: {teacher_forced_eval_error}"
                    )

            if ex is not None:
                try:
                    sample_max_new_tokens = scaled_max_new_tokens_for_target(
                        base_max_new_tokens=self.max_new_tokens,
                        target_text=metadata["gold_text"],
                        cap=self.max_new_tokens_cap,
                    )

                    pred_text = generate_prediction(
                        model=model,
                        processor=self.processor,
                        collator=self.collator,
                        audio=ex["audio"],
                        sr=self.sr,
                        max_new_tokens=sample_max_new_tokens,
                    )
                except Exception as e:
                    if is_fatal_eval_exception(e):
                        raise
                    eval_error = repr(e)
                    print(
                        f"[WARN] rank {rank} [{dataset.name}] eval index {i} "
                        "generation failed and will count as an empty "
                        f"prediction: {eval_error}"
                    )

            if EMPTY_CACHE_DURING_EVAL:
                clear_gpu_cache()

            gold_emotions = metadata.get("gold_emotions") or []
            gold_spans = metadata.get("gold_spans") or []
            pred_emotions = extract_emotions_from_text(pred_text)
            pred_spans = extract_timestamp_spans(pred_text)

            sample_metrics = evaluation_metrics_for_sample(
                gold_emotions=gold_emotions,
                gold_spans=gold_spans,
                pred_emotions=pred_emotions,
                pred_spans=pred_spans,
                frame_step=EVAL_FRAME_STEP,
                max_time=MAX_SECONDS,
            )

            record = {
                "index": i,
                "rank": rank,
                "id": metadata.get("id", str(i)),
                "dataset": metadata.get("dataset", dataset.name),
                "dataset_name": dataset.name,
                "sample_type": sample_metrics["sample_type"],
                "gold_emotions": gold_emotions,
                "pred_emotions": pred_emotions,
                "gold_spans": gold_spans,
                "pred_spans": pred_spans,
                "matching_policy": sample_metrics["matching_policy"],
                "matched_segment_pairs": sample_metrics["matched_segment_pairs"],
                "selected_pred_segment_indices": sample_metrics[
                    "selected_pred_segment_indices"
                ],
                "unmatched_pred_segment_indices": sample_metrics[
                    "unmatched_pred_segment_indices"
                ],
                "total_predicted_segments": sample_metrics[
                    "total_predicted_segments"
                ],
                "selected_predicted_segments": sample_metrics[
                    "selected_predicted_segments"
                ],
                "unmatched_predicted_segments": sample_metrics[
                    "unmatched_predicted_segments"
                ],
                "duration_tp": sample_metrics["duration_tp"],
                "duration_fp": sample_metrics["duration_fp"],
                "duration_fn": sample_metrics["duration_fn"],
                "duration_precision": sample_metrics["duration_precision"],
                "duration_recall": sample_metrics["duration_recall"],
                "duration_f1": sample_metrics["duration_f1"],
                "span_metrics": sample_metrics["span_metrics"],
                "prediction": pred_text,
                "gold_text": metadata.get("gold_text", ""),
            }

            if sample_metrics["sample_type"] == "single_span":
                record["gold_emotion"] = sample_metrics["gold_emotion"]
                record["primary_pred_emotion"] = sample_metrics[
                    "primary_pred_emotion"
                ]
                record["emotion_accuracy"] = bool(sample_metrics["emotion_correct"])
                record["emotion_hit_accuracy"] = bool(
                    sample_metrics["emotion_hit_correct"]
                )
            else:
                record["emotion_segment_precision"] = sample_metrics[
                    "emotion_segment_precision"
                ]
                record["emotion_segment_recall"] = sample_metrics[
                    "emotion_segment_recall"
                ]
                record["emotion_segment_f1"] = sample_metrics[
                    "emotion_segment_f1"
                ]
                record["emotion_tp"] = sample_metrics["emotion_tp"]
                record["emotion_gold"] = sample_metrics["emotion_gold"]
                record["emotion_pred"] = sample_metrics["emotion_pred"]

            if eval_error is not None:
                record["eval_error"] = eval_error
            if teacher_forced_eval_counts is not None:
                record["teacher_forced_eval_counts"] = (
                    teacher_forced_eval_counts
                )
            if teacher_forced_eval_error is not None:
                record["teacher_forced_eval_error"] = (
                    teacher_forced_eval_error
                )

            records.append(record)

        return records

    def _summarize_records(self, dataset_name, state, records, pred_path):
        """Aggregate the per-sample counts already computed during generation."""
        single = {
            "samples": 0,
            "emotion_correct": 0,
            "emotion_hit_correct": 0,
            "total_predicted_segments": 0,
            "selected_predicted_segments": 0,
            "unmatched_predicted_segments": 0,
            "duration_tp": 0,
            "duration_fp": 0,
            "duration_fn": 0,
            "teacher_forced_counts": empty_teacher_forced_eval_counts(),
            "emotion_per_class_counts": {
                label: {
                    "true_positive": 0,
                    "predicted": 0,
                    "support": 0,
                }
                for label in EMOTION_AUXILIARY_LABELS
            },
            "span": {
                f"{tolerance:.2f}": {"correct": 0, "gold": 0, "pred": 0}
                for tolerance in SPAN_EVAL_TOLERANCES
            },
        }
        multi = {
            "samples": 0,
            "emotion_tp": 0,
            "emotion_gold": 0,
            "emotion_pred": 0,
            "total_predicted_segments": 0,
            "selected_predicted_segments": 0,
            "unmatched_predicted_segments": 0,
            "duration_tp": 0,
            "duration_fp": 0,
            "duration_fn": 0,
            "teacher_forced_counts": empty_teacher_forced_eval_counts(),
            "span": {
                f"{tolerance:.2f}": {"correct": 0, "gold": 0, "pred": 0}
                for tolerance in SPAN_EVAL_TOLERANCES
            },
        }

        eval_errors = 0
        teacher_forced_eval_errors = 0
        all_teacher_forced_counts = empty_teacher_forced_eval_counts()

        for item in records:
            if item.get("eval_error"):
                eval_errors += 1

            target = single if item["sample_type"] == "single_span" else multi
            target["samples"] += 1
            target["duration_tp"] += item["duration_tp"]
            target["duration_fp"] += item["duration_fp"]
            target["duration_fn"] += item["duration_fn"]
            target["total_predicted_segments"] += item[
                "total_predicted_segments"
            ]
            target["selected_predicted_segments"] += item[
                "selected_predicted_segments"
            ]
            target["unmatched_predicted_segments"] += item[
                "unmatched_predicted_segments"
            ]

            teacher_forced_counts = item.get(
                "teacher_forced_eval_counts"
            )
            if self.log_teacher_forced_ce and not teacher_forced_counts:
                teacher_forced_eval_errors += 1
            if teacher_forced_counts:
                add_teacher_forced_eval_counts(
                    target["teacher_forced_counts"],
                    teacher_forced_counts,
                )
                add_teacher_forced_eval_counts(
                    all_teacher_forced_counts,
                    teacher_forced_counts,
                )

            for tolerance_key, counts in item["span_metrics"].items():
                target["span"][tolerance_key]["correct"] += counts["correct"]
                target["span"][tolerance_key]["gold"] += counts["gold"]
                target["span"][tolerance_key]["pred"] += counts["pred"]

            if item["sample_type"] == "single_span":
                single["emotion_correct"] += int(item["emotion_accuracy"])
                single["emotion_hit_correct"] += int(item["emotion_hit_accuracy"])

                gold_emotion = normalize_emotion_label(
                    item.get("gold_emotion")
                )
                pred_emotion = normalize_emotion_label(
                    item.get("primary_pred_emotion")
                )

                # Preserve any valid gold class that is present in evaluation
                # data even if it is not part of the restricted training
                # taxonomy. This keeps "support of each emotion" complete.
                if (
                    gold_emotion not in {"unknown", "other"}
                    and gold_emotion not in single["emotion_per_class_counts"]
                ):
                    single["emotion_per_class_counts"][gold_emotion] = {
                        "true_positive": 0,
                        "predicted": 0,
                        "support": 0,
                    }

                # Retain valid predicted labels in the raw counts even if they
                # are not a gold class in this particular dataset. If another
                # eval dataset uses that label as gold, the pooled precision
                # must include this prediction as a possible false positive.
                if (
                    pred_emotion not in {"unknown", "other"}
                    and pred_emotion not in single["emotion_per_class_counts"]
                ):
                    single["emotion_per_class_counts"][pred_emotion] = {
                        "true_positive": 0,
                        "predicted": 0,
                        "support": 0,
                    }

                if gold_emotion in single["emotion_per_class_counts"]:
                    single["emotion_per_class_counts"][gold_emotion][
                        "support"
                    ] += 1
                if pred_emotion in single["emotion_per_class_counts"]:
                    single["emotion_per_class_counts"][pred_emotion][
                        "predicted"
                    ] += 1
                if (
                    gold_emotion == pred_emotion
                    and gold_emotion in single["emotion_per_class_counts"]
                ):
                    single["emotion_per_class_counts"][gold_emotion][
                        "true_positive"
                    ] += 1
            else:
                multi["emotion_tp"] += item["emotion_tp"]
                multi["emotion_gold"] += item["emotion_gold"]
                multi["emotion_pred"] += item["emotion_pred"]

        total_predicted_segments = (
            single["total_predicted_segments"]
            + multi["total_predicted_segments"]
        )
        selected_predicted_segments = (
            single["selected_predicted_segments"]
            + multi["selected_predicted_segments"]
        )
        unmatched_predicted_segments = (
            single["unmatched_predicted_segments"]
            + multi["unmatched_predicted_segments"]
        )

        summary = {
            "dataset": dataset_name,
            "step": state.global_step,
            "matching_policy": "gold_anchored_maximum_overlap",
            "num_samples": len(records),
            "num_successful_generations": len(records) - eval_errors,
            "eval_errors": eval_errors,
            "teacher_forced_eval_errors": teacher_forced_eval_errors,
            "single_span_num_samples": single["samples"],
            "multi_span_num_samples": multi["samples"],
            "total_predicted_segments": total_predicted_segments,
            "selected_predicted_segments": selected_predicted_segments,
            "unmatched_predicted_segments": unmatched_predicted_segments,
            "unmatched_prediction_rate": (
                unmatched_predicted_segments / total_predicted_segments
                if total_predicted_segments > 0
                else 0.0
            ),
            "predictions_path": str(pred_path),
        }

        if self.log_teacher_forced_ce:
            summary["teacher_forced_eval"] = (
                summarize_teacher_forced_eval_counts(
                    all_teacher_forced_counts
                )
            )
            summary["teacher_forced_eval_counts"] = (
                all_teacher_forced_counts
            )
            summary["single_span_teacher_forced_eval"] = (
                summarize_teacher_forced_eval_counts(
                    single["teacher_forced_counts"]
                )
            )
            summary["single_span_teacher_forced_eval_counts"] = single[
                "teacher_forced_counts"
            ]
            summary["multi_span_teacher_forced_eval"] = (
                summarize_teacher_forced_eval_counts(
                    multi["teacher_forced_counts"]
                )
            )
            summary["multi_span_teacher_forced_eval_counts"] = multi[
                "teacher_forced_counts"
            ]

        if single["samples"] > 0:
            summary["single_span_total_predicted_segments"] = single[
                "total_predicted_segments"
            ]
            summary["single_span_selected_predicted_segments"] = single[
                "selected_predicted_segments"
            ]
            summary["single_span_unmatched_predicted_segments"] = single[
                "unmatched_predicted_segments"
            ]
            summary["single_span_unmatched_prediction_rate"] = (
                single["unmatched_predicted_segments"]
                / single["total_predicted_segments"]
                if single["total_predicted_segments"] > 0
                else 0.0
            )
            summary["single_span_emotion_accuracy"] = (
                single["emotion_correct"] / single["samples"]
            )
            summary["single_span_emotion_hit_accuracy"] = (
                single["emotion_hit_correct"] / single["samples"]
            )
            summary["single_span_emotion_per_class_counts"] = single[
                "emotion_per_class_counts"
            ]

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
            summary["multi_span_total_predicted_segments"] = multi[
                "total_predicted_segments"
            ]
            summary["multi_span_selected_predicted_segments"] = multi[
                "selected_predicted_segments"
            ]
            summary["multi_span_unmatched_predicted_segments"] = multi[
                "unmatched_predicted_segments"
            ]
            summary["multi_span_unmatched_prediction_rate"] = (
                multi["unmatched_predicted_segments"]
                / multi["total_predicted_segments"]
                if multi["total_predicted_segments"] > 0
                else 0.0
            )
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

    def evaluate_one_dataset(self, dataset, state, model):
        rank = get_distributed_rank()
        world_size = get_distributed_world_size()
        n = self._num_eval_items(dataset)

        if n == 0:
            if rank == 0:
                print(f"[WARN] Eval dataset {dataset.name} has zero valid samples; skipping.")
            return None

        if rank == 0:
            print("\n" + "#" * 80)
            print(f"Evaluating: {dataset.name}")
            print(f"Eval samples: {n}; world_size: {world_size}; sharded generation across ranks")
            print("#" * 80)

        local_records = self._local_eval_records(
            dataset=dataset,
            model=model,
            n=n,
            rank=rank,
            world_size=world_size,
        )

        # This is the only collective in the eval pass. It happens after all ranks
        # have evaluated their shards, so no rank waits through the whole eval.
        gathered = gather_object_from_all_ranks(local_records)

        if rank != 0:
            return None

        all_records = []
        for rank_records in gathered:
            if rank_records:
                all_records.extend(rank_records)
        all_records.sort(key=lambda x: x.get("index", -1))

        pred_dir = self.output_dir / "predictions"
        pred_dir.mkdir(parents=True, exist_ok=True)
        pred_path = pred_dir / f"{safe_name_for_file(dataset.name)}_step_{state.global_step}.jsonl"

        with pred_path.open("w", encoding="utf-8") as f_pred:
            for item in all_records:
                f_pred.write(json.dumps(item, ensure_ascii=False) + "\n")

        printed = 0
        for item in all_records:
            if printed >= self.print_first:
                break
            if item.get("eval_error"):
                continue
            print("\n" + "-" * 80)
            print(f"[{dataset.name}] sample {item['index']}: {item['id']}  (rank {item['rank']})")
            print("-" * 80)
            print("SAMPLE TYPE:", item["sample_type"])
            print("GOLD EMOTIONS:", item["gold_emotions"])
            print("PRED EMOTIONS:", item["pred_emotions"])
            if item["sample_type"] == "single_span":
                print("EMOTION ACCURACY:", item["emotion_accuracy"])
                print("EMOTION HIT ACCURACY:", item["emotion_hit_accuracy"])
            else:
                print("EMOTION SEGMENT PRECISION:", item["emotion_segment_precision"])
                print("EMOTION SEGMENT RECALL:", item["emotion_segment_recall"])
                print("EMOTION SEGMENT F1:", item["emotion_segment_f1"])
            print("DURATION P/R/F1:", item["duration_precision"], item["duration_recall"], item["duration_f1"])
            print("SPAN METRICS:", item["span_metrics"])
            print("GOLD SPANS:", item["gold_spans"])
            print("PRED SPANS:", item["pred_spans"])
            print("MATCHED SEGMENT PAIRS:", item["matched_segment_pairs"])
            print(
                "SELECTED/UNMATCHED PREDICTED SEGMENTS:",
                item["selected_pred_segment_indices"],
                item["unmatched_pred_segment_indices"],
            )
            print("\nPRED TEXT:")
            print(item["prediction"])
            print("\nGOLD TEXT:")
            print(item["gold_text"])
            printed += 1

        summary = self._summarize_records(
            dataset_name=dataset.name,
            state=state,
            records=all_records,
            pred_path=pred_path,
        )

        concise_keys = (
            "num_samples",
            "eval_errors",
            "single_span_emotion_accuracy",
            "single_span_duration_f1",
            "single_span_span_f1_at_0.25",
            "single_span_span_f1_at_0.50",
            "multi_span_emotion_segment_f1",
            "multi_span_duration_f1",
            "multi_span_span_f1_at_0.25",
            "multi_span_span_f1_at_0.50",
        )
        concise_summary = {
            key: summary[key]
            for key in concise_keys
            if key in summary
        }
        teacher_forced = summary.get("teacher_forced_eval") or {}
        for key in (
            "sft_ce_per_token",
            "emotion_restricted_ce_per_span",
            "emotion_restricted_span_sum_loss",
            "emotion_full_vocab_ce_per_span",
            "emotion_restricted_accuracy",
        ):
            if key in teacher_forced:
                concise_summary[f"teacher_forced/{key}"] = (
                    teacher_forced[key]
                )

        print(
            f"[eval-summary] {dataset.name}: "
            + json.dumps(concise_summary, ensure_ascii=False)
        )

        return summary

    def run_eval(self, state, model):
        rank = get_distributed_rank()
        model.eval()

        if EMPTY_CACHE_DURING_EVAL:
            clear_gpu_cache()

        try:
            if rank == 0:
                print("\n" + "=" * 80)
                print(f"JSONL devset emotion + timestamp evaluation at step {state.global_step}")
                print("=" * 80)

            all_summaries = []

            for dataset in self.eval_datasets:
                summary = self.evaluate_one_dataset(
                    dataset=dataset,
                    state=state,
                    model=model,
                )
                if rank == 0 and summary is not None:
                    all_summaries.append(summary)

            if rank == 0:
                if not all_summaries:
                    print("[WARN] No eval summaries were produced at this step.")
                    distributed_barrier()
                    return

                summary_dir = self.output_dir / "summaries"
                summary_dir.mkdir(parents=True, exist_ok=True)
                summary_path = summary_dir / f"eval_step_{state.global_step}.json"
                pooled_emotion_path = (
                    summary_dir
                    / (
                        f"eval_step_{state.global_step}_"
                        "single_span_emotion_per_class.json"
                    )
                )

                with summary_path.open("w", encoding="utf-8") as f:
                    json.dump(all_summaries, f, indent=2, ensure_ascii=False)

                pooled_single_span_emotion = (
                    aggregate_single_span_emotion_classification(
                        all_summaries=all_summaries,
                        step=state.global_step,
                        scope_name=self.aggregate_log_prefix,
                    )
                )
                pooled_single_span_teacher_forced_counts = (
                    empty_teacher_forced_eval_counts()
                )
                for summary in all_summaries:
                    add_teacher_forced_eval_counts(
                        pooled_single_span_teacher_forced_counts,
                        summary.get(
                            "single_span_teacher_forced_eval_counts"
                        ),
                    )
                pooled_single_span_emotion["teacher_forced_eval"] = (
                    summarize_teacher_forced_eval_counts(
                        pooled_single_span_teacher_forced_counts
                    )
                )
                pooled_single_span_emotion["summary_path"] = str(
                    pooled_emotion_path
                )
                with pooled_emotion_path.open("w", encoding="utf-8") as f:
                    json.dump(
                        pooled_single_span_emotion,
                        f,
                        indent=2,
                        ensure_ascii=False,
                    )

                print(
                    "[pooled-single-span] "
                    f"{self.aggregate_log_prefix}: "
                    + json.dumps(
                        {
                            "accuracy": pooled_single_span_emotion[
                                "accuracy"
                            ],
                            "macro_precision": pooled_single_span_emotion[
                                "macro_precision"
                            ],
                            "macro_recall": pooled_single_span_emotion[
                                "macro_recall"
                            ],
                            "total_support": pooled_single_span_emotion[
                                "total_support"
                            ],
                        },
                        ensure_ascii=False,
                    )
                )

                self._maybe_save_best_checkpoint(
                    state=state,
                    model=model,
                    all_summaries=all_summaries,
                )

                try:
                    import wandb

                    if wandb.run is not None:
                        log_data = {}

                        metric_keys = [
                            "single_span_emotion_accuracy",
                            "single_span_duration_f1",
                            "single_span_span_f1_at_0.25",
                            "single_span_span_f1_at_0.50",
                            "multi_span_emotion_segment_f1",
                            "multi_span_duration_f1",
                            "multi_span_span_f1_at_0.25",
                            "multi_span_span_f1_at_0.50",
                        ]
                        teacher_metric_keys = (
                            "sft_ce_per_token",
                            "emotion_restricted_ce_per_span",
                            "emotion_restricted_span_sum_loss",
                            "emotion_full_vocab_ce_per_span",
                            "emotion_restricted_accuracy",
                            "emotion_global_accuracy",
                            "emotion_candidate_probability_mass",
                        )

                        for summary in all_summaries:
                            prefix = summary["dataset"]
                            for metric_key in metric_keys:
                                value = summary.get(metric_key)
                                if value is not None:
                                    log_data[f"{prefix}/{metric_key}"] = value

                            log_data[f"{prefix}/num_samples"] = summary["num_samples"]
                            log_data[f"{prefix}/single_span_num_samples"] = summary[
                                "single_span_num_samples"
                            ]
                            log_data[f"{prefix}/multi_span_num_samples"] = summary[
                                "multi_span_num_samples"
                            ]
                            log_data[f"{prefix}/eval_errors"] = summary["eval_errors"]
                            log_data[
                                f"{prefix}/teacher_forced/eval_errors"
                            ] = summary.get(
                                "teacher_forced_eval_errors",
                                0,
                            )

                            teacher_metrics = summary.get(
                                "teacher_forced_eval"
                            ) or {}
                            for metric_key in teacher_metric_keys:
                                value = teacher_metrics.get(metric_key)
                                if value is not None:
                                    log_data[
                                        f"{prefix}/teacher_forced/{metric_key}"
                                    ] = value

                        pooled_prefix = self.aggregate_log_prefix
                        log_data[f"{pooled_prefix}/emotion/accuracy"] = (
                            pooled_single_span_emotion["accuracy"]
                        )
                        log_data[f"{pooled_prefix}/emotion/macro_precision"] = (
                            pooled_single_span_emotion["macro_precision"]
                        )
                        log_data[f"{pooled_prefix}/emotion/macro_recall"] = (
                            pooled_single_span_emotion["macro_recall"]
                        )
                        log_data[f"{pooled_prefix}/emotion/total_support"] = (
                            pooled_single_span_emotion["total_support"]
                        )
                        if self.log_per_emotion_metrics:
                            for label, class_metrics in (
                                pooled_single_span_emotion[
                                    "per_emotion"
                                ].items()
                            ):
                                label_key = safe_name_for_file(label)
                                class_prefix = (
                                    f"{pooled_prefix}/emotion/{label_key}"
                                )
                                log_data[f"{class_prefix}/precision"] = (
                                    class_metrics["precision"]
                                )
                                log_data[f"{class_prefix}/recall"] = (
                                    class_metrics["recall"]
                                )
                                log_data[f"{class_prefix}/support"] = (
                                    class_metrics["support"]
                                )

                        pooled_teacher_forced = (
                            pooled_single_span_emotion[
                                "teacher_forced_eval"
                            ]
                        )
                        for metric_key in teacher_metric_keys:
                            value = pooled_teacher_forced.get(metric_key)
                            if value is not None:
                                log_data[
                                    f"{pooled_prefix}/teacher_forced/{metric_key}"
                                ] = value

                        wandb.log(log_data, step=state.global_step)

                except Exception as e:
                    print(f"WandB logging failed during eval: {e}")

            # Keep all ranks synchronized after rank 0 writes eval outputs and,
            # if enabled, saves the best checkpoint. Without this, nonzero ranks
            # can resume training while rank 0 is still writing files.
            distributed_barrier()

        finally:
            if EMPTY_CACHE_DURING_EVAL:
                clear_gpu_cache()
            model.train()

    def on_train_begin(self, args, state, control, model=None, **kwargs):
        if not self.run_initial_eval:
            return

        if state.is_world_process_zero:
            print("\nRunning initial sharded JSONL devset evaluation before training...")

        self.run_eval(state, model)

    def on_step_end(self, args, state, control, model=None, **kwargs):
        if state.global_step == 0:
            return

        if state.global_step % self.every_n_steps != 0:
            return

        self.run_eval(state, model)


# ============================================================
# Weighted SFT trainer + dataset curriculum callback
# ============================================================

class WeightedSFTTrainer(Trainer):
    """
    Trainer with token-level auxiliary objectives:

    1) vanilla next-token CE over all assistant target tokens
    2) per-sample sum of CE over ground-truth start timestamp positions
    3) per-sample sum of CE over ground-truth end timestamp positions
    4) per-sample sum of restricted CE over emotion first-token candidates
    5) optional distance-based coefficient inside start/end timestamp CE
    6) optional tone-masked emotion-token supervision on sampled examples

    The auxiliary losses do not replace vanilla SFT. They add extra pressure to
    positions that matter most for your task while keeping the full structured
    output trainable. Span losses are summed inside each sample and the
    resulting sample sums are averaged across the batch. Tone masking replaces
    only the first-emotion-token logits in SFT and restricted emotion CE; all
    other targets continue to use the ordinary tone-visible forward.
    """

    MAX_LOGGED_EMOTION_SPANS = 4

    def __init__(
        self,
        *args,
        sft_loss_weight=1.0,
        start_timestamp_loss_weight=1.0,
        end_timestamp_loss_weight=1.0,
        emotion_loss_weight=1.0,
        timestamp_distance_coeff_enabled=False,
        timestamp_distance_coeff_warmup_epochs=0.0,
        timestamp_distance_coeff_pivot_sec=0.75,
        timestamp_distance_coeff_min=0.25,
        timestamp_distance_coeff_max=4.0,
        timestamp_token_id_to_value=None,
        emotion_token_ids=None,
        timestamp_loss_warmup_epochs=0.0,
        emotion_loss_warmup_epochs=0.0,
        log_emotion_source_attention=True,
        emotion_attention_log_every_n_steps=10,
        tone_mask_probability=0.0,
        tone_mask_start_epoch=0.0,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.sft_loss_weight = float(sft_loss_weight)
        self.start_timestamp_loss_weight = float(start_timestamp_loss_weight)
        self.end_timestamp_loss_weight = float(end_timestamp_loss_weight)
        self.emotion_loss_weight = float(emotion_loss_weight)
        self.timestamp_distance_coeff_enabled = bool(timestamp_distance_coeff_enabled)
        self.timestamp_distance_coeff_warmup_epochs = max(0.0, float(timestamp_distance_coeff_warmup_epochs))
        self.timestamp_distance_coeff_pivot_sec = max(1e-8, float(timestamp_distance_coeff_pivot_sec))
        self.timestamp_distance_coeff_min = max(0.0, float(timestamp_distance_coeff_min))
        self.timestamp_distance_coeff_max = max(self.timestamp_distance_coeff_min, float(timestamp_distance_coeff_max))
        self.timestamp_loss_warmup_epochs = max(0.0, float(timestamp_loss_warmup_epochs))
        self.emotion_loss_warmup_epochs = max(0.0, float(emotion_loss_warmup_epochs))
        self.log_emotion_source_attention = bool(
            log_emotion_source_attention
        )
        self.emotion_attention_log_every_n_steps = max(
            1,
            int(emotion_attention_log_every_n_steps),
        )
        self.tone_mask_probability = float(tone_mask_probability)
        self.tone_mask_start_epoch = max(
            0.0,
            float(tone_mask_start_epoch),
        )
        if not 0.0 <= self.tone_mask_probability <= 1.0:
            raise ValueError(
                "TONE_MASK_PROBABILITY must be between 0.0 and 1.0, "
                f"got {self.tone_mask_probability}."
            )

        timestamp_token_id_to_value = timestamp_token_id_to_value or {}
        sorted_items = sorted((int(k), float(v)) for k, v in timestamp_token_id_to_value.items())
        self.timestamp_token_ids_for_distance = [k for k, _ in sorted_items]
        self.timestamp_token_values_for_distance = [v for _, v in sorted_items]
        self.emotion_token_ids = tuple(
            dict.fromkeys(int(token_id) for token_id in (emotion_token_ids or []))
        )
        if not self.emotion_token_ids:
            raise ValueError(
                "Restricted emotion loss requires at least one emotion token ID."
            )

        # Detached diagnostics are accumulated over every local microbatch
        # between normal Trainer log events. This makes the values meaningful
        # when gradient accumulation is enabled.
        self._training_diagnostic_sums = {}
        self._last_attention_probe_step = -1
        self._attention_probe_modules = None
        self._attention_probe_warning_printed = False

    @staticmethod
    def _zero_like_loss(tensor):
        return tensor.sum() * 0.0

    def _current_epoch_float(self):
        # TrainerState.epoch is fractional during training and is restored when
        # resuming from a checkpoint. It can be None before the first update.
        epoch = getattr(self.state, "epoch", None)
        if epoch is None:
            return 0.0
        try:
            return float(epoch)
        except Exception:
            return 0.0

    def _using_timestamp_loss_warmup(self):
        return self._current_epoch_float() < self.timestamp_loss_warmup_epochs

    def _using_emotion_loss_warmup(self):
        return self._current_epoch_float() < self.emotion_loss_warmup_epochs

    def _using_timestamp_distance_coeff_warmup(self):
        return self._current_epoch_float() < self.timestamp_distance_coeff_warmup_epochs

    def _sample_tone_masked_samples(
        self,
        model,
        emotion_label_mask,
        tone_source_mask,
    ):
        """Draw an independent Bernoulli decision for each eligible sample."""
        if emotion_label_mask is None:
            return None, 0

        batch_size = int(emotion_label_mask.size(0))
        selected = torch.zeros(
            batch_size,
            device=emotion_label_mask.device,
            dtype=torch.bool,
        )
        if (
            not model.training
            or self.tone_mask_probability <= 0.0
            or self._current_epoch_float() < self.tone_mask_start_epoch
            or tone_source_mask is None
        ):
            return selected, 0

        eligible = (
            emotion_label_mask.bool().any(dim=-1)
            & tone_source_mask.bool().any(dim=-1)
        )
        eligible_count = int(eligible.sum().detach().cpu().item())
        if eligible_count == 0:
            return selected, 0

        selected = eligible & (
            torch.rand(
                batch_size,
                device=emotion_label_mask.device,
            )
            < self.tone_mask_probability
        )
        return selected, eligible_count

    @staticmethod
    def _model_for_tone_mask_forward(model):
        """Avoid starting a second DDP forward bookkeeping cycle.

        The unwrapped DDP module shares exactly the same parameters, autocast
        context, and gradient graph. The ordinary wrapped forward still defines
        DDP's used-parameter set for this iteration.
        """
        if isinstance(
            model,
            torch.nn.parallel.DistributedDataParallel,
        ):
            return model.module
        return model

    @staticmethod
    def _build_tone_masked_inputs(
        inputs,
        tone_source_mask,
        selected_samples,
    ):
        attention_mask = inputs.get("attention_mask")
        if attention_mask is None:
            raise ValueError(
                "Tone masking requires a two-dimensional attention_mask."
            )
        if attention_mask.dim() != 2:
            raise ValueError(
                "Tone masking expected a two-dimensional attention_mask, "
                f"got shape {tuple(attention_mask.shape)}."
            )
        if tuple(tone_source_mask.shape) != tuple(attention_mask.shape):
            raise ValueError(
                "Tone source mask does not align with attention_mask: "
                f"{tuple(tone_source_mask.shape)} != "
                f"{tuple(attention_mask.shape)}."
            )

        masked_attention = attention_mask.clone()
        positions_to_hide = (
            tone_source_mask.bool()
            & selected_samples.bool().unsqueeze(-1)
        )
        masked_attention[positions_to_hide] = 0

        masked_inputs = dict(inputs)
        masked_inputs["attention_mask"] = masked_attention
        return masked_inputs

    def _should_probe_emotion_attention(self, model, emotion_label_mask):
        if not self.log_emotion_source_attention:
            return False
        if not model.training:
            return False
        if emotion_label_mask is None or not emotion_label_mask.any():
            return False

        # compute_loss runs before the optimizer update, so global_step + 1 is
        # the step whose normal Trainer log will consume this diagnostic.
        target_step = int(getattr(self.state, "global_step", 0)) + 1
        if target_step % self.emotion_attention_log_every_n_steps != 0:
            return False
        if target_step == self._last_attention_probe_step:
            return False

        # With gradient accumulation, probe only the first microbatch that maps
        # to this optimizer step.
        self._last_attention_probe_step = target_step
        return True

    def _warn_attention_probe_once(self, message):
        self.log_emotion_source_attention = False
        if self._attention_probe_warning_printed:
            return
        self._attention_probe_warning_printed = True
        if self.is_world_process_zero():
            print(f"[WARN] Emotion attention logging disabled: {message}")

    def _find_attention_probe_modules(self, model):
        if self._attention_probe_modules is not None:
            return self._attention_probe_modules

        named_modules = list(model.named_modules())
        decoder_attention = []
        for name, module in named_modules:
            if not name.endswith("self_attn"):
                continue
            if "language_model" not in name:
                continue
            if not hasattr(module, "q_proj") or not hasattr(module, "k_proj"):
                continue

            layer_match = re.search(r"\.layers\.(\d+)\.self_attn$", name)
            if layer_match is None:
                continue
            decoder_attention.append(
                (int(layer_match.group(1)), name, module)
            )

        if not decoder_attention:
            self._warn_attention_probe_once(
                "could not find language-model decoder self-attention modules"
            )
            return None

        _, attention_name, attention_module = max(
            decoder_attention,
            key=lambda item: item[0],
        )

        rotary_module = getattr(attention_module, "rotary_emb", None)
        if not isinstance(rotary_module, torch.nn.Module):
            decoder_prefix = attention_name.split(".layers.", 1)[0]
            rotary_candidates = [
                (name, module)
                for name, module in named_modules
                if name.startswith(decoder_prefix)
                and name.endswith("rotary_emb")
                and isinstance(module, torch.nn.Module)
            ]
            rotary_module = (
                min(rotary_candidates, key=lambda item: len(item[0]))[1]
                if rotary_candidates
                else None
            )

        self._attention_probe_modules = (
            attention_name,
            attention_module,
            rotary_module,
        )
        return self._attention_probe_modules

    @staticmethod
    def _capture_first_tensor(output):
        if torch.is_tensor(output):
            return output.detach()
        if isinstance(output, (tuple, list)):
            for value in output:
                if torch.is_tensor(value):
                    return value.detach()
        return None

    def _register_attention_probe_hooks(self, model):
        modules = self._find_attention_probe_modules(model)
        if modules is None:
            return None, []

        _, attention_module, rotary_module = modules
        captured = {"attention_module": attention_module}
        handles = []

        def capture_query(module, args, output):
            captured["query_projection"] = self._capture_first_tensor(output)

        def capture_key(module, args, output):
            captured["key_projection"] = self._capture_first_tensor(output)

        def capture_rotary(module, args, output):
            if isinstance(output, (tuple, list)) and len(output) >= 2:
                if torch.is_tensor(output[0]) and torch.is_tensor(output[1]):
                    captured["cos"] = output[0].detach()
                    captured["sin"] = output[1].detach()

        handles.append(
            attention_module.q_proj.register_forward_hook(capture_query)
        )
        handles.append(
            attention_module.k_proj.register_forward_hook(capture_key)
        )
        if rotary_module is not None:
            handles.append(rotary_module.register_forward_hook(capture_rotary))

        # Newer Transformers passes precomputed rotary embeddings into every
        # decoder layer. Capture them directly when that API is available.
        def capture_attention_kwargs(module, args, kwargs):
            position_embeddings = kwargs.get("position_embeddings")
            if (
                isinstance(position_embeddings, (tuple, list))
                and len(position_embeddings) >= 2
                and torch.is_tensor(position_embeddings[0])
                and torch.is_tensor(position_embeddings[1])
            ):
                captured["cos"] = position_embeddings[0].detach()
                captured["sin"] = position_embeddings[1].detach()

        try:
            handles.append(
                attention_module.register_forward_pre_hook(
                    capture_attention_kwargs,
                    with_kwargs=True,
                )
            )
        except TypeError:
            # Older PyTorch lacks with_kwargs. The rotary-module hook above
            # remains the compatible path.
            pass

        return captured, handles

    @staticmethod
    def _remove_hooks(handles):
        for handle in handles:
            try:
                handle.remove()
            except Exception:
                pass

    @staticmethod
    def _rotate_half(hidden_states):
        first_half, second_half = hidden_states.chunk(2, dim=-1)
        return torch.cat((-second_half, first_half), dim=-1)

    @staticmethod
    def _normalize_rotary_tensor(value, batch_size, seq_len, head_dim):
        if value is None or not torch.is_tensor(value):
            return None

        # Qwen2 versions use [batch, seq, dim], [seq, dim], or occasionally
        # [batch, 1, seq, dim].
        if value.dim() == 4 and value.size(1) == 1:
            value = value[:, 0]
        if value.dim() == 2:
            value = value.unsqueeze(0)
        if value.dim() != 3:
            return None
        if value.size(0) == 1 and batch_size > 1:
            value = value.expand(batch_size, -1, -1)
        if (
            value.size(0) != batch_size
            or value.size(1) < seq_len
            or value.size(2) < head_dim
        ):
            return None
        return value[:, :seq_len, :head_dim].unsqueeze(1)

    @torch.no_grad()
    def _emotion_source_attention_stats(
        self,
        captured,
        emotion_label_mask,
        attention_mask,
        source_masks,
    ):
        if not captured:
            return None

        query_projection = captured.get("query_projection")
        key_projection = captured.get("key_projection")
        attention_module = captured.get("attention_module")
        if (
            query_projection is None
            or key_projection is None
            or attention_module is None
            or query_projection.dim() != 3
            or key_projection.dim() != 3
        ):
            self._warn_attention_probe_once(
                "the final decoder query/key projections were not captured"
            )
            return None

        batch_size, seq_len, query_width = query_projection.shape
        key_width = key_projection.size(-1)

        config = getattr(attention_module, "config", None)
        num_heads = int(
            getattr(
                attention_module,
                "num_heads",
                getattr(config, "num_attention_heads", 0),
            )
        )
        num_key_value_heads = int(
            getattr(
                attention_module,
                "num_key_value_heads",
                getattr(config, "num_key_value_heads", 0),
            )
        )
        head_dim = int(
            getattr(
                attention_module,
                "head_dim",
                query_width // num_heads if num_heads > 0 else 0,
            )
        )

        if (
            num_heads <= 0
            or num_key_value_heads <= 0
            or head_dim <= 0
            or query_width != num_heads * head_dim
            or key_width != num_key_value_heads * head_dim
            or num_heads % num_key_value_heads != 0
        ):
            self._warn_attention_probe_once(
                "unsupported decoder attention head dimensions"
            )
            return None

        cos = self._normalize_rotary_tensor(
            captured.get("cos"),
            batch_size=batch_size,
            seq_len=seq_len,
            head_dim=head_dim,
        )
        sin = self._normalize_rotary_tensor(
            captured.get("sin"),
            batch_size=batch_size,
            seq_len=seq_len,
            head_dim=head_dim,
        )
        if cos is None or sin is None:
            self._warn_attention_probe_once(
                "rotary position embeddings were not captured"
            )
            return None

        query_states = query_projection.view(
            batch_size,
            seq_len,
            num_heads,
            head_dim,
        ).transpose(1, 2)
        key_states = key_projection.view(
            batch_size,
            seq_len,
            num_key_value_heads,
            head_dim,
        ).transpose(1, 2)

        query_states = (
            query_states * cos
            + self._rotate_half(query_states) * sin
        )
        key_states = (
            key_states * cos
            + self._rotate_half(key_states) * sin
        )
        if num_key_value_heads != num_heads:
            key_states = key_states.repeat_interleave(
                num_heads // num_key_value_heads,
                dim=1,
            )

        emotion_label_mask = emotion_label_mask.bool()
        if attention_mask is None:
            valid_input = torch.ones(
                batch_size,
                seq_len,
                device=query_states.device,
                dtype=torch.bool,
            )
        else:
            valid_input = attention_mask.bool()

        source_masks = {
            name: mask.bool()
            for name, mask in source_masks.items()
            if mask is not None
        }
        expected_shape = (batch_size, seq_len)
        if (
            tuple(emotion_label_mask.shape) != expected_shape
            or tuple(valid_input.shape) != expected_shape
            or any(
            tuple(mask.shape) != expected_shape
            for mask in source_masks.values()
            )
        ):
            self._warn_attention_probe_once(
                "source masks do not align with decoder token positions"
            )
            return None

        category_sums = {
            name: torch.zeros(
                (),
                device=query_states.device,
                dtype=torch.float32,
            )
            for name in source_masks
        }
        query_count = 0
        key_positions = torch.arange(seq_len, device=query_states.device)
        scaling = float(
            getattr(attention_module, "scaling", head_dim ** -0.5)
        )

        for batch_idx in range(batch_size):
            target_positions = torch.nonzero(
                emotion_label_mask[batch_idx],
                as_tuple=False,
            ).squeeze(-1)
            keys = key_states[batch_idx].float()

            for target_position in target_positions.tolist():
                query_position = int(target_position) - 1
                if query_position < 0 or query_position >= seq_len:
                    continue

                valid_keys = (
                    valid_input[batch_idx]
                    & (key_positions <= query_position)
                )
                if not valid_keys.any():
                    continue

                query = query_states[
                    batch_idx,
                    :,
                    query_position,
                    :,
                ].float()
                scores = torch.einsum("hd,hkd->hk", query, keys) * scaling
                scores = scores.masked_fill(
                    ~valid_keys.unsqueeze(0),
                    torch.finfo(scores.dtype).min,
                )
                attention = torch.softmax(scores, dim=-1).mean(dim=0)

                for name, mask in source_masks.items():
                    category_keys = mask[batch_idx] & valid_keys
                    category_sums[name] += attention[category_keys].sum()
                query_count += 1

        if query_count == 0:
            return None

        return {
            "category_sums": category_sums,
            "query_count": query_count,
        }

    @staticmethod
    def _masked_ce_loss(token_ce, shift_labels, shifted_mask, token_weights=None):
        if shifted_mask is None:
            return WeightedSFTTrainer._zero_like_loss(token_ce), 0, 0

        shifted_mask = shifted_mask.bool() & (shift_labels != -100)
        num_tokens = int(shifted_mask.sum().detach().cpu().item())
        sample_has_target = shifted_mask.any(dim=-1)
        num_samples = int(sample_has_target.sum().detach().cpu().item())

        if num_tokens == 0:
            return WeightedSFTTrainer._zero_like_loss(token_ce), 0, 0

        masked_loss = torch.where(
            shifted_mask,
            token_ce,
            torch.zeros_like(token_ce),
        )
        if token_weights is not None:
            token_weights = token_weights.to(
                device=token_ce.device,
                dtype=token_ce.dtype,
            )
            if token_weights.numel() != num_tokens:
                raise ValueError(
                    "Timestamp coefficient count does not match its auxiliary "
                    f"mask: {token_weights.numel()} != {num_tokens}."
                )
            weight_matrix = torch.ones_like(token_ce)
            weight_matrix[shifted_mask] = token_weights
            masked_loss = masked_loss * weight_matrix

        # Sum all span positions inside each sample, then average sample sums.
        # This avoids diluting a multi-span sample while keeping batch-size
        # normalization stable.
        per_sample_sum = masked_loss.sum(dim=-1)
        loss = per_sample_sum[sample_has_target].mean()
        return loss, num_tokens, num_samples

    @staticmethod
    def _sft_ce_with_emotion_replacement(
        token_ce,
        shift_labels,
        shifted_emotion_mask,
        alternate_shift_logits=None,
        alternate_sample_mask=None,
    ):
        """Replace only selected first-emotion-token CE values in SFT."""
        valid_sft_mask = shift_labels != -100
        num_sft_tokens = int(
            valid_sft_mask.sum().detach().cpu().item()
        )
        if num_sft_tokens == 0:
            return WeightedSFTTrainer._zero_like_loss(token_ce), 0

        replacement_mask = torch.zeros_like(
            valid_sft_mask,
            dtype=torch.bool,
        )
        if (
            alternate_shift_logits is not None
            and alternate_sample_mask is not None
            and shifted_emotion_mask is not None
        ):
            replacement_mask = (
                shifted_emotion_mask.bool()
                & valid_sft_mask
                & alternate_sample_mask.bool().unsqueeze(-1)
            )

        replacement_tokens = int(
            replacement_mask.sum().detach().cpu().item()
        )
        if replacement_tokens == 0:
            return token_ce[valid_sft_mask].mean(), 0

        if tuple(alternate_shift_logits.shape[:2]) != tuple(
            shift_labels.shape
        ):
            raise ValueError(
                "Tone-masked logits do not align with shifted labels: "
                f"{tuple(alternate_shift_logits.shape[:2])} != "
                f"{tuple(shift_labels.shape)}."
            )

        masked_emotion_ce = F.cross_entropy(
            alternate_shift_logits[replacement_mask],
            shift_labels[replacement_mask],
            reduction="sum",
        )
        normal_mask = valid_sft_mask & ~replacement_mask
        normal_ce_sum = token_ce[normal_mask].sum()
        loss = (normal_ce_sum + masked_emotion_ce) / num_sft_tokens
        return loss, replacement_tokens

    @staticmethod
    def _restricted_emotion_ce_loss(
        shift_logits,
        shift_labels,
        shifted_mask,
        emotion_token_ids,
        max_logged_spans=4,
        alternate_shift_logits=None,
        alternate_sample_mask=None,
    ):
        batch_size = int(shift_labels.size(0))
        empty_position_stats = {
            "ce_sums": torch.zeros(
                max_logged_spans,
                device=shift_logits.device,
                dtype=torch.float32,
            ),
            "sample_count": torch.tensor(
                float(batch_size),
                device=shift_logits.device,
                dtype=torch.float32,
            ),
            "tone_visible_ce_sum": torch.zeros(
                (),
                device=shift_logits.device,
                dtype=torch.float32,
            ),
            "tone_masked_ce_sum": torch.zeros(
                (),
                device=shift_logits.device,
                dtype=torch.float32,
            ),
            "tone_masked_tokens": torch.zeros(
                (),
                device=shift_logits.device,
                dtype=torch.float32,
            ),
        }

        if shifted_mask is None:
            return (
                WeightedSFTTrainer._zero_like_loss(shift_logits),
                0,
                0,
                empty_position_stats,
            )

        shifted_mask = shifted_mask.bool() & (shift_labels != -100)
        num_tokens = int(shifted_mask.sum().detach().cpu().item())
        sample_has_target = shifted_mask.any(dim=-1)
        num_samples = int(sample_has_target.sum().detach().cpu().item())

        if num_tokens == 0:
            return (
                WeightedSFTTrainer._zero_like_loss(shift_logits),
                0,
                0,
                empty_position_stats,
            )

        candidate_token_ids = torch.tensor(
            emotion_token_ids,
            device=shift_logits.device,
            dtype=torch.long,
        )
        if (
            (candidate_token_ids < 0).any()
            or (candidate_token_ids >= shift_logits.size(-1)).any()
        ):
            raise ValueError(
                "An emotion candidate token ID is outside the model vocabulary."
            )

        # Restrict the softmax denominator to the first tokens of the valid
        # emotion labels. Full-vocabulary validity is still trained by SFT.
        visible_emotion_logits = shift_logits[shifted_mask].index_select(
            dim=-1,
            index=candidate_token_ids,
        )
        emotion_logits = visible_emotion_logits
        masked_token_selector = torch.zeros(
            num_tokens,
            device=shift_logits.device,
            dtype=torch.bool,
        )

        token_coordinates = torch.nonzero(
            shifted_mask,
            as_tuple=False,
        )
        sample_indices = token_coordinates[:, 0]
        token_positions = token_coordinates[:, 1]

        if alternate_shift_logits is not None:
            if alternate_sample_mask is None:
                raise ValueError(
                    "alternate_sample_mask is required with "
                    "alternate_shift_logits."
                )
            if tuple(alternate_shift_logits.shape) != tuple(shift_logits.shape):
                raise ValueError(
                    "Tone-masked logits do not align with normal logits: "
                    f"{tuple(alternate_shift_logits.shape)} != "
                    f"{tuple(shift_logits.shape)}."
                )
            if (
                alternate_sample_mask.dim() != 1
                or alternate_sample_mask.numel() != batch_size
            ):
                raise ValueError(
                    "alternate_sample_mask must have one value per sample."
                )

            masked_token_selector = alternate_sample_mask.bool()[
                sample_indices
            ]
            if masked_token_selector.any():
                alternate_emotion_logits = alternate_shift_logits[
                    sample_indices[masked_token_selector],
                    token_positions[masked_token_selector],
                ].index_select(
                    dim=-1,
                    index=candidate_token_ids,
                )
                emotion_logits = visible_emotion_logits.clone()
                emotion_logits[masked_token_selector] = (
                    alternate_emotion_logits
                )

        gold_token_ids = shift_labels[shifted_mask]
        gold_candidate_matches = (
            gold_token_ids.unsqueeze(-1) == candidate_token_ids.unsqueeze(0)
        )

        if (gold_candidate_matches.sum(dim=-1) != 1).any():
            invalid_ids = torch.unique(
                gold_token_ids[gold_candidate_matches.sum(dim=-1) != 1]
            ).tolist()
            raise ValueError(
                "Emotion auxiliary mask points to labels outside the restricted "
                f"emotion candidate set: {invalid_ids}."
            )

        gold_candidate_indices = gold_candidate_matches.to(torch.long).argmax(
            dim=-1
        )
        per_token_ce = F.cross_entropy(
            emotion_logits,
            gold_candidate_indices,
            reduction="none",
        )

        tone_visible_ce_sum = empty_position_stats[
            "tone_visible_ce_sum"
        ]
        tone_masked_ce_sum = empty_position_stats[
            "tone_masked_ce_sum"
        ]
        tone_masked_tokens = empty_position_stats[
            "tone_masked_tokens"
        ]
        if masked_token_selector.any():
            visible_selected_ce = F.cross_entropy(
                visible_emotion_logits[masked_token_selector],
                gold_candidate_indices[masked_token_selector],
                reduction="none",
            )
            tone_visible_ce_sum = (
                visible_selected_ce.detach().float().sum()
            )
            tone_masked_ce_sum = (
                per_token_ce[masked_token_selector].detach().float().sum()
            )
            tone_masked_tokens = masked_token_selector.sum().to(
                dtype=torch.float32
            )

        # The flattened masked tokens are in row-major order. Scatter each
        # restricted CE back to its sample, sum all spans within that sample,
        # then average across samples containing an emotion target.
        per_sample_sum = torch.zeros(
            batch_size,
            device=per_token_ce.device,
            dtype=per_token_ce.dtype,
        ).scatter_add(
            0,
            sample_indices,
            per_token_ce,
        )
        loss = per_sample_sum[sample_has_target].mean()

        # Ordinal 0/1/2/3 corresponds to the first/second/third/fourth emotion
        # marker in each sample. Missing positions contribute zero to the
        # requested ordinal-position log.
        token_ordinals = (
            shifted_mask.to(dtype=torch.long).cumsum(dim=-1)[shifted_mask]
            - 1
        )
        detached_ce = per_token_ce.detach().float()
        position_ce_sums = torch.zeros(
            max_logged_spans,
            device=shift_logits.device,
            dtype=torch.float32,
        )

        for position_idx in range(max_logged_spans):
            at_position = token_ordinals == position_idx
            position_ce_sums[position_idx] = detached_ce[
                at_position
            ].sum()

        position_stats = {
            "ce_sums": position_ce_sums,
            "sample_count": empty_position_stats["sample_count"],
            "tone_visible_ce_sum": tone_visible_ce_sum,
            "tone_masked_ce_sum": tone_masked_ce_sum,
            "tone_masked_tokens": tone_masked_tokens,
        }

        return loss, num_tokens, num_samples, position_stats

    def _accumulate_diagnostic_tensor(self, key, value):
        if value is None:
            return

        detached = value.detach().to(dtype=torch.float64)
        existing = self._training_diagnostic_sums.get(key)
        if existing is None:
            self._training_diagnostic_sums[key] = detached.clone()
            return

        if existing.shape != detached.shape:
            raise ValueError(
                f"Diagnostic accumulator shape changed for {key!r}: "
                f"{tuple(existing.shape)} != {tuple(detached.shape)}."
            )
        existing.add_(detached.to(device=existing.device))

    def _accumulate_diagnostic_count(self, key, count, reference):
        self._accumulate_diagnostic_tensor(
            key,
            torch.as_tensor(
                float(count),
                device=reference.device,
                dtype=torch.float64,
            ),
        )

    def _accumulate_diagnostic_mean(self, key, mean_value, count):
        if mean_value is None or count <= 0:
            return

        count_tensor = torch.as_tensor(
            float(count),
            device=mean_value.device,
            dtype=torch.float64,
        )
        self._accumulate_diagnostic_tensor(
            f"{key}_sum",
            mean_value.detach().to(dtype=torch.float64) * count_tensor,
        )
        self._accumulate_diagnostic_tensor(f"{key}_count", count_tensor)

    def _consume_training_diagnostics(self):
        if not self._training_diagnostic_sums:
            return {}

        sums = self._training_diagnostic_sums

        def scalar(key, default=0.0):
            value = sums.get(key)
            if value is None:
                return float(default)
            return float(value.detach().cpu().item())

        def vector(key, length):
            value = sums.get(key)
            if value is None:
                return torch.zeros(length, dtype=torch.float64)
            return value.detach().cpu().to(dtype=torch.float64)

        def accumulated_mean(key, default=0.0):
            count = scalar(f"{key}_count")
            if count <= 0.0:
                return float(default)
            return scalar(f"{key}_sum") / count

        # Keep only losses that describe the optimized objective, the requested
        # ordinal emotion diagnostic, and the three source-attention masses.
        # Trainer already logs total loss, gradient norm, LR, step, and epoch.
        logs = {
            "train/sft_ce": accumulated_mean("sft_ce"),
            "train/start_timestamp_ce": accumulated_mean(
                "start_timestamp_aux"
            ),
            "train/end_timestamp_ce": accumulated_mean(
                "end_timestamp_aux"
            ),
            "train/emotion_ce": accumulated_mean("emotion_aux"),
            "train/emotion_ce_per_span": (
                scalar("emotion_aux_sum") / scalar("emotion_tokens")
                if scalar("emotion_tokens") > 0.0
                else 0.0
            ),
        }

        position_ce_sums = vector(
            "emotion_position_ce_sums",
            self.MAX_LOGGED_EMOTION_SPANS,
        )
        position_sample_count = scalar("emotion_position_sample_count")

        for position_idx in range(self.MAX_LOGGED_EMOTION_SPANS):
            ce_sum = float(position_ce_sums[position_idx].item())
            prefix = f"train/emotion_span_{position_idx + 1}"

            # Preserve the requested zero-for-missing definition: CE is summed
            # at this ordinal position and divided by all sampled examples.
            logs[f"{prefix}_ce"] = (
                ce_sum / position_sample_count
                if position_sample_count > 0.0
                else 0.0
            )

        for category in ("audio", "speech", "tone"):
            count = scalar("emotion_attention_query_count")
            if count > 0.0:
                logs[f"train/emotion_attention_{category}_mass"] = (
                    scalar(f"emotion_attention_{category}_sum") / count
                )

        tone_mask_eligible = scalar("tone_mask_eligible_samples")
        if tone_mask_eligible > 0.0:
            logs["train/tone_mask_fraction"] = (
                scalar("tone_mask_selected_samples")
                / tone_mask_eligible
            )

        tone_masked_emotion_tokens = scalar(
            "tone_masked_emotion_tokens"
        )
        if tone_masked_emotion_tokens > 0.0:
            logs["train/emotion_ce_tone_visible"] = (
                scalar("tone_visible_emotion_ce_sum")
                / tone_masked_emotion_tokens
            )
            logs["train/emotion_ce_tone_masked"] = (
                scalar("tone_masked_emotion_ce_sum")
                / tone_masked_emotion_tokens
            )

        self._training_diagnostic_sums = {}
        return logs

    def log(self, logs, *args, **kwargs):
        """Attach window-aggregated diagnostics to normal Trainer logs."""
        logs = dict(logs)
        is_normal_training_log = (
            getattr(self, "is_in_train", False)
            and any(
                key in logs
                for key in ("loss", "grad_norm", "learning_rate")
            )
        )

        if is_normal_training_log and self._training_diagnostic_sums:
            logs.update(self._consume_training_diagnostics())

        return super().log(logs, *args, **kwargs)

    def _timestamp_distance_coefficients(
        self,
        shift_logits,
        shift_labels,
        shifted_mask,
    ):
        if shifted_mask is None:
            return None, 0, None, None

        if not self.timestamp_token_ids_for_distance:
            return None, 0, None, None

        shifted_mask = (
            shifted_mask.bool()
            & (shift_labels != -100)
        )
        num_tokens = int(shifted_mask.sum().detach().cpu().item())

        if num_tokens == 0:
            return None, 0, None, None

        with torch.no_grad():
            timestamp_token_ids = torch.tensor(
                self.timestamp_token_ids_for_distance,
                dtype=torch.long,
                device=shift_logits.device,
            )
            timestamp_values = torch.tensor(
                self.timestamp_token_values_for_distance,
                dtype=torch.float32,
                device=shift_logits.device,
            )

            # Use the actual full-vocabulary prediction. Renormalizing over only
            # timestamp logits can make a non-timestamp prediction look correct.
            predicted_token_ids = shift_logits.detach()[shifted_mask].argmax(dim=-1)
            gold_token_ids = shift_labels[shifted_mask]

            predicted_time_lookup = torch.full(
                (shift_logits.size(-1),),
                fill_value=-1.0,
                dtype=torch.float32,
                device=shift_logits.device,
            )
            predicted_time_lookup[timestamp_token_ids] = timestamp_values
            gold_time = predicted_time_lookup[gold_token_ids]
            if (gold_time < 0.0).any():
                invalid_ids = torch.unique(gold_token_ids[gold_time < 0.0]).tolist()
                raise ValueError(
                    "Timestamp auxiliary mask points to non-timestamp label IDs: "
                    f"{invalid_ids}"
                )

            pred_time = predicted_time_lookup[predicted_token_ids]
            predicted_is_timestamp = pred_time >= 0.0
            distance = torch.abs(pred_time - gold_time)

            # Timestamp values are quantized. Dividing near errors by one grid
            # step beyond the pivot keeps every error <= pivot strictly below
            # 1. Errors beyond the pivot use distance/pivot and are > 1.
            near_coeff = distance / (
                self.timestamp_distance_coeff_pivot_sec + TIMESTAMP_STEP
            )
            far_coeff = distance / self.timestamp_distance_coeff_pivot_sec
            coeff = torch.where(
                distance <= self.timestamp_distance_coeff_pivot_sec,
                near_coeff,
                far_coeff,
            )
            coeff = torch.clamp(
                coeff,
                min=self.timestamp_distance_coeff_min,
                max=self.timestamp_distance_coeff_max,
            )

            # Predicting an ordinary vocabulary token at a timestamp target is
            # always treated as the maximum timestamp error.
            coeff = torch.where(
                predicted_is_timestamp,
                coeff,
                torch.full_like(coeff, self.timestamp_distance_coeff_max),
            )

            coeff = torch.nan_to_num(
                coeff,
                nan=self.timestamp_distance_coeff_max,
                posinf=self.timestamp_distance_coeff_max,
                neginf=self.timestamp_distance_coeff_min,
            )

            effective_distance = torch.where(
                predicted_is_timestamp,
                distance,
                torch.full_like(
                    distance,
                    self.timestamp_distance_coeff_pivot_sec
                    * self.timestamp_distance_coeff_max,
                ),
            )
            distance_mean = effective_distance.mean()
            coeff_mean = coeff.mean()

        return coeff, num_tokens, distance_mean, coeff_mean

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        labels = inputs.pop("labels")
        start_timestamp_label_mask = inputs.pop("start_timestamp_label_mask", None)
        end_timestamp_label_mask = inputs.pop("end_timestamp_label_mask", None)
        emotion_label_mask = inputs.pop("emotion_label_mask", None)
        audio_source_mask = inputs.pop("audio_source_mask", None)
        speech_source_mask = inputs.pop("speech_source_mask", None)
        tone_source_mask = inputs.pop("tone_source_mask", None)

        (
            tone_masked_samples,
            tone_mask_eligible_samples,
        ) = self._sample_tone_masked_samples(
            model=model,
            emotion_label_mask=emotion_label_mask,
            tone_source_mask=tone_source_mask,
        )
        tone_masked_sample_count = (
            int(tone_masked_samples.sum().detach().cpu().item())
            if tone_masked_samples is not None
            else 0
        )

        capture_attention = self._should_probe_emotion_attention(
            model=model,
            emotion_label_mask=emotion_label_mask,
        )
        normal_attention_capture = None
        normal_attention_hook_handles = []
        if capture_attention and tone_masked_sample_count == 0:
            (
                normal_attention_capture,
                normal_attention_hook_handles,
            ) = (
                self._register_attention_probe_hooks(model)
            )

        try:
            outputs = model(**inputs)
        finally:
            self._remove_hooks(normal_attention_hook_handles)

        logits = outputs.logits

        tone_masked_logits = None
        effective_attention_capture = normal_attention_capture
        effective_attention_mask = inputs.get("attention_mask")

        if tone_masked_sample_count > 0:
            tone_masked_inputs = self._build_tone_masked_inputs(
                inputs=inputs,
                tone_source_mask=tone_source_mask,
                selected_samples=tone_masked_samples,
            )
            masked_attention_capture = None
            masked_attention_hook_handles = []
            masked_forward_model = self._model_for_tone_mask_forward(model)
            if capture_attention:
                (
                    masked_attention_capture,
                    masked_attention_hook_handles,
                ) = self._register_attention_probe_hooks(
                    masked_forward_model
                )

            try:
                tone_masked_outputs = masked_forward_model(
                    **tone_masked_inputs
                )
            finally:
                self._remove_hooks(masked_attention_hook_handles)

            tone_masked_logits = tone_masked_outputs.logits
            effective_attention_capture = masked_attention_capture
            effective_attention_mask = tone_masked_inputs.get(
                "attention_mask"
            )

        attention_stats = None
        if effective_attention_capture:
            attention_stats = self._emotion_source_attention_stats(
                captured=effective_attention_capture,
                emotion_label_mask=emotion_label_mask,
                attention_mask=effective_attention_mask,
                source_masks={
                    "audio": audio_source_mask,
                    "speech": speech_source_mask,
                    "tone": tone_source_mask,
                },
            )

        # Standard causal LM shift:
        # logits[:, t] predicts labels[:, t+1].
        shift_logits = logits[..., :-1, :].contiguous()
        shift_labels = labels[..., 1:].contiguous()
        tone_masked_shift_logits = (
            tone_masked_logits[..., :-1, :].contiguous()
            if tone_masked_logits is not None
            else None
        )

        # Calculate full-vocabulary CE once for SFT and timestamp objectives.
        # Emotion CE is calculated separately over only valid emotion candidates.
        token_ce = F.cross_entropy(
            shift_logits.reshape(-1, shift_logits.size(-1)),
            shift_labels.reshape(-1),
            reduction="none",
            ignore_index=-100,
        ).view_as(shift_labels)

        if start_timestamp_label_mask is not None:
            start_timestamp_label_mask = start_timestamp_label_mask[..., 1:].contiguous()

        if end_timestamp_label_mask is not None:
            end_timestamp_label_mask = end_timestamp_label_mask[..., 1:].contiguous()

        if emotion_label_mask is not None:
            emotion_label_mask = emotion_label_mask[..., 1:].contiguous()

        (
            sft_loss,
            tone_masked_sft_tokens,
        ) = self._sft_ce_with_emotion_replacement(
            token_ce=token_ce,
            shift_labels=shift_labels,
            shifted_emotion_mask=emotion_label_mask,
            alternate_shift_logits=tone_masked_shift_logits,
            alternate_sample_mask=tone_masked_samples,
        )
        valid_sft_mask = shift_labels != -100

        using_timestamp_loss_warmup = self._using_timestamp_loss_warmup()
        using_emotion_loss_warmup = self._using_emotion_loss_warmup()
        using_distance_coeff_warmup = self._using_timestamp_distance_coeff_warmup()
        use_distance_coeff = (
            self.timestamp_distance_coeff_enabled
            and not using_timestamp_loss_warmup
            and not using_distance_coeff_warmup
        )

        start_coeff = None
        start_coeff_tokens = 0
        start_distance_mean = None
        start_coeff_mean = None
        if use_distance_coeff:
            start_coeff, start_coeff_tokens, start_distance_mean, start_coeff_mean = (
                self._timestamp_distance_coefficients(
                    shift_logits=shift_logits,
                    shift_labels=shift_labels,
                    shifted_mask=start_timestamp_label_mask,
                )
            )

        (
            start_timestamp_loss,
            start_timestamp_tokens,
            start_timestamp_samples,
        ) = self._masked_ce_loss(
            token_ce=token_ce,
            shift_labels=shift_labels,
            shifted_mask=start_timestamp_label_mask,
            token_weights=start_coeff,
        )

        end_coeff = None
        end_coeff_tokens = 0
        end_distance_mean = None
        end_coeff_mean = None
        if use_distance_coeff:
            end_coeff, end_coeff_tokens, end_distance_mean, end_coeff_mean = (
                self._timestamp_distance_coefficients(
                    shift_logits=shift_logits,
                    shift_labels=shift_labels,
                    shifted_mask=end_timestamp_label_mask,
                )
            )

        (
            end_timestamp_loss,
            end_timestamp_tokens,
            end_timestamp_samples,
        ) = self._masked_ce_loss(
            token_ce=token_ce,
            shift_labels=shift_labels,
            shifted_mask=end_timestamp_label_mask,
            token_weights=end_coeff,
        )

        (
            emotion_loss,
            emotion_tokens,
            emotion_samples,
            emotion_position_stats,
        ) = self._restricted_emotion_ce_loss(
            shift_logits=shift_logits,
            shift_labels=shift_labels,
            shifted_mask=emotion_label_mask,
            emotion_token_ids=self.emotion_token_ids,
            max_logged_spans=self.MAX_LOGGED_EMOTION_SPANS,
            alternate_shift_logits=tone_masked_shift_logits,
            alternate_sample_mask=tone_masked_samples,
        )
        restricted_tone_masked_tokens = int(
            emotion_position_stats["tone_masked_tokens"]
            .detach()
            .cpu()
            .item()
        )
        if restricted_tone_masked_tokens != tone_masked_sft_tokens:
            raise ValueError(
                "Tone-masked SFT and restricted-emotion token counts differ: "
                f"{tone_masked_sft_tokens} != "
                f"{restricted_tone_masked_tokens}."
            )

        if using_timestamp_loss_warmup:
            active_start_timestamp_loss_weight = 0.0
            active_end_timestamp_loss_weight = 0.0
        else:
            active_start_timestamp_loss_weight = self.start_timestamp_loss_weight
            active_end_timestamp_loss_weight = self.end_timestamp_loss_weight

        if using_emotion_loss_warmup:
            active_emotion_loss_weight = 0.0
        else:
            active_emotion_loss_weight = self.emotion_loss_weight

        loss = (
            self.sft_loss_weight * sft_loss
            + active_start_timestamp_loss_weight * start_timestamp_loss
            + active_end_timestamp_loss_weight * end_timestamp_loss
            + active_emotion_loss_weight * emotion_loss
        )

        # Accumulate detached sufficient statistics and attach their averages to
        # the next normal Trainer log event. The loss and gradients above remain
        # independent of this logging path.
        if model.training:
            sft_tokens = int(valid_sft_mask.sum().detach().cpu().item())
            self._accumulate_diagnostic_mean(
                "sft_ce",
                sft_loss,
                sft_tokens,
            )
            self._accumulate_diagnostic_mean(
                "start_timestamp_aux",
                start_timestamp_loss,
                start_timestamp_samples,
            )
            self._accumulate_diagnostic_mean(
                "end_timestamp_aux",
                end_timestamp_loss,
                end_timestamp_samples,
            )
            self._accumulate_diagnostic_mean(
                "emotion_aux",
                emotion_loss,
                emotion_samples,
            )
            self._accumulate_diagnostic_count(
                "emotion_tokens",
                emotion_tokens,
                loss,
            )

            self._accumulate_diagnostic_tensor(
                "emotion_position_ce_sums",
                emotion_position_stats["ce_sums"],
            )
            self._accumulate_diagnostic_tensor(
                "emotion_position_sample_count",
                emotion_position_stats["sample_count"],
            )

            if tone_mask_eligible_samples > 0:
                self._accumulate_diagnostic_count(
                    "tone_mask_eligible_samples",
                    tone_mask_eligible_samples,
                    loss,
                )
                self._accumulate_diagnostic_count(
                    "tone_mask_selected_samples",
                    tone_masked_sample_count,
                    loss,
                )

            if restricted_tone_masked_tokens > 0:
                self._accumulate_diagnostic_tensor(
                    "tone_visible_emotion_ce_sum",
                    emotion_position_stats["tone_visible_ce_sum"],
                )
                self._accumulate_diagnostic_tensor(
                    "tone_masked_emotion_ce_sum",
                    emotion_position_stats["tone_masked_ce_sum"],
                )
                self._accumulate_diagnostic_count(
                    "tone_masked_emotion_tokens",
                    restricted_tone_masked_tokens,
                    loss,
                )

            if attention_stats is not None:
                query_count = attention_stats["query_count"]
                self._accumulate_diagnostic_count(
                    "emotion_attention_query_count",
                    query_count,
                    loss,
                )
                for category, category_sum in attention_stats[
                    "category_sums"
                ].items():
                    self._accumulate_diagnostic_tensor(
                        f"emotion_attention_{category}_sum",
                        category_sum,
                    )

        return (loss, outputs) if return_outputs else loss


class DatasetWarmupCallback(TrainerCallback):
    """Update the training dataset's active curriculum stage from TrainerState."""

    def __init__(self, train_dataset):
        self.train_dataset = train_dataset
        self._last_printed_stage = None

    def _set_epoch_from_state(self, state):
        epoch = getattr(state, "epoch", None)
        if hasattr(self.train_dataset, "set_epoch"):
            self.train_dataset.set_epoch(0.0 if epoch is None else epoch)
        return 0.0 if epoch is None else float(epoch)

    def _maybe_print(self, state):
        if not getattr(state, "is_world_process_zero", False):
            return
        if not hasattr(self.train_dataset, "using_single_span_dataset_warmup"):
            return

        active = bool(self.train_dataset.using_single_span_dataset_warmup())
        stage = "single_span_dataset_warmup" if active else "full_mixture_dataset"
        if stage == self._last_printed_stage:
            return

        self._last_printed_stage = stage
        print(
            f"[dataset-stage] epoch={getattr(self.train_dataset, 'current_epoch', 0.0):.4f} "
            f"stage={stage} "
            f"single_span_warmup_epochs={getattr(self.train_dataset, 'single_span_dataset_warmup_epochs', 0.0)}"
        )

    def on_train_begin(self, args, state, control, **kwargs):
        self._set_epoch_from_state(state)
        self._maybe_print(state)

    def on_epoch_begin(self, args, state, control, **kwargs):
        self._set_epoch_from_state(state)
        self._maybe_print(state)

    def on_step_end(self, args, state, control, **kwargs):
        # Keeps fractional-epoch switches accurate when the user sets a non-integer
        # SINGLE_SPAN_DATASET_WARMUP_EPOCHS value.
        self._set_epoch_from_state(state)
        self._maybe_print(state)


class WandbExperimentConfigCallback(TrainerCallback):
    """Store the selected experiment controls once in the W&B run config."""

    def __init__(self, config):
        self.config = dict(config)

    def on_train_begin(self, args, state, control, **kwargs):
        if not state.is_world_process_zero:
            return

        try:
            import wandb

            if wandb.run is None:
                print("[WARN] W&B run is unavailable; experiment config was not logged.")
                return

            wandb.config.update(self.config, allow_val_change=True)
            print(f"Logged {len(self.config)} experiment controls to W&B config.")
        except Exception as e:
            print(f"WandB experiment-config logging failed: {e}")


def configure_multi_modal_projector_training(model):
    """
    Configure multimodal projector training with PEFT.

    Important PEFT detail:
    when modules_to_save=["multi_modal_projector"] is used, PEFT can keep an
    unused copy under names containing `.original_module.` and an active trainable
    copy under names containing `.modules_to_save.`. The original copy must remain
    frozen; otherwise DDP may report it as unused, even though the active saved
    module is being trained.
    """
    projector_total = 0
    projector_trainable = 0
    projector_frozen = 0

    for name, param in model.named_parameters():
        if "multi_modal_projector" not in name:
            continue

        projector_total += param.numel()

        if FREEZE_MULTI_MODAL_PROJECTOR or not TRAIN_MULTI_MODAL_PROJECTOR:
            param.requires_grad = False
        else:
            # PEFT ModulesToSaveWrapper keeps an original copy that is not used in
            # forward. Do not train it, or DDP will complain about unused params.
            if ".original_module." in name:
                param.requires_grad = False
            else:
                param.requires_grad = True

        if param.requires_grad:
            projector_trainable += param.numel()
        else:
            projector_frozen += param.numel()

    print(
        "multi_modal_projector params: "
        f"total={projector_total:,}, "
        f"trainable={projector_trainable:,}, "
        f"frozen={projector_frozen:,}, "
        f"TRAIN_MULTI_MODAL_PROJECTOR={TRAIN_MULTI_MODAL_PROJECTOR}, "
        f"FREEZE_MULTI_MODAL_PROJECTOR={FREEZE_MULTI_MODAL_PROJECTOR}"
    )

    printed = 0
    for name, param in model.named_parameters():
        if "multi_modal_projector" in name and param.requires_grad:
            print(f"Trainable projector parameter: {name} shape={tuple(param.shape)}")
            printed += 1
            if printed >= 20:
                break

    return model


# ============================================================
# Model
# ============================================================

def load_model_and_processor(model_id, use_4bit=True, bf16=True):
    processor = AutoProcessor.from_pretrained(model_id)

    timestamp_tokens = make_timestamp_tokens(
        max_time=MAX_SECONDS,
        step=TIMESTAMP_STEP,
    )

    processor.tokenizer.add_special_tokens(
        {"additional_special_tokens": timestamp_tokens}
    )
    timestamp_token_ids = processor.tokenizer.convert_tokens_to_ids(timestamp_tokens)
    timestamp_token_ids = [int(token_id) for token_id in timestamp_token_ids]
    if len(set(timestamp_token_ids)) != len(timestamp_tokens):
        raise ValueError("Timestamp tokens did not receive unique tokenizer IDs.")

    if processor.tokenizer.pad_token is None:
        processor.tokenizer.pad_token = processor.tokenizer.eos_token

    quant_config = None

    if use_4bit:
        quant_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16 if bf16 else torch.float16,
            bnb_4bit_use_double_quant=True,
        )

    model = Qwen2AudioForConditionalGeneration.from_pretrained(
        model_id,
        torch_dtype=torch.bfloat16 if bf16 else torch.float16,
        quantization_config=quant_config,
    )

    model.resize_token_embeddings(len(processor.tokenizer))
    model.config.use_cache = False

    if use_4bit:
        model = prepare_model_for_kbit_training(model)

    lora_config = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
            # The base lm_head rows for the newly added tokens are otherwise
            # frozen. A small LoRA update makes their output logits learnable.
            # "lm_head",
        ],
        # Train and save only the newly added timestamp rows in the input
        # embedding instead of unfreezing the full vocabulary matrix.
        trainable_token_indices={
            "language_model.model.embed_tokens": timestamp_token_ids,
            "language_model.lm_head": timestamp_token_ids,
        },
        # This makes PEFT save the full projector weights alongside the LoRA adapter.
        # Without this, fine-tuned projector weights can be missing from adapter-only
        # checkpoints.
        modules_to_save=["multi_modal_projector"] if TRAIN_MULTI_MODAL_PROJECTOR else None,
    )

    model = get_peft_model(model, lora_config)
    model = configure_multi_modal_projector_training(model)

    model.print_trainable_parameters()
    return model, processor


# ============================================================
# Main
# ============================================================

def main():
    # Seed before model construction so newly initialized timestamp-token rows,
    # data sampling, and random audio augmentation are repeatable.
    set_seed(SEED)

    Path(OUTPUT_DIR).mkdir(parents=True, exist_ok=True)
    Path(CACHE_AUDIO_DIR).mkdir(parents=True, exist_ok=True)
    if RUN_DEVSET_EVAL:
        Path(CACHE_EVAL_AUDIO_DIR).mkdir(parents=True, exist_ok=True)
    if RUN_SINGLE_SPAN_TRAIN_EVAL:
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
    print(f"EVAL_MAX_SAMPLES_PER_DATASET: {EVAL_MAX_SAMPLES_PER_DATASET}")
    print(f"EVAL_MAX_NEW_TOKENS: {EVAL_MAX_NEW_TOKENS}")
    print(f"LOG_EVAL_TEACHER_FORCED_CE: {LOG_EVAL_TEACHER_FORCED_CE}")
    print(f"EVAL_FRAME_STEP: {EVAL_FRAME_STEP}")
    print(f"SPAN_EVAL_TOLERANCES: {SPAN_EVAL_TOLERANCES}")
    print(f"SPAN_TOLERANCE_MAX_FRACTION: {SPAN_TOLERANCE_MAX_FRACTION}")
    print(f"SPAN_TOLERANCE_MIN_SEC: {SPAN_TOLERANCE_MIN_SEC}")
    print(f"RUN_SINGLE_SPAN_TRAIN_EVAL: {RUN_SINGLE_SPAN_TRAIN_EVAL}")
    print(f"SINGLE_SPAN_TRAIN_EVAL_EVERY_N_STEPS: {SINGLE_SPAN_TRAIN_EVAL_EVERY_N_STEPS}")
    print(f"SINGLE_SPAN_TRAIN_EVAL_MAX_SAMPLES: {SINGLE_SPAN_TRAIN_EVAL_MAX_SAMPLES}")
    print(f"SINGLE_SPAN_TRAIN_EVAL_MAX_NEW_TOKENS: {SINGLE_SPAN_TRAIN_EVAL_MAX_NEW_TOKENS}")
    print(f"SINGLE_SPAN_TRAIN_EVAL_MAX_NEW_TOKENS_CAP: {SINGLE_SPAN_TRAIN_EVAL_MAX_NEW_TOKENS_CAP}")
    print(f"SINGLE_SPAN_TRAIN_EVAL_OUTPUT_DIR: {SINGLE_SPAN_TRAIN_EVAL_OUTPUT_DIR}")
    print(f"AUTO_SCALE_MAX_NEW_TOKENS_FOR_CONCAT: {AUTO_SCALE_MAX_NEW_TOKENS_FOR_CONCAT}")
    print(f"GEN_TOKENS_PER_TARGET_SEGMENT: {GEN_TOKENS_PER_TARGET_SEGMENT}")
    print(f"EVAL_MAX_NEW_TOKENS_CAP: {EVAL_MAX_NEW_TOKENS_CAP}")
    print(f"SEED: {SEED}")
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
        "LOG_EMOTION_SOURCE_ATTENTION: "
        f"{LOG_EMOTION_SOURCE_ATTENTION}"
    )
    print(
        "EMOTION_ATTENTION_LOG_EVERY_N_STEPS: "
        f"{EMOTION_ATTENTION_LOG_EVERY_N_STEPS}"
    )
    print(f"TONE_MASK_PROBABILITY: {TONE_MASK_PROBABILITY}")
    print(f"TONE_MASK_START_EPOCH: {TONE_MASK_START_EPOCH}")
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
    print(f"DDP_FIND_UNUSED_PARAMETERS: {DDP_FIND_UNUSED_PARAMETERS}")
    print(f"USE_4BIT: {USE_4BIT}")
    print(f"BF16: {BF16}")
    print(f"torch.cuda.is_available(): {torch.cuda.is_available()}")
    print(f"torch.cuda.device_count(): {torch.cuda.device_count()}")
    print("=" * 80)

    model, processor = load_model_and_processor(
        model_id=MODEL_ID,
        use_4bit=USE_4BIT,
        bf16=BF16,
    )

    train_dataset = AudioJsonlDataset(
        config_path=TRAIN_CONFIG,
        sr=SR,
        max_seconds=MAX_SECONDS,
        cache_dir=CACHE_AUDIO_DIR,
        augment_edge_audio=AUGMENT_EDGE_AUDIO,
        single_span_dataset_warmup_epochs=SINGLE_SPAN_DATASET_WARMUP_EPOCHS,
    )

    if RUN_DEVSET_EVAL:
        # Sharded eval requires every rank to load the same eval datasets, because
        # each rank generates predictions for a different subset of indices.
        eval_datasets = load_eval_datasets(
            config_path=EVAL_CONFIG,
            sr=SR,
            max_seconds=MAX_SECONDS,
            cache_dir=CACHE_EVAL_AUDIO_DIR,
            strict_config=STRICT_EVAL_CONFIG,
            skip_bad_samples=SKIP_BAD_EVAL_SAMPLES,
        )
        if get_distributed_rank() == 0 and len(eval_datasets) == 0:
            print("[WARN] RUN_DEVSET_EVAL=true, but no valid eval datasets were loaded. Eval callback will still be registered safely.")
    else:
        eval_datasets = []
        if get_distributed_rank() == 0:
            print("Devset evaluation is disabled: skipping eval dataset loading and eval callback.")

    collator = QwenAudioCollator(
        processor=processor,
        sr=SR,
    )

    args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        run_name=WANDB_RUN_NAME,
        seed=SEED,
        data_seed=SEED,

        num_train_epochs=NUM_TRAIN_EPOCHS,
        learning_rate=LEARNING_RATE,

        per_device_train_batch_size=PER_DEVICE_TRAIN_BATCH_SIZE,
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
        # Standard Transformers schedule: warm up from zero over the first 3%
        # of optimizer steps, then apply cosine decay over the remaining steps.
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

    report_targets = {
        value
        for value in re.split(r"[,\s]+", REPORT_TO.strip().lower())
        if value
    }
    if "wandb" in report_targets or "all" in report_targets:
        callbacks.append(
            WandbExperimentConfigCallback(
                config={
                    "TRAIN_MULTI_MODAL_PROJECTOR": TRAIN_MULTI_MODAL_PROJECTOR,
                    "TIMESTAMP_DISTANCE_COEFF_ENABLED": TIMESTAMP_DISTANCE_COEFF_ENABLED,
                    "SINGLE_SPAN_DATASET_WARMUP_EPOCHS": SINGLE_SPAN_DATASET_WARMUP_EPOCHS,
                    "LR_SCHEDULE_POLICY": (
                        "standard_warmup_then_cosine"
                    ),
                    "LR_WARMUP_RATIO": 0.03,
                    "LOG_EMOTION_SOURCE_ATTENTION": (
                        LOG_EMOTION_SOURCE_ATTENTION
                    ),
                    "EMOTION_ATTENTION_LOG_EVERY_N_STEPS": (
                        EMOTION_ATTENTION_LOG_EVERY_N_STEPS
                    ),
                    "TONE_MASK_PROBABILITY": TONE_MASK_PROBABILITY,
                    "TONE_MASK_START_EPOCH": TONE_MASK_START_EPOCH,
                    "TONE_MASK_POLICY": (
                        "replace_first_emotion_token_logits_only"
                    ),
                    "EMOTION_LOSS_WARMUP_EPOCHS": EMOTION_LOSS_WARMUP_EPOCHS,
                    "TIMESTAMP_LOSS_WARMUP_EPOCHS": TIMESTAMP_LOSS_WARMUP_EPOCHS,
                    "TIMESTAMP_DISTANCE_COEFF_WARMUP_EPOCHS": TIMESTAMP_DISTANCE_COEFF_WARMUP_EPOCHS,
                    "SFT_LOSS_WEIGHT": SFT_LOSS_WEIGHT,
                    "EMOTION_LOSS_WEIGHT": EMOTION_LOSS_WEIGHT,
                    "START_TIMESTAMP_LOSS_WEIGHT": START_TIMESTAMP_LOSS_WEIGHT,
                    "END_TIMESTAMP_LOSS_WEIGHT": END_TIMESTAMP_LOSS_WEIGHT,
                    "AUXILIARY_LOSS_REDUCTION": (
                        "mean_over_samples_of_within_sample_span_sum"
                    ),
                    "MAX_LOGGED_EMOTION_SPANS": (
                        WeightedSFTTrainer.MAX_LOGGED_EMOTION_SPANS
                    ),
                    "LOG_EVAL_TEACHER_FORCED_CE": (
                        LOG_EVAL_TEACHER_FORCED_CE
                    ),
                }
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
                JsonlEmotionTimestampEvalCallback(
                    processor=processor,
                    eval_datasets=[single_span_train_eval_dataset],
                    collator=collator,
                    every_n_steps=SINGLE_SPAN_TRAIN_EVAL_EVERY_N_STEPS,
                    max_samples_per_dataset=None,
                    max_new_tokens=SINGLE_SPAN_TRAIN_EVAL_MAX_NEW_TOKENS,
                    max_new_tokens_cap=SINGLE_SPAN_TRAIN_EVAL_MAX_NEW_TOKENS_CAP,
                    sr=SR,
                    output_dir=Path(SINGLE_SPAN_TRAIN_EVAL_OUTPUT_DIR),
                    print_first=SINGLE_SPAN_TRAIN_EVAL_PRINT_FIRST,
                    run_initial_eval=False,
                    save_best_checkpoint=False,
                    aggregate_log_prefix="single_span_train_eval",
                    log_teacher_forced_ce=LOG_EVAL_TEACHER_FORCED_CE,
                    log_per_emotion_metrics=False,
                )
            )

    if RUN_DEVSET_EVAL and len(eval_datasets) > 0:
        callbacks.append(
            JsonlEmotionTimestampEvalCallback(
                processor=processor,
                eval_datasets=eval_datasets,
                collator=collator,
                every_n_steps=EVAL_EVERY_N_STEPS,
                max_samples_per_dataset=EVAL_MAX_SAMPLES_PER_DATASET,
                max_new_tokens=EVAL_MAX_NEW_TOKENS,
                max_new_tokens_cap=EVAL_MAX_NEW_TOKENS_CAP,
                sr=SR,
                output_dir=Path(OUTPUT_DIR) / "devset_eval",
                print_first=EVAL_PRINT_FIRST,
                run_initial_eval=RUN_INITIAL_EVAL,
                aggregate_log_prefix="all_single_span_eval",
                log_teacher_forced_ce=LOG_EVAL_TEACHER_FORCED_CE,
            )
        )

    trainer = WeightedSFTTrainer(
        model=model,
        args=args,
        train_dataset=train_dataset,
        data_collator=collator,
        callbacks=callbacks,
        sft_loss_weight=SFT_LOSS_WEIGHT,
        start_timestamp_loss_weight=START_TIMESTAMP_LOSS_WEIGHT,
        end_timestamp_loss_weight=END_TIMESTAMP_LOSS_WEIGHT,
        emotion_loss_weight=EMOTION_LOSS_WEIGHT,
        timestamp_distance_coeff_enabled=TIMESTAMP_DISTANCE_COEFF_ENABLED,
        timestamp_distance_coeff_warmup_epochs=TIMESTAMP_DISTANCE_COEFF_WARMUP_EPOCHS,
        timestamp_distance_coeff_pivot_sec=TIMESTAMP_DISTANCE_COEFF_PIVOT_SEC,
        timestamp_distance_coeff_min=TIMESTAMP_DISTANCE_COEFF_MIN,
        timestamp_distance_coeff_max=TIMESTAMP_DISTANCE_COEFF_MAX,
        timestamp_token_id_to_value=collator.timestamp_id_to_value,
        emotion_token_ids=collator.emotion_first_token_ids,
        timestamp_loss_warmup_epochs=TIMESTAMP_LOSS_WARMUP_EPOCHS,
        emotion_loss_warmup_epochs=EMOTION_LOSS_WARMUP_EPOCHS,
        log_emotion_source_attention=LOG_EMOTION_SOURCE_ATTENTION,
        emotion_attention_log_every_n_steps=(
            EMOTION_ATTENTION_LOG_EVERY_N_STEPS
        ),
        tone_mask_probability=TONE_MASK_PROBABILITY,
        tone_mask_start_epoch=TONE_MASK_START_EPOCH,
    )

    checkpoint = os.getenv("CHECKPOINT")
    trainer.train(resume_from_checkpoint=checkpoint if checkpoint else None)

    trainer.save_model(OUTPUT_DIR)
    processor.save_pretrained(OUTPUT_DIR)

    print(f"Saved model to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
