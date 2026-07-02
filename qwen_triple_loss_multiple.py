# SCRIPT_VERSION = "qwen2_audio_sft_concat_weighted_loss_dataset_warmup_v1_2026_07_02"
import json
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
    str(WORK / "checkpoints" / "qwen2_lora_only_multiple"),
)

CACHE_AUDIO_DIR = os.environ.get("CACHE_AUDIO_DIR", str(WORK / "cached_audio"))
CACHE_EVAL_AUDIO_DIR = os.environ.get("CACHE_EVAL_AUDIO_DIR", str(WORK / "cached_eval_audio"))

SR = env_int("SR", 16000)
MAX_SECONDS = env_float("MAX_SECONDS", 30.0)
TIMESTAMP_STEP = env_float("TIMESTAMP_STEP", 0.25)
TIMESTAMP_TOLERANCE = env_float("TIMESTAMP_TOLERANCE", 0.25)

# Keep this False on LUMI unless you have explicitly installed/tested ROCm-compatible bitsandbytes.
USE_4BIT = env_bool("USE_4BIT", False)
BF16 = env_bool("BF16", True)

WANDB_PROJECT = os.environ.get("WANDB_PROJECT", "qwen2_audio_sft_lumi")
WANDB_RUN_NAME = os.environ.get("WANDB_RUN_NAME", "qwen2_lora_only_multiple_triple")
os.environ.setdefault("WANDB_PROJECT", WANDB_PROJECT)

# Safe defaults for the first LUMI multi-GPU run. Increase after the first successful job.
NUM_TRAIN_EPOCHS = env_float("NUM_TRAIN_EPOCHS", 40)
LEARNING_RATE = env_float("LEARNING_RATE", 5e-5)
PER_DEVICE_TRAIN_BATCH_SIZE = env_int("PER_DEVICE_TRAIN_BATCH_SIZE", 1)
GRADIENT_ACCUMULATION_STEPS = env_int("GRADIENT_ACCUMULATION_STEPS", 4)
DATALOADER_NUM_WORKERS = env_int("DATALOADER_NUM_WORKERS", 0)
DATALOADER_PIN_MEMORY = env_bool("DATALOADER_PIN_MEMORY", False)
SAVE_STEPS = env_int("SAVE_STEPS", 1000)
LOGGING_STEPS = env_int("LOGGING_STEPS", 10)
EVAL_EVERY_N_STEPS = env_int("EVAL_EVERY_N_STEPS", 500)
TRAIN_GEN_EVERY_N_STEPS = env_int("TRAIN_GEN_EVERY_N_STEPS", 1500)
EVAL_MAX_SAMPLES_PER_DATASET = env_optional_int("EVAL_MAX_SAMPLES_PER_DATASET", 400)
RUN_INITIAL_EVAL = env_bool("RUN_INITIAL_EVAL", False)
# Master switch: when False, devset JSONL evaluation is not loaded and no eval callback is registered.
# Default is True in this eval-safe version, but the Slurm script can still override it.
RUN_DEVSET_EVAL = env_bool("RUN_DEVSET_EVAL", True)
# Safer eval behavior for cluster runs.
STRICT_EVAL_CONFIG = env_bool("STRICT_EVAL_CONFIG", False)
SKIP_BAD_EVAL_SAMPLES = env_bool("SKIP_BAD_EVAL_SAMPLES", True)
EVAL_PRINT_FIRST = env_int("EVAL_PRINT_FIRST", 5)
# Keep eval/generation conservative by default on LUMI to avoid eval-only OOMs.
EVAL_MAX_NEW_TOKENS = env_int("EVAL_MAX_NEW_TOKENS", 120)
TRAIN_GEN_MAX_NEW_TOKENS = env_int("TRAIN_GEN_MAX_NEW_TOKENS", 120)

# Concatenated utterances can require more generated tokens than a single utterance.
# This does not change the prompts; it only prevents generation from being cut off
# when gold/predicted targets contain multiple [speech]/[tone]/[emotion] segments.
AUTO_SCALE_MAX_NEW_TOKENS_FOR_CONCAT = env_bool("AUTO_SCALE_MAX_NEW_TOKENS_FOR_CONCAT", True)
GEN_TOKENS_PER_TARGET_SEGMENT = env_int("GEN_TOKENS_PER_TARGET_SEGMENT", 90)
EVAL_MAX_NEW_TOKENS_CAP = env_int("EVAL_MAX_NEW_TOKENS_CAP", 512)
TRAIN_GEN_MAX_NEW_TOKENS_CAP = env_int("TRAIN_GEN_MAX_NEW_TOKENS_CAP", 512)

EMPTY_CACHE_DURING_EVAL = env_bool("EMPTY_CACHE_DURING_EVAL", True)
REPORT_TO = os.environ.get("REPORT_TO", "wandb")

# ============================================================
# Weighted SFT objective + curriculum controls
# ============================================================
# Total loss after the loss warmup stage:
#   SFT_LOSS_WEIGHT       * CE over all assistant target tokens
# + TIMESTAMP_LOSS_WEIGHT * CE only over ground-truth timestamp token positions
# + EMOTION_LOSS_WEIGHT   * CE only over ground-truth emotion-label token positions
#
# Loss warmup:
#   For the first VANILLA_SFT_WARMUP_EPOCHS epochs, train with vanilla SFT only.
#   At epoch >= VANILLA_SFT_WARMUP_EPOCHS, switch to the triple objective.
#
# Dataset warmup:
#   For the first SINGLE_SPAN_DATASET_WARMUP_EPOCHS epochs, draw training
#   examples only from samples that contain exactly one timestamp span.
#   At epoch >= SINGLE_SPAN_DATASET_WARMUP_EPOCHS, draw from the full mixture
#   of one-, two-, three-, and four-span samples.
#
# Set either auxiliary weight to 0.0 to disable that term without changing code.
SFT_LOSS_WEIGHT = env_float("SFT_LOSS_WEIGHT", 1.0)
TIMESTAMP_LOSS_WEIGHT = env_float("TIMESTAMP_LOSS_WEIGHT", 1.0)
EMOTION_LOSS_WEIGHT = env_float("EMOTION_LOSS_WEIGHT", 1.0)
VANILLA_SFT_WARMUP_EPOCHS = env_float("VANILLA_SFT_WARMUP_EPOCHS", 0.0)
SINGLE_SPAN_DATASET_WARMUP_EPOCHS = env_float("SINGLE_SPAN_DATASET_WARMUP_EPOCHS", 0.0)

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
# Supported values include any scalar summary key, e.g.:
#   emotion_segment_accuracy
#   emotion_sequence_accuracy
#   emotion_accuracy
#   timestamp_span_accuracy
#   timestamp_start_accuracy
#   timestamp_end_accuracy
# plus the custom value:
#   combined_emotion_timestamp
BEST_CHECKPOINT_METRIC = os.environ.get(
    "BEST_CHECKPOINT_METRIC",
    "combined_emotion_timestamp",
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
    "excitement": "excitement",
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


def extract_emotion_from_text(text):
    """Backward-compatible single-label helper: return the last emotion."""
    emotions = extract_emotions_from_text(text)
    if not emotions:
        return "unknown"
    return emotions[-1]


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


def get_gold_emotion(record):
    """Backward-compatible single-label helper: return the last gold emotion."""
    emotions = get_gold_emotions(record)
    if emotions:
        return emotions[-1]
    return "unknown"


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


def timestamp_metrics_for_sample(gold_spans, pred_spans, tol=0.25):
    """
    Ordered span alignment.

    Correct span = both start and end are within tolerance.
    """
    n_gold = len(gold_spans)
    n_pred = len(pred_spans)
    n = min(n_gold, n_pred)

    out = {
        "n_gold_spans": n_gold,
        "n_pred_spans": n_pred,
        "n_matched_spans": n,
        "missing_spans": max(0, n_gold - n_pred),
        "extra_spans": max(0, n_pred - n_gold),

        "start_correct": 0,
        "end_correct": 0,
        "span_correct": 0,

        "start_abs_errors": [],
        "end_abs_errors": [],
        "span_abs_errors": [],
    }

    for i in range(n):
        gs, ge = gold_spans[i]
        ps, pe = pred_spans[i]

        start_err = abs(ps - gs)
        end_err = abs(pe - ge)

        out["start_abs_errors"].append(start_err)
        out["end_abs_errors"].append(end_err)
        out["span_abs_errors"].append((start_err + end_err) / 2.0)

        start_ok = start_err <= tol
        end_ok = end_err <= tol

        out["start_correct"] += int(start_ok)
        out["end_correct"] += int(end_ok)
        out["span_correct"] += int(start_ok and end_ok)

    return out


def emotion_metrics_for_sample(gold_emotions, pred_emotions):
    """Ordered emotion metrics for single or concatenated targets."""
    gold_emotions = [normalize_emotion_label(e) for e in (gold_emotions or [])]
    pred_emotions = [normalize_emotion_label(e) for e in (pred_emotions or [])]

    n_gold = len(gold_emotions)
    n_pred = len(pred_emotions)
    n = min(n_gold, n_pred)

    correct = 0
    for i in range(n):
        correct += int(gold_emotions[i] == pred_emotions[i])

    return {
        "n_gold_emotions": n_gold,
        "n_pred_emotions": n_pred,
        "n_matched_emotions": n,
        "emotion_segment_correct": correct,
        "missing_emotions": max(0, n_gold - n_pred),
        "extra_emotions": max(0, n_pred - n_gold),
        "emotion_sequence_correct": int(gold_emotions == pred_emotions),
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
                        "instruction": r.get(
                            "instruction",
                            "Describe the timestamped speech, vocal tone, and emotion label in the audio.",
                        ),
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
            "instruction": sample["instruction"],
            "final_target_text": final_target_text,
            "num_spans": sample.get("num_spans", 1),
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
        max_samples=None,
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
        self.skip_bad_samples = skip_bad_samples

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
                        "record": record_for_gold,
                        "media_path": str(media_path),
                        "media_type": media_type,
                        "gold_text": gold_text,
                        "gold_emotions": get_gold_emotions(record_for_gold),
                        "gold_emotion": get_gold_emotion(record_for_gold),
                        "gold_spans": get_gold_spans(record_for_gold),
                    })

                    if max_samples is not None and len(self.samples) >= max_samples:
                        break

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
    max_samples_per_dataset=None,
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
            max_samples=max_samples_per_dataset,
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
        self.timestamp_token_ids = {
            int(tid) for tid in timestamp_ids
            if tid is not None and int(tid) >= 0
        }

        self.system_prompt = (
            "You are an affective audio expert in emotion recognition.\n\n"
            # "Your task is to analyze the input audio, first infer the speaker’s vocal tone "
            # "and delivery from audible evidence, and then produce the final emotion label.\n\n"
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

    def _char_span_to_token_mask(self, text, char_start, char_end, seq_len):
        """
        Convert a character span in the rendered chat template to token positions.

        This is used only for the auxiliary emotion-label loss. The fallback path
        avoids hard failure if a tokenizer does not expose offset mappings.
        """
        mask = torch.zeros(seq_len, dtype=torch.bool)

        if char_start is None or char_end is None or char_end <= char_start:
            return mask

        try:
            enc = self.processor.tokenizer(
                text,
                add_special_tokens=False,
                return_offsets_mapping=True,
            )

            offsets = enc.get("offset_mapping", [])
            for token_idx, (start, end) in enumerate(offsets):
                if token_idx >= seq_len:
                    break

                if end > char_start and start < char_end:
                    mask[token_idx] = True

            if mask.any():
                return mask
        except Exception:
            pass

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

        if self.processor.tokenizer.pad_token_id is not None:
            labels[labels == self.processor.tokenizer.pad_token_id] = -100

        assistant_marker = "<|im_start|>assistant"

        for i, text in enumerate(texts):
            if assistant_marker not in text:
                raise ValueError("Could not find assistant marker in chat template.")

            prefix = text.split(assistant_marker)[0] + assistant_marker
            prefix_ids = self.processor.tokenizer(
                prefix,
                add_special_tokens=False,
            )["input_ids"]

            labels[i, :len(prefix_ids)] = -100

        # Auxiliary timestamp target mask: positions whose ground-truth label is
        # one of the added timestamp special tokens, excluding prompt/pad tokens.
        # This naturally covers one, two, three, or four timestamp spans because
        # every gold timestamp token is selected.
        timestamp_label_mask = torch.zeros_like(labels, dtype=torch.bool)
        if self.timestamp_token_ids:
            timestamp_ids = torch.tensor(
                sorted(self.timestamp_token_ids),
                dtype=labels.dtype,
                device=labels.device,
            )
            timestamp_label_mask = torch.isin(labels, timestamp_ids) & (labels != -100)

        # Auxiliary emotion target mask: token positions corresponding to every
        # ground-truth emotion label after every [emotion] marker. This is the
        # important multi-span change compared with the single-label version.
        emotion_label_mask = torch.zeros_like(labels, dtype=torch.bool)

        for i, (rendered_text, target_text) in enumerate(zip(texts, target_texts)):
            target_start = rendered_text.rfind(target_text)
            emotion_spans = find_emotion_label_char_spans(target_text)

            if target_start < 0 or not emotion_spans:
                continue

            row_mask = torch.zeros(labels.shape[1], dtype=torch.bool)

            for span_start, span_end in emotion_spans:
                char_start = target_start + span_start
                char_end = target_start + span_end
                row_mask |= self._char_span_to_token_mask(
                    rendered_text,
                    char_start=char_start,
                    char_end=char_end,
                    seq_len=labels.shape[1],
                )

            emotion_label_mask[i] = row_mask.to(labels.device) & (labels[i] != -100)

        batch["labels"] = labels
        batch["timestamp_label_mask"] = timestamp_label_mask
        batch["emotion_label_mask"] = emotion_label_mask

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


def metric_value_from_summary(summary, metric_name):
    """Return the scalar value used to select the best checkpoint."""
    if metric_name == "combined_emotion_timestamp":
        emotion_value = summary.get(
            "emotion_segment_accuracy",
            summary.get("emotion_accuracy", 0.0),
        )
        timestamp_value = summary.get("timestamp_span_accuracy", 0.0)
        return 0.5 * float(emotion_value) + 0.5 * float(timestamp_value)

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


# ============================================================
# Callbacks
# ============================================================

class GenerateFromTrainCallback(TrainerCallback):
    def __init__(
        self,
        processor,
        dataset,
        collator,
        num_samples=3,
        every_n_steps=200,
        max_new_tokens=180,
        max_new_tokens_cap=None,
        sr=16000,
    ):
        self.processor = processor
        self.dataset = dataset
        self.collator = collator
        self.num_samples = num_samples
        self.every_n_steps = every_n_steps
        self.max_new_tokens = max_new_tokens
        self.max_new_tokens_cap = max_new_tokens_cap
        self.sr = sr

    def on_step_end(self, args, state, control, model=None, **kwargs):
        if state.global_step == 0 or state.global_step % self.every_n_steps != 0:
            return

        # In DDP, callbacks run on every rank. Only rank 0 should generate/print,
        # while the other ranks wait here to avoid entering the next all-reduce early.
        if not state.is_world_process_zero:
            distributed_barrier()
            return

        print("\n" + "=" * 80)
        print(f"Training generation samples at step {state.global_step}")
        print("=" * 80)

        model.eval()

        indices = random.sample(
            range(len(self.dataset)),
            k=min(self.num_samples, len(self.dataset)),
        )

        for i, idx in enumerate(indices):
            ex = self.dataset[idx]

            sample_max_new_tokens = scaled_max_new_tokens_for_target(
                base_max_new_tokens=self.max_new_tokens,
                target_text=ex.get("final_target_text", ""),
                cap=self.max_new_tokens_cap,
            )

            pred = generate_prediction(
                model=model,
                processor=self.processor,
                collator=self.collator,
                audio=ex["audio"],
                sr=self.sr,
                max_new_tokens=sample_max_new_tokens,
            )

            print(f"\n--- Train sample {i} ---")
            print("TARGET:")
            print(ex["final_target_text"])
            print("\nPRED:")
            print(pred)

        model.train()
        distributed_barrier()


class JsonlEmotionTimestampEvalCallback(TrainerCallback):
    """Generation-based JSONL devset evaluation that is safe for DDP/LUMI.

    Important design choice:
    - All ranks participate in evaluation.
    - Each rank evaluates only indices where i % world_size == rank.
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
        timestamp_tolerance=0.25,
        output_dir="./eval_outputs",
        print_first=3,
        run_initial_eval=True,
    ):
        self.processor = processor
        self.eval_datasets = eval_datasets
        self.collator = collator
        self.every_n_steps = every_n_steps
        self.max_samples_per_dataset = max_samples_per_dataset
        self.max_new_tokens = max_new_tokens
        self.max_new_tokens_cap = max_new_tokens_cap
        self.sr = sr
        self.timestamp_tolerance = timestamp_tolerance
        self.output_dir = Path(output_dir)
        self.print_first = print_first
        self.run_initial_eval = run_initial_eval

        self.save_best_checkpoint = SAVE_BEST_CHECKPOINT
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
        return min(self.max_samples_per_dataset, len(dataset))

    def _local_eval_records(self, dataset, state, model, n, rank, world_size):
        records = []

        # Shard by modulo so every rank gets approximately the same number of
        # generation calls. This keeps the final all_gather wait short.
        for i in range(rank, n, world_size):
            try:
                ex = dataset[i]

                sample_max_new_tokens = scaled_max_new_tokens_for_target(
                    base_max_new_tokens=self.max_new_tokens,
                    target_text=ex.get("gold_text", ""),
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
                if EMPTY_CACHE_DURING_EVAL:
                    clear_gpu_cache()
                records.append({
                    "dataset_name": dataset.name,
                    "index": i,
                    "rank": rank,
                    "eval_error": repr(e),
                })
                print(f"[WARN] rank {rank} [{dataset.name}] skipping eval index {i}: {repr(e)}")
                continue

            if EMPTY_CACHE_DURING_EVAL:
                clear_gpu_cache()

            gold_emotions = ex.get("gold_emotions") or [ex.get("gold_emotion", "unknown")]
            pred_emotions = extract_emotions_from_text(pred_text)
            emotion_metrics = emotion_metrics_for_sample(gold_emotions, pred_emotions)

            gold_spans = ex["gold_spans"]
            pred_spans = extract_timestamp_spans(pred_text)

            is_emotion_correct = bool(emotion_metrics["emotion_sequence_correct"])

            records.append({
                "index": i,
                "rank": rank,
                "id": ex["id"],
                "dataset": ex["dataset"],
                "dataset_name": dataset.name,

                # Backward-compatible display fields. For concatenated rows these
                # are pipe-joined ordered labels. Use gold_emotions/pred_emotions
                # for the full structured lists.
                "gold_emotion": "|".join(gold_emotions),
                "pred_emotion": "|".join(pred_emotions) if pred_emotions else "unknown",
                "gold_emotions": gold_emotions,
                "pred_emotions": pred_emotions,
                "emotion_correct": is_emotion_correct,
                "emotion_sequence_correct": is_emotion_correct,
                "emotion_segment_correct": emotion_metrics["emotion_segment_correct"],
                "num_gold_emotions": emotion_metrics["n_gold_emotions"],
                "num_pred_emotions": emotion_metrics["n_pred_emotions"],
                "num_matched_emotions": emotion_metrics["n_matched_emotions"],
                "missing_emotions": emotion_metrics["missing_emotions"],
                "extra_emotions": emotion_metrics["extra_emotions"],

                "gold_spans": gold_spans,
                "pred_spans": pred_spans,

                "num_gold_spans": len(gold_spans),
                "num_pred_spans": len(pred_spans),

                "prediction": pred_text,
                "gold_text": ex["gold_text"],
            })

        return records

    def _summarize_records(self, dataset_name, state, records, pred_path):
        # emotion_accuracy is kept as sequence-exact sample accuracy for backward compatibility.
        # emotion_segment_accuracy is the main useful metric for concatenated samples.
        emotion_sequence_correct = 0
        emotion_sequence_total = 0
        emotion_segment_correct = 0
        emotion_segment_total = 0
        emotion_total_matched = 0
        missing_emotions = 0
        extra_emotions = 0

        ts_total_gold_spans = 0
        ts_total_pred_spans = 0
        ts_total_matched_spans = 0

        ts_start_correct = 0
        ts_end_correct = 0
        ts_span_correct = 0

        all_start_errors = []
        all_end_errors = []
        all_span_errors = []

        missing_spans = 0
        extra_spans = 0
        skipped_eval_errors = 0

        per_emotion = defaultdict(lambda: {"correct": 0, "total": 0})

        for item in records:
            if item.get("eval_error"):
                skipped_eval_errors += 1
                continue

            gold_emotions = item.get("gold_emotions") or []
            pred_emotions = item.get("pred_emotions") or []
            em = emotion_metrics_for_sample(gold_emotions, pred_emotions)

            emotion_sequence_correct += int(em["emotion_sequence_correct"])
            emotion_sequence_total += 1
            emotion_segment_correct += em["emotion_segment_correct"]
            emotion_segment_total += em["n_gold_emotions"]
            emotion_total_matched += em["n_matched_emotions"]
            missing_emotions += em["missing_emotions"]
            extra_emotions += em["extra_emotions"]

            for j in range(em["n_matched_emotions"]):
                gold_emotion = gold_emotions[j]
                pred_emotion = pred_emotions[j]
                ok = gold_emotion == pred_emotion
                per_emotion[gold_emotion]["correct"] += int(ok)
                per_emotion[gold_emotion]["total"] += 1

            # Missing gold emotions count as incorrect for their gold class.
            for j in range(em["n_matched_emotions"], len(gold_emotions)):
                gold_emotion = gold_emotions[j]
                per_emotion[gold_emotion]["correct"] += 0
                per_emotion[gold_emotion]["total"] += 1

            ts = timestamp_metrics_for_sample(
                gold_spans=item["gold_spans"],
                pred_spans=item["pred_spans"],
                tol=self.timestamp_tolerance,
            )

            ts_total_gold_spans += ts["n_gold_spans"]
            ts_total_pred_spans += ts["n_pred_spans"]
            ts_total_matched_spans += ts["n_matched_spans"]

            missing_spans += ts["missing_spans"]
            extra_spans += ts["extra_spans"]

            ts_start_correct += ts["start_correct"]
            ts_end_correct += ts["end_correct"]
            ts_span_correct += ts["span_correct"]

            all_start_errors.extend(ts["start_abs_errors"])
            all_end_errors.extend(ts["end_abs_errors"])
            all_span_errors.extend(ts["span_abs_errors"])

        emotion_sequence_acc = emotion_sequence_correct / max(emotion_sequence_total, 1)
        emotion_segment_acc = emotion_segment_correct / max(emotion_segment_total, 1)
        start_acc = ts_start_correct / max(ts_total_matched_spans, 1)
        end_acc = ts_end_correct / max(ts_total_matched_spans, 1)
        span_acc = ts_span_correct / max(ts_total_matched_spans, 1)

        mean_start_mae = float(np.mean(all_start_errors)) if all_start_errors else None
        mean_end_mae = float(np.mean(all_end_errors)) if all_end_errors else None
        mean_span_mae = float(np.mean(all_span_errors)) if all_span_errors else None

        per_emotion_summary = {
            em: {
                "accuracy": v["correct"] / max(v["total"], 1),
                "correct": v["correct"],
                "total": v["total"],
            }
            for em, v in sorted(per_emotion.items())
        }

        return {
            "dataset": dataset_name,
            "step": state.global_step,
            "num_samples": emotion_sequence_total,

            # Backward-compatible name: exact ordered emotion sequence per sample.
            "emotion_accuracy": emotion_sequence_acc,
            "emotion_correct": emotion_sequence_correct,
            "emotion_total": emotion_sequence_total,

            # Concatenated-sample metrics.
            "emotion_sequence_accuracy": emotion_sequence_acc,
            "emotion_sequence_correct": emotion_sequence_correct,
            "emotion_sequence_total": emotion_sequence_total,
            "emotion_segment_accuracy": emotion_segment_acc,
            "emotion_segment_correct": emotion_segment_correct,
            "emotion_segment_total": emotion_segment_total,
            "total_gold_emotions": emotion_segment_total,
            "total_pred_emotions": sum(
                len(item.get("pred_emotions") or [])
                for item in records
                if not item.get("eval_error")
            ),
            "total_matched_emotions": emotion_total_matched,
            "missing_emotions": missing_emotions,
            "extra_emotions": extra_emotions,

            "timestamp_tolerance_sec": self.timestamp_tolerance,
            "timestamp_start_accuracy": start_acc,
            "timestamp_end_accuracy": end_acc,
            "timestamp_span_accuracy": span_acc,
            "timestamp_start_mae_sec": mean_start_mae,
            "timestamp_end_mae_sec": mean_end_mae,
            "timestamp_span_mae_sec": mean_span_mae,
            "total_gold_spans": ts_total_gold_spans,
            "total_pred_spans": ts_total_pred_spans,
            "total_matched_spans": ts_total_matched_spans,
            "missing_spans": missing_spans,
            "extra_spans": extra_spans,
            "skipped_eval_errors": skipped_eval_errors,
            "per_emotion": per_emotion_summary,
            "predictions_path": str(pred_path),
        }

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
            state=state,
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
            print("GOLD EMOTIONS:", item.get("gold_emotions", item["gold_emotion"]))
            print("PRED EMOTIONS:", item.get("pred_emotions", item["pred_emotion"]))
            print("EMOTION SEQUENCE OK:", item.get("emotion_sequence_correct", item["emotion_correct"]))
            print("EMOTION SEGMENT CORRECT:", item.get("emotion_segment_correct"))
            print("GOLD SPANS:", item["gold_spans"])
            print("PRED SPANS:", item["pred_spans"])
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

        print("\n" + "#" * 80)
        print(f"SUMMARY: {dataset.name}")
        print("#" * 80)
        print(json.dumps(summary, indent=2, ensure_ascii=False))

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

                with summary_path.open("w", encoding="utf-8") as f:
                    json.dump(all_summaries, f, indent=2, ensure_ascii=False)

                self._maybe_save_best_checkpoint(
                    state=state,
                    model=model,
                    all_summaries=all_summaries,
                )

                try:
                    import wandb

                    if wandb.run is not None:
                        log_data = {}

                        for summary in all_summaries:
                            prefix = summary["dataset"]
                            log_data[f"{prefix}/emotion_accuracy"] = summary["emotion_accuracy"]
                            log_data[f"{prefix}/emotion_sequence_accuracy"] = summary.get("emotion_sequence_accuracy", summary["emotion_accuracy"])
                            log_data[f"{prefix}/emotion_segment_accuracy"] = summary.get("emotion_segment_accuracy", summary["emotion_accuracy"])
                            log_data[f"{prefix}/missing_emotions"] = summary.get("missing_emotions", 0)
                            log_data[f"{prefix}/extra_emotions"] = summary.get("extra_emotions", 0)
                            log_data[f"{prefix}/total_gold_emotions"] = summary.get("total_gold_emotions", summary.get("emotion_total", 0))
                            log_data[f"{prefix}/timestamp_start_accuracy"] = summary["timestamp_start_accuracy"]
                            log_data[f"{prefix}/timestamp_end_accuracy"] = summary["timestamp_end_accuracy"]
                            log_data[f"{prefix}/timestamp_span_accuracy"] = summary["timestamp_span_accuracy"]

                            if summary["timestamp_start_mae_sec"] is not None:
                                log_data[f"{prefix}/timestamp_start_mae_sec"] = summary["timestamp_start_mae_sec"]
                            if summary["timestamp_end_mae_sec"] is not None:
                                log_data[f"{prefix}/timestamp_end_mae_sec"] = summary["timestamp_end_mae_sec"]
                            if summary["timestamp_span_mae_sec"] is not None:
                                log_data[f"{prefix}/timestamp_span_mae_sec"] = summary["timestamp_span_mae_sec"]

                            log_data[f"{prefix}/missing_spans"] = summary["missing_spans"]
                            log_data[f"{prefix}/extra_spans"] = summary["extra_spans"]
                            log_data[f"{prefix}/num_samples"] = summary["num_samples"]
                            log_data[f"{prefix}/skipped_eval_errors"] = summary.get("skipped_eval_errors", 0)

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

    def _run_eval_all_ranks(self, state, model):
        # All ranks run eval on their own shard. Do not put nonzero ranks in a
        # long barrier while rank 0 generates, because that can timeout on LUMI.
        self.run_eval(state, model)

    def on_train_begin(self, args, state, control, model=None, **kwargs):
        if not self.run_initial_eval:
            return

        if state.is_world_process_zero:
            print("\nRunning initial sharded JSONL devset evaluation before training...")

        self._run_eval_all_ranks(state, model)

    def on_step_end(self, args, state, control, model=None, **kwargs):
        if state.global_step == 0:
            return

        if state.global_step % self.every_n_steps != 0:
            return

        self._run_eval_all_ranks(state, model)


# ============================================================
# Weighted SFT trainer + dataset curriculum callback
# ============================================================

class WeightedSFTTrainer(Trainer):
    """
    Trainer with a three-term token-level objective:

    1) vanilla next-token CE over all assistant target tokens
    2) auxiliary CE over ground-truth timestamp token positions
    3) auxiliary CE over ground-truth emotion-label token positions

    The auxiliary losses do not replace vanilla SFT. They add extra pressure to
    positions that matter most for your task while keeping the full structured
    output trainable.
    """

    def __init__(
        self,
        *args,
        sft_loss_weight=1.0,
        timestamp_loss_weight=1.0,
        emotion_loss_weight=1.0,
        vanilla_sft_warmup_epochs=0.0,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.sft_loss_weight = float(sft_loss_weight)
        self.timestamp_loss_weight = float(timestamp_loss_weight)
        self.emotion_loss_weight = float(emotion_loss_weight)
        self.vanilla_sft_warmup_epochs = max(0.0, float(vanilla_sft_warmup_epochs))
        self._last_aux_log_step = -1

    @staticmethod
    def _zero_like_loss(logits):
        return logits.sum() * 0.0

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

    def _using_vanilla_warmup_objective(self):
        return self._current_epoch_float() < self.vanilla_sft_warmup_epochs

    @staticmethod
    def _masked_ce_loss(shift_logits, shift_labels, shifted_mask):
        if shifted_mask is None:
            return WeightedSFTTrainer._zero_like_loss(shift_logits), 0

        shifted_mask = shifted_mask.bool() & (shift_labels != -100)
        num_tokens = int(shifted_mask.sum().detach().cpu().item())

        if num_tokens == 0:
            return WeightedSFTTrainer._zero_like_loss(shift_logits), 0

        loss = F.cross_entropy(
            shift_logits[shifted_mask],
            shift_labels[shifted_mask],
        )

        return loss, num_tokens

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        labels = inputs.pop("labels")
        timestamp_label_mask = inputs.pop("timestamp_label_mask", None)
        emotion_label_mask = inputs.pop("emotion_label_mask", None)

        outputs = model(**inputs)
        logits = outputs.logits

        # Standard causal LM shift:
        # logits[:, t] predicts labels[:, t+1].
        shift_logits = logits[..., :-1, :].contiguous()
        shift_labels = labels[..., 1:].contiguous()

        sft_loss = F.cross_entropy(
            shift_logits.reshape(-1, shift_logits.size(-1)),
            shift_labels.reshape(-1),
            ignore_index=-100,
        )

        if timestamp_label_mask is not None:
            timestamp_label_mask = timestamp_label_mask[..., 1:].contiguous()
        timestamp_loss, timestamp_tokens = self._masked_ce_loss(
            shift_logits=shift_logits,
            shift_labels=shift_labels,
            shifted_mask=timestamp_label_mask,
        )

        if emotion_label_mask is not None:
            emotion_label_mask = emotion_label_mask[..., 1:].contiguous()
        emotion_loss, emotion_tokens = self._masked_ce_loss(
            shift_logits=shift_logits,
            shift_labels=shift_labels,
            shifted_mask=emotion_label_mask,
        )

        current_epoch = self._current_epoch_float()
        using_vanilla_warmup = self._using_vanilla_warmup_objective()

        if using_vanilla_warmup:
            active_timestamp_loss_weight = 0.0
            active_emotion_loss_weight = 0.0
            loss_stage = "vanilla_sft_warmup"
        else:
            active_timestamp_loss_weight = self.timestamp_loss_weight
            active_emotion_loss_weight = self.emotion_loss_weight
            loss_stage = "triple_weighted_sft"

        loss = (
            self.sft_loss_weight * sft_loss
            + active_timestamp_loss_weight * timestamp_loss
            + active_emotion_loss_weight * emotion_loss
        )

        # Lightweight logging: Trainer will merge this with normal training logs.
        if (
            self.state.global_step > 0
            and self.state.global_step % max(1, LOGGING_STEPS) == 0
            and self._last_aux_log_step != self.state.global_step
        ):
            self._last_aux_log_step = self.state.global_step
            self.log({
                "train/sft_ce_loss": float(sft_loss.detach().cpu()),
                "train/timestamp_ce_loss": float(timestamp_loss.detach().cpu()),
                "train/emotion_ce_loss": float(emotion_loss.detach().cpu()),
                "train/timestamp_loss_tokens": timestamp_tokens,
                "train/emotion_loss_tokens": emotion_tokens,
                "train/current_epoch": current_epoch,
                "train/vanilla_sft_warmup_active": int(using_vanilla_warmup),
                "train/active_timestamp_loss_weight": active_timestamp_loss_weight,
                "train/active_emotion_loss_weight": active_emotion_loss_weight,
            })

            if self.is_world_process_zero():
                print(
                    f"[loss-stage] step={self.state.global_step} "
                    f"epoch={current_epoch:.4f} stage={loss_stage} "
                    f"timestamp_w={active_timestamp_loss_weight} "
                    f"emotion_w={active_emotion_loss_weight}"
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
        ],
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
    Path(OUTPUT_DIR).mkdir(parents=True, exist_ok=True)
    Path(CACHE_AUDIO_DIR).mkdir(parents=True, exist_ok=True)
    Path(CACHE_EVAL_AUDIO_DIR).mkdir(parents=True, exist_ok=True)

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
    print(f"TRAIN_GEN_MAX_NEW_TOKENS: {TRAIN_GEN_MAX_NEW_TOKENS}")
    print(f"AUTO_SCALE_MAX_NEW_TOKENS_FOR_CONCAT: {AUTO_SCALE_MAX_NEW_TOKENS_FOR_CONCAT}")
    print(f"GEN_TOKENS_PER_TARGET_SEGMENT: {GEN_TOKENS_PER_TARGET_SEGMENT}")
    print(f"EVAL_MAX_NEW_TOKENS_CAP: {EVAL_MAX_NEW_TOKENS_CAP}")
    print(f"TRAIN_GEN_MAX_NEW_TOKENS_CAP: {TRAIN_GEN_MAX_NEW_TOKENS_CAP}")
    print(f"SFT_LOSS_WEIGHT: {SFT_LOSS_WEIGHT}")
    print(f"TIMESTAMP_LOSS_WEIGHT: {TIMESTAMP_LOSS_WEIGHT}")
    print(f"EMOTION_LOSS_WEIGHT: {EMOTION_LOSS_WEIGHT}")
    print(f"VANILLA_SFT_WARMUP_EPOCHS: {VANILLA_SFT_WARMUP_EPOCHS}")
    print(f"SINGLE_SPAN_DATASET_WARMUP_EPOCHS: {SINGLE_SPAN_DATASET_WARMUP_EPOCHS}")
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

    collator = QwenAudioCollator(
        processor=processor,
        sr=SR,
    )

    args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        run_name=WANDB_RUN_NAME,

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
    ]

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
                timestamp_tolerance=TIMESTAMP_TOLERANCE,
                output_dir=Path(OUTPUT_DIR) / "devset_eval",
                print_first=EVAL_PRINT_FIRST,
                run_initial_eval=RUN_INITIAL_EVAL,
            )
        )

    trainer = WeightedSFTTrainer(
        model=model,
        args=args,
        train_dataset=train_dataset,
        data_collator=collator,
        callbacks=callbacks,
        sft_loss_weight=SFT_LOSS_WEIGHT,
        timestamp_loss_weight=TIMESTAMP_LOSS_WEIGHT,
        emotion_loss_weight=EMOTION_LOSS_WEIGHT,
        vanilla_sft_warmup_epochs=VANILLA_SFT_WARMUP_EPOCHS,
    )

    trainer.train()

    trainer.save_model(OUTPUT_DIR)
    processor.save_pretrained(OUTPUT_DIR)

    print(f"Saved model to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()