

# import json
# import os
# import re
# import random
# import subprocess
# from pathlib import Path
# from collections import defaultdict

# import numpy as np
# import librosa
# import torch
# from torch.utils.data import Dataset

# from transformers import (
#     AutoProcessor,
#     Qwen2AudioForConditionalGeneration,
#     TrainingArguments,
#     Trainer,
#     BitsAndBytesConfig,
#     TrainerCallback,
# )

# from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training


# # ============================================================
# # Config
# # ============================================================

# def env_bool(name, default):
#     value = os.environ.get(name)
#     if value is None:
#         return default
#     return str(value).strip().lower() in {"1", "true", "yes", "y", "on"}


# def env_int(name, default):
#     value = os.environ.get(name)
#     if value is None or str(value).strip() == "":
#         return default
#     return int(value)


# def env_float(name, default):
#     value = os.environ.get(name)
#     if value is None or str(value).strip() == "":
#         return default
#     return float(value)


# def env_optional_int(name, default=None):
#     value = os.environ.get(name)
#     if value is None or str(value).strip().lower() in {"", "none", "null"}:
#         return default
#     return int(value)


# # LUMI/Slurm-safe path handling.
# # Set WORK in your job script, e.g. /scratch/project_465002706/$USER.
# WORK = Path(os.environ.get("WORK", ".")).expanduser()

# MODEL_ID = os.environ.get("MODEL_ID", "Qwen/Qwen2-Audio-7B-Instruct")

# TRAIN_CONFIG = os.environ.get(
#     "TRAIN_CONFIG",
#     str(WORK / "code" / "emote" / "train_datasets.json"),
# )

# # Example eval_datasets.json:
# # [
# #   {
# #     "name": "MELD-dev",
# #     "jsonl_path": "/scratch/project_465002706/abdelram/data/devsets/meld_dev.jsonl",
# #     "audio_root": "/scratch/project_465002706/abdelram/data",
# #     "video_root": "/scratch/project_465002706/abdelram/data"
# #   }
# # ]
# EVAL_CONFIG = os.environ.get(
#     "EVAL_CONFIG",
#     str(WORK / "code" / "emote" / "eval_datasets.json"),
# )

# OUTPUT_DIR = os.environ.get(
#     "OUTPUT_DIR",
#     str(WORK / "checkpoints" / "projection_and_lora_single_all"),
# )

# CACHE_AUDIO_DIR = os.environ.get("CACHE_AUDIO_DIR", str(WORK / "cached_audio"))
# CACHE_EVAL_AUDIO_DIR = os.environ.get("CACHE_EVAL_AUDIO_DIR", str(WORK / "cached_eval_audio"))

# SR = env_int("SR", 16000)
# MAX_SECONDS = env_float("MAX_SECONDS", 30.0)
# TIMESTAMP_STEP = env_float("TIMESTAMP_STEP", 0.25)
# TIMESTAMP_TOLERANCE = env_float("TIMESTAMP_TOLERANCE", 0.25)

# # Keep this False on LUMI unless you have explicitly installed/tested ROCm-compatible bitsandbytes.
# USE_4BIT = env_bool("USE_4BIT", False)
# BF16 = env_bool("BF16", True)

# WANDB_PROJECT = os.environ.get("WANDB_PROJECT", "qwen2-audio-emotion")
# WANDB_RUN_NAME = "projection_and_lora_single_all"
# os.environ.setdefault("WANDB_PROJECT", WANDB_PROJECT)

# # Safe defaults for the first LUMI multi-GPU run. Increase after the first successful job.
# NUM_TRAIN_EPOCHS = env_float("NUM_TRAIN_EPOCHS", 25)
# LEARNING_RATE = env_float("LEARNING_RATE", 5e-5)
# PER_DEVICE_TRAIN_BATCH_SIZE = env_int("PER_DEVICE_TRAIN_BATCH_SIZE", 1)
# GRADIENT_ACCUMULATION_STEPS = env_int("GRADIENT_ACCUMULATION_STEPS", 4)
# DATALOADER_NUM_WORKERS = env_int("DATALOADER_NUM_WORKERS", 0)
# DATALOADER_PIN_MEMORY = env_bool("DATALOADER_PIN_MEMORY", False)
# SAVE_STEPS = env_int("SAVE_STEPS", 1000)
# LOGGING_STEPS = env_int("LOGGING_STEPS", 10)
# EVAL_EVERY_N_STEPS = env_int("EVAL_EVERY_N_STEPS", 500)
# TRAIN_GEN_EVERY_N_STEPS = env_int("TRAIN_GEN_EVERY_N_STEPS", 1500)
# EVAL_MAX_SAMPLES_PER_DATASET = env_optional_int("EVAL_MAX_SAMPLES_PER_DATASET", 400)
# RUN_INITIAL_EVAL = env_bool("RUN_INITIAL_EVAL", False)
# # Master switch: when False, devset JSONL evaluation is not loaded and no eval callback is registered.
# # Default is True in this eval-safe version, but the Slurm script can still override it.
# RUN_DEVSET_EVAL = env_bool("RUN_DEVSET_EVAL", True)
# # Safer eval behavior for cluster runs.
# STRICT_EVAL_CONFIG = env_bool("STRICT_EVAL_CONFIG", False)
# SKIP_BAD_EVAL_SAMPLES = env_bool("SKIP_BAD_EVAL_SAMPLES", True)
# EVAL_PRINT_FIRST = env_int("EVAL_PRINT_FIRST", 5)
# # Keep eval/generation conservative by default on LUMI to avoid eval-only OOMs.
# EVAL_MAX_NEW_TOKENS = env_int("EVAL_MAX_NEW_TOKENS", 120)
# TRAIN_GEN_MAX_NEW_TOKENS = env_int("TRAIN_GEN_MAX_NEW_TOKENS", 120)
# EMPTY_CACHE_DURING_EVAL = env_bool("EMPTY_CACHE_DURING_EVAL", True)
# REPORT_TO = os.environ.get("REPORT_TO", "wandb")


# # ============================================================
# # Random start/end padding
# # ============================================================

# AUGMENT_EDGE_AUDIO = env_bool("AUGMENT_EDGE_AUDIO", True)

# PAD_MIN_SECONDS = env_float("PAD_MIN_SECONDS", 0.5)
# PAD_MAX_SECONDS = env_float("PAD_MAX_SECONDS", 2.0)

# PAD_MODES = ("silence", "noise")
# NOISE_STD = env_float("NOISE_STD", 0.003)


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


# def extract_emotion_from_text(text):
#     if not text:
#         return "unknown"

#     matches = re.findall(
#         r"\[emotion\]\s*([A-Za-z0-9_+-]+)",
#         text,
#         flags=re.IGNORECASE,
#     )

#     if not matches:
#         return "unknown"

#     return normalize_emotion_label(matches[-1])


# def normalize_emotions_in_text(text):
#     if not text:
#         return text

#     def repl(m):
#         return f"[emotion] {normalize_emotion_label(m.group(1))}"

#     return re.sub(
#         r"\[emotion\]\s*([A-Za-z0-9_+-]+)",
#         repl,
#         text,
#         flags=re.IGNORECASE,
#     )


# def get_target_text(record):
#     """
#     Return the target text used for training/evaluation.

#     Supports:
#     - final_target_text
#     - target_text
#     - pseudo_target
#     - text

#     Also checks event-level fields because your MELD row stores text/pseudo_target
#     inside the event as well as target_text at the record level.
#     """
#     for key in ["final_target_text", "target_text", "pseudo_target", "text"]:
#         value = record.get(key)
#         if isinstance(value, str) and value.strip():
#             return value.strip()

#     events = record.get("events", [])

#     for e in events:
#         if not isinstance(e, dict):
#             continue

#         for key in ["final_target_text", "target_text", "pseudo_target", "text"]:
#             value = e.get(key)
#             if isinstance(value, str) and value.strip():
#                 return value.strip()

#     return ""


# def get_gold_emotion(record):
#     """
#     Prefer target text because this is the exact output format the model learns.
#     Fallback to record-level and event-level emotion fields.
#     """
#     target = get_target_text(record)
#     em = extract_emotion_from_text(target)

#     if em != "unknown":
#         return em

#     if record.get("emotion") is not None:
#         return normalize_emotion_label(record.get("emotion"))

#     events = record.get("events", [])

#     if events:
#         for e in reversed(events):
#             if isinstance(e, dict) and e.get("emotion") is not None:
#                 return normalize_emotion_label(e.get("emotion"))

#     return "unknown"


# def keep_sample(record):
#     bad_consistency = {"inconsistent", "unclear"}
#     bad_emotions = {"unknown", "xxx", "oth", "other", None}

#     values = []
#     values.append(record.get("emotion_tone_consistency"))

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


# def keep_eval_sample(record):
#     """
#     Evaluation requires:
#     - valid gold emotion
#     - at least one gold timestamp span
#     """
#     bad_emotions = {"unknown", "xxx", "oth", "other", None}

#     gold_emotion = get_gold_emotion(record)

#     if gold_emotion in bad_emotions:
#         return False

#     gold_spans = get_gold_spans(record)

#     if len(gold_spans) == 0:
#         return False

#     return True


# # ============================================================
# # Timestamp tokens and timestamp metrics
# # ============================================================

# def make_timestamp_tokens(max_time=30.0, step=0.25):
#     return [f"<|{i * step:.2f}|>" for i in range(int(max_time / step) + 1)]


# def quantize_timestamps(text, max_time=30.0, step=0.25):
#     if not text:
#         return text

#     def repl(m):
#         t = float(m.group(1))
#         t = max(0.0, min(t, max_time))
#         q = round(t / step) * step
#         q = max(0.0, min(q, max_time))
#         return f"<|{q:.2f}|>"

#     return re.sub(r"<\|(\d+(?:\.\d+)?)\|>", repl, text)


# def shift_timestamp_tokens(text, shift_sec, max_time=30.0, step=0.25):
#     if not text:
#         return text

#     def repl(m):
#         t = float(m.group(1))
#         t = t + shift_sec
#         t = max(0.0, min(t, max_time))
#         q = round(t / step) * step
#         q = max(0.0, min(q, max_time))
#         return f"<|{q:.2f}|>"

#     return re.sub(r"<\|(\d+(?:\.\d+)?)\|>", repl, text)


# def parse_ts_token(token):
#     m = re.match(r"<\|(\d+(?:\.\d+)?)\|>", token)

#     if not m:
#         return None

#     return float(m.group(1))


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

#     for m in pattern.finditer(text):
#         start = float(m.group(1))
#         end = float(m.group(2))
#         spans.append((start, end))

#     if spans:
#         return spans

#     tokens = re.findall(r"<\|\d+(?:\.\d+)?\|>", text)
#     values = [parse_ts_token(t) for t in tokens]
#     values = [v for v in values if v is not None]

#     if len(values) < 2:
#         return []

#     fallback_spans = []

#     for i in range(0, len(values) - 1, 2):
#         start = values[i]
#         end = values[i + 1]
#         fallback_spans.append((start, end))

#     return fallback_spans


# def get_gold_spans(record):
#     """
#     Prefer timestamps from target text.

#     For your MELD example, this correctly returns:
#         [(0.00, 0.50)]

#     instead of falling back to:
#         start=0.0, end=0.504
#     """
#     target = get_target_text(record)
#     spans = extract_timestamp_spans(target)

#     if spans:
#         return spans

#     spans = []

#     for e in record.get("events", []):
#         if not isinstance(e, dict):
#             continue

#         start = e.get("start")
#         end = e.get("end")

#         if start is None:
#             start = e.get("start_sec")
#         if end is None:
#             end = e.get("end_sec")

#         if start is None or end is None:
#             continue

#         try:
#             spans.append((float(start), float(end)))
#         except Exception:
#             continue

#     return spans


# def timestamp_metrics_for_sample(gold_spans, pred_spans, tol=0.25):
#     """
#     Ordered span alignment.

#     Correct span = both start and end are within tolerance.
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
#         gs, ge = gold_spans[i]
#         ps, pe = pred_spans[i]

#         start_err = abs(ps - gs)
#         end_err = abs(pe - ge)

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
#     final_target_text,
#     sr=16000,
#     max_seconds=30.0,
#     pad_min=0.5,
#     pad_max=2.0,
#     pad_modes=("silence", "noise"),
#     noise_std=0.003,
# ):
#     audio = np.asarray(audio, dtype=np.float32)

#     start_pad_sec = random.uniform(pad_min, pad_max)
#     end_pad_sec = random.uniform(pad_min, pad_max)

#     start_mode = random.choice(pad_modes)
#     end_mode = random.choice(pad_modes)

#     start_pad = make_pad_audio(
#         start_pad_sec,
#         sr=sr,
#         mode=start_mode,
#         noise_std=noise_std,
#     )

#     end_pad = make_pad_audio(
#         end_pad_sec,
#         sr=sr,
#         mode=end_mode,
#         noise_std=noise_std,
#     )

#     augmented_audio = np.concatenate(
#         [start_pad, audio, end_pad],
#         axis=0,
#     ).astype(np.float32)

#     max_len = int(sr * max_seconds)
#     augmented_audio = augmented_audio[:max_len]

#     shifted_target = shift_timestamp_tokens(
#         final_target_text,
#         shift_sec=start_pad_sec,
#         max_time=max_seconds,
#         step=TIMESTAMP_STEP,
#     )

#     return augmented_audio, shifted_target


# def resolve_media_path(record, audio_root, video_root):
#     """
#     Chooses the audio/video file for training/evaluation.

#     For timestamp evaluation, the audio should match the target timeline.
#     Your MELD row has:
#         target_timeline = cropped_audio
#         audio_path_used_for_target = meld_devset/hybrid_cleaned_speech/...
#         audio_path = meld_devset/hybrid_cleaned_speech/...

#     So this function will correctly choose audio_path first.
#     """
#     audio_root = Path(audio_root)
#     video_root = Path(video_root)

#     # Highest priority: explicit target audio path if present.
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
#             p = Path(record[key])

#             if p.is_absolute():
#                 return p, "audio"

#             return audio_root / p, "audio"

#     for key in video_fields:
#         if record.get(key):
#             p = Path(record[key])

#             if p.is_absolute():
#                 return p, "video"

#             return video_root / p, "video"

#     events = record.get("events", [])

#     for e in events:
#         if not isinstance(e, dict):
#             continue

#         for key in audio_fields:
#             if e.get(key):
#                 p = Path(e[key])

#                 if p.is_absolute():
#                     return p, "audio"

#                 return audio_root / p, "audio"

#         for key in video_fields:
#             if e.get(key):
#                 p = Path(e[key])

#                 if p.is_absolute():
#                     return p, "video"

#                 return video_root / p, "video"

#     return None, None


# # ============================================================
# # Training dataset
# # ============================================================

# class AudioJsonlDataset(Dataset):
#     def __init__(
#         self,
#         config_path,
#         sr=16000,
#         max_seconds=30.0,
#         cache_dir=CACHE_AUDIO_DIR,
#         augment_edge_audio=True,
#     ):
#         self.sr = sr
#         self.max_seconds = max_seconds
#         self.cache_dir = Path(cache_dir)
#         self.augment_edge_audio = augment_edge_audio
#         self.samples = []

#         with open(config_path, "r", encoding="utf-8") as f:
#             dataset_configs = json.load(f)

#         for cfg in dataset_configs:
#             name = cfg["name"]
#             jsonl_path = Path(cfg["jsonl_path"])
#             audio_root = Path(cfg["audio_root"]) if cfg.get("audio_root") else jsonl_path.parent
#             video_root = Path(cfg["video_root"]) if cfg.get("video_root") else jsonl_path.parent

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
#                         max_time=max_seconds,
#                         step=TIMESTAMP_STEP,
#                     )

#                     media_path, media_type = resolve_media_path(
#                         record=r,
#                         audio_root=audio_root,
#                         video_root=video_root,
#                     )

#                     if media_path is None:
#                         continue

#                     self.samples.append({
#                         "id": r.get("id", media_path.stem),
#                         "dataset": r.get("dataset", name),
#                         "media_path": str(media_path),
#                         "media_type": media_type,
#                         "instruction": r.get(
#                             "instruction",
#                             "Describe the timestamped speech, vocal tone, and emotion label in the audio.",
#                         ),
#                         "final_target_text": target,
#                     })

#         print(f"Loaded {len(self.samples)} training samples.")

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

#         final_target_text = sample["final_target_text"]

#         if self.augment_edge_audio:
#             audio, final_target_text = add_random_start_end_padding(
#                 audio=audio,
#                 final_target_text=final_target_text,
#                 sr=self.sr,
#                 max_seconds=self.max_seconds,
#                 pad_min=PAD_MIN_SECONDS,
#                 pad_max=PAD_MAX_SECONDS,
#                 pad_modes=PAD_MODES,
#                 noise_std=NOISE_STD,
#             )

#         return {
#             "audio": audio,
#             "instruction": sample["instruction"],
#             "final_target_text": final_target_text,
#         }


# # ============================================================
# # Eval safety helpers
# # ============================================================

# def safe_name_for_file(name):
#     return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(name)).strip("_") or "dataset"


# def warn_or_raise(message, strict=False):
#     if strict:
#         raise RuntimeError(message)
#     print(f"[WARN] {message}")


# def is_fatal_eval_exception(exc):
#     msg = str(exc).lower()
#     fatal_terms = [
#         "out of memory",
#         "hip out of memory",
#         "cuda out of memory",
#         "nccl",
#         "rccl",
#         "collective",
#         "distributed",
#     ]
#     return any(term in msg for term in fatal_terms)


# # ============================================================
# # Generic JSONL devset for MELD and IEMOCAP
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
#         cache_dir=CACHE_EVAL_AUDIO_DIR,
#         max_samples=None,
#         strict_config=STRICT_EVAL_CONFIG,
#         skip_bad_samples=SKIP_BAD_EVAL_SAMPLES,
#     ):
#         self.name = name
#         self.jsonl_path = Path(jsonl_path)
#         self.audio_root = Path(audio_root) if audio_root else self.jsonl_path.parent
#         self.video_root = Path(video_root) if video_root else self.jsonl_path.parent
#         self.sr = sr
#         self.max_seconds = max_seconds
#         self.cache_dir = Path(cache_dir)
#         self.samples = []
#         self.skip_bad_samples = skip_bad_samples

#         skipped = defaultdict(int)
#         warned_missing_media = 0
#         warned_bad_line = 0

#         if not self.jsonl_path.exists():
#             warn_or_raise(
#                 f"[{self.name}] Eval JSONL does not exist: {self.jsonl_path}",
#                 strict=strict_config,
#             )
#             return

#         with self.jsonl_path.open("r", encoding="utf-8") as f:
#             for line_idx, line in enumerate(f, start=1):
#                 if not line.strip():
#                     continue

#                 try:
#                     record = json.loads(line)
#                 except Exception as e:
#                     skipped["bad_json"] += 1
#                     if warned_bad_line < 5:
#                         print(f"[WARN] [{self.name}] Bad JSON at line {line_idx}: {e}")
#                         warned_bad_line += 1
#                     if not skip_bad_samples:
#                         raise
#                     continue

#                 try:
#                     if not keep_eval_sample(record):
#                         skipped["invalid_gold"] += 1
#                         continue

#                     media_path, media_type = resolve_media_path(
#                         record=record,
#                         audio_root=self.audio_root,
#                         video_root=self.video_root,
#                     )

#                     if media_path is None:
#                         skipped["missing_media_field"] += 1
#                         continue

#                     media_path = Path(media_path)
#                     if not media_path.exists():
#                         skipped["missing_media_file"] += 1
#                         if warned_missing_media < 10:
#                             print(f"[WARN] [{self.name}] Missing eval media file: {media_path}")
#                             warned_missing_media += 1
#                         continue

#                     gold_text = get_target_text(record)
#                     if not gold_text:
#                         skipped["empty_gold_text"] += 1
#                         continue

#                     gold_text = normalize_emotions_in_text(gold_text)
#                     gold_text = quantize_timestamps(
#                         gold_text,
#                         max_time=max_seconds,
#                         step=TIMESTAMP_STEP,
#                     )

#                     record_for_gold = dict(record)
#                     record_for_gold["final_target_text"] = gold_text

#                     self.samples.append({
#                         "id": record.get("id", media_path.stem),
#                         "dataset": record.get("dataset", name),
#                         "record": record_for_gold,
#                         "media_path": str(media_path),
#                         "media_type": media_type,
#                         "gold_text": gold_text,
#                         "gold_emotion": get_gold_emotion(record_for_gold),
#                         "gold_spans": get_gold_spans(record_for_gold),
#                     })

#                     if max_samples is not None and len(self.samples) >= max_samples:
#                         break

#                 except Exception as e:
#                     skipped["other_load_error"] += 1
#                     print(f"[WARN] [{self.name}] Skipping eval line {line_idx} due to error: {repr(e)}")
#                     if not skip_bad_samples:
#                         raise
#                     continue

#         print(f"[{self.name}] Loaded {len(self.samples)} eval samples.")
#         if skipped:
#             print(f"[{self.name}] Skipped eval samples: {dict(skipped)}")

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


# def load_eval_datasets(
#     config_path,
#     sr=16000,
#     max_seconds=30.0,
#     cache_dir="./cached_eval_audio",
#     max_samples_per_dataset=None,
#     strict_config=STRICT_EVAL_CONFIG,
#     skip_bad_samples=SKIP_BAD_EVAL_SAMPLES,
# ):
#     config_path = Path(config_path)

#     if not config_path.exists():
#         warn_or_raise(
#             f"Eval config does not exist: {config_path}. Devset evaluation will be skipped.",
#             strict=strict_config,
#         )
#         return []

#     with config_path.open("r", encoding="utf-8") as f:
#         dataset_configs = json.load(f)

#     if not isinstance(dataset_configs, list):
#         warn_or_raise(
#             f"Eval config must be a list of dataset configs, got {type(dataset_configs).__name__}.",
#             strict=strict_config,
#         )
#         return []

#     datasets = []

#     for cfg_idx, cfg in enumerate(dataset_configs):
#         if not isinstance(cfg, dict):
#             warn_or_raise(
#                 f"Eval config item {cfg_idx} is not an object/dict; skipping it.",
#                 strict=strict_config,
#             )
#             continue

#         if "name" not in cfg or "jsonl_path" not in cfg:
#             warn_or_raise(
#                 f"Eval config item {cfg_idx} must contain at least 'name' and 'jsonl_path'; skipping it. Item={cfg}",
#                 strict=strict_config,
#             )
#             continue

#         ds = AudioJsonlEvalDataset(
#             name=cfg["name"],
#             jsonl_path=cfg["jsonl_path"],
#             audio_root=cfg.get("audio_root"),
#             video_root=cfg.get("video_root"),
#             sr=sr,
#             max_seconds=max_seconds,
#             cache_dir=cache_dir,
#             max_samples=max_samples_per_dataset,
#             strict_config=strict_config,
#             skip_bad_samples=skip_bad_samples,
#         )

#         if len(ds) == 0:
#             warn_or_raise(
#                 f"Eval dataset '{cfg['name']}' loaded 0 valid samples; skipping callback for this dataset.",
#                 strict=False,
#             )
#             continue

#         datasets.append(ds)

#     return datasets


# # ============================================================
# # Collator
# # ============================================================

# class QwenAudioCollator:
#     def __init__(self, processor, sr=16000):
#         self.processor = processor
#         self.sr = sr

#         self.system_prompt = (
#             "You are an affective audio expert in emotion recognition.\n\n"
#             # "Your task is to analyze the input audio, first infer the speaker’s vocal tone "
#             # "and delivery from audible evidence, and then produce the final emotion label.\n\n"
#             "Guidelines:\n"
#             "- Focus only on the audio.\n"
#             "- Infer tone and speech before emotion.\n"
#             "- Describe tone using audible cues such as pitch, loudness, speaking rate, "
#             "pauses, hesitation, tension, shakiness, breathiness, emphasis, sighing, "
#             "confidence, uncertainty, or sarcasm when clearly supported.\n"
#             "- Use the acoustic evidence to support the emotion label.\n"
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

#     def build_prompt_only(self):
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

#     def __call__(self, batch):
#         texts = []
#         audios = []

#         for ex in batch:
#             conversation = self.build_prompt_only() + [
#                 {
#                     "role": "assistant",
#                     "content": [{"type": "text", "text": ex["final_target_text"]}],
#                 }
#             ]

#             text = self.processor.apply_chat_template(
#                 conversation,
#                 add_generation_prompt=False,
#                 tokenize=False,
#             )

#             texts.append(text)
#             audios.append(ex["audio"])

#         batch = self.processor(
#             text=texts,
#             audio=audios,
#             sampling_rate=self.sr,
#             padding=True,
#             return_tensors="pt",
#         )

#         labels = batch["input_ids"].clone()

#         if self.processor.tokenizer.pad_token_id is not None:
#             labels[labels == self.processor.tokenizer.pad_token_id] = -100

#         assistant_marker = "<|im_start|>assistant"

#         for i, text in enumerate(texts):
#             if assistant_marker not in text:
#                 raise ValueError("Could not find assistant marker in chat template.")

#             prefix = text.split(assistant_marker)[0] + assistant_marker
#             prefix_ids = self.processor.tokenizer(
#                 prefix,
#                 add_special_tokens=False,
#             )["input_ids"]

#             labels[i, :len(prefix_ids)] = -100

#         batch["labels"] = labels

#         return batch


# # ============================================================
# # Distributed helpers
# # ============================================================

# def is_distributed():
#     return torch.distributed.is_available() and torch.distributed.is_initialized()


# def distributed_barrier():
#     if is_distributed():
#         torch.distributed.barrier()


# def get_distributed_rank():
#     if is_distributed():
#         return torch.distributed.get_rank()
#     return int(os.environ.get("RANK", "0"))


# def get_distributed_world_size():
#     if is_distributed():
#         return torch.distributed.get_world_size()
#     return int(os.environ.get("WORLD_SIZE", "1"))


# def gather_object_from_all_ranks(obj):
#     if not is_distributed():
#         return [obj]
#     gathered = [None for _ in range(torch.distributed.get_world_size())]
#     torch.distributed.all_gather_object(gathered, obj)
#     return gathered


# def unwrap_model_for_generation(model):
#     # DDP/FSDP wrappers do not always expose .generate directly.
#     return model.module if hasattr(model, "module") else model


# def get_model_device(model):
#     try:
#         return next(model.parameters()).device
#     except StopIteration:
#         return torch.device("cuda" if torch.cuda.is_available() else "cpu")


# def clear_gpu_cache():
#     """Release cached GPU memory between eval generation calls.

#     On ROCm, PyTorch still exposes this through torch.cuda.*.
#     This does not reduce model memory, but it can reduce fragmentation after generation.
#     """
#     if torch.cuda.is_available():
#         try:
#             torch.cuda.empty_cache()
#         except Exception as e:
#             print(f"[WARN] torch.cuda.empty_cache() failed: {repr(e)}")


# # ============================================================
# # Generation helper
# # ============================================================

# @torch.no_grad()
# def generate_prediction(
#     model,
#     processor,
#     collator,
#     audio,
#     sr=16000,
#     max_new_tokens=200,
# ):
#     text = processor.apply_chat_template(
#         collator.build_prompt_only(),
#         add_generation_prompt=True,
#         tokenize=False,
#     )

#     inputs = processor(
#         text=text,
#         audio=[audio],
#         sampling_rate=sr,
#         return_tensors="pt",
#         padding=True,
#     )

#     gen_model = unwrap_model_for_generation(model)
#     device = get_model_device(gen_model)

#     inputs = {
#         k: v.to(device) if hasattr(v, "to") else v
#         for k, v in inputs.items()
#     }

#     input_len = inputs["input_ids"].shape[1]

#     output_ids = gen_model.generate(
#         **inputs,
#         max_new_tokens=max_new_tokens,
#         do_sample=False,
#     )

#     # Important:
#     # Decode only new generated tokens.
#     # If you decode the full sequence, the prompt example timestamps
#     # <|0.00|> and <|0.25|> can pollute timestamp parsing.
#     gen_ids = output_ids[:, input_len:]

#     pred = processor.batch_decode(
#         gen_ids,
#         skip_special_tokens=False,
#     )[0]

#     return pred.strip()


# # ============================================================
# # Callbacks
# # ============================================================

# class GenerateFromTrainCallback(TrainerCallback):
#     def __init__(
#         self,
#         processor,
#         dataset,
#         collator,
#         num_samples=3,
#         every_n_steps=200,
#         max_new_tokens=180,
#         sr=16000,
#     ):
#         self.processor = processor
#         self.dataset = dataset
#         self.collator = collator
#         self.num_samples = num_samples
#         self.every_n_steps = every_n_steps
#         self.max_new_tokens = max_new_tokens
#         self.sr = sr

#     def on_step_end(self, args, state, control, model=None, **kwargs):
#         if state.global_step == 0 or state.global_step % self.every_n_steps != 0:
#             return

#         # In DDP, callbacks run on every rank. Only rank 0 should generate/print,
#         # while the other ranks wait here to avoid entering the next all-reduce early.
#         if not state.is_world_process_zero:
#             distributed_barrier()
#             return

#         print("\n" + "=" * 80)
#         print(f"Training generation samples at step {state.global_step}")
#         print("=" * 80)

#         model.eval()

#         indices = random.sample(
#             range(len(self.dataset)),
#             k=min(self.num_samples, len(self.dataset)),
#         )

#         for i, idx in enumerate(indices):
#             ex = self.dataset[idx]

#             pred = generate_prediction(
#                 model=model,
#                 processor=self.processor,
#                 collator=self.collator,
#                 audio=ex["audio"],
#                 sr=self.sr,
#                 max_new_tokens=self.max_new_tokens,
#             )

#             print(f"\n--- Train sample {i} ---")
#             print("TARGET:")
#             print(ex["final_target_text"])
#             print("\nPRED:")
#             print(pred)

#         model.train()
#         distributed_barrier()


# class JsonlEmotionTimestampEvalCallback(TrainerCallback):
#     """Generation-based JSONL devset evaluation that is safe for DDP/LUMI.

#     Important design choice:
#     - All ranks participate in evaluation.
#     - Each rank evaluates only indices where i % world_size == rank.
#     - At the end of each dataset, ranks briefly all_gather Python objects.
#     - Only rank 0 writes prediction/summary files and logs W&B metrics.

#     This avoids the unsafe pattern where rank 0 spends a long time generating
#     while every other rank sits in a barrier and can hit a process-group timeout.
#     """

#     def __init__(
#         self,
#         processor,
#         eval_datasets,
#         collator,
#         every_n_steps=500,
#         max_samples_per_dataset=200,
#         max_new_tokens=200,
#         sr=16000,
#         timestamp_tolerance=0.25,
#         output_dir="./eval_outputs",
#         print_first=3,
#         run_initial_eval=True,
#     ):
#         self.processor = processor
#         self.eval_datasets = eval_datasets
#         self.collator = collator
#         self.every_n_steps = every_n_steps
#         self.max_samples_per_dataset = max_samples_per_dataset
#         self.max_new_tokens = max_new_tokens
#         self.sr = sr
#         self.timestamp_tolerance = timestamp_tolerance
#         self.output_dir = Path(output_dir)
#         self.print_first = print_first
#         self.run_initial_eval = run_initial_eval

#     def _num_eval_items(self, dataset):
#         if self.max_samples_per_dataset is None:
#             return len(dataset)
#         return min(self.max_samples_per_dataset, len(dataset))

#     def _local_eval_records(self, dataset, state, model, n, rank, world_size):
#         records = []

#         # Shard by modulo so every rank gets approximately the same number of
#         # generation calls. This keeps the final all_gather wait short.
#         for i in range(rank, n, world_size):
#             try:
#                 ex = dataset[i]

#                 pred_text = generate_prediction(
#                     model=model,
#                     processor=self.processor,
#                     collator=self.collator,
#                     audio=ex["audio"],
#                     sr=self.sr,
#                     max_new_tokens=self.max_new_tokens,
#                 )
#             except Exception as e:
#                 if is_fatal_eval_exception(e):
#                     raise
#                 if EMPTY_CACHE_DURING_EVAL:
#                     clear_gpu_cache()
#                 records.append({
#                     "dataset_name": dataset.name,
#                     "index": i,
#                     "rank": rank,
#                     "eval_error": repr(e),
#                 })
#                 print(f"[WARN] rank {rank} [{dataset.name}] skipping eval index {i}: {repr(e)}")
#                 continue

#             if EMPTY_CACHE_DURING_EVAL:
#                 clear_gpu_cache()

#             gold_emotion = ex["gold_emotion"]
#             pred_emotion = extract_emotion_from_text(pred_text)

#             gold_spans = ex["gold_spans"]
#             pred_spans = extract_timestamp_spans(pred_text)

#             is_emotion_correct = pred_emotion == gold_emotion

#             records.append({
#                 "index": i,
#                 "rank": rank,
#                 "id": ex["id"],
#                 "dataset": ex["dataset"],
#                 "dataset_name": dataset.name,

#                 "gold_emotion": gold_emotion,
#                 "pred_emotion": pred_emotion,
#                 "emotion_correct": is_emotion_correct,

#                 "gold_spans": gold_spans,
#                 "pred_spans": pred_spans,

#                 "num_gold_spans": len(gold_spans),
#                 "num_pred_spans": len(pred_spans),

#                 "prediction": pred_text,
#                 "gold_text": ex["gold_text"],
#             })

#         return records

#     def _summarize_records(self, dataset_name, state, records, pred_path):
#         emotion_correct = 0
#         emotion_total = 0

#         ts_total_gold_spans = 0
#         ts_total_pred_spans = 0
#         ts_total_matched_spans = 0

#         ts_start_correct = 0
#         ts_end_correct = 0
#         ts_span_correct = 0

#         all_start_errors = []
#         all_end_errors = []
#         all_span_errors = []

#         missing_spans = 0
#         extra_spans = 0
#         skipped_eval_errors = 0

#         per_emotion = defaultdict(lambda: {"correct": 0, "total": 0})

#         for item in records:
#             if item.get("eval_error"):
#                 skipped_eval_errors += 1
#                 continue

#             gold_emotion = item["gold_emotion"]
#             pred_emotion = item["pred_emotion"]
#             is_emotion_correct = bool(item["emotion_correct"])

#             emotion_correct += int(is_emotion_correct)
#             emotion_total += 1

#             per_emotion[gold_emotion]["correct"] += int(is_emotion_correct)
#             per_emotion[gold_emotion]["total"] += 1

#             ts = timestamp_metrics_for_sample(
#                 gold_spans=item["gold_spans"],
#                 pred_spans=item["pred_spans"],
#                 tol=self.timestamp_tolerance,
#             )

#             ts_total_gold_spans += ts["n_gold_spans"]
#             ts_total_pred_spans += ts["n_pred_spans"]
#             ts_total_matched_spans += ts["n_matched_spans"]

#             missing_spans += ts["missing_spans"]
#             extra_spans += ts["extra_spans"]

#             ts_start_correct += ts["start_correct"]
#             ts_end_correct += ts["end_correct"]
#             ts_span_correct += ts["span_correct"]

#             all_start_errors.extend(ts["start_abs_errors"])
#             all_end_errors.extend(ts["end_abs_errors"])
#             all_span_errors.extend(ts["span_abs_errors"])

#         emotion_acc = emotion_correct / max(emotion_total, 1)
#         start_acc = ts_start_correct / max(ts_total_matched_spans, 1)
#         end_acc = ts_end_correct / max(ts_total_matched_spans, 1)
#         span_acc = ts_span_correct / max(ts_total_matched_spans, 1)

#         mean_start_mae = float(np.mean(all_start_errors)) if all_start_errors else None
#         mean_end_mae = float(np.mean(all_end_errors)) if all_end_errors else None
#         mean_span_mae = float(np.mean(all_span_errors)) if all_span_errors else None

#         per_emotion_summary = {
#             em: {
#                 "accuracy": v["correct"] / max(v["total"], 1),
#                 "correct": v["correct"],
#                 "total": v["total"],
#             }
#             for em, v in sorted(per_emotion.items())
#         }

#         return {
#             "dataset": dataset_name,
#             "step": state.global_step,
#             "num_samples": emotion_total,
#             "emotion_accuracy": emotion_acc,
#             "emotion_correct": emotion_correct,
#             "emotion_total": emotion_total,
#             "timestamp_tolerance_sec": self.timestamp_tolerance,
#             "timestamp_start_accuracy": start_acc,
#             "timestamp_end_accuracy": end_acc,
#             "timestamp_span_accuracy": span_acc,
#             "timestamp_start_mae_sec": mean_start_mae,
#             "timestamp_end_mae_sec": mean_end_mae,
#             "timestamp_span_mae_sec": mean_span_mae,
#             "total_gold_spans": ts_total_gold_spans,
#             "total_pred_spans": ts_total_pred_spans,
#             "total_matched_spans": ts_total_matched_spans,
#             "missing_spans": missing_spans,
#             "extra_spans": extra_spans,
#             "skipped_eval_errors": skipped_eval_errors,
#             "per_emotion": per_emotion_summary,
#             "predictions_path": str(pred_path),
#         }

#     def evaluate_one_dataset(self, dataset, state, model):
#         rank = get_distributed_rank()
#         world_size = get_distributed_world_size()
#         n = self._num_eval_items(dataset)

#         if n == 0:
#             if rank == 0:
#                 print(f"[WARN] Eval dataset {dataset.name} has zero valid samples; skipping.")
#             return None

#         if rank == 0:
#             print("\n" + "#" * 80)
#             print(f"Evaluating: {dataset.name}")
#             print(f"Eval samples: {n}; world_size: {world_size}; sharded generation across ranks")
#             print("#" * 80)

#         local_records = self._local_eval_records(
#             dataset=dataset,
#             state=state,
#             model=model,
#             n=n,
#             rank=rank,
#             world_size=world_size,
#         )

#         # This is the only collective in the eval pass. It happens after all ranks
#         # have evaluated their shards, so no rank waits through the whole eval.
#         gathered = gather_object_from_all_ranks(local_records)

#         if rank != 0:
#             return None

#         all_records = []
#         for rank_records in gathered:
#             if rank_records:
#                 all_records.extend(rank_records)
#         all_records.sort(key=lambda x: x.get("index", -1))

#         pred_dir = self.output_dir / "predictions"
#         pred_dir.mkdir(parents=True, exist_ok=True)
#         pred_path = pred_dir / f"{safe_name_for_file(dataset.name)}_step_{state.global_step}.jsonl"

#         with pred_path.open("w", encoding="utf-8") as f_pred:
#             for item in all_records:
#                 f_pred.write(json.dumps(item, ensure_ascii=False) + "\n")

#         printed = 0
#         for item in all_records:
#             if printed >= self.print_first:
#                 break
#             if item.get("eval_error"):
#                 continue
#             print("\n" + "-" * 80)
#             print(f"[{dataset.name}] sample {item['index']}: {item['id']}  (rank {item['rank']})")
#             print("-" * 80)
#             print("GOLD EMOTION:", item["gold_emotion"])
#             print("PRED EMOTION:", item["pred_emotion"])
#             print("EMOTION OK:", item["emotion_correct"])
#             print("GOLD SPANS:", item["gold_spans"])
#             print("PRED SPANS:", item["pred_spans"])
#             print("\nPRED TEXT:")
#             print(item["prediction"])
#             print("\nGOLD TEXT:")
#             print(item["gold_text"])
#             printed += 1

#         summary = self._summarize_records(
#             dataset_name=dataset.name,
#             state=state,
#             records=all_records,
#             pred_path=pred_path,
#         )

#         print("\n" + "#" * 80)
#         print(f"SUMMARY: {dataset.name}")
#         print("#" * 80)
#         print(json.dumps(summary, indent=2, ensure_ascii=False))

#         return summary

#     def run_eval(self, state, model):
#         rank = get_distributed_rank()
#         model.eval()

#         if EMPTY_CACHE_DURING_EVAL:
#             clear_gpu_cache()

#         try:
#             if rank == 0:
#                 print("\n" + "=" * 80)
#                 print(f"JSONL devset emotion + timestamp evaluation at step {state.global_step}")
#                 print("=" * 80)

#             all_summaries = []

#             for dataset in self.eval_datasets:
#                 summary = self.evaluate_one_dataset(
#                     dataset=dataset,
#                     state=state,
#                     model=model,
#                 )
#                 if rank == 0 and summary is not None:
#                     all_summaries.append(summary)

#             if rank == 0:
#                 if not all_summaries:
#                     print("[WARN] No eval summaries were produced at this step.")
#                     return

#                 summary_dir = self.output_dir / "summaries"
#                 summary_dir.mkdir(parents=True, exist_ok=True)
#                 summary_path = summary_dir / f"eval_step_{state.global_step}.json"

#                 with summary_path.open("w", encoding="utf-8") as f:
#                     json.dump(all_summaries, f, indent=2, ensure_ascii=False)

#                 try:
#                     import wandb

#                     if wandb.run is not None:
#                         log_data = {}

#                         for summary in all_summaries:
#                             prefix = summary["dataset"]
#                             log_data[f"{prefix}/emotion_accuracy"] = summary["emotion_accuracy"]
#                             log_data[f"{prefix}/timestamp_start_accuracy"] = summary["timestamp_start_accuracy"]
#                             log_data[f"{prefix}/timestamp_end_accuracy"] = summary["timestamp_end_accuracy"]
#                             log_data[f"{prefix}/timestamp_span_accuracy"] = summary["timestamp_span_accuracy"]

#                             if summary["timestamp_start_mae_sec"] is not None:
#                                 log_data[f"{prefix}/timestamp_start_mae_sec"] = summary["timestamp_start_mae_sec"]
#                             if summary["timestamp_end_mae_sec"] is not None:
#                                 log_data[f"{prefix}/timestamp_end_mae_sec"] = summary["timestamp_end_mae_sec"]
#                             if summary["timestamp_span_mae_sec"] is not None:
#                                 log_data[f"{prefix}/timestamp_span_mae_sec"] = summary["timestamp_span_mae_sec"]

#                             log_data[f"{prefix}/missing_spans"] = summary["missing_spans"]
#                             log_data[f"{prefix}/extra_spans"] = summary["extra_spans"]
#                             log_data[f"{prefix}/num_samples"] = summary["num_samples"]
#                             log_data[f"{prefix}/skipped_eval_errors"] = summary.get("skipped_eval_errors", 0)

#                         wandb.log(log_data, step=state.global_step)

#                 except Exception as e:
#                     print(f"WandB logging failed during eval: {e}")

#         finally:
#             if EMPTY_CACHE_DURING_EVAL:
#                 clear_gpu_cache()
#             model.train()

#     def _run_eval_all_ranks(self, state, model):
#         # All ranks run eval on their own shard. Do not put nonzero ranks in a
#         # long barrier while rank 0 generates, because that can timeout on LUMI.
#         self.run_eval(state, model)

#     def on_train_begin(self, args, state, control, model=None, **kwargs):
#         if not self.run_initial_eval:
#             return

#         if state.is_world_process_zero:
#             print("\nRunning initial sharded JSONL devset evaluation before training...")

#         self._run_eval_all_ranks(state, model)

#     def on_step_end(self, args, state, control, model=None, **kwargs):
#         if state.global_step == 0:
#             return

#         if state.global_step % self.every_n_steps != 0:
#             return

#         self._run_eval_all_ranks(state, model)


# # ============================================================
# # Model
# # ============================================================

# def load_model_and_processor(model_id, use_4bit=True, bf16=True):
#     processor = AutoProcessor.from_pretrained(model_id)

#     timestamp_tokens = make_timestamp_tokens(
#         max_time=MAX_SECONDS,
#         step=TIMESTAMP_STEP,
#     )

#     processor.tokenizer.add_special_tokens(
#         {"additional_special_tokens": timestamp_tokens}
#     )

#     if processor.tokenizer.pad_token is None:
#         processor.tokenizer.pad_token = processor.tokenizer.eos_token

#     quant_config = None

#     if use_4bit:
#         quant_config = BitsAndBytesConfig(
#             load_in_4bit=True,
#             bnb_4bit_quant_type="nf4",
#             bnb_4bit_compute_dtype=torch.bfloat16 if bf16 else torch.float16,
#             bnb_4bit_use_double_quant=True,
#         )

#     model = Qwen2AudioForConditionalGeneration.from_pretrained(
#         model_id,
#         torch_dtype=torch.bfloat16 if bf16 else torch.float16,
#         quantization_config=quant_config,
#     )

#     model.resize_token_embeddings(len(processor.tokenizer))
#     model.config.use_cache = False

#     if use_4bit:
#         model = prepare_model_for_kbit_training(model)

#     lora_config = LoraConfig(
#         r=16,
#         lora_alpha=32,
#         lora_dropout=0.05,
#         bias="none",
#         task_type="CAUSAL_LM",
#         target_modules=[
#             "q_proj",
#             "k_proj",
#             "v_proj",
#             "o_proj",
#             "gate_proj",
#             "up_proj",
#             "down_proj",
#         ],
#         modules_to_save=[
#             "multi_modal_projector",
#         ],
#     )

#     model = get_peft_model(model, lora_config)

#     for name, param in model.named_parameters():
#         if "multi_modal_projector" in name:
#             param.requires_grad = True

#     model.print_trainable_parameters()
#     return model, processor


# # ============================================================
# # Main
# # ============================================================

# def main():
#     Path(OUTPUT_DIR).mkdir(parents=True, exist_ok=True)
#     Path(CACHE_AUDIO_DIR).mkdir(parents=True, exist_ok=True)
#     Path(CACHE_EVAL_AUDIO_DIR).mkdir(parents=True, exist_ok=True)

#     print("=" * 80)
#     print("LUMI / distributed training configuration")
#     print("=" * 80)
#     print(f"WORK: {WORK}")
#     print(f"TRAIN_CONFIG: {TRAIN_CONFIG}")
#     print(f"EVAL_CONFIG: {EVAL_CONFIG}")
#     print(f"OUTPUT_DIR: {OUTPUT_DIR}")
#     print(f"CACHE_AUDIO_DIR: {CACHE_AUDIO_DIR}")
#     print(f"CACHE_EVAL_AUDIO_DIR: {CACHE_EVAL_AUDIO_DIR}")
#     print(f"RUN_DEVSET_EVAL: {RUN_DEVSET_EVAL}")
#     print(f"RUN_INITIAL_EVAL: {RUN_INITIAL_EVAL}")
#     print(f"EVAL_MAX_SAMPLES_PER_DATASET: {EVAL_MAX_SAMPLES_PER_DATASET}")
#     print(f"EVAL_MAX_NEW_TOKENS: {EVAL_MAX_NEW_TOKENS}")
#     print(f"TRAIN_GEN_MAX_NEW_TOKENS: {TRAIN_GEN_MAX_NEW_TOKENS}")
#     print(f"EMPTY_CACHE_DURING_EVAL: {EMPTY_CACHE_DURING_EVAL}")
#     print(f"STRICT_EVAL_CONFIG: {STRICT_EVAL_CONFIG}")
#     print(f"SKIP_BAD_EVAL_SAMPLES: {SKIP_BAD_EVAL_SAMPLES}")
#     print(f"USE_4BIT: {USE_4BIT}")
#     print(f"BF16: {BF16}")
#     print(f"torch.cuda.is_available(): {torch.cuda.is_available()}")
#     print(f"torch.cuda.device_count(): {torch.cuda.device_count()}")
#     print("=" * 80)

#     model, processor = load_model_and_processor(
#         model_id=MODEL_ID,
#         use_4bit=USE_4BIT,
#         bf16=BF16,
#     )

#     train_dataset = AudioJsonlDataset(
#         config_path=TRAIN_CONFIG,
#         sr=SR,
#         max_seconds=MAX_SECONDS,
#         cache_dir=CACHE_AUDIO_DIR,
#         augment_edge_audio=AUGMENT_EDGE_AUDIO,
#     )

#     if RUN_DEVSET_EVAL:
#         # Sharded eval requires every rank to load the same eval datasets, because
#         # each rank generates predictions for a different subset of indices.
#         eval_datasets = load_eval_datasets(
#             config_path=EVAL_CONFIG,
#             sr=SR,
#             max_seconds=MAX_SECONDS,
#             cache_dir=CACHE_EVAL_AUDIO_DIR,
#             max_samples_per_dataset=EVAL_MAX_SAMPLES_PER_DATASET,
#             strict_config=STRICT_EVAL_CONFIG,
#             skip_bad_samples=SKIP_BAD_EVAL_SAMPLES,
#         )
#         if get_distributed_rank() == 0 and len(eval_datasets) == 0:
#             print("[WARN] RUN_DEVSET_EVAL=true, but no valid eval datasets were loaded. Eval callback will still be registered safely.")
#     else:
#         eval_datasets = []
#         if get_distributed_rank() == 0:
#             print("Devset evaluation is disabled: skipping eval dataset loading and eval callback.")

#     collator = QwenAudioCollator(
#         processor=processor,
#         sr=SR,
#     )

#     args = TrainingArguments(
#         output_dir=OUTPUT_DIR,
#         run_name=WANDB_RUN_NAME,

#         num_train_epochs=NUM_TRAIN_EPOCHS,
#         learning_rate=LEARNING_RATE,

#         per_device_train_batch_size=PER_DEVICE_TRAIN_BATCH_SIZE,
#         gradient_accumulation_steps=GRADIENT_ACCUMULATION_STEPS,

#         logging_steps=LOGGING_STEPS,
#         save_steps=SAVE_STEPS,
#         save_total_limit=8,

#         bf16=BF16,
#         fp16=not BF16,

#         gradient_checkpointing=True,
#         gradient_checkpointing_kwargs={"use_reentrant": False},
#         remove_unused_columns=False,

#         optim="paged_adamw_8bit" if USE_4BIT else "adamw_torch",
#         warmup_ratio=0.03,
#         lr_scheduler_type="cosine",

#         dataloader_num_workers=DATALOADER_NUM_WORKERS,
#         dataloader_pin_memory=DATALOADER_PIN_MEMORY,

#         ddp_find_unused_parameters=False,
#         save_on_each_node=False,
#         log_on_each_node=False,

#         report_to=REPORT_TO,
#     )

#     callbacks = [
#         GenerateFromTrainCallback(
#             processor=processor,
#             dataset=train_dataset,
#             collator=collator,
#             num_samples=3,
#             every_n_steps=TRAIN_GEN_EVERY_N_STEPS,
#             max_new_tokens=200,
#             sr=SR,
#         )
#     ]

#     if RUN_DEVSET_EVAL and len(eval_datasets) > 0:
#         callbacks.append(
#             JsonlEmotionTimestampEvalCallback(
#                 processor=processor,
#                 eval_datasets=eval_datasets,
#                 collator=collator,
#                 every_n_steps=EVAL_EVERY_N_STEPS,
#                 max_samples_per_dataset=EVAL_MAX_SAMPLES_PER_DATASET,
#                 max_new_tokens=EVAL_MAX_NEW_TOKENS,
#                 sr=SR,
#                 timestamp_tolerance=TIMESTAMP_TOLERANCE,
#                 output_dir=Path(OUTPUT_DIR) / "devset_eval",
#                 print_first=EVAL_PRINT_FIRST,
#                 run_initial_eval=RUN_INITIAL_EVAL,
#             )
#         )

#     trainer = Trainer(
#         model=model,
#         args=args,
#         train_dataset=train_dataset,
#         data_collator=collator,
#         callbacks=callbacks,
#     )

#     trainer.train()

#     trainer.save_model(OUTPUT_DIR)
#     processor.save_pretrained(OUTPUT_DIR)

#     print(f"Saved model to {OUTPUT_DIR}")


# if __name__ == "__main__":
#     main()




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
    str(WORK / "checkpoints" / "qwen2_lora"),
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
WANDB_RUN_NAME = "qwen2_lora"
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
EMPTY_CACHE_DURING_EVAL = env_bool("EMPTY_CACHE_DURING_EVAL", True)
REPORT_TO = os.environ.get("REPORT_TO", "wandb")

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


def extract_emotion_from_text(text):
    if not text:
        return "unknown"

    matches = re.findall(
        r"\[emotion\]\s*([A-Za-z0-9_+-]+)",
        text,
        flags=re.IGNORECASE,
    )

    if not matches:
        return "unknown"

    return normalize_emotion_label(matches[-1])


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


def get_gold_emotion(record):
    """
    Prefer target text because this is the exact output format the model learns.
    Fallback to record-level and event-level emotion fields.
    """
    target = get_target_text(record)
    em = extract_emotion_from_text(target)

    if em != "unknown":
        return em

    if record.get("emotion") is not None:
        return normalize_emotion_label(record.get("emotion"))

    events = record.get("events", [])

    if events:
        for e in reversed(events):
            if isinstance(e, dict) and e.get("emotion") is not None:
                return normalize_emotion_label(e.get("emotion"))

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
    - valid gold emotion
    - at least one gold timestamp span
    """
    bad_emotions = {"unknown", "xxx", "oth", "other", None}

    gold_emotion = get_gold_emotion(record)

    if gold_emotion in bad_emotions:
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

    start_pad_sec = random.uniform(pad_min, pad_max)
    end_pad_sec = random.uniform(pad_min, pad_max)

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

    max_len = int(sr * max_seconds)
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
    ):
        self.sr = sr
        self.max_seconds = max_seconds
        self.cache_dir = Path(cache_dir)
        self.augment_edge_audio = augment_edge_audio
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
                    })

        print(f"Loaded {len(self.samples)} training samples.")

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

        batch["labels"] = labels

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
        sr=16000,
    ):
        self.processor = processor
        self.dataset = dataset
        self.collator = collator
        self.num_samples = num_samples
        self.every_n_steps = every_n_steps
        self.max_new_tokens = max_new_tokens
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

            pred = generate_prediction(
                model=model,
                processor=self.processor,
                collator=self.collator,
                audio=ex["audio"],
                sr=self.sr,
                max_new_tokens=self.max_new_tokens,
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
        self.max_samples_per_dataset = None #BANG
        self.max_new_tokens = max_new_tokens
        self.sr = sr
        self.timestamp_tolerance = timestamp_tolerance
        self.output_dir = Path(output_dir)
        self.print_first = print_first
        self.run_initial_eval = run_initial_eval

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

                pred_text = generate_prediction(
                    model=model,
                    processor=self.processor,
                    collator=self.collator,
                    audio=ex["audio"],
                    sr=self.sr,
                    max_new_tokens=self.max_new_tokens,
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

            gold_emotion = ex["gold_emotion"]
            pred_emotion = extract_emotion_from_text(pred_text)

            gold_spans = ex["gold_spans"]
            pred_spans = extract_timestamp_spans(pred_text)

            is_emotion_correct = pred_emotion == gold_emotion

            records.append({
                "index": i,
                "rank": rank,
                "id": ex["id"],
                "dataset": ex["dataset"],
                "dataset_name": dataset.name,

                "gold_emotion": gold_emotion,
                "pred_emotion": pred_emotion,
                "emotion_correct": is_emotion_correct,

                "gold_spans": gold_spans,
                "pred_spans": pred_spans,

                "num_gold_spans": len(gold_spans),
                "num_pred_spans": len(pred_spans),

                "prediction": pred_text,
                "gold_text": ex["gold_text"],
            })

        return records

    def _summarize_records(self, dataset_name, state, records, pred_path):
        emotion_correct = 0
        emotion_total = 0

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

            gold_emotion = item["gold_emotion"]
            pred_emotion = item["pred_emotion"]
            is_emotion_correct = bool(item["emotion_correct"])

            emotion_correct += int(is_emotion_correct)
            emotion_total += 1

            per_emotion[gold_emotion]["correct"] += int(is_emotion_correct)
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

        emotion_acc = emotion_correct / max(emotion_total, 1)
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
            "num_samples": emotion_total,
            "emotion_accuracy": emotion_acc,
            "emotion_correct": emotion_correct,
            "emotion_total": emotion_total,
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
            print("GOLD EMOTION:", item["gold_emotion"])
            print("PRED EMOTION:", item["pred_emotion"])
            print("EMOTION OK:", item["emotion_correct"])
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
                    return

                summary_dir = self.output_dir / "summaries"
                summary_dir.mkdir(parents=True, exist_ok=True)
                summary_path = summary_dir / f"eval_step_{state.global_step}.json"

                with summary_path.open("w", encoding="utf-8") as f:
                    json.dump(all_summaries, f, indent=2, ensure_ascii=False)

                try:
                    import wandb

                    if wandb.run is not None:
                        log_data = {}

                        for summary in all_summaries:
                            prefix = summary["dataset"]
                            log_data[f"{prefix}/emotion_accuracy"] = summary["emotion_accuracy"]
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
        GenerateFromTrainCallback(
            processor=processor,
            dataset=train_dataset,
            collator=collator,
            num_samples=3,
            every_n_steps=TRAIN_GEN_EVERY_N_STEPS,
            max_new_tokens=200,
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
                sr=SR,
                timestamp_tolerance=TIMESTAMP_TOLERANCE,
                output_dir=Path(OUTPUT_DIR) / "devset_eval",
                print_first=EVAL_PRINT_FIRST,
                run_initial_eval=RUN_INITIAL_EVAL,
            )
        )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_dataset,
        data_collator=collator,
        callbacks=callbacks,
    )

    trainer.train()

    trainer.save_model(OUTPUT_DIR)
    processor.save_pretrained(OUTPUT_DIR)

    print(f"Saved model to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()