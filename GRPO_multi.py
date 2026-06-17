
# import argparse
# import hashlib
# import json
# import random
# import re
# import string
# import subprocess
# from pathlib import Path

# import librosa
# import numpy as np
# import torch
# import torch.distributed as dist
# import torch.nn.functional as F
# import yaml
# import wandb
# from peft import PeftModel, prepare_model_for_kbit_training
# from sentence_transformers import SentenceTransformer
# from accelerate import Accelerator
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

#     project = cfg_get(cfg, "wandb.project", "qwen2-audio-grpo")
#     entity = cfg_get(cfg, "wandb.entity", None)
#     run_name = cfg_get(cfg, "wandb.run_name", None)
#     tags = cfg_get(cfg, "wandb.tags", None)
#     mode = cfg_get(cfg, "wandb.mode", "online")

#     run = wandb.init(
#         project=project,
#         entity=entity,
#         name=run_name,
#         tags=tags,
#         config=cfg,
#         mode=mode,
#     )

#     print(f"WandB enabled: project={project}, run={run.name}")
#     return run


# def wandb_log_completion_table(global_step, sample, result):
#     if wandb.run is None:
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
#     "joy": "joy",
#     "excitement": "excitement",
#     "surprise": "surprise",
#     "fear": "fear",
#     "disgust": "disgust",
# }


# def normalize_emotion_label(label):
#     if label is None:
#         return "unknown"

#     key = str(label).strip().lower()
#     return EMOTION_MAP.get(key, key)


# def extract_emotion_from_text(text):
#     matches = re.findall(
#         r"\[emotion\]\s*([A-Za-z0-9_+-]+)",
#         str(text),
#         flags=re.IGNORECASE,
#     )

#     if not matches:
#         return "unknown"

#     return normalize_emotion_label(matches[-1])


# def normalize_emotions_in_text(text):
#     def repl(m):
#         return f"[emotion] {normalize_emotion_label(m.group(1))}"

#     return re.sub(
#         r"\[emotion\]\s*([A-Za-z0-9_+-]+)",
#         repl,
#         str(text),
#     )


# def keep_sample(record):
#     bad_consistency = {"inconsistent", "unclear"}
#     bad_emotions = {"unknown", "xxx", "oth", None}

#     values = [record.get("emotion_tone_consistency")]

#     for e in record.get("events", []):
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
# ):
#     audio = np.asarray(audio, dtype=np.float32)

#     start_pad_sec = random.uniform(pad_min, pad_max)
#     end_pad_sec = random.uniform(pad_min, pad_max)

#     start_mode = random.choice(tuple(pad_modes))
#     end_mode = random.choice(tuple(pad_modes))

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
#         target_text,
#         shift_sec=start_pad_sec,
#         max_time=max_seconds,
#         step=0.25,
#     )

#     return augmented_audio, shifted_target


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


# def parse_target_text(target_text):
#     start, end = extract_timestamps(target_text)

#     return {
#         "gold_speech": extract_speech(target_text),
#         "gold_tone": extract_tone(target_text),
#         "gold_emotion": extract_emotion_from_text(target_text),
#         "gold_start": start,
#         "gold_end": end,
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
#         self.cache_dir = Path(cfg_get(cfg, "data.cache_dir", "./cached_audio_manual_grpo"))
#         self.augment_edge_audio = bool(cfg_get(cfg, "augmentation.augment_edge_audio", True))
#         self.prompt_builder = prompt_builder

#         self.pad_min = float(cfg_get(cfg, "augmentation.pad_min_seconds", 0.5))
#         self.pad_max = float(cfg_get(cfg, "augmentation.pad_max_seconds", 2.0))
#         self.pad_modes = tuple(cfg_get(cfg, "augmentation.pad_modes", ["silence", "noise"]))
#         self.noise_std = float(cfg_get(cfg, "augmentation.noise_std", 0.003))

#         self.samples = []
#         max_samples = cfg_get(cfg, "data.max_train_samples", None)

#         config_path = Path(cfg_get(cfg, "data.train_config"))

#         with open(config_path, "r", encoding="utf-8") as f:
#             dataset_configs = json.load(f)

#         for ds_cfg in dataset_configs:
#             name = ds_cfg["name"]
#             jsonl_path = Path(ds_cfg["jsonl_path"])

#             audio_root = (
#                 Path(ds_cfg["audio_root"])
#                 if ds_cfg.get("audio_root")
#                 else jsonl_path.parent
#             )

#             video_root = (
#                 Path(ds_cfg["video_root"])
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

#                     target = r.get("target_text")
#                     if target is None:
#                         continue

#                     target = normalize_emotions_in_text(target)
#                     target = quantize_timestamps(
#                         target,
#                         max_time=self.max_seconds,
#                         step=0.25,
#                     )

#                     media_path = None
#                     media_type = None

#                     if r.get("original_audio_path"):
#                         media_path = audio_root / r["original_audio_path"]
#                         media_type = "audio"
#                     elif r.get("audio_path"):
#                         media_path = audio_root / r["audio_path"]
#                         media_type = "audio"
#                     elif r.get("source_wav"):
#                         media_path = audio_root / r["source_wav"]
#                         media_type = "audio"
#                     elif r.get("trimmed_wav"):
#                         media_path = audio_root / r["trimmed_wav"]
#                         media_type = "audio"
#                     elif r.get("video_path"):
#                         media_path = video_root / r["video_path"]
#                         media_type = "video"
#                     elif r.get("source_video"):
#                         media_path = video_root / r["source_video"]
#                         media_type = "video"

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
#                         "gold_tone": parsed["gold_tone"],
#                         "gold_emotion": parsed["gold_emotion"],
#                         "gold_start": parsed["gold_start"],
#                         "gold_end": parsed["gold_end"],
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
#             )

#             parsed = parse_target_text(target_text)
#         else:
#             parsed = {
#                 "gold_speech": sample["gold_speech"],
#                 "gold_tone": sample["gold_tone"],
#                 "gold_emotion": sample["gold_emotion"],
#                 "gold_start": sample["gold_start"],
#                 "gold_end": sample["gold_end"],
#             }

#         return {
#             "prompt": self.prompt_builder.build_prompt(),
#             "audio": audio,
#             "id": sample["id"],
#             "dataset": sample["dataset"],
#             "target_text": target_text,
#             "gold_speech": parsed["gold_speech"],
#             "gold_tone": parsed["gold_tone"],
#             "gold_emotion": parsed["gold_emotion"],
#             "gold_start": parsed["gold_start"],
#             "gold_end": parsed["gold_end"],
#         }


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

#     def format_reward_single(self, text):
#         lower = str(text).lower()

#         has_speech = "[speech]" in lower
#         has_tone = "[tone]" in lower
#         has_emotion = "[emotion]" in lower

#         start, end = extract_timestamps(text)

#         has_valid_time = (
#             start is not None
#             and end is not None
#             and end > start
#             and 0.0 <= start <= self.max_seconds
#             and 0.0 <= end <= self.max_seconds
#         )

#         score = 0.0
#         score += 0.25 if has_speech else 0.0
#         score += 0.25 if has_tone else 0.0
#         score += 0.25 if has_emotion else 0.0
#         score += 0.25 if has_valid_time else 0.0

#         return float(score)

#     def timestamp_reward_single(self, text, gold_start, gold_end):
#         pred_start, pred_end = extract_timestamps(text)

#         if pred_start is None or pred_end is None:
#             return 0.0

#         if gold_start is None or gold_end is None:
#             return 0.0

#         if pred_end <= pred_start:
#             return 0.0

#         try:
#             gold_start = float(gold_start)
#             gold_end = float(gold_end)
#         except Exception:
#             return 0.0

#         err = abs(pred_start - gold_start) + abs(pred_end - gold_end)

#         return float(max(0.0, 1.0 - err / self.timestamp_tolerance))

#     def emotion_reward_single(self, text, gold_emotion):
#         pred = extract_emotion_from_text(text)
#         gold = normalize_emotion_label(gold_emotion)

#         return 1.0 if pred == gold else 0.0

#     def speech_reward_single(self, text, gold_speech):
#         if gold_speech is None or str(gold_speech).strip() == "":
#             return None

#         pred_speech = extract_speech(text)

#         if pred_speech.strip() == "":
#             return 0.0

#         wer = word_error_rate(pred_speech, str(gold_speech))

#         if wer is None:
#             return None

#         if wer <= self.max_allowed_wer:
#             return 1.0

#         return float(
#             max(
#                 0.0,
#                 1.0 - ((wer - self.max_allowed_wer) / (1.0 - self.max_allowed_wer)),
#             )
#         )

#     def tone_rewards_batch(self, completions, gold_tone):
#         if gold_tone is None or str(gold_tone).strip() == "":
#             return [None for _ in completions]

#         pred_tones = []
#         valid_indices = []
#         rewards = [0.0 for _ in completions]

#         for i, text in enumerate(completions):
#             pred_tone = extract_tone(text)

#             if pred_tone.strip() == "":
#                 rewards[i] = 0.0
#                 continue

#             pred_tones.append(pred_tone)
#             valid_indices.append(i)

#         if len(valid_indices) == 0:
#             return rewards

#         gold_tones = [str(gold_tone)] * len(pred_tones)

#         with torch.no_grad():
#             pred_emb = self.tone_encoder.encode(
#                 pred_tones,
#                 convert_to_tensor=True,
#                 normalize_embeddings=True,
#                 show_progress_bar=False,
#             )

#             gold_emb = self.tone_encoder.encode(
#                 gold_tones,
#                 convert_to_tensor=True,
#                 normalize_embeddings=True,
#                 show_progress_bar=False,
#             )

#             sims = (pred_emb * gold_emb).sum(dim=-1)
#             sims = ((sims + 1.0) / 2.0).detach().cpu().tolist()

#         for idx, score in zip(valid_indices, sims):
#             rewards[idx] = float(score)

#         return rewards

#     def score_completions(self, completions, sample):
#         tone_rewards = self.tone_rewards_batch(
#             completions=completions,
#             gold_tone=sample.get("gold_tone", ""),
#         )

#         all_scores = []
#         all_details = []

#         for text, tone_score in zip(completions, tone_rewards):
#             fmt = self.format_reward_single(text)

#             ts = self.timestamp_reward_single(
#                 text,
#                 gold_start=sample.get("gold_start"),
#                 gold_end=sample.get("gold_end"),
#             )

#             emo = self.emotion_reward_single(
#                 text,
#                 gold_emotion=sample.get("gold_emotion"),
#             )

#             speech = self.speech_reward_single(
#                 text,
#                 gold_speech=sample.get("gold_speech", ""),
#             )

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
#                 "speech": speech,
#                 "tone": tone_score,
#                 "final": float(final_reward),
#             })

#         return all_scores, all_details


# # ============================================================
# # Model helpers
# # ============================================================

# def check_timestamp_tokens(processor):
#     vocab = processor.tokenizer.get_vocab()

#     required = ["<|0.00|>", "<|0.25|>", "<|1.00|>", "<|30.00|>"]
#     missing = [tok for tok in required if tok not in vocab]

#     if missing:
#         raise ValueError(
#             "Missing timestamp tokens in tokenizer. "
#             f"Missing: {missing}. "
#             "The timestamp tokens must be added before loading/resizing the model."
#         )

#     print("Timestamp token check passed.")


# def validate_lora_dir(path):
#     path = Path(path)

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

#     if main_proc:
#         print(f"Loading processor from base model: {base_model_id}")

#     processor = AutoProcessor.from_pretrained(
#         base_model_id,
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

#     check_timestamp_tokens(processor)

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
#         base_model.gradient_checkpointing_enable()
#         try:
#             base_model.enable_input_require_grads()
#         except Exception:
#             pass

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

#     text = text.replace("assistant", "", 1).strip()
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
#     max_new_tokens = int(cfg_get(cfg, "training.max_new_tokens", 180))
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

# def compute_group_advantages(rewards, device):
#     rewards = torch.tensor(
#         rewards,
#         dtype=torch.float32,
#         device=device,
#     )

#     mean = rewards.mean()
#     std = rewards.std(unbiased=False)

#     if std.item() < 1e-8:
#         advantages = torch.zeros_like(rewards)
#     else:
#         advantages = (rewards - mean) / (std + 1e-8)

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

#         if not accelerator.is_main_process:
#             return

#         model_to_save = accelerator.unwrap_model(model)
#     else:
#         model_to_save = model

#     save_dir.mkdir(parents=True, exist_ok=True)

#     model_to_save.save_pretrained(save_dir)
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
# ):
#     output_dir = cfg_get(cfg, "model.output_dir", "./qwen2_audio_manual_grpo")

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

#     global_step = 0
#     update_step = 0
#     backward_since_update = 0

#     policy_model.train()
#     optimizer.zero_grad(set_to_none=True)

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
#                 print(f"ratio_mean={result['ratio_mean']:.6f}")
#                 print(f"clip_fraction={result['clip_fraction']:.6f}")
#                 print(f"rewards={result['rewards']}")
#                 print(f"advantages={result['advantages']}")

#                 if len(result["reward_details"]) > 0:
#                     print("\nReward details for completion 0:")
#                     print(json.dumps(result["reward_details"][0], indent=2))

#                 if len(result["completions"]) > 0:
#                     print("\nTarget:")
#                     print(sample["target_text"])

#                     print("\nCompletion 0:")
#                     print(result["completions"][0])

#                 print("=" * 100)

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

#             if torch.cuda.is_available() and global_step % 20 == 0:
#                 torch.cuda.empty_cache()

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

#     seed = int(cfg_get(cfg, "training.seed", 42))
#     set_seed(seed)

#     wandb_run = init_wandb(cfg)

#     device = "cuda" if torch.cuda.is_available() else "cpu"

#     print("Loading policy model from base model + SFT LoRA adapter...")

#     policy_model, processor = load_policy_model_and_processor(cfg)

#     use_kl_penalty = bool(cfg_get(cfg, "kl.use_kl_penalty", True))

#     if use_kl_penalty:
#         print("Loading frozen reference model for KL penalty...")

#         ref_model = load_reference_model(
#             cfg=cfg,
#             tokenizer_len=len(processor.tokenizer),
#         )
#     else:
#         ref_model = None
#         print("KL penalty disabled.")

#     prompt_builder = QwenAudioPromptBuilder()

#     train_dataset = AudioJsonlManualGrpoDataset(
#         cfg=cfg,
#         prompt_builder=prompt_builder,
#     )

#     if len(train_dataset) == 0:
#         raise RuntimeError("No training samples loaded.")

#     print("Building reward computer...")

#     reward_computer = RewardComputer(
#         cfg=cfg,
#         device=device,
#     )

#     print("\nExample sample:")
#     ex = train_dataset[0]
#     print("id:", ex["id"])
#     print("dataset:", ex["dataset"])
#     print("target_text:", ex["target_text"])
#     print("gold_speech:", ex["gold_speech"])
#     print("gold_tone:", ex["gold_tone"])
#     print("gold_emotion:", ex["gold_emotion"])
#     print("gold_start:", ex["gold_start"])
#     print("gold_end:", ex["gold_end"])

#     print("\nStarting GRPO training...")

#     try:
#         train_manual_grpo(
#             policy_model=policy_model,
#             ref_model=ref_model,
#             processor=processor,
#             train_dataset=train_dataset,
#             reward_computer=reward_computer,
#             cfg=cfg,
#             wandb_run=wandb_run,
#         )
#     finally:
#         if wandb_run is not None:
#             wandb.finish()


# if __name__ == "__main__":
#     main()



import argparse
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
import wandb
from peft import PeftModel, prepare_model_for_kbit_training
from sentence_transformers import SentenceTransformer
from accelerate import Accelerator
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


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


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

    project = cfg_get(cfg, "wandb.project", "qwen2-audio-grpo")
    entity = cfg_get(cfg, "wandb.entity", None)
    run_name = cfg_get(cfg, "wandb.run_name", None)
    tags = cfg_get(cfg, "wandb.tags", None)
    mode = cfg_get(cfg, "wandb.mode", "online")

    run = wandb.init(
        project=project,
        entity=entity,
        name=run_name,
        tags=tags,
        config=cfg,
        mode=mode,
    )

    print(f"WandB enabled: project={project}, run={run.name}")
    return run


def wandb_log_completion_table(global_step, sample, result):
    if wandb.run is None:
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
    matches = re.findall(
        r"\[emotion\]\s*([A-Za-z0-9_+-]+)",
        str(text),
        flags=re.IGNORECASE,
    )

    if not matches:
        return "unknown"

    return normalize_emotion_label(matches[-1])


def normalize_emotions_in_text(text):
    def repl(m):
        return f"[emotion] {normalize_emotion_label(m.group(1))}"

    return re.sub(
        r"\[emotion\]\s*([A-Za-z0-9_+-]+)",
        repl,
        str(text),
    )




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


def get_gold_emotion(record):
    """
    Prefer target text because this is the exact output format the model learns.
    Fallback to record-level and event-level emotion fields.
    """
    target = get_target_text(record)
    emotion = extract_emotion_from_text(target)

    if emotion != "unknown":
        return emotion

    if record.get("emotion") is not None:
        return normalize_emotion_label(record.get("emotion"))

    events = record.get("events", [])
    for event in reversed(events):
        if isinstance(event, dict) and event.get("emotion") is not None:
            return normalize_emotion_label(event.get("emotion"))

    return "unknown"

def keep_sample(record):
    bad_consistency = {"inconsistent", "unclear"}
    bad_emotions = {"unknown", "xxx", "oth", None}

    values = [record.get("emotion_tone_consistency")]

    for e in record.get("events", []):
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
        em = normalize_emotion_label(e.get("emotion"))
        if em in bad_emotions:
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
    Evaluation requires a valid gold emotion and at least one gold timestamp span.
    """
    bad_emotions = {"unknown", "xxx", "oth", "other", None}

    gold_emotion = get_gold_emotion(record)
    if gold_emotion in bad_emotions:
        return False

    gold_spans = get_gold_spans(record)
    if len(gold_spans) == 0:
        return False

    return True


def timestamp_metrics_for_sample(gold_spans, pred_spans, tol=0.25):
    """
    Ordered span alignment. A span is correct only when both start and end are
    within tolerance.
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
        gold_start, gold_end = gold_spans[i]
        pred_start, pred_end = pred_spans[i]

        start_err = abs(pred_start - gold_start)
        end_err = abs(pred_end - gold_end)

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
    target_text,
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

    start_mode = random.choice(tuple(pad_modes))
    end_mode = random.choice(tuple(pad_modes))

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
        target_text,
        shift_sec=start_pad_sec,
        max_time=max_seconds,
        step=0.25,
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

    for key in audio_fields:
        if record.get(key):
            path = Path(record[key])
            if path.is_absolute():
                return path, "audio"
            return audio_root / path, "audio"

    for key in video_fields:
        if record.get(key):
            path = Path(record[key])
            if path.is_absolute():
                return path, "video"
            return video_root / path, "video"

    for event in record.get("events", []):
        if not isinstance(event, dict):
            continue

        for key in audio_fields:
            if event.get(key):
                path = Path(event[key])
                if path.is_absolute():
                    return path, "audio"
                return audio_root / path, "audio"

        for key in video_fields:
            if event.get(key):
                path = Path(event[key])
                if path.is_absolute():
                    return path, "video"
                return video_root / path, "video"

    return None, None

# ============================================================
# Text parsing helpers
# ============================================================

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


def extract_timestamps(text):
    text = str(text)

    m = re.search(
        r"from\s+<\|(\d+(?:\.\d+)?)\|>s?\s+to\s+<\|(\d+(?:\.\d+)?)\|>s?",
        text,
        flags=re.IGNORECASE,
    )

    if m:
        return float(m.group(1)), float(m.group(2))

    toks = re.findall(r"<\|(\d+(?:\.\d+)?)\|>", text)

    if len(toks) >= 2:
        return float(toks[0]), float(toks[1])

    return None, None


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


def parse_target_text(target_text):
    start, end = extract_timestamps(target_text)

    return {
        "gold_speech": extract_speech(target_text),
        "gold_tone": extract_tone(target_text),
        "gold_emotion": extract_emotion_from_text(target_text),
        "gold_start": start,
        "gold_end": end,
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
        self.sr = int(cfg_get(cfg, "data.sr", 16000))
        self.max_seconds = float(cfg_get(cfg, "data.max_seconds", 30.0))
        self.cache_dir = Path(cfg_get(cfg, "data.cache_dir", "./cached_audio_manual_grpo"))
        self.augment_edge_audio = bool(cfg_get(cfg, "augmentation.augment_edge_audio", True))
        self.prompt_builder = prompt_builder

        self.pad_min = float(cfg_get(cfg, "augmentation.pad_min_seconds", 0.5))
        self.pad_max = float(cfg_get(cfg, "augmentation.pad_max_seconds", 2.0))
        self.pad_modes = tuple(cfg_get(cfg, "augmentation.pad_modes", ["silence", "noise"]))
        self.noise_std = float(cfg_get(cfg, "augmentation.noise_std", 0.003))

        self.samples = []
        max_samples = cfg_get(cfg, "data.max_train_samples", None)

        config_path = Path(cfg_get(cfg, "data.train_config"))

        with open(config_path, "r", encoding="utf-8") as f:
            dataset_configs = json.load(f)

        for ds_cfg in dataset_configs:
            name = ds_cfg["name"]
            jsonl_path = Path(ds_cfg["jsonl_path"])

            audio_root = (
                Path(ds_cfg["audio_root"])
                if ds_cfg.get("audio_root")
                else jsonl_path.parent
            )

            video_root = (
                Path(ds_cfg["video_root"])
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
                        "gold_tone": parsed["gold_tone"],
                        "gold_emotion": parsed["gold_emotion"],
                        "gold_start": parsed["gold_start"],
                        "gold_end": parsed["gold_end"],
                    })

                    if max_samples is not None and len(self.samples) >= int(max_samples):
                        break

            if max_samples is not None and len(self.samples) >= int(max_samples):
                break

        print(f"Loaded {len(self.samples)} GRPO samples.")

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

        target_text = sample["target_text"]

        if self.augment_edge_audio:
            audio, target_text = add_random_start_end_padding(
                audio=audio,
                target_text=target_text,
                sr=self.sr,
                max_seconds=self.max_seconds,
                pad_min=self.pad_min,
                pad_max=self.pad_max,
                pad_modes=self.pad_modes,
                noise_std=self.noise_std,
            )

            parsed = parse_target_text(target_text)
        else:
            parsed = {
                "gold_speech": sample["gold_speech"],
                "gold_tone": sample["gold_tone"],
                "gold_emotion": sample["gold_emotion"],
                "gold_start": sample["gold_start"],
                "gold_end": sample["gold_end"],
            }

        return {
            "prompt": self.prompt_builder.build_prompt(),
            "audio": audio,
            "id": sample["id"],
            "dataset": sample["dataset"],
            "target_text": target_text,
            "gold_speech": parsed["gold_speech"],
            "gold_tone": parsed["gold_tone"],
            "gold_emotion": parsed["gold_emotion"],
            "gold_start": parsed["gold_start"],
            "gold_end": parsed["gold_end"],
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
    ):
        self.name = name
        self.jsonl_path = Path(jsonl_path)
        self.audio_root = Path(audio_root) if audio_root else self.jsonl_path.parent
        self.video_root = Path(video_root) if video_root else self.jsonl_path.parent
        self.sr = sr
        self.max_seconds = max_seconds
        self.timestamp_step = timestamp_step
        self.cache_dir = Path(cache_dir)
        self.samples = []

        with self.jsonl_path.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue

                record = json.loads(line)

                if not keep_eval_sample(record):
                    continue

                media_path, media_type = resolve_media_path(
                    record=record,
                    audio_root=self.audio_root,
                    video_root=self.video_root,
                )

                if media_path is None:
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
                    "dataset": record.get("dataset", name),
                    "record": record_for_gold,
                    "media_path": str(media_path),
                    "media_type": media_type,
                    "gold_text": gold_text,
                    "gold_emotion": get_gold_emotion(record_for_gold),
                    "gold_spans": get_gold_spans(record_for_gold),
                })

                if max_samples is not None and len(self.samples) >= int(max_samples):
                    break

        print(f"[{self.name}] Loaded {len(self.samples)} eval samples.")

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

    config_path = Path(config_path)
    if not config_path.exists():
        raise FileNotFoundError(f"Eval config not found: {config_path}")

    sr = int(cfg_get(cfg, "data.sr", 16000))
    max_seconds = float(cfg_get(cfg, "data.max_seconds", 30.0))
    timestamp_step = float(cfg_get(cfg, "data.timestamp_step", 0.25))
    cache_dir = cfg_get(cfg, "eval.cache_dir", "./cached_eval_audio_manual_grpo")
    max_samples = cfg_get(cfg, "eval.max_samples_per_dataset", None)

    with config_path.open("r", encoding="utf-8") as f:
        dataset_configs = json.load(f)

    eval_datasets = []
    for ds_cfg in dataset_configs:
        ds = AudioJsonlEvalDataset(
            name=ds_cfg["name"],
            jsonl_path=ds_cfg["jsonl_path"],
            audio_root=ds_cfg.get("audio_root"),
            video_root=ds_cfg.get("video_root"),
            sr=sr,
            max_seconds=max_seconds,
            timestamp_step=timestamp_step,
            cache_dir=cache_dir,
            max_samples=max_samples,
        )
        eval_datasets.append(ds)

    return eval_datasets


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


def evaluate_one_dataset_grpo(
    model,
    processor,
    prompt_builder,
    dataset,
    cfg,
    global_step,
):
    sr = int(cfg_get(cfg, "data.sr", 16000))
    max_new_tokens = int(cfg_get(cfg, "eval.max_new_tokens", 200))
    timestamp_tolerance = float(cfg_get(cfg, "eval.timestamp_tolerance", 0.25))
    print_first = int(cfg_get(cfg, "eval.print_first", 3))
    output_dir = Path(cfg_get(cfg, "eval.output_dir", cfg_get(cfg, "model.output_dir", "./qwen2_audio_manual_grpo")))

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

    per_emotion = defaultdict(lambda: {"correct": 0, "total": 0})

    pred_dir = output_dir / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)
    pred_path = pred_dir / f"{dataset.name}_step_{global_step}.jsonl"

    max_samples = cfg_get(cfg, "eval.max_samples_per_dataset", None)
    # n = len(dataset) if max_samples is None else min(int(max_samples), len(dataset))
    n = len(dataset)

    with pred_path.open("w", encoding="utf-8") as f_pred:
        for i in range(n):
            ex = dataset[i]

            pred_text = generate_eval_prediction(
                model=model,
                processor=processor,
                prompt_builder=prompt_builder,
                audio=ex["audio"],
                sr=sr,
                max_new_tokens=max_new_tokens,
            )

            gold_emotion = ex["gold_emotion"]
            pred_emotion = extract_emotion_from_text(pred_text)

            gold_spans = ex["gold_spans"]
            pred_spans = extract_timestamp_spans(pred_text)

            is_emotion_correct = pred_emotion == gold_emotion

            emotion_correct += int(is_emotion_correct)
            emotion_total += 1

            per_emotion[gold_emotion]["correct"] += int(is_emotion_correct)
            per_emotion[gold_emotion]["total"] += 1

            ts = timestamp_metrics_for_sample(
                gold_spans=gold_spans,
                pred_spans=pred_spans,
                tol=timestamp_tolerance,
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

            item = {
                "id": ex["id"],
                "dataset": ex["dataset"],
                "gold_emotion": gold_emotion,
                "pred_emotion": pred_emotion,
                "emotion_correct": is_emotion_correct,
                "gold_spans": gold_spans,
                "pred_spans": pred_spans,
                "num_gold_spans": len(gold_spans),
                "num_pred_spans": len(pred_spans),
                "prediction": pred_text,
                "gold_text": ex["gold_text"],
            }

            f_pred.write(json.dumps(item, ensure_ascii=False) + "\n")

            if i < print_first:
                print("\n" + "-" * 80)
                print(f"[{dataset.name}] sample {i}: {ex['id']}")
                print("-" * 80)
                print("GOLD EMOTION:", gold_emotion)
                print("PRED EMOTION:", pred_emotion)
                print("EMOTION OK:", is_emotion_correct)
                print("GOLD SPANS:", gold_spans)
                print("PRED SPANS:", pred_spans)
                print("\nPRED TEXT:")
                print(pred_text)
                print("\nGOLD TEXT:")
                print(ex["gold_text"])

    emotion_acc = emotion_correct / max(emotion_total, 1)

    start_acc = ts_start_correct / max(ts_total_matched_spans, 1)
    end_acc = ts_end_correct / max(ts_total_matched_spans, 1)
    span_acc = ts_span_correct / max(ts_total_matched_spans, 1)

    mean_start_mae = float(np.mean(all_start_errors)) if all_start_errors else None
    mean_end_mae = float(np.mean(all_end_errors)) if all_end_errors else None
    mean_span_mae = float(np.mean(all_span_errors)) if all_span_errors else None

    per_emotion_summary = {
        em: {
            "accuracy": values["correct"] / max(values["total"], 1),
            "correct": values["correct"],
            "total": values["total"],
        }
        for em, values in sorted(per_emotion.items())
    }

    summary = {
        "dataset": dataset.name,
        "step": global_step,
        "num_samples": emotion_total,
        "emotion_accuracy": emotion_acc,
        "emotion_correct": emotion_correct,
        "emotion_total": emotion_total,
        "timestamp_tolerance_sec": timestamp_tolerance,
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
        "per_emotion": per_emotion_summary,
        "predictions_path": str(pred_path),
    }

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
    if not eval_datasets:
        return []

    if accelerator is not None:
        accelerator.wait_for_everyone()

    main_proc = accelerator is None or accelerator.is_main_process

    all_summaries = []

    if main_proc:
        model_for_eval = (
            accelerator.unwrap_model(policy_model)
            if accelerator is not None
            else policy_model
        )

        print("\n" + "=" * 80)
        print(f"JSONL devset emotion + timestamp evaluation at step {global_step}")
        print("=" * 80)

        for dataset in eval_datasets:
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
            )

            all_summaries.append(summary)

            print("\n" + "#" * 80)
            print(f"SUMMARY: {dataset.name}")
            print("#" * 80)
            print(json.dumps(summary, indent=2, ensure_ascii=False))

        output_dir = Path(cfg_get(cfg, "eval.output_dir", cfg_get(cfg, "model.output_dir", "./qwen2_audio_manual_grpo")))
        summary_dir = output_dir / "summaries"
        summary_dir.mkdir(parents=True, exist_ok=True)
        summary_path = summary_dir / f"eval_step_{global_step}.json"

        with summary_path.open("w", encoding="utf-8") as f:
            json.dump(all_summaries, f, indent=2, ensure_ascii=False)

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

            wandb.log(log_data, step=global_step)

    if accelerator is not None:
        accelerator.wait_for_everyone()

    policy_model.train()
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

    def format_reward_single(self, text):
        lower = str(text).lower()

        has_speech = "[speech]" in lower
        has_tone = "[tone]" in lower
        has_emotion = "[emotion]" in lower

        start, end = extract_timestamps(text)

        has_valid_time = (
            start is not None
            and end is not None
            and end > start
            and 0.0 <= start <= self.max_seconds
            and 0.0 <= end <= self.max_seconds
        )

        score = 0.0
        score += 0.25 if has_speech else 0.0
        score += 0.25 if has_tone else 0.0
        score += 0.25 if has_emotion else 0.0
        score += 0.25 if has_valid_time else 0.0

        return float(score)

    def timestamp_reward_single(self, text, gold_start, gold_end):
        pred_start, pred_end = extract_timestamps(text)

        if pred_start is None or pred_end is None:
            return 0.0

        if gold_start is None or gold_end is None:
            return 0.0

        if pred_end <= pred_start:
            return 0.0

        try:
            gold_start = float(gold_start)
            gold_end = float(gold_end)
        except Exception:
            return 0.0

        err = abs(pred_start - gold_start) + abs(pred_end - gold_end)

        return float(max(0.0, 1.0 - err / self.timestamp_tolerance))

    def emotion_reward_single(self, text, gold_emotion):
        pred = extract_emotion_from_text(text)
        gold = normalize_emotion_label(gold_emotion)

        return 1.0 if pred == gold else 0.0

    def speech_reward_single(self, text, gold_speech):
        if gold_speech is None or str(gold_speech).strip() == "":
            return None

        pred_speech = extract_speech(text)

        if pred_speech.strip() == "":
            return 0.0

        wer = word_error_rate(pred_speech, str(gold_speech))

        if wer is None:
            return None

        if wer <= self.max_allowed_wer:
            return 1.0

        return float(
            max(
                0.0,
                1.0 - ((wer - self.max_allowed_wer) / (1.0 - self.max_allowed_wer)),
            )
        )

    def tone_rewards_batch(self, completions, gold_tone):
        if gold_tone is None or str(gold_tone).strip() == "":
            return [None for _ in completions]

        pred_tones = []
        valid_indices = []
        rewards = [0.0 for _ in completions]

        for i, text in enumerate(completions):
            pred_tone = extract_tone(text)

            if pred_tone.strip() == "":
                rewards[i] = 0.0
                continue

            pred_tones.append(pred_tone)
            valid_indices.append(i)

        if len(valid_indices) == 0:
            return rewards

        gold_tones = [str(gold_tone)] * len(pred_tones)

        with torch.no_grad():
            pred_emb = self.tone_encoder.encode(
                pred_tones,
                convert_to_tensor=True,
                normalize_embeddings=True,
                show_progress_bar=False,
            )

            gold_emb = self.tone_encoder.encode(
                gold_tones,
                convert_to_tensor=True,
                normalize_embeddings=True,
                show_progress_bar=False,
            )

            sims = (pred_emb * gold_emb).sum(dim=-1)
            sims = ((sims + 1.0) / 2.0).detach().cpu().tolist()

        for idx, score in zip(valid_indices, sims):
            rewards[idx] = float(score)

        return rewards

    def score_completions(self, completions, sample):
        tone_rewards = self.tone_rewards_batch(
            completions=completions,
            gold_tone=sample.get("gold_tone", ""),
        )

        all_scores = []
        all_details = []

        for text, tone_score in zip(completions, tone_rewards):
            fmt = self.format_reward_single(text)

            ts = self.timestamp_reward_single(
                text,
                gold_start=sample.get("gold_start"),
                gold_end=sample.get("gold_end"),
            )

            emo = self.emotion_reward_single(
                text,
                gold_emotion=sample.get("gold_emotion"),
            )

            speech = self.speech_reward_single(
                text,
                gold_speech=sample.get("gold_speech", ""),
            )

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
            weights = [w / weight_sum for w in weights]

            final_reward = sum(w * c for w, c in zip(weights, components))

            all_scores.append(float(final_reward))

            all_details.append({
                "format": fmt,
                "timestamp": ts,
                "emotion": emo,
                "speech": speech,
                "tone": tone_score,
                "final": float(final_reward),
            })

        return all_scores, all_details


# ============================================================
# Model helpers
# ============================================================

def check_timestamp_tokens(processor):
    vocab = processor.tokenizer.get_vocab()

    required = ["<|0.00|>", "<|0.25|>", "<|1.00|>", "<|30.00|>"]
    missing = [tok for tok in required if tok not in vocab]

    if missing:
        raise ValueError(
            "Missing timestamp tokens in tokenizer. "
            f"Missing: {missing}. "
            "The timestamp tokens must be added before loading/resizing the model."
        )

    print("Timestamp token check passed.")


def validate_lora_dir(path):
    path = Path(path)

    if not (path / "adapter_config.json").exists():
        raise FileNotFoundError(
            f"Could not find adapter_config.json in: {path}\n\n"
            "This is not a valid PEFT LoRA adapter directory.\n"
            "Set model.sft_checkpoint_dir to the folder that directly contains:\n"
            "- adapter_config.json\n"
            "- adapter_model.safetensors or adapter_model.bin"
        )

    return str(path)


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

    main_proc = accelerator is None or accelerator.is_main_process

    processor_source = cfg_get(cfg, "model.processor_dir", None)

    if processor_source is None:
        sft_path = Path(sft_checkpoint_dir)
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

    check_timestamp_tokens(processor)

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
        base_model.gradient_checkpointing_enable()
        try:
            base_model.enable_input_require_grads()
        except Exception:
            pass

    if use_4bit:
        base_model = prepare_model_for_kbit_training(base_model)

    if main_proc:
        print(f"Loading trainable LoRA adapter from: {sft_checkpoint_dir}")

    model = PeftModel.from_pretrained(
        base_model,
        sft_checkpoint_dir,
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

    text = text.replace("assistant", "", 1).strip()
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


def decode_generated_only(processor, output_ids, prompt_len):
    gen_ids = output_ids[:, prompt_len:]

    raw_texts = processor.batch_decode(
        gen_ids,
        skip_special_tokens=False,
    )

    texts = [
        clean_generated_completion(t, processor.tokenizer)
        for t in raw_texts
    ]

    return texts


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
    max_new_tokens = int(cfg_get(cfg, "training.max_new_tokens", 180))
    temperature = float(cfg_get(cfg, "training.temperature", 0.9))
    top_p = float(cfg_get(cfg, "training.top_p", 0.95))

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

    completions = decode_generated_only(
        processor=processor,
        output_ids=output_ids,
        prompt_len=prompt_len,
    )

    return completions



# ============================================================
# Log-prob and KL computation
# ============================================================

def build_full_inputs_for_completion(processor, prompt, audio, completion_text, sr, model):
    conversation = prompt + [
        {
            "role": "assistant",
            "content": [{"type": "text", "text": completion_text}],
        }
    ]

    full_text = processor.apply_chat_template(
        conversation,
        add_generation_prompt=False,
        tokenize=False,
    )

    prompt_text = processor.apply_chat_template(
        prompt,
        add_generation_prompt=True,
        tokenize=False,
    )

    full_inputs = processor(
        text=[full_text],
        audio=[audio],
        sampling_rate=sr,
        return_tensors="pt",
        padding=True,
    )

    prompt_inputs = processor(
        text=[prompt_text],
        audio=[audio],
        sampling_rate=sr,
        return_tensors="pt",
        padding=True,
    )

    prompt_len = prompt_inputs["input_ids"].shape[1]

    full_inputs = move_to_model_device(full_inputs, model)

    return full_inputs, prompt_len


def token_logprobs_and_mask(model, processor, prompt, audio, completion_text, sr):
    full_inputs, prompt_len = build_full_inputs_for_completion(
        processor=processor,
        prompt=prompt,
        audio=audio,
        completion_text=completion_text,
        sr=sr,
        model=model,
    )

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
    completion_start = max(prompt_len - 1, 0)
    completion_mask[:, completion_start:] = 1.0

    if attention_mask is not None:
        shifted_attention = attention_mask[:, 1:].float()
        completion_mask = completion_mask * shifted_attention

    return selected_logprobs, completion_mask


def sequence_mean_logprob_from_tokens(token_logprobs, completion_mask):
    completion_len = completion_mask.sum().clamp(min=1.0)
    return (token_logprobs * completion_mask).sum() / completion_len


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

def compute_group_advantages(rewards, device):
    rewards = torch.tensor(
        rewards,
        dtype=torch.float32,
        device=device,
    )

    mean = rewards.mean()
    std = rewards.std(unbiased=False)

    if std.item() < 1e-8:
        advantages = torch.zeros_like(rewards)
    else:
        advantages = (rewards - mean) / (std + 1e-8)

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
    prompt = sample["prompt"]
    audio = sample["audio"]
    sr = int(cfg_get(cfg, "data.sr", 16000))

    generation_model = (
        accelerator.unwrap_model(policy_model)
        if accelerator is not None
        else policy_model
    )

    local_completions = generate_completions(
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
        "completions": local_completions,
        "rewards": local_reward_values,
        "reward_details": local_reward_details,
    }

    gathered_payloads = all_gather_object(local_payload)
    gathered_payloads = sorted(gathered_payloads, key=lambda x: x["rank"])

    all_completions = flatten_list([p["completions"] for p in gathered_payloads])
    all_reward_values = flatten_list([p["rewards"] for p in gathered_payloads])
    all_reward_details = flatten_list([p["reward_details"] for p in gathered_payloads])

    device = get_model_device(policy_model)
    rewards, advantages = compute_group_advantages(
        all_reward_values,
        device=device,
    )

    local_rank = get_rank()
    local_start = 0

    for payload in gathered_payloads:
        if payload["rank"] == local_rank:
            break
        local_start += len(payload["completions"])

    local_end = local_start + len(local_completions)
    local_advantages = advantages[local_start:local_end]

    if advantages.abs().sum().item() == 0.0:
        return {
            "did_backward": False,
            "loss": 0.0,
            "policy_loss": 0.0,
            "kl_loss": 0.0,
            "reward_mean": rewards.mean().item(),
            "reward_std": rewards.std(unbiased=False).item(),
            "ratio_mean": 1.0,
            "clip_fraction": 0.0,
            "rewards": all_reward_values,
            "advantages": advantages.detach().cpu().tolist(),
            "completions": all_completions,
            "reward_details": all_reward_details,
        }

    policy_model.train()

    use_kl_penalty = bool(cfg_get(cfg, "kl.use_kl_penalty", True))
    use_non_negative_kl = bool(cfg_get(cfg, "kl.use_non_negative_kl", True))
    kl_beta = float(cfg_get(cfg, "kl.beta", 0.01))

    grad_accum_steps = int(cfg_get(cfg, "training.grad_accum_steps", 1))
    clip_epsilon = float(cfg_get(cfg, "grpo.clip_epsilon", 0.2))

    local_num_generations = max(len(local_completions), 1)

    total_loss_value = 0.0
    total_policy_loss_value = 0.0
    total_kl_loss_value = 0.0
    total_ratio_value = 0.0
    total_clip_fraction_value = 0.0

    for completion, advantage in zip(local_completions, local_advantages):
        # Old log-probs are computed with the current policy before the update.
        # In this manual implementation, clipping is still weak unless you add
        # a rollout buffer / multiple update epochs.
        policy_model.eval()
        with torch.no_grad():
            old_logprobs, old_mask = token_logprobs_and_mask(
                model=policy_model,
                processor=processor,
                prompt=prompt,
                audio=audio,
                completion_text=completion,
                sr=sr,
            )
            old_logprobs = old_logprobs.detach()
            old_mask = old_mask.detach()

        policy_model.train()

        current_logprobs, completion_mask = token_logprobs_and_mask(
            model=policy_model,
            processor=processor,
            prompt=prompt,
            audio=audio,
            completion_text=completion,
            sr=sr,
        )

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
                    processor=processor,
                    prompt=prompt,
                    audio=audio,
                    completion_text=completion,
                    sr=sr,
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
        scaled_loss_i = loss_i / grad_accum_steps / local_num_generations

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
        del old_mask
        del current_logprobs
        del completion_mask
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

def save_checkpoint(model, processor, save_dir, accelerator=None):
    save_dir = Path(save_dir)

    if accelerator is not None:
        accelerator.wait_for_everyone()

        if not accelerator.is_main_process:
            return

        model_to_save = accelerator.unwrap_model(model)
    else:
        model_to_save = model

    save_dir.mkdir(parents=True, exist_ok=True)

    model_to_save.save_pretrained(save_dir)
    processor.save_pretrained(save_dir)

    print(f"Saved checkpoint to {save_dir}")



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
    output_dir = cfg_get(cfg, "model.output_dir", "./qwen2_audio_grpo")

    learning_rate = float(cfg_get(cfg, "training.learning_rate", 1e-6))
    num_epochs = int(cfg_get(cfg, "training.num_epochs", 1))
    grad_accum_steps = int(cfg_get(cfg, "training.grad_accum_steps", 8))
    max_grad_norm = float(cfg_get(cfg, "training.max_grad_norm", 1.0))
    log_every_steps = int(cfg_get(cfg, "training.log_every_steps", 10))
    save_every_steps = int(cfg_get(cfg, "training.save_every_steps", 250))
    seed = int(cfg_get(cfg, "training.seed", 42))

    main_proc = accelerator is None or accelerator.is_main_process
    use_wandb = wandb_run is not None and main_proc

    wandb_log_every_steps = int(cfg_get(cfg, "wandb.log_every_steps", log_every_steps))
    wandb_log_completions_every_steps = int(
        cfg_get(cfg, "wandb.log_completions_every_steps", save_every_steps)
    )

    optimizer = AdamW(
        [p for p in policy_model.parameters() if p.requires_grad],
        lr=learning_rate,
    )

    if accelerator is not None:
        policy_model, optimizer = accelerator.prepare(policy_model, optimizer)

    global_step = 0
    update_step = 0
    backward_since_update = 0

    policy_model.train()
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

    for epoch in range(num_epochs):
        indices = list(range(len(train_dataset)))

        # All ranks must see the same sample order so that gathered completions
        # belong to the same audio/target group.
        epoch_rng = random.Random(seed + epoch)
        epoch_rng.shuffle(indices)

        for _, idx in enumerate(indices):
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

            if result["did_backward"]:
                backward_since_update += 1

            if backward_since_update >= grad_accum_steps:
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
                    detail0 = result["reward_details"][0]

                    log_dict.update({
                        "reward_components/format": detail0.get("format"),
                        "reward_components/timestamp": detail0.get("timestamp"),
                        "reward_components/emotion": detail0.get("emotion"),
                        "reward_components/speech": detail0.get("speech"),
                        "reward_components/tone": detail0.get("tone"),
                        "reward_components/final": detail0.get("final"),
                    })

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

            if global_step % save_every_steps == 0:
                save_dir = Path(output_dir) / f"checkpoint-{global_step}"
                save_checkpoint(
                    policy_model,
                    processor,
                    save_dir,
                    accelerator=accelerator,
                )

                if use_wandb:
                    wandb.log(
                        {
                            "checkpoint/global_step": global_step,
                            "checkpoint/path": str(save_dir),
                        },
                        step=global_step,
                    )

            if torch.cuda.is_available() and global_step % 20 == 0:
                torch.cuda.empty_cache()

    if backward_since_update > 0:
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

    save_checkpoint(
        policy_model,
        processor,
        output_dir,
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

    accelerator = Accelerator()

    cfg = load_yaml_config(args.config)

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
        ex = train_dataset[0]
        print("id:", ex["id"])
        print("dataset:", ex["dataset"])
        print("target_text:", ex["target_text"])
        print("gold_speech:", ex["gold_speech"])
        print("gold_tone:", ex["gold_tone"])
        print("gold_emotion:", ex["gold_emotion"])
        print("gold_start:", ex["gold_start"])
        print("gold_end:", ex["gold_end"])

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
        if accelerator.is_main_process and wandb_run is not None:
            wandb.finish()


if __name__ == "__main__":
    main()
