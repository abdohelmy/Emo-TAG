# # import argparse
# # import gc
# # import json
# # import re
# # import subprocess
# # from pathlib import Path
# # from collections import defaultdict, Counter

# # import numpy as np
# # import librosa
# # import torch

# # from transformers import (
# #     AutoProcessor,
# #     AutoModel,
# #     Qwen2AudioForConditionalGeneration,
# # )


# # # ============================================================
# # # Default config
# # # ============================================================

# # SR = 16000
# # MAX_SECONDS = 30.0

# # WANDB_PROJECT = "qwen2-audio-emotion"
# # WANDB_RUN_NAME = "baseline-qwen2-afnext-emotion-eval"
# # WANDB_ENTITY = None

# # DEFAULT_MODELS = [
# #     {
# #         "name": "qwen2-audio",
# #         "type": "qwen2_audio",
# #         "model_id": "Qwen/Qwen2-Audio-7B",
# #     },
# #     {
# #         "name": "qwen2-audio-instruct",
# #         "type": "qwen2_audio",
# #         "model_id": "Qwen/Qwen2-Audio-7B-Instruct",
# #     },
# #     {
# #         "name": "audio-flamingo-next",
# #         "type": "afnext",
# #         "model_id": "nvidia/audio-flamingo-next-hf",
# #     },
# #     {
# #         "name": "audio-flamingo-next-thinker",
# #         "type": "afnext",
# #         "model_id": "nvidia/audio-flamingo-next-think-hf",
# #     },
# # ]


# # # ============================================================
# # # Emotion helpers
# # # ============================================================

# # EMOTION_MAP = {
# #     # IEMOCAP short labels
# #     "neu": "neutral",
# #     "fru": "frustration",
# #     "ang": "anger",
# #     "sad": "sadness",
# #     "hap": "happiness",
# #     "exc": "excitement",
# #     "sur": "surprise",
# #     "fea": "fear",
# #     "dis": "disgust",
# #     "oth": "other",
# #     "xxx": "unknown",

# #     # Numeric labels
# #     "1": "happiness",
# #     "2": "sadness",
# #     "3": "neutral",
# #     "4": "anger",
# #     "5": "surprise",
# #     "6": "disgust",
# #     "7": "fear",

# #     # Full names / variants
# #     "neutral": "neutral",
# #     "frustration": "frustration",
# #     "frustrated": "frustration",
# #     "anger": "anger",
# #     "angry": "anger",
# #     "sadness": "sadness",
# #     "sad": "sadness",
# #     "happiness": "happiness",
# #     "happy": "happiness",
# #     "joy": "happiness",
# #     "excited": "excitement",
# #     "excitement": "excitement",
# #     "surprised": "surprise",
# #     "surprise": "surprise",
# #     "fear": "fear",
# #     "fearful": "fear",
# #     "disgust": "disgust",
# #     "disgusted": "disgust",
# #     "other": "other",
# #     "unknown": "unknown",
# # }

# # BAD_EMOTIONS = {"unknown", "other", "xxx", "oth", None}


# # def normalize_emotion_label(label):
# #     if label is None:
# #         return "unknown"

# #     key = str(label).strip().lower()
# #     key = key.strip(" .,:;!?\"'`")

# #     return EMOTION_MAP.get(key, key)


# # def extract_emotion_from_target_text(text):
# #     """
# #     Extract gold emotion from your target format:
# #         ... [emotion] anger.
# #     """
# #     if not text:
# #         return "unknown"

# #     matches = re.findall(
# #         r"\[emotion\]\s*([A-Za-z0-9_+\-]+)",
# #         text,
# #         flags=re.IGNORECASE,
# #     )

# #     if not matches:
# #         return "unknown"

# #     return normalize_emotion_label(matches[-1])


# # def get_gold_emotion(record):
# #     """
# #     Priority:
# #     1. final_target_text
# #     2. record-level emotion
# #     3. last event-level emotion
# #     """
# #     target = record.get("final_target_text", "")
# #     em = extract_emotion_from_target_text(target)

# #     if em != "unknown":
# #         return em

# #     if record.get("emotion") is not None:
# #         return normalize_emotion_label(record.get("emotion"))

# #     events = record.get("events", [])

# #     if isinstance(events, list) and len(events) > 0:
# #         return normalize_emotion_label(events[-1].get("emotion"))

# #     return "unknown"


# # def extract_pred_emotion(text, allowed_labels=None):
# #     """
# #     Robust parser for model predictions.

# #     Supports:
# #     - {"emotion": "anger"}
# #     - [emotion] anger
# #     - Emotion: anger
# #     - raw label-only answer
# #     - explanatory answer containing one allowed label
# #     """
# #     if not text:
# #         return "unknown"

# #     raw = str(text).strip()
# #     low = raw.lower()

# #     # Remove thinking traces if generated.
# #     low = re.sub(
# #         r"<think>.*?</think>",
# #         " ",
# #         low,
# #         flags=re.DOTALL | re.IGNORECASE,
# #     )

# #     # 1. JSON-like answer
# #     json_match = re.search(r"\{.*?\}", raw, flags=re.DOTALL)
# #     if json_match:
# #         try:
# #             obj = json.loads(json_match.group(0))
# #             if isinstance(obj, dict):
# #                 for key in ["emotion", "label", "predicted_emotion", "answer"]:
# #                     if key in obj:
# #                         return normalize_emotion_label(obj[key])
# #         except Exception:
# #             pass

# #     # 2. [emotion] label
# #     matches = re.findall(
# #         r"\[emotion\]\s*([A-Za-z0-9_+\-]+)",
# #         raw,
# #         flags=re.IGNORECASE,
# #     )
# #     if matches:
# #         return normalize_emotion_label(matches[-1])

# #     # 3. Emotion: label / Label: label / Answer: label
# #     matches = re.findall(
# #         r"(?:emotion|label|answer|final answer|predicted emotion)\s*[:=\-]\s*([A-Za-z0-9_+\-]+)",
# #         raw,
# #         flags=re.IGNORECASE,
# #     )
# #     if matches:
# #         return normalize_emotion_label(matches[-1])

# #     # 4. Search allowed labels in output
# #     if allowed_labels:
# #         normalized_allowed = [
# #             normalize_emotion_label(x)
# #             for x in allowed_labels
# #         ]
# #         normalized_allowed = sorted(
# #             set(normalized_allowed),
# #             key=len,
# #             reverse=True,
# #         )

# #         hits = []

# #         for lab in normalized_allowed:
# #             pattern = r"\b" + re.escape(lab.lower()) + r"\b"
# #             if re.search(pattern, low):
# #                 hits.append(lab)

# #         if hits:
# #             return hits[-1]

# #     # 5. Search known labels
# #     known = sorted(set(EMOTION_MAP.values()), key=len, reverse=True)
# #     hits = []

# #     for lab in known:
# #         if lab in BAD_EMOTIONS:
# #             continue

# #         pattern = r"\b" + re.escape(lab.lower()) + r"\b"

# #         if re.search(pattern, low):
# #             hits.append(lab)

# #     if hits:
# #         return hits[-1]

# #     # 6. Raw one-word label
# #     one = normalize_emotion_label(raw)

# #     if allowed_labels:
# #         allowed_set = {
# #             normalize_emotion_label(x)
# #             for x in allowed_labels
# #         }

# #         if one in allowed_set:
# #             return one

# #     return "unknown"


# # # ============================================================
# # # Audio / media helpers
# # # ============================================================

# # def extract_audio(video_path, wav_path, sr=16000):
# #     video_path = Path(video_path)
# #     wav_path = Path(wav_path)
# #     wav_path.parent.mkdir(parents=True, exist_ok=True)

# #     if wav_path.exists():
# #         return wav_path

# #     subprocess.run(
# #         [
# #             "ffmpeg",
# #             "-y",
# #             "-i",
# #             str(video_path),
# #             "-ac",
# #             "1",
# #             "-ar",
# #             str(sr),
# #             str(wav_path),
# #         ],
# #         check=True,
# #     )

# #     return wav_path


# # def load_audio(path, sr=16000, max_seconds=30.0):
# #     audio, _ = librosa.load(path, sr=sr, mono=True)
# #     audio = audio.astype(np.float32)

# #     max_len = int(sr * max_seconds)
# #     audio = audio[:max_len]

# #     return audio


# # def resolve_media_path(record, audio_root, video_root):
# #     """
# #     Prefer audio fields first because your eval JSONLs usually already
# #     contain extracted/trimmed audio paths.
# #     """
# #     audio_root = Path(audio_root)
# #     video_root = Path(video_root)

# #     audio_fields = [
# #         "audio_path",
# #         "trimmed_wav",
# #         "wide_whisper_audio_path",
# #         "original_audio_path",
# #         "source_wav",
# #         "wav_path",
# #         "path",
# #     ]

# #     video_fields = [
# #         "video_path",
# #         "source_video",
# #         "mp4_path",
# #     ]

# #     for key in audio_fields:
# #         if record.get(key):
# #             p = Path(record[key])

# #             if p.is_absolute():
# #                 return p, "audio"

# #             return audio_root / p, "audio"

# #     for key in video_fields:
# #         if record.get(key):
# #             p = Path(record[key])

# #             if p.is_absolute():
# #                 return p, "video"

# #             return video_root / p, "video"

# #     return None, None


# # # ============================================================
# # # Dataset loading
# # # ============================================================

# # class JsonlEmotionEvalDataset:
# #     def __init__(
# #         self,
# #         name,
# #         jsonl_path,
# #         audio_root=None,
# #         video_root=None,
# #         sr=16000,
# #         max_seconds=30.0,
# #         cache_dir="./cached_eval_audio",
# #         max_samples=None,
# #         skip_bad_emotions=True,
# #     ):
# #         self.name = name
# #         self.jsonl_path = Path(jsonl_path)
# #         self.audio_root = Path(audio_root) if audio_root else self.jsonl_path.parent
# #         self.video_root = Path(video_root) if video_root else self.jsonl_path.parent
# #         self.sr = sr
# #         self.max_seconds = max_seconds
# #         self.cache_dir = Path(cache_dir)
# #         self.samples = []

# #         with self.jsonl_path.open("r", encoding="utf-8") as f:
# #             for line in f:
# #                 if not line.strip():
# #                     continue

# #                 record = json.loads(line)
# #                 gold_emotion = get_gold_emotion(record)

# #                 if skip_bad_emotions and gold_emotion in BAD_EMOTIONS:
# #                     continue

# #                 media_path, media_type = resolve_media_path(
# #                     record=record,
# #                     audio_root=self.audio_root,
# #                     video_root=self.video_root,
# #                 )

# #                 if media_path is None:
# #                     continue

# #                 self.samples.append(
# #                     {
# #                         "id": record.get("id", Path(media_path).stem),
# #                         "dataset": record.get("dataset", name),
# #                         "record": record,
# #                         "media_path": str(media_path),
# #                         "media_type": media_type,
# #                         "gold_emotion": gold_emotion,
# #                         "utterance": record.get("utterance", ""),
# #                         "final_target_text": record.get("final_target_text", ""),
# #                     }
# #                 )

# #                 if max_samples is not None and len(self.samples) >= max_samples:
# #                     break

# #         print(f"[{self.name}] Loaded {len(self.samples)} eval samples.")

# #     def __len__(self):
# #         return len(self.samples)

# #     def get_audio_path(self, sample):
# #         path = Path(sample["media_path"])

# #         if sample["media_type"] == "audio":
# #             return path

# #         safe_id = str(sample["id"]).replace("/", "_").replace("\\", "_")
# #         wav_path = self.cache_dir / sample["dataset"] / f"{safe_id}.wav"

# #         return extract_audio(path, wav_path, sr=self.sr)

# #     def __getitem__(self, idx):
# #         sample = self.samples[idx]
# #         audio_path = self.get_audio_path(sample)

# #         audio = load_audio(
# #             audio_path,
# #             sr=self.sr,
# #             max_seconds=self.max_seconds,
# #         )

# #         return {
# #             **sample,
# #             "audio_path_resolved": str(audio_path),
# #             "audio": audio,
# #         }


# # def load_eval_datasets(
# #     config_path,
# #     sr=16000,
# #     max_seconds=30.0,
# #     cache_dir="./cached_eval_audio",
# #     max_samples_per_dataset=None,
# #     skip_bad_emotions=True,
# # ):
# #     with open(config_path, "r", encoding="utf-8") as f:
# #         configs = json.load(f)

# #     datasets = []

# #     for cfg in configs:
# #         ds = JsonlEmotionEvalDataset(
# #             name=cfg["name"],
# #             jsonl_path=cfg["jsonl_path"],
# #             audio_root=cfg.get("audio_root"),
# #             video_root=cfg.get("video_root"),
# #             sr=sr,
# #             max_seconds=max_seconds,
# #             cache_dir=cache_dir,
# #             max_samples=max_samples_per_dataset,
# #             skip_bad_emotions=skip_bad_emotions,
# #         )

# #         datasets.append(ds)

# #     return datasets


# # def collect_allowed_labels(datasets):
# #     labels = set()

# #     for ds in datasets:
# #         for s in ds.samples:
# #             em = normalize_emotion_label(s["gold_emotion"])

# #             if em not in BAD_EMOTIONS:
# #                 labels.add(em)

# #     return sorted(labels)


# # # ============================================================
# # # Prompt
# # # ============================================================

# # def build_emotion_prompt(allowed_labels):
# #     label_str = ", ".join(allowed_labels)

# #     return (
# #         "You are evaluating emotion recognition from audio.\n\n"
# #         "Listen to the audio and predict the speaker's emotion.\n"
# #         "Use only the audio evidence. Do not explain.\n\n"
# #         f"Allowed emotion labels: {label_str}\n\n"
# #         "Return ONLY valid JSON in exactly this format:\n"
# #         "{\"emotion\": \"label\"}"
# #     )


# # # ============================================================
# # # Model wrappers
# # # ============================================================

# # class Qwen2AudioBaseline:
# #     def __init__(self, model_id, bf16=True, use_4bit=False):
# #         self.model_id = model_id
# #         self.bf16 = bf16
# #         self.use_4bit = use_4bit

# #         self.processor = AutoProcessor.from_pretrained(
# #             model_id,
# #             trust_remote_code=True,
# #         )

# #         if self.processor.tokenizer.pad_token is None:
# #             self.processor.tokenizer.pad_token = self.processor.tokenizer.eos_token

# #         quantization_config = None

# #         if use_4bit:
# #             from transformers import BitsAndBytesConfig

# #             quantization_config = BitsAndBytesConfig(
# #                 load_in_4bit=True,
# #                 bnb_4bit_quant_type="nf4",
# #                 bnb_4bit_compute_dtype=torch.bfloat16 if bf16 else torch.float16,
# #                 bnb_4bit_use_double_quant=True,
# #             )

# #         self.model = Qwen2AudioForConditionalGeneration.from_pretrained(
# #             model_id,
# #             device_map="cuda",
# #             torch_dtype=torch.bfloat16 if bf16 else torch.float16,
# #             quantization_config=quantization_config,
# #             trust_remote_code=True,
# #         ).eval()

# #         self.model.config.use_cache = True

# #     def build_input_text(self, prompt):
# #         conversation = [
# #             {
# #                 "role": "user",
# #                 "content": [
# #                     {"type": "audio"},
# #                     {"type": "text", "text": prompt},
# #                 ],
# #             }
# #         ]

# #         try:
# #             return self.processor.apply_chat_template(
# #                 conversation,
# #                 add_generation_prompt=True,
# #                 tokenize=False,
# #             )
# #         except Exception:
# #             # Fallback mainly for base checkpoint if chat template fails.
# #             return f"<|audio_bos|><|AUDIO|><|audio_eos|>\n{prompt}\n"

# #     @torch.no_grad()
# #     def generate(self, audio, prompt, sr=16000, max_new_tokens=64):
# #         text = self.build_input_text(prompt)

# #         inputs = self.processor(
# #             text=text,
# #             audio=[audio],
# #             sampling_rate=sr,
# #             return_tensors="pt",
# #             padding=True,
# #         )

# #         inputs = {
# #             k: v.to(self.model.device) if hasattr(v, "to") else v
# #             for k, v in inputs.items()
# #         }

# #         input_len = inputs["input_ids"].shape[1]

# #         output_ids = self.model.generate(
# #             **inputs,
# #             max_new_tokens=max_new_tokens,
# #             do_sample=False,
# #             temperature=None,
# #             top_p=None,
# #         )

# #         gen_ids = output_ids[:, input_len:]

# #         text = self.processor.batch_decode(
# #             gen_ids,
# #             skip_special_tokens=True,
# #             clean_up_tokenization_spaces=False,
# #         )[0]

# #         return text.strip()

# #     def unload(self):
# #         del self.model
# #         del self.processor
# #         gc.collect()

# #         if torch.cuda.is_available():
# #             torch.cuda.empty_cache()


# # class AudioFlamingoNextBaseline:
# #     def __init__(self, model_id, bf16=True):
# #         self.model_id = model_id
# #         self.bf16 = bf16

# #         self.processor = AutoProcessor.from_pretrained(
# #             model_id,
# #             trust_remote_code=True,
# #         )

# #         self.model = AutoModel.from_pretrained(
# #             model_id,
# #             torch_dtype=torch.bfloat16 if bf16 else torch.float16,
# #             device_map="cuda",
# #             trust_remote_code=True,
# #         ).eval()

# #     @torch.no_grad()
# #     def generate(self, audio_path, prompt, max_new_tokens=64):
# #         conversation = [
# #             [
# #                 {
# #                     "role": "user",
# #                     "content": [
# #                         {"type": "text", "text": prompt},
# #                         {"type": "audio", "path": str(audio_path)},
# #                     ],
# #                 }
# #             ]
# #         ]

# #         batch = self.processor.apply_chat_template(
# #             conversation,
# #             tokenize=True,
# #             add_generation_prompt=True,
# #             return_dict=True,
# #         ).to(self.model.device)

# #         if "input_features" in batch:
# #             batch["input_features"] = batch["input_features"].to(self.model.dtype)

# #         output_ids = self.model.generate(
# #             **batch,
# #             max_new_tokens=max_new_tokens,
# #             do_sample=False,
# #             repetition_penalty=1.1,
# #         )

# #         prompt_len = batch["input_ids"].shape[1]
# #         gen_ids = output_ids[:, prompt_len:]

# #         text = self.processor.batch_decode(
# #             gen_ids,
# #             skip_special_tokens=True,
# #             clean_up_tokenization_spaces=False,
# #         )[0]

# #         return text.strip()

# #     def unload(self):
# #         del self.model
# #         del self.processor
# #         gc.collect()

# #         if torch.cuda.is_available():
# #             torch.cuda.empty_cache()


# # def load_baseline(model_cfg, bf16=True, use_4bit=False):
# #     model_type = model_cfg["type"]
# #     model_id = model_cfg["model_id"]

# #     if model_type == "qwen2_audio":
# #         return Qwen2AudioBaseline(
# #             model_id=model_id,
# #             bf16=bf16,
# #             use_4bit=use_4bit,
# #         )

# #     if model_type == "afnext":
# #         return AudioFlamingoNextBaseline(
# #             model_id=model_id,
# #             bf16=bf16,
# #         )

# #     raise ValueError(f"Unknown model type: {model_type}")


# # # ============================================================
# # # Metrics
# # # ============================================================

# # def compute_accuracy(items):
# #     correct = sum(int(x["emotion_correct"]) for x in items)
# #     total = len(items)

# #     return correct / max(total, 1), correct, total


# # def compute_per_emotion(items):
# #     d = defaultdict(lambda: {"correct": 0, "total": 0})

# #     for x in items:
# #         gold = x["gold_emotion"]
# #         d[gold]["total"] += 1
# #         d[gold]["correct"] += int(x["emotion_correct"])

# #     out = {}

# #     for em, v in sorted(d.items()):
# #         out[em] = {
# #             "accuracy": v["correct"] / max(v["total"], 1),
# #             "correct": v["correct"],
# #             "total": v["total"],
# #         }

# #     return out


# # def compute_macro_f1(items, labels):
# #     f1s = {}

# #     for lab in labels:
# #         tp = sum(
# #             1 for x in items
# #             if x["gold_emotion"] == lab and x["pred_emotion"] == lab
# #         )
# #         fp = sum(
# #             1 for x in items
# #             if x["gold_emotion"] != lab and x["pred_emotion"] == lab
# #         )
# #         fn = sum(
# #             1 for x in items
# #             if x["gold_emotion"] == lab and x["pred_emotion"] != lab
# #         )

# #         precision = tp / max(tp + fp, 1)
# #         recall = tp / max(tp + fn, 1)

# #         if precision + recall == 0:
# #             f1 = 0.0
# #         else:
# #             f1 = 2 * precision * recall / (precision + recall)

# #         f1s[lab] = {
# #             "precision": precision,
# #             "recall": recall,
# #             "f1": f1,
# #             "tp": tp,
# #             "fp": fp,
# #             "fn": fn,
# #         }

# #     macro_f1 = float(np.mean([v["f1"] for v in f1s.values()])) if f1s else 0.0

# #     return macro_f1, f1s


# # def write_confusion_matrix_csv(items, labels, path):
# #     path = Path(path)
# #     path.parent.mkdir(parents=True, exist_ok=True)

# #     labels = list(labels)
# #     counts = Counter(
# #         (x["gold_emotion"], x["pred_emotion"])
# #         for x in items
# #     )

# #     with path.open("w", encoding="utf-8") as f:
# #         f.write("gold/pred," + ",".join(labels) + "\n")

# #         for gold in labels:
# #             row = [gold]

# #             for pred in labels:
# #                 row.append(str(counts[(gold, pred)]))

# #             f.write(",".join(row) + "\n")


# # # ============================================================
# # # WandB helpers
# # # ============================================================

# # def init_wandb(args, models_config):
# #     if not args.use_wandb:
# #         return None

# #     try:
# #         import wandb

# #         run = wandb.init(
# #             project=args.wandb_project,
# #             name=args.wandb_run_name,
# #             entity=args.wandb_entity,
# #             config={
# #                 "eval_config": args.eval_config,
# #                 "models_config": models_config,
# #                 "output_dir": args.output_dir,
# #                 "sr": args.sr,
# #                 "max_seconds": args.max_seconds,
# #                 "max_samples_per_dataset": args.max_samples_per_dataset,
# #                 "max_new_tokens": args.max_new_tokens,
# #                 "bf16": not args.fp16,
# #                 "use_4bit": args.use_4bit,
# #                 "skip_bad_emotions": not args.keep_bad_emotions,
# #             },
# #         )

# #         return run

# #     except Exception as e:
# #         print(f"WandB init failed: {e}")
# #         return None


# # def wandb_update_config(extra_config):
# #     try:
# #         import wandb

# #         if wandb.run is not None:
# #             wandb.config.update(
# #                 extra_config,
# #                 allow_val_change=True,
# #             )

# #     except Exception as e:
# #         print(f"WandB config update failed: {e}")


# # def wandb_log_summary(summary, step=None):
# #     try:
# #         import wandb

# #         if wandb.run is None:
# #             return

# #         model = summary["model"]
# #         dataset = summary["dataset"]
# #         prefix = f"{model}/{dataset}"

# #         log_data = {
# #             f"{prefix}/emotion_accuracy": summary["emotion_accuracy"],
# #             f"{prefix}/macro_f1": summary["macro_f1"],
# #             f"{prefix}/num_samples": summary["num_samples"],
# #             f"{prefix}/emotion_correct": summary["emotion_correct"],
# #             f"{prefix}/emotion_total": summary["emotion_total"],
# #         }

# #         for emotion, item in summary.get("per_emotion", {}).items():
# #             log_data[f"{prefix}/per_emotion/{emotion}_accuracy"] = item["accuracy"]
# #             log_data[f"{prefix}/per_emotion/{emotion}_correct"] = item["correct"]
# #             log_data[f"{prefix}/per_emotion/{emotion}_total"] = item["total"]

# #         for emotion, item in summary.get("f1_by_label", {}).items():
# #             log_data[f"{prefix}/f1/{emotion}"] = item["f1"]
# #             log_data[f"{prefix}/precision/{emotion}"] = item["precision"]
# #             log_data[f"{prefix}/recall/{emotion}"] = item["recall"]

# #         if step is None:
# #             wandb.log(log_data)
# #         else:
# #             wandb.log(log_data, step=step)

# #     except Exception as e:
# #         print(f"WandB logging failed: {e}")


# # def wandb_log_artifact(path, name, artifact_type):
# #     try:
# #         import wandb

# #         if wandb.run is None:
# #             return

# #         path = Path(path)

# #         if not path.exists():
# #             return

# #         artifact = wandb.Artifact(
# #             name=name,
# #             type=artifact_type,
# #         )
# #         artifact.add_file(str(path))

# #         wandb.log_artifact(artifact)

# #     except Exception as e:
# #         print(f"WandB artifact logging failed for {path}: {e}")


# # def finish_wandb():
# #     try:
# #         import wandb

# #         if wandb.run is not None:
# #             wandb.finish()

# #     except Exception:
# #         pass


# # # ============================================================
# # # Evaluation
# # # ============================================================

# # def evaluate_model_on_dataset(
# #     model_name,
# #     model_type,
# #     baseline,
# #     dataset,
# #     allowed_labels,
# #     output_dir,
# #     sr=16000,
# #     max_new_tokens=64,
# #     print_first=3,
# # ):
# #     prompt = build_emotion_prompt(allowed_labels)

# #     model_out_dir = Path(output_dir) / model_name
# #     pred_dir = model_out_dir / "predictions"
# #     pred_dir.mkdir(parents=True, exist_ok=True)

# #     pred_path = pred_dir / f"{dataset.name}.jsonl"

# #     results = []

# #     with pred_path.open("w", encoding="utf-8") as f:
# #         for i in range(len(dataset)):
# #             ex = dataset[i]

# #             if model_type == "qwen2_audio":
# #                 pred_text = baseline.generate(
# #                     audio=ex["audio"],
# #                     prompt=prompt,
# #                     sr=sr,
# #                     max_new_tokens=max_new_tokens,
# #                 )

# #             elif model_type == "afnext":
# #                 pred_text = baseline.generate(
# #                     audio_path=ex["audio_path_resolved"],
# #                     prompt=prompt,
# #                     max_new_tokens=max_new_tokens,
# #                 )

# #             else:
# #                 raise ValueError(f"Unsupported model type: {model_type}")

# #             pred_emotion = extract_pred_emotion(
# #                 pred_text,
# #                 allowed_labels=allowed_labels,
# #             )

# #             gold_emotion = ex["gold_emotion"]
# #             correct = pred_emotion == gold_emotion

# #             item = {
# #                 "id": ex["id"],
# #                 "dataset": dataset.name,
# #                 "model": model_name,
# #                 "gold_emotion": gold_emotion,
# #                 "pred_emotion": pred_emotion,
# #                 "emotion_correct": correct,
# #                 "prediction_text": pred_text,
# #                 "audio_path": ex["audio_path_resolved"],
# #                 "utterance": ex.get("utterance", ""),
# #                 "final_target_text": ex.get("final_target_text", ""),
# #             }

# #             results.append(item)
# #             f.write(json.dumps(item, ensure_ascii=False) + "\n")

# #             if i < print_first:
# #                 print("\n" + "-" * 80)
# #                 print(f"[{model_name} | {dataset.name}] sample {i}: {ex['id']}")
# #                 print("-" * 80)
# #                 print("GOLD:", gold_emotion)
# #                 print("PRED:", pred_emotion)
# #                 print("OK:", correct)
# #                 print("RAW OUTPUT:")
# #                 print(pred_text)

# #     acc, correct, total = compute_accuracy(results)
# #     macro_f1, f1_by_label = compute_macro_f1(results, allowed_labels)
# #     per_emotion = compute_per_emotion(results)

# #     cm_path = model_out_dir / "confusion_matrices" / f"{dataset.name}.csv"
# #     write_confusion_matrix_csv(results, allowed_labels, cm_path)

# #     summary = {
# #         "model": model_name,
# #         "dataset": dataset.name,
# #         "num_samples": total,
# #         "emotion_accuracy": acc,
# #         "emotion_correct": correct,
# #         "emotion_total": total,
# #         "macro_f1": macro_f1,
# #         "allowed_labels": allowed_labels,
# #         "per_emotion": per_emotion,
# #         "f1_by_label": f1_by_label,
# #         "predictions_path": str(pred_path),
# #         "confusion_matrix_path": str(cm_path),
# #     }

# #     return summary


# # def evaluate_all_models(
# #     eval_config,
# #     models_config,
# #     output_dir,
# #     sr=16000,
# #     max_seconds=30.0,
# #     max_samples_per_dataset=None,
# #     max_new_tokens=64,
# #     bf16=True,
# #     use_4bit=False,
# #     print_first=3,
# #     skip_bad_emotions=True,
# #     use_wandb=False,
# #     wandb_log_artifacts=True,
# # ):
# #     datasets = load_eval_datasets(
# #         config_path=eval_config,
# #         sr=sr,
# #         max_seconds=max_seconds,
# #         cache_dir=Path(output_dir) / "cached_eval_audio",
# #         max_samples_per_dataset=max_samples_per_dataset,
# #         skip_bad_emotions=skip_bad_emotions,
# #     )

# #     allowed_labels = collect_allowed_labels(datasets)

# #     print("\nAllowed labels inferred from eval datasets:")
# #     print(allowed_labels)

# #     if use_wandb:
# #         wandb_update_config(
# #             {
# #                 "allowed_labels": allowed_labels,
# #                 "num_eval_datasets": len(datasets),
# #                 "eval_dataset_names": [ds.name for ds in datasets],
# #             }
# #         )

# #     all_summaries = []

# #     for model_idx, model_cfg in enumerate(models_config):
# #         model_name = model_cfg["name"]
# #         model_type = model_cfg["type"]
# #         model_id = model_cfg["model_id"]

# #         print("\n" + "=" * 100)
# #         print(f"Loading model: {model_name} ({model_id})")
# #         print("=" * 100)

# #         baseline = load_baseline(
# #             model_cfg=model_cfg,
# #             bf16=bf16,
# #             use_4bit=use_4bit if model_type == "qwen2_audio" else False,
# #         )

# #         model_summaries = []

# #         for dataset_idx, dataset in enumerate(datasets):
# #             print("\n" + "#" * 100)
# #             print(f"Evaluating {model_name} on {dataset.name}")
# #             print("#" * 100)

# #             summary = evaluate_model_on_dataset(
# #                 model_name=model_name,
# #                 model_type=model_type,
# #                 baseline=baseline,
# #                 dataset=dataset,
# #                 allowed_labels=allowed_labels,
# #                 output_dir=output_dir,
# #                 sr=sr,
# #                 max_new_tokens=max_new_tokens,
# #                 print_first=print_first,
# #             )

# #             print("\nSUMMARY:")
# #             print(json.dumps(summary, indent=2, ensure_ascii=False))

# #             model_summaries.append(summary)
# #             all_summaries.append(summary)

# #             if use_wandb:
# #                 step = model_idx * len(datasets) + dataset_idx
# #                 wandb_log_summary(summary, step=step)

# #                 if wandb_log_artifacts:
# #                     safe_model = model_name.replace("/", "_")
# #                     safe_dataset = dataset.name.replace("/", "_")

# #                     wandb_log_artifact(
# #                         path=summary["predictions_path"],
# #                         name=f"{safe_model}_{safe_dataset}_predictions",
# #                         artifact_type="predictions",
# #                     )

# #                     wandb_log_artifact(
# #                         path=summary["confusion_matrix_path"],
# #                         name=f"{safe_model}_{safe_dataset}_confusion_matrix",
# #                         artifact_type="confusion_matrix",
# #                     )

# #         summary_dir = Path(output_dir) / model_name / "summaries"
# #         summary_dir.mkdir(parents=True, exist_ok=True)

# #         model_summary_path = summary_dir / "summary.json"

# #         with model_summary_path.open("w", encoding="utf-8") as f:
# #             json.dump(model_summaries, f, indent=2, ensure_ascii=False)

# #         if use_wandb and wandb_log_artifacts:
# #             safe_model = model_name.replace("/", "_")

# #             wandb_log_artifact(
# #                 path=model_summary_path,
# #                 name=f"{safe_model}_summary",
# #                 artifact_type="summary",
# #             )

# #         baseline.unload()

# #     final_summary_path = Path(output_dir) / "all_models_summary.json"
# #     final_summary_path.parent.mkdir(parents=True, exist_ok=True)

# #     with final_summary_path.open("w", encoding="utf-8") as f:
# #         json.dump(all_summaries, f, indent=2, ensure_ascii=False)

# #     if use_wandb and wandb_log_artifacts:
# #         wandb_log_artifact(
# #             path=final_summary_path,
# #             name="all_models_summary",
# #             artifact_type="summary",
# #         )

# #     print("\n" + "=" * 100)
# #     print("FINAL SUMMARY")
# #     print("=" * 100)
# #     print(json.dumps(all_summaries, indent=2, ensure_ascii=False))
# #     print(f"\nSaved final summary to: {final_summary_path}")


# # # ============================================================
# # # CLI
# # # ============================================================

# # def parse_args():
# #     parser = argparse.ArgumentParser()

# #     parser.add_argument(
# #         "--eval_config",
# #         type=str,
# #         default="./eval_datasets.json",
# #         help="Path to JSON config listing eval JSONL datasets.",
# #     )

# #     parser.add_argument(
# #         "--models_config",
# #         type=str,
# #         default=None,
# #         help="Optional JSON config listing models. If omitted, uses default baselines.",
# #     )

# #     parser.add_argument(
# #         "--output_dir",
# #         type=str,
# #         default="./baseline_emotion_eval_outputs",
# #     )

# #     parser.add_argument("--sr", type=int, default=SR)
# #     parser.add_argument("--max_seconds", type=float, default=MAX_SECONDS)
# #     parser.add_argument("--max_samples_per_dataset", type=int, default=None)
# #     parser.add_argument("--max_new_tokens", type=int, default=512)

# #     parser.add_argument("--bf16", action="store_true")
# #     parser.add_argument("--fp16", action="store_true")

# #     parser.add_argument(
# #         "--use_4bit",
# #         action="store_false",
# #         help="Use 4-bit quantization for Qwen2-Audio models only.",
# #     )

# #     parser.add_argument("--print_first", type=int, default=3)

# #     parser.add_argument(
# #         "--keep_bad_emotions",
# #         action="store_true",
# #         help="Do not skip unknown/other/xxx/oth labels.",
# #     )

# #     parser.add_argument(
# #         "--use_wandb",
# #         action="store_true",
# #         help="Log evaluation metrics to WandB.",
# #     )

# #     parser.add_argument(
# #         "--wandb_project",
# #         type=str,
# #         default=WANDB_PROJECT,
# #     )

# #     parser.add_argument(
# #         "--wandb_run_name",
# #         type=str,
# #         default=WANDB_RUN_NAME,
# #     )

# #     parser.add_argument(
# #         "--wandb_entity",
# #         type=str,
# #         default=WANDB_ENTITY,
# #     )

# #     parser.add_argument(
# #         "--no_wandb_artifacts",
# #         action="store_true",
# #         help="Disable logging prediction JSONLs and confusion matrices as WandB artifacts.",
# #     )

# #     return parser.parse_args()


# # def main():
# #     args = parse_args()

# #     if args.fp16:
# #         bf16 = False
# #     else:
# #         bf16 = True

# #     if args.models_config is not None:
# #         with open(args.models_config, "r", encoding="utf-8") as f:
# #             models_config = json.load(f)
# #     else:
# #         models_config = DEFAULT_MODELS

# #     if args.use_wandb:
# #         init_wandb(
# #             args=args,
# #             models_config=models_config,
# #         )

# #     try:
# #         evaluate_all_models(
# #             eval_config=args.eval_config,
# #             models_config=models_config,
# #             output_dir=args.output_dir,
# #             sr=args.sr,
# #             max_seconds=args.max_seconds,
# #             max_samples_per_dataset=args.max_samples_per_dataset,
# #             max_new_tokens=args.max_new_tokens,
# #             bf16=bf16,
# #             use_4bit=args.use_4bit,
# #             print_first=args.print_first,
# #             skip_bad_emotions=not args.keep_bad_emotions,
# #             use_wandb=args.use_wandb,
# #             wandb_log_artifacts=not args.no_wandb_artifacts,
# #         )

# #     finally:
# #         if args.use_wandb:
# #             finish_wandb()


# # if __name__ == "__main__":
# #     main()

# import argparse
# import gc
# import json
# import re
# import subprocess
# from pathlib import Path
# from collections import defaultdict, Counter

# import numpy as np
# import librosa
# import torch

# from transformers import (
#     AutoProcessor,
#     AutoModel,
#     Qwen2AudioForConditionalGeneration,
# )


# # ============================================================
# # Default config
# # ============================================================

# SR = 16000
# MAX_SECONDS = 30.0

# WANDB_PROJECT = "qwen2-audio-emotion"
# WANDB_RUN_NAME = "baseline-qwen2-afnext-emotion-eval"
# WANDB_ENTITY = None

# DEFAULT_MODELS = [
#     # {
#     #     "name": "qwen2-audio",
#     #     "type": "qwen2_audio",
#     #     "model_id": "Qwen/Qwen2-Audio-7B",
#     # },
#     {
#         "name": "qwen2-audio-instruct",
#         "type": "qwen2_audio",
#         "model_id": "Qwen/Qwen2-Audio-7B-Instruct",
#     },
#     {
#         "name": "audio-flamingo-next",
#         "type": "afnext",
#         "model_id": "nvidia/audio-flamingo-next-hf",
#     },
#     {
#         "name": "audio-flamingo-next-thinker",
#         "type": "afnext",
#         "model_id": "nvidia/audio-flamingo-next-think-hf",
#     },
# ]


# # ============================================================
# # Emotion helpers
# # ============================================================

# EMOTION_MAP = {
#     # IEMOCAP short labels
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

#     # Numeric labels
#     "1": "happiness",
#     "2": "sadness",
#     "3": "neutral",
#     "4": "anger",
#     "5": "surprise",
#     "6": "disgust",
#     "7": "fear",

#     # Full names / variants
#     "neutral": "neutral",
#     "frustration": "frustration",
#     "frustrated": "frustration",
#     "anger": "anger",
#     "angry": "anger",
#     "mad": "anger",
#     "sadness": "sadness",
#     "sad": "sadness",
#     "happiness": "happiness",
#     "happy": "happiness",
#     "joy": "happiness",
#     "joyful": "happiness",
#     "excited": "excitement",
#     "excitement": "excitement",
#     "surprised": "surprise",
#     "surprise": "surprise",
#     "fear": "fear",
#     "fearful": "fear",
#     "afraid": "fear",
#     "scared": "fear",
#     "disgust": "disgust",
#     "disgusted": "disgust",
#     "other": "other",
#     "unknown": "unknown",
# }

# BAD_EMOTIONS = {"unknown", "other", "xxx", "oth", None}


# def normalize_emotion_label(label):
#     if label is None:
#         return "unknown"

#     key = str(label).strip().lower()
#     key = key.strip(" .,:;!?\"'`")

#     return EMOTION_MAP.get(key, key)


# def clean_text_encoding(text):
#     if text is None:
#         return ""

#     text = str(text)

#     replacements = {
#         "\u0092": "'",
#         "": "'",
#         "‘": "'",
#         "’": "'",
#         "“": "\"",
#         "”": "\"",
#         "–": "-",
#         "—": "-",
#     }

#     for old, new in replacements.items():
#         text = text.replace(old, new)

#     return text


# def extract_emotion_from_target_text(text):
#     """
#     Extract gold emotion from your target format:
#         ... [emotion] anger.
#     """
#     if not text:
#         return "unknown"

#     text = clean_text_encoding(text)

#     matches = re.findall(
#         r"\[emotion\]\s*([A-Za-z0-9_+\-]+)",
#         text,
#         flags=re.IGNORECASE,
#     )

#     if not matches:
#         return "unknown"

#     return normalize_emotion_label(matches[-1])


# def get_gold_emotion(record):
#     """
#     Priority:
#     1. final_target_text
#     2. record-level emotion
#     3. last event-level emotion
#     """
#     target = record.get("final_target_text", "")
#     em = extract_emotion_from_target_text(target)

#     if em != "unknown":
#         return em

#     if record.get("emotion") is not None:
#         return normalize_emotion_label(record.get("emotion"))

#     events = record.get("events", [])

#     if isinstance(events, list) and len(events) > 0:
#         return normalize_emotion_label(events[-1].get("emotion"))

#     return "unknown"


# def emotion_label_variants(label):
#     """
#     Acceptable textual variants for checking whether the gold emotion
#     appears in the model output.
#     """
#     label = normalize_emotion_label(label)

#     variants = {
#         "neutral": [
#             "neutral",
#         ],
#         "frustration": [
#             "frustration",
#             "frustrated",
#         ],
#         "anger": [
#             "anger",
#             "angry",
#         ],
#         "sadness": [
#             "sadness",
#             "sad",
#         ],
#         "happiness": [
#             "happiness",
#             "happy",
#             "joy",
#             "joyful",
#         ],
#         "excitement": [
#             "excitement",
#             "excited",
#         ],
#         "surprise": [
#             "surprise",
#             "surprised",
#         ],
#         "fear": [
#             "fear",
#             "fearful",
#             "afraid",
#             "scared",
#         ],
#         "disgust": [
#             "disgust",
#             "disgusted",
#         ],
#     }

#     return variants.get(label, [label])


# def remove_thinking_traces(text):
#     if not text:
#         return ""

#     text = str(text)

#     text = re.sub(
#         r"<think>.*?</think>",
#         " ",
#         text,
#         flags=re.DOTALL | re.IGNORECASE,
#     )

#     text = re.sub(
#         r"<\|.*?\|>",
#         " ",
#         text,
#         flags=re.DOTALL,
#     )

#     return text


# def output_contains_gold_emotion(output_text, gold_emotion):
#     """
#     Main scoring logic.

#     A prediction is considered correct if the gold emotion label, or one of
#     its accepted variants, appears anywhere in the model output.

#     Example:
#         gold = surprise
#         output = "The speaker sounds surprised and confused."
#         correct = True
#     """
#     if not output_text:
#         return False

#     gold_emotion = normalize_emotion_label(gold_emotion)

#     if gold_emotion in BAD_EMOTIONS:
#         return False

#     text = clean_text_encoding(output_text)
#     text = remove_thinking_traces(text)
#     text = text.lower()

#     variants = emotion_label_variants(gold_emotion)

#     for variant in variants:
#         variant = str(variant).lower().strip()
#         pattern = r"\b" + re.escape(variant) + r"\b"

#         if re.search(pattern, text):
#             return True

#     return False


# def extract_pred_emotion(text, allowed_labels=None):
#     """
#     Robust parser for model predictions.

#     This is used for logging/debugging/confusion matrix.
#     The actual correctness uses output_contains_gold_emotion().
#     """
#     if not text:
#         return "unknown"

#     raw = clean_text_encoding(text)
#     cleaned = remove_thinking_traces(raw)
#     low = cleaned.lower()

#     # 1. JSON-like answer
#     json_match = re.search(r"\{.*?\}", raw, flags=re.DOTALL)
#     if json_match:
#         try:
#             obj = json.loads(json_match.group(0))
#             if isinstance(obj, dict):
#                 for key in ["emotion", "label", "predicted_emotion", "answer"]:
#                     if key in obj:
#                         return normalize_emotion_label(obj[key])
#         except Exception:
#             pass

#     # 2. [emotion] label
#     matches = re.findall(
#         r"\[emotion\]\s*([A-Za-z0-9_+\-]+)",
#         raw,
#         flags=re.IGNORECASE,
#     )
#     if matches:
#         return normalize_emotion_label(matches[-1])

#     # 3. Emotion: label / Label: label / Answer: label
#     matches = re.findall(
#         r"(?:emotion|label|answer|final answer|predicted emotion)\s*[:=\-]\s*([A-Za-z0-9_+\-]+)",
#         raw,
#         flags=re.IGNORECASE,
#     )
#     if matches:
#         return normalize_emotion_label(matches[-1])

#     # 4. Search allowed labels in output
#     if allowed_labels:
#         normalized_allowed = [
#             normalize_emotion_label(x)
#             for x in allowed_labels
#         ]
#         normalized_allowed = sorted(
#             set(normalized_allowed),
#             key=len,
#             reverse=True,
#         )

#         hits = []

#         for lab in normalized_allowed:
#             variants = emotion_label_variants(lab)

#             for variant in variants:
#                 pattern = r"\b" + re.escape(variant.lower()) + r"\b"

#                 if re.search(pattern, low):
#                     hits.append(lab)
#                     break

#         if hits:
#             return hits[-1]

#     # 5. Search known labels
#     known = sorted(set(EMOTION_MAP.values()), key=len, reverse=True)
#     hits = []

#     for lab in known:
#         if lab in BAD_EMOTIONS:
#             continue

#         variants = emotion_label_variants(lab)

#         for variant in variants:
#             pattern = r"\b" + re.escape(variant.lower()) + r"\b"

#             if re.search(pattern, low):
#                 hits.append(lab)
#                 break

#     if hits:
#         return hits[-1]

#     # 6. Raw one-word label
#     one = normalize_emotion_label(cleaned)

#     if allowed_labels:
#         allowed_set = {
#             normalize_emotion_label(x)
#             for x in allowed_labels
#         }

#         if one in allowed_set:
#             return one

#     return "unknown"


# # ============================================================
# # Audio / media helpers
# # ============================================================

# def extract_audio(video_path, wav_path, sr=16000):
#     video_path = Path(video_path)
#     wav_path = Path(wav_path)
#     wav_path.parent.mkdir(parents=True, exist_ok=True)

#     if wav_path.exists():
#         return wav_path

#     subprocess.run(
#         [
#             "ffmpeg",
#             "-y",
#             "-i",
#             str(video_path),
#             "-ac",
#             "1",
#             "-ar",
#             str(sr),
#             str(wav_path),
#         ],
#         check=True,
#     )

#     return wav_path


# def load_audio(path, sr=16000, max_seconds=30.0):
#     audio, _ = librosa.load(path, sr=sr, mono=True)
#     audio = audio.astype(np.float32)

#     max_len = int(sr * max_seconds)
#     audio = audio[:max_len]

#     return audio


# def resolve_media_path(record, audio_root, video_root):
#     """
#     Prefer audio fields first because your eval JSONLs usually already
#     contain extracted/trimmed audio paths.
#     """
#     audio_root = Path(audio_root)
#     video_root = Path(video_root)

#     audio_fields = [
#         "audio_path",
#         "trimmed_wav",
#         "wide_whisper_audio_path",
#         "original_audio_path",
#         "source_wav",
#         "wav_path",
#         "path",
#     ]

#     video_fields = [
#         "video_path",
#         "source_video",
#         "mp4_path",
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

#     return None, None


# # ============================================================
# # Dataset loading
# # ============================================================

# class JsonlEmotionEvalDataset:
#     def __init__(
#         self,
#         name,
#         jsonl_path,
#         audio_root=None,
#         video_root=None,
#         sr=16000,
#         max_seconds=30.0,
#         cache_dir="./cached_eval_audio",
#         max_samples=None,
#         skip_bad_emotions=True,
#     ):
#         self.name = name
#         self.jsonl_path = Path(jsonl_path)
#         self.audio_root = Path(audio_root) if audio_root else self.jsonl_path.parent
#         self.video_root = Path(video_root) if video_root else self.jsonl_path.parent
#         self.sr = sr
#         self.max_seconds = max_seconds
#         self.cache_dir = Path(cache_dir)
#         self.samples = []

#         with self.jsonl_path.open("r", encoding="utf-8") as f:
#             for line in f:
#                 if not line.strip():
#                     continue

#                 record = json.loads(line)
#                 gold_emotion = get_gold_emotion(record)

#                 if skip_bad_emotions and gold_emotion in BAD_EMOTIONS:
#                     continue

#                 media_path, media_type = resolve_media_path(
#                     record=record,
#                     audio_root=self.audio_root,
#                     video_root=self.video_root,
#                 )

#                 if media_path is None:
#                     continue

#                 self.samples.append(
#                     {
#                         "id": record.get("id", Path(media_path).stem),
#                         "dataset": record.get("dataset", name),
#                         "record": record,
#                         "media_path": str(media_path),
#                         "media_type": media_type,
#                         "gold_emotion": gold_emotion,
#                         "utterance": clean_text_encoding(record.get("utterance", "")),
#                         "final_target_text": clean_text_encoding(
#                             record.get("final_target_text", "")
#                         ),
#                     }
#                 )

#                 if max_samples is not None and len(self.samples) >= max_samples:
#                     break

#         print(f"[{self.name}] Loaded {len(self.samples)} eval samples.")

#     def __len__(self):
#         return len(self.samples)

#     def get_audio_path(self, sample):
#         path = Path(sample["media_path"])

#         if sample["media_type"] == "audio":
#             return path

#         safe_id = str(sample["id"]).replace("/", "_").replace("\\", "_")
#         wav_path = self.cache_dir / sample["dataset"] / f"{safe_id}.wav"

#         return extract_audio(path, wav_path, sr=self.sr)

#     def __getitem__(self, idx):
#         sample = self.samples[idx]
#         audio_path = self.get_audio_path(sample)

#         audio = load_audio(
#             audio_path,
#             sr=self.sr,
#             max_seconds=self.max_seconds,
#         )

#         return {
#             **sample,
#             "audio_path_resolved": str(audio_path),
#             "audio": audio,
#         }


# def load_eval_datasets(
#     config_path,
#     sr=16000,
#     max_seconds=30.0,
#     cache_dir="./cached_eval_audio",
#     max_samples_per_dataset=None,
#     skip_bad_emotions=True,
# ):
#     with open(config_path, "r", encoding="utf-8") as f:
#         configs = json.load(f)

#     datasets = []

#     for cfg in configs:
#         ds = JsonlEmotionEvalDataset(
#             name=cfg["name"],
#             jsonl_path=cfg["jsonl_path"],
#             audio_root=cfg.get("audio_root"),
#             video_root=cfg.get("video_root"),
#             sr=sr,
#             max_seconds=max_seconds,
#             cache_dir=cache_dir,
#             max_samples=max_samples_per_dataset,
#             skip_bad_emotions=skip_bad_emotions,
#         )

#         datasets.append(ds)

#     return datasets


# def collect_allowed_labels(datasets):
#     labels = set()

#     for ds in datasets:
#         for s in ds.samples:
#             em = normalize_emotion_label(s["gold_emotion"])

#             if em not in BAD_EMOTIONS:
#                 labels.add(em)

#     return sorted(labels)


# # ============================================================
# # Prompt
# # ============================================================

# def build_emotion_prompt(allowed_labels):
#     label_str = ", ".join(allowed_labels)

#     return (
#         # "what is the emotion of the speaker in the audio?\n\n"
#         "You are an emotion recognetion expecrt, you are evaluating emotion recognition from audio.\n\n"
#         "Listen to the audio and predict the speaker's emotion.\n"
#         "Use only the audio evidence. Do not explain.\n\n"
#         f"Allowed emotion labels: {label_str}\n\n"
#         "Return ONLY valid JSON in exactly this format:\n"
#         "{\"emotion\": \"label\"}"
#     )


# # ============================================================
# # Model wrappers
# # ============================================================

# class Qwen2AudioBaseline:
#     def __init__(self, model_id, bf16=True, use_4bit=False):
#         self.model_id = model_id
#         self.bf16 = bf16
#         self.use_4bit = use_4bit

#         self.processor = AutoProcessor.from_pretrained(
#             model_id,
#             trust_remote_code=True,
#         )

#         if self.processor.tokenizer.pad_token is None:
#             self.processor.tokenizer.pad_token = self.processor.tokenizer.eos_token

#         quantization_config = None

#         if use_4bit:
#             from transformers import BitsAndBytesConfig

#             quantization_config = BitsAndBytesConfig(
#                 load_in_4bit=True,
#                 bnb_4bit_quant_type="nf4",
#                 bnb_4bit_compute_dtype=torch.bfloat16 if bf16 else torch.float16,
#                 bnb_4bit_use_double_quant=True,
#             )

#         self.model = Qwen2AudioForConditionalGeneration.from_pretrained(
#             model_id,
#             device_map="cuda",
#             torch_dtype=torch.bfloat16 if bf16 else torch.float16,
#             quantization_config=quantization_config,
#             trust_remote_code=True,
#         ).eval()

#         self.model.config.use_cache = True

#     def build_input_text(self, prompt):
#         conversation = [
#             {
#                 "role": "user",
#                 "content": [
#                     {"type": "audio"},
#                     {"type": "text", "text": prompt},
#                 ],
#             }
#         ]

#         try:
#             return self.processor.apply_chat_template(
#                 conversation,
#                 add_generation_prompt=True,
#                 tokenize=False,
#             )
#         except Exception:
#             # Fallback mainly for base checkpoint if chat template fails.
#             return f"<|audio_bos|><|AUDIO|><|audio_eos|>\n{prompt}\n"

#     @torch.no_grad()
#     def generate(self, audio, prompt, sr=16000, max_new_tokens=64):
#         text = self.build_input_text(prompt)

#         inputs = self.processor(
#             text=text,
#             audio=[audio],
#             sampling_rate=sr,
#             return_tensors="pt",
#             padding=True,
#         )

#         inputs = {
#             k: v.to(self.model.device) if hasattr(v, "to") else v
#             for k, v in inputs.items()
#         }

#         input_len = inputs["input_ids"].shape[1]

#         output_ids = self.model.generate(
#             **inputs,
#             max_new_tokens=max_new_tokens,
#             do_sample=False,
#             temperature=None,
#             top_p=None,
#         )

#         gen_ids = output_ids[:, input_len:]

#         text = self.processor.batch_decode(
#             gen_ids,
#             skip_special_tokens=True,
#             clean_up_tokenization_spaces=False,
#         )[0]

#         return text.strip()

#     def unload(self):
#         del self.model
#         del self.processor
#         gc.collect()

#         if torch.cuda.is_available():
#             torch.cuda.empty_cache()


# class AudioFlamingoNextBaseline:
#     def __init__(self, model_id, bf16=True):
#         self.model_id = model_id
#         self.bf16 = bf16

#         self.processor = AutoProcessor.from_pretrained(
#             model_id,
#             trust_remote_code=True,
#         )

#         self.model = AutoModel.from_pretrained(
#             model_id,
#             torch_dtype=torch.bfloat16 if bf16 else torch.float16,
#             device_map="cuda",
#             trust_remote_code=True,
#         ).eval()

#     @torch.no_grad()
#     def generate(self, audio_path, prompt, max_new_tokens=64):
#         conversation = [
#             [
#                 {
#                     "role": "user",
#                     "content": [
#                         {"type": "text", "text": prompt},
#                         {"type": "audio", "path": str(audio_path)},
#                     ],
#                 }
#             ]
#         ]

#         batch = self.processor.apply_chat_template(
#             conversation,
#             tokenize=True,
#             add_generation_prompt=True,
#             return_dict=True,
#         ).to(self.model.device)

#         if "input_features" in batch:
#             batch["input_features"] = batch["input_features"].to(self.model.dtype)

#         output_ids = self.model.generate(
#             **batch,
#             max_new_tokens=max_new_tokens,
#             do_sample=False,
#             repetition_penalty=1.1,
#         )

#         prompt_len = batch["input_ids"].shape[1]
#         gen_ids = output_ids[:, prompt_len:]

#         text = self.processor.batch_decode(
#             gen_ids,
#             skip_special_tokens=True,
#             clean_up_tokenization_spaces=False,
#         )[0]

#         return text.strip()

#     def unload(self):
#         del self.model
#         del self.processor
#         gc.collect()

#         if torch.cuda.is_available():
#             torch.cuda.empty_cache()


# def load_baseline(model_cfg, bf16=True, use_4bit=False):
#     model_type = model_cfg["type"]
#     model_id = model_cfg["model_id"]

#     if model_type == "qwen2_audio":
#         return Qwen2AudioBaseline(
#             model_id=model_id,
#             bf16=bf16,
#             use_4bit=use_4bit,
#         )

#     if model_type == "afnext":
#         return AudioFlamingoNextBaseline(
#             model_id=model_id,
#             bf16=bf16,
#         )

#     raise ValueError(f"Unknown model type: {model_type}")


# # ============================================================
# # Metrics
# # ============================================================

# def compute_accuracy(items):
#     correct = sum(int(x["emotion_correct"]) for x in items)
#     total = len(items)

#     return correct / max(total, 1), correct, total


# def compute_per_emotion(items):
#     d = defaultdict(lambda: {"correct": 0, "total": 0})

#     for x in items:
#         gold = x["gold_emotion"]
#         d[gold]["total"] += 1
#         d[gold]["correct"] += int(x["emotion_correct"])

#     out = {}

#     for em, v in sorted(d.items()):
#         out[em] = {
#             "accuracy": v["correct"] / max(v["total"], 1),
#             "correct": v["correct"],
#             "total": v["total"],
#         }

#     return out


# def compute_macro_f1(items, labels):
#     """
#     Macro-F1 based on extracted pred_emotion.

#     Note:
#     emotion_accuracy uses gold-label-in-output matching.
#     macro_f1 still uses pred_emotion extraction for a rough diagnostic.
#     """
#     f1s = {}

#     for lab in labels:
#         tp = sum(
#             1 for x in items
#             if x["gold_emotion"] == lab and x["pred_emotion"] == lab
#         )
#         fp = sum(
#             1 for x in items
#             if x["gold_emotion"] != lab and x["pred_emotion"] == lab
#         )
#         fn = sum(
#             1 for x in items
#             if x["gold_emotion"] == lab and x["pred_emotion"] != lab
#         )

#         precision = tp / max(tp + fp, 1)
#         recall = tp / max(tp + fn, 1)

#         if precision + recall == 0:
#             f1 = 0.0
#         else:
#             f1 = 2 * precision * recall / (precision + recall)

#         f1s[lab] = {
#             "precision": precision,
#             "recall": recall,
#             "f1": f1,
#             "tp": tp,
#             "fp": fp,
#             "fn": fn,
#         }

#     macro_f1 = float(np.mean([v["f1"] for v in f1s.values()])) if f1s else 0.0

#     return macro_f1, f1s


# def write_confusion_matrix_csv(items, labels, path):
#     """
#     Confusion matrix based on extracted pred_emotion, not gold-label-in-output matching.
#     """
#     path = Path(path)
#     path.parent.mkdir(parents=True, exist_ok=True)

#     labels = list(labels)
#     labels_with_unknown = list(labels)

#     if "unknown" not in labels_with_unknown:
#         labels_with_unknown.append("unknown")

#     counts = Counter(
#         (x["gold_emotion"], x["pred_emotion"])
#         for x in items
#     )

#     with path.open("w", encoding="utf-8") as f:
#         f.write("gold/pred," + ",".join(labels_with_unknown) + "\n")

#         for gold in labels:
#             row = [gold]

#             for pred in labels_with_unknown:
#                 row.append(str(counts[(gold, pred)]))

#             f.write(",".join(row) + "\n")


# # ============================================================
# # WandB helpers
# # ============================================================

# def init_wandb(args, models_config):
#     if not True:
#         return None

#     try:
#         import wandb

#         run = wandb.init(
#             project=args.wandb_project,
#             name=args.wandb_run_name,
#             entity=args.wandb_entity,
#             config={
#                 "eval_config": args.eval_config,
#                 "models_config": models_config,
#                 "output_dir": args.output_dir,
#                 "sr": args.sr,
#                 "max_seconds": args.max_seconds,
#                 "max_samples_per_dataset": args.max_samples_per_dataset,
#                 "max_new_tokens": args.max_new_tokens,
#                 "bf16": not args.fp16,
#                 "use_4bit": args.use_4bit,
#                 "skip_bad_emotions": not args.keep_bad_emotions,
#                 "scoring_logic": "gold_label_or_variant_appears_anywhere_in_output",
#             },
#         )

#         return run

#     except Exception as e:
#         print(f"WandB init failed: {e}")
#         return None


# def wandb_update_config(extra_config):
#     try:
#         import wandb

#         if wandb.run is not None:
#             wandb.config.update(
#                 extra_config,
#                 allow_val_change=True,
#             )

#     except Exception as e:
#         print(f"WandB config update failed: {e}")


# def wandb_log_summary(summary, step=None):
#     try:
#         import wandb

#         if wandb.run is None:
#             return

#         model = summary["model"]
#         dataset = summary["dataset"]
#         prefix = f"{model}/{dataset}"

#         log_data = {
#             f"{prefix}/emotion_accuracy": summary["emotion_accuracy"],
#             f"{prefix}/macro_f1_extracted_label": summary["macro_f1_extracted_label"],
#             f"{prefix}/num_samples": summary["num_samples"],
#             f"{prefix}/emotion_correct": summary["emotion_correct"],
#             f"{prefix}/emotion_total": summary["emotion_total"],
#         }

#         for emotion, item in summary.get("per_emotion", {}).items():
#             log_data[f"{prefix}/per_emotion/{emotion}_accuracy"] = item["accuracy"]
#             log_data[f"{prefix}/per_emotion/{emotion}_correct"] = item["correct"]
#             log_data[f"{prefix}/per_emotion/{emotion}_total"] = item["total"]

#         for emotion, item in summary.get("f1_by_label_extracted_label", {}).items():
#             log_data[f"{prefix}/f1_extracted_label/{emotion}"] = item["f1"]
#             log_data[f"{prefix}/precision_extracted_label/{emotion}"] = item["precision"]
#             log_data[f"{prefix}/recall_extracted_label/{emotion}"] = item["recall"]

#         if step is None:
#             wandb.log(log_data)
#         else:
#             wandb.log(log_data, step=step)

#     except Exception as e:
#         print(f"WandB logging failed: {e}")


# def wandb_log_artifact(path, name, artifact_type):
#     try:
#         import wandb

#         if wandb.run is None:
#             return

#         path = Path(path)

#         if not path.exists():
#             return

#         artifact = wandb.Artifact(
#             name=name,
#             type=artifact_type,
#         )
#         artifact.add_file(str(path))

#         wandb.log_artifact(artifact)

#     except Exception as e:
#         print(f"WandB artifact logging failed for {path}: {e}")


# def finish_wandb():
#     try:
#         import wandb

#         if wandb.run is not None:
#             wandb.finish()

#     except Exception:
#         pass


# # ============================================================
# # Evaluation
# # ============================================================

# def evaluate_model_on_dataset(
#     model_name,
#     model_type,
#     baseline,
#     dataset,
#     allowed_labels,
#     output_dir,
#     sr=16000,
#     max_new_tokens=64,
#     print_first=3,
# ):
#     prompt = build_emotion_prompt(allowed_labels)

#     model_out_dir = Path(output_dir) / model_name
#     pred_dir = model_out_dir / "predictions"
#     pred_dir.mkdir(parents=True, exist_ok=True)

#     pred_path = pred_dir / f"{dataset.name}.jsonl"

#     results = []

#     with pred_path.open("w", encoding="utf-8") as f:
#         for i in range(len(dataset)):
#             ex = dataset[i]

#             if model_type == "qwen2_audio":
#                 pred_text = baseline.generate(
#                     audio=ex["audio"],
#                     prompt=prompt,
#                     sr=sr,
#                     max_new_tokens=max_new_tokens,
#                 )

#             elif model_type == "afnext":
#                 pred_text = baseline.generate(
#                     audio_path=ex["audio_path_resolved"],
#                     prompt=prompt,
#                     max_new_tokens=max_new_tokens,
#                 )

#             else:
#                 raise ValueError(f"Unsupported model type: {model_type}")

#             gold_emotion = ex["gold_emotion"]

#             # Main requested scoring logic:
#             correct = output_contains_gold_emotion(
#                 output_text=pred_text,
#                 gold_emotion=gold_emotion,
#             )

#             # Diagnostic only:
#             pred_emotion = extract_pred_emotion(
#                 pred_text,
#                 allowed_labels=allowed_labels,
#             )

#             item = {
#                 "id": ex["id"],
#                 "dataset": dataset.name,
#                 "model": model_name,

#                 "gold_emotion": gold_emotion,
#                 "pred_emotion": pred_emotion,

#                 "emotion_correct": correct,
#                 "gold_emotion_found_in_output": correct,

#                 "prediction_text": pred_text,
#                 "audio_path": ex["audio_path_resolved"],
#                 "utterance": ex.get("utterance", ""),
#                 "final_target_text": ex.get("final_target_text", ""),
#             }

#             results.append(item)
#             f.write(json.dumps(item, ensure_ascii=False) + "\n")

#             if i < print_first:
#                 print("\n" + "-" * 80)
#                 print(f"[{model_name} | {dataset.name}] sample {i}: {ex['id']}")
#                 print("-" * 80)
#                 print("GOLD:", gold_emotion)
#                 print("EXTRACTED PRED:", pred_emotion)
#                 print("GOLD FOUND IN OUTPUT:", correct)
#                 print("RAW OUTPUT:")
#                 print(pred_text)

#     acc, correct, total = compute_accuracy(results)
#     macro_f1, f1_by_label = compute_macro_f1(results, allowed_labels)
#     per_emotion = compute_per_emotion(results)

#     cm_path = model_out_dir / "confusion_matrices" / f"{dataset.name}.csv"
#     write_confusion_matrix_csv(results, allowed_labels, cm_path)

#     summary = {
#         "model": model_name,
#         "dataset": dataset.name,
#         "num_samples": total,

#         # Main metric:
#         "emotion_accuracy": acc,
#         "emotion_correct": correct,
#         "emotion_total": total,
#         "scoring_logic": "gold_label_or_variant_appears_anywhere_in_output",

#         # Diagnostic metric only:
#         "macro_f1_extracted_label": macro_f1,

#         "allowed_labels": allowed_labels,
#         "per_emotion": per_emotion,
#         "f1_by_label_extracted_label": f1_by_label,
#         "predictions_path": str(pred_path),
#         "confusion_matrix_path": str(cm_path),
#     }

#     return summary


# def evaluate_all_models(
#     eval_config,
#     models_config,
#     output_dir,
#     sr=16000,
#     max_seconds=30.0,
#     max_samples_per_dataset=None,
#     max_new_tokens=64,
#     bf16=True,
#     use_4bit=False,
#     print_first=3,
#     skip_bad_emotions=True,
#     use_wandb=False,
#     wandb_log_artifacts=True,
# ):
#     datasets = load_eval_datasets(
#         config_path=eval_config,
#         sr=sr,
#         max_seconds=max_seconds,
#         cache_dir=Path(output_dir) / "cached_eval_audio",
#         max_samples_per_dataset=max_samples_per_dataset,
#         skip_bad_emotions=skip_bad_emotions,
#     )

#     allowed_labels = collect_allowed_labels(datasets)

#     print("\nAllowed labels inferred from eval datasets:")
#     print(allowed_labels)

#     if use_wandb:
#         wandb_update_config(
#             {
#                 "allowed_labels": allowed_labels,
#                 "num_eval_datasets": len(datasets),
#                 "eval_dataset_names": [ds.name for ds in datasets],
#             }
#         )

#     all_summaries = []

#     for model_idx, model_cfg in enumerate(models_config):
#         model_name = model_cfg["name"]
#         model_type = model_cfg["type"]
#         model_id = model_cfg["model_id"]

#         print("\n" + "=" * 100)
#         print(f"Loading model: {model_name} ({model_id})")
#         print("=" * 100)

#         baseline = load_baseline(
#             model_cfg=model_cfg,
#             bf16=bf16,
#             use_4bit=use_4bit if model_type == "qwen2_audio" else False,
#         )

#         model_summaries = []

#         for dataset_idx, dataset in enumerate(datasets):
#             print("\n" + "#" * 100)
#             print(f"Evaluating {model_name} on {dataset.name}")
#             print("#" * 100)

#             summary = evaluate_model_on_dataset(
#                 model_name=model_name,
#                 model_type=model_type,
#                 baseline=baseline,
#                 dataset=dataset,
#                 allowed_labels=allowed_labels,
#                 output_dir=output_dir,
#                 sr=sr,
#                 max_new_tokens=max_new_tokens,
#                 print_first=print_first,
#             )

#             print("\nSUMMARY:")
#             print(json.dumps(summary, indent=2, ensure_ascii=False))

#             model_summaries.append(summary)
#             all_summaries.append(summary)

#             if use_wandb:
#                 step = model_idx * len(datasets) + dataset_idx
#                 wandb_log_summary(summary, step=step)

#                 if wandb_log_artifacts:
#                     safe_model = model_name.replace("/", "_")
#                     safe_dataset = dataset.name.replace("/", "_")

#                     wandb_log_artifact(
#                         path=summary["predictions_path"],
#                         name=f"{safe_model}_{safe_dataset}_predictions",
#                         artifact_type="predictions",
#                     )

#                     wandb_log_artifact(
#                         path=summary["confusion_matrix_path"],
#                         name=f"{safe_model}_{safe_dataset}_confusion_matrix",
#                         artifact_type="confusion_matrix",
#                     )

#         summary_dir = Path(output_dir) / model_name / "summaries"
#         summary_dir.mkdir(parents=True, exist_ok=True)

#         model_summary_path = summary_dir / "summary.json"

#         with model_summary_path.open("w", encoding="utf-8") as f:
#             json.dump(model_summaries, f, indent=2, ensure_ascii=False)

#         if use_wandb and wandb_log_artifacts:
#             safe_model = model_name.replace("/", "_")

#             wandb_log_artifact(
#                 path=model_summary_path,
#                 name=f"{safe_model}_summary",
#                 artifact_type="summary",
#             )

#         baseline.unload()

#     final_summary_path = Path(output_dir) / "all_models_summary.json"
#     final_summary_path.parent.mkdir(parents=True, exist_ok=True)

#     with final_summary_path.open("w", encoding="utf-8") as f:
#         json.dump(all_summaries, f, indent=2, ensure_ascii=False)

#     if use_wandb and wandb_log_artifacts:
#         wandb_log_artifact(
#             path=final_summary_path,
#             name="all_models_summary",
#             artifact_type="summary",
#         )

#     print("\n" + "=" * 100)
#     print("FINAL SUMMARY")
#     print("=" * 100)
#     print(json.dumps(all_summaries, indent=2, ensure_ascii=False))
#     print(f"\nSaved final summary to: {final_summary_path}")


# # ============================================================
# # CLI
# # ============================================================

# def parse_args():
#     parser = argparse.ArgumentParser()

#     parser.add_argument(
#         "--eval_config",
#         type=str,
#         default="./eval_datasets.json",
#         help="Path to JSON config listing eval JSONL datasets.",
#     )

#     parser.add_argument(
#         "--models_config",
#         type=str,
#         default=None,
#         help="Optional JSON config listing models. If omitted, uses default baselines.",
#     )

#     parser.add_argument(
#         "--output_dir",
#         type=str,
#         default="./baseline_emotion_eval_outputs",
#     )

#     parser.add_argument("--sr", type=int, default=SR)
#     parser.add_argument("--max_seconds", type=float, default=MAX_SECONDS)
#     parser.add_argument("--max_samples_per_dataset", type=int, default=None)
#     parser.add_argument("--max_new_tokens", type=int, default=512)

#     parser.add_argument("--bf16", action="store_true")
#     parser.add_argument("--fp16", action="store_true")

#     parser.add_argument(
#         "--use_4bit",
#         action="store_false",
#         help="Use 4-bit quantization for Qwen2-Audio models only.",
#     )

#     parser.add_argument("--print_first", type=int, default=3)

#     parser.add_argument(
#         "--keep_bad_emotions",
#         action="store_true",
#         help="Do not skip unknown/other/xxx/oth labels.",
#     )

#     parser.add_argument(
#         "--use_wandb",
#         action="store_true",
#         help="Log evaluation metrics to WandB.",
#     )

#     parser.add_argument(
#         "--wandb_project",
#         type=str,
#         default=WANDB_PROJECT,
#     )

#     parser.add_argument(
#         "--wandb_run_name",
#         type=str,
#         default=WANDB_RUN_NAME,
#     )

#     parser.add_argument(
#         "--wandb_entity",
#         type=str,
#         default=WANDB_ENTITY,
#     )

#     parser.add_argument(
#         "--no_wandb_artifacts",
#         action="store_true",
#         help="Disable logging prediction JSONLs and confusion matrices as WandB artifacts.",
#     )

#     return parser.parse_args()


# def main():
#     args = parse_args()

#     if args.fp16:
#         bf16 = False
#     else:
#         bf16 = True

#     if args.models_config is not None:
#         with open(args.models_config, "r", encoding="utf-8") as f:
#             models_config = json.load(f)
#     else:
#         models_config = DEFAULT_MODELS

#     if True:
#         init_wandb(
#             args=args,
#             models_config=models_config,
#         )

#     try:
#         evaluate_all_models(
#             eval_config=args.eval_config,
#             models_config=models_config,
#             output_dir=args.output_dir,
#             sr=args.sr,
#             max_seconds=args.max_seconds,
#             max_samples_per_dataset=args.max_samples_per_dataset,
#             max_new_tokens=args.max_new_tokens,
#             bf16=True,
#             use_4bit=False,
#             print_first=args.print_first,
#             skip_bad_emotions=not args.keep_bad_emotions,
#             use_wandb=True,
#             wandb_log_artifacts=not args.no_wandb_artifacts,
#         )

#     finally:
#         if True:
#             finish_wandb()


# if __name__ == "__main__":
#     main()




import argparse
import gc
import json
import re
import subprocess
from pathlib import Path
from collections import defaultdict, Counter

import numpy as np
import librosa
import torch

from transformers import (
    AutoProcessor,
    AutoModel,
    Qwen2AudioForConditionalGeneration,
)


# ============================================================
# Default config
# ============================================================

SR = 16000
MAX_SECONDS = 30.0

WANDB_PROJECT = "qwen2-audio-emotion"
WANDB_RUN_NAME = "baseline-qwen2-afnext-emotion-eval"
WANDB_ENTITY = None

DEFAULT_MODELS = [
    {
        "name": "qwen2-audio",
        "type": "qwen2_audio",
        "model_id": "Qwen/Qwen2-Audio-7B",
    },
    {
        "name": "qwen2-audio-instruct",
        "type": "qwen2_audio",
        "model_id": "Qwen/Qwen2-Audio-7B-Instruct",
    },
    {
        "name": "audio-flamingo-next",
        "type": "afnext",
        "model_id": "nvidia/audio-flamingo-next-hf",
    },
    {
        "name": "audio-flamingo-next-thinker",
        "type": "afnext",
        "model_id": "nvidia/audio-flamingo-next-think-hf",
    },
]


# ============================================================
# Emotion helpers
# ============================================================

EMOTION_MAP = {
    # IEMOCAP short labels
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

    # Numeric labels
    "1": "happiness",
    "2": "sadness",
    "3": "neutral",
    "4": "anger",
    "5": "surprise",
    "6": "disgust",
    "7": "fear",

    # Full names / variants
    "neutral": "neutral",
    "frustration": "frustration",
    "frustrated": "frustration",
    "anger": "anger",
    "angry": "anger",
    "mad": "anger",
    "sadness": "sadness",
    "sad": "sadness",
    "happiness": "happiness",
    "happy": "happiness",
    "joy": "happiness",
    "joyful": "happiness",
    "excited": "excitement",
    "excitement": "excitement",
    "surprised": "surprise",
    "surprise": "surprise",
    "fear": "fear",
    "fearful": "fear",
    "afraid": "fear",
    "scared": "fear",
    "disgust": "disgust",
    "disgusted": "disgust",
    "other": "other",
    "unknown": "unknown",
}

BAD_EMOTIONS = {"unknown", "other", "xxx", "oth", None}


def normalize_emotion_label(label):
    if label is None:
        return "unknown"

    key = str(label).strip().lower()
    key = key.strip(" .,:;!?\"'`")

    return EMOTION_MAP.get(key, key)


def clean_text_encoding(text):
    if text is None:
        return ""

    text = str(text)

    replacements = {
        "\u0092": "'",
        "": "'",
        "‘": "'",
        "’": "'",
        "“": "\"",
        "”": "\"",
        "–": "-",
        "—": "-",
    }

    for old, new in replacements.items():
        text = text.replace(old, new)

    return text


def extract_emotion_from_target_text(text):
    """
    Extract gold emotion from your target format:
        ... [emotion] anger.
    """
    if not text:
        return "unknown"

    text = clean_text_encoding(text)

    matches = re.findall(
        r"\[emotion\]\s*([A-Za-z0-9_+\-]+)",
        text,
        flags=re.IGNORECASE,
    )

    if not matches:
        return "unknown"

    return normalize_emotion_label(matches[-1])


def get_gold_emotion(record):
    """
    Priority:
    1. final_target_text
    2. record-level emotion
    3. last event-level emotion
    """
    target = record.get("final_target_text", "")
    em = extract_emotion_from_target_text(target)

    if em != "unknown":
        return em

    if record.get("emotion") is not None:
        return normalize_emotion_label(record.get("emotion"))

    events = record.get("events", [])

    if isinstance(events, list) and len(events) > 0:
        return normalize_emotion_label(events[-1].get("emotion"))

    return "unknown"


def emotion_label_variants(label):
    """
    Acceptable textual variants for checking whether the gold emotion
    appears in the model output.
    """
    label = normalize_emotion_label(label)

    variants = {
        "neutral": [
            "neutral",
        ],
        "frustration": [
            "frustration",
            "frustrated",
        ],
        "anger": [
            "anger",
            "angry",
        ],
        "sadness": [
            "sadness",
            "sad",
        ],
        "happiness": [
            "happiness",
            "happy",
            "joy",
            "joyful",
        ],
        "excitement": [
            "excitement",
            "excited",
        ],
        "surprise": [
            "surprise",
            "surprised",
        ],
        "fear": [
            "fear",
            "fearful",
            "afraid",
            "scared",
        ],
        "disgust": [
            "disgust",
            "disgusted",
        ],
    }

    return variants.get(label, [label])


def remove_thinking_traces(text):
    if not text:
        return ""

    text = str(text)

    # Remove both closed and unfinished thinking traces.
    # The unfinished case matters for thinker models that stop before </think>.
    text = re.sub(
        r"<think>.*?(?:</think>|$)",
        " ",
        text,
        flags=re.DOTALL | re.IGNORECASE,
    )

    text = re.sub(
        r"<\|.*?\|>",
        " ",
        text,
        flags=re.DOTALL,
    )

    return text.strip()


def output_contains_gold_emotion(output_text, gold_emotion):
    """
    Main scoring logic.

    A prediction is considered correct if the gold emotion label, or one of
    its accepted variants, appears anywhere in the model output.

    Example:
        gold = surprise
        output = "The speaker sounds surprised and confused."
        correct = True
    """
    if not output_text:
        return False

    gold_emotion = normalize_emotion_label(gold_emotion)

    if gold_emotion in BAD_EMOTIONS:
        return False

    text = clean_text_encoding(output_text)
    text = remove_thinking_traces(text)
    text = text.lower()

    variants = emotion_label_variants(gold_emotion)

    for variant in variants:
        variant = str(variant).lower().strip()
        pattern = r"\b" + re.escape(variant) + r"\b"

        if re.search(pattern, text):
            return True

    return False


def find_label_mentions(text, labels):
    """
    Return normalized emotion-label mentions with character offsets.

    This is used as a fallback for non-instruction-following models that may
    answer with prose instead of valid JSON. If multiple labels are mentioned,
    the parser later chooses the last mention, because models often end with
    the final answer after reasoning/prose.
    """
    if not text:
        return []

    low = text.lower()
    mentions = []

    normalized_labels = sorted(
        {normalize_emotion_label(x) for x in labels if normalize_emotion_label(x) not in BAD_EMOTIONS},
        key=len,
        reverse=True,
    )

    for lab in normalized_labels:
        for variant in emotion_label_variants(lab):
            variant = str(variant).lower().strip()
            if not variant:
                continue

            pattern = r"\b" + re.escape(variant) + r"\b"

            for m in re.finditer(pattern, low):
                mentions.append(
                    {
                        "label": lab,
                        "variant": variant,
                        "start": m.start(),
                        "end": m.end(),
                    }
                )

    mentions.sort(key=lambda x: (x["start"], x["end"]))
    return mentions


def extract_pred_emotion(text, allowed_labels=None):
    """
    Robust parser for model predictions.

    This returns exactly one normalized label when possible. The main accuracy
    uses this parsed label, not loose gold-label-in-output matching.

    Parser priority:
    1. JSON-like fields such as {"emotion": "anger"}
    2. Explicit markers such as [emotion] anger
    3. Explicit prose fields such as Emotion: anger / Final answer: anger
    4. A raw one-word label
    5. Last emotion-label mention in free-form prose
    """
    if not text:
        return "unknown"

    raw = clean_text_encoding(text)
    cleaned = remove_thinking_traces(raw).strip()
    allowed_set = None

    if allowed_labels:
        allowed_set = {
            normalize_emotion_label(x)
            for x in allowed_labels
            if normalize_emotion_label(x) not in BAD_EMOTIONS
        }

    def valid_or_unknown(candidate):
        candidate = normalize_emotion_label(candidate)

        if candidate in BAD_EMOTIONS:
            return "unknown"

        if allowed_set is not None and candidate not in allowed_set:
            return "unknown"

        return candidate

    # 1. JSON-like answer.
    # Use cleaned text, not raw, to avoid parsing JSON-like content inside <think> traces.
    json_matches = re.findall(r"\{.*?\}", cleaned, flags=re.DOTALL)
    for json_text in reversed(json_matches):
        try:
            obj = json.loads(json_text)
            if isinstance(obj, dict):
                for key in ["emotion", "label", "predicted_emotion", "answer"]:
                    if key in obj:
                        candidate = valid_or_unknown(obj[key])
                        if candidate != "unknown":
                            return candidate
        except Exception:
            pass

    # 2. [emotion] label
    matches = re.findall(
        r"\[emotion\]\s*([A-Za-z0-9_+\-]+)",
        cleaned,
        flags=re.IGNORECASE,
    )
    for m in reversed(matches):
        candidate = valid_or_unknown(m)
        if candidate != "unknown":
            return candidate

    # 3. Emotion: label / Label: label / Answer: label / Final answer: label
    matches = re.findall(
        r"(?:predicted emotion|final answer|emotion|label|answer)\s*[:=\-]\s*([A-Za-z0-9_+\-]+)",
        cleaned,
        flags=re.IGNORECASE,
    )
    for m in reversed(matches):
        candidate = valid_or_unknown(m)
        if candidate != "unknown":
            return candidate

    # 4. Raw one-word label, useful for base/non-instruct models.
    one = valid_or_unknown(cleaned)
    if one != "unknown":
        return one

    # 5. Free-form fallback: choose the last valid emotion mention.
    # This keeps non-instruction-following models evaluable, while still
    # producing one strict parsed prediction for accuracy/confusion matrices.
    labels_to_search = allowed_set if allowed_set is not None else set(EMOTION_MAP.values())
    mentions = find_label_mentions(cleaned, labels_to_search)

    if mentions:
        return mentions[-1]["label"]

    return "unknown"


# ============================================================
# Audio / media helpers
# ============================================================

def extract_audio(video_path, wav_path, sr=16000):
    video_path = Path(video_path)
    wav_path = Path(wav_path)
    wav_path.parent.mkdir(parents=True, exist_ok=True)

    if wav_path.exists():
        return wav_path

    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-i",
            str(video_path),
            "-ac",
            "1",
            "-ar",
            str(sr),
            str(wav_path),
        ],
        check=True,
    )

    return wav_path


def load_audio(path, sr=16000, max_seconds=30.0):
    audio, _ = librosa.load(path, sr=sr, mono=True)
    audio = audio.astype(np.float32)

    max_len = int(sr * max_seconds)
    audio = audio[:max_len]

    return audio


def resolve_media_path(record, audio_root, video_root):
    """
    Prefer audio fields first because your eval JSONLs usually already
    contain extracted/trimmed audio paths.
    """
    audio_root = Path(audio_root)
    video_root = Path(video_root)

    audio_fields = [
        "audio_path",
        "trimmed_wav",
        "wide_whisper_audio_path",
        "original_audio_path",
        "source_wav",
        "wav_path",
        "path",
    ]

    video_fields = [
        "video_path",
        "source_video",
        "mp4_path",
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

    return None, None


# ============================================================
# Dataset loading
# ============================================================

class JsonlEmotionEvalDataset:
    def __init__(
        self,
        name,
        jsonl_path,
        audio_root=None,
        video_root=None,
        sr=16000,
        max_seconds=30.0,
        cache_dir="./cached_eval_audio",
        max_samples=None,
        skip_bad_emotions=True,
    ):
        self.name = name
        self.jsonl_path = Path(jsonl_path)
        self.audio_root = Path(audio_root) if audio_root else self.jsonl_path.parent
        self.video_root = Path(video_root) if video_root else self.jsonl_path.parent
        self.sr = sr
        self.max_seconds = max_seconds
        self.cache_dir = Path(cache_dir)
        self.samples = []

        with self.jsonl_path.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue

                record = json.loads(line)
                gold_emotion = get_gold_emotion(record)

                if skip_bad_emotions and gold_emotion in BAD_EMOTIONS:
                    continue

                media_path, media_type = resolve_media_path(
                    record=record,
                    audio_root=self.audio_root,
                    video_root=self.video_root,
                )

                if media_path is None:
                    continue

                self.samples.append(
                    {
                        "id": record.get("id", Path(media_path).stem),
                        "dataset": record.get("dataset", name),
                        "record": record,
                        "media_path": str(media_path),
                        "media_type": media_type,
                        "gold_emotion": gold_emotion,
                        "utterance": clean_text_encoding(record.get("utterance", "")),
                        "final_target_text": clean_text_encoding(
                            record.get("final_target_text", "")
                        ),
                    }
                )

                if max_samples is not None and len(self.samples) >= max_samples:
                    break

        print(f"[{self.name}] Loaded {len(self.samples)} eval samples.")

    def __len__(self):
        return len(self.samples)

    def get_audio_path(self, sample):
        path = Path(sample["media_path"])

        if sample["media_type"] == "audio":
            return path

        safe_id = str(sample["id"]).replace("/", "_").replace("\\", "_")
        wav_path = self.cache_dir / sample["dataset"] / f"{safe_id}.wav"

        return extract_audio(path, wav_path, sr=self.sr)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        audio_path = self.get_audio_path(sample)

        audio = load_audio(
            audio_path,
            sr=self.sr,
            max_seconds=self.max_seconds,
        )

        return {
            **sample,
            "audio_path_resolved": str(audio_path),
            "audio": audio,
        }


def load_eval_datasets(
    config_path,
    sr=16000,
    max_seconds=30.0,
    cache_dir="./cached_eval_audio",
    max_samples_per_dataset=None,
    skip_bad_emotions=True,
):
    with open(config_path, "r", encoding="utf-8") as f:
        configs = json.load(f)

    datasets = []

    for cfg in configs:
        ds = JsonlEmotionEvalDataset(
            name=cfg["name"],
            jsonl_path=cfg["jsonl_path"],
            audio_root=cfg.get("audio_root"),
            video_root=cfg.get("video_root"),
            sr=sr,
            max_seconds=max_seconds,
            cache_dir=cache_dir,
            max_samples=max_samples_per_dataset,
            skip_bad_emotions=skip_bad_emotions,
        )

        datasets.append(ds)

    return datasets


def collect_allowed_labels(datasets):
    labels = set()

    for ds in datasets:
        for s in ds.samples:
            em = normalize_emotion_label(s["gold_emotion"])

            if em not in BAD_EMOTIONS:
                labels.add(em)

    return sorted(labels)


# ============================================================
# Prompt
# ============================================================

def build_emotion_prompt(allowed_labels):
    label_str = ", ".join(allowed_labels)

    return (
        # "what is the emotion of the speaker in the audio?\n\n"
        "You are an emotion recognition expert evaluating emotion recognition from audio.\n\n"
        "Listen to the audio and predict the speaker's emotion.\n"
        f"Allowed emotion labels: {label_str}\n\n"
        "Return ONLY valid JSON in exactly this format:\n"
        "{\"emotion\": \"label\"}"
    )


# ============================================================
# Model wrappers
# ============================================================

class Qwen2AudioBaseline:
    def __init__(self, model_id, bf16=True, use_4bit=False):
        self.model_id = model_id
        self.bf16 = bf16
        self.use_4bit = use_4bit

        self.processor = AutoProcessor.from_pretrained(
            model_id,
            trust_remote_code=True,
        )

        if self.processor.tokenizer.pad_token is None:
            self.processor.tokenizer.pad_token = self.processor.tokenizer.eos_token

        quantization_config = None

        if use_4bit:
            from transformers import BitsAndBytesConfig

            quantization_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16 if bf16 else torch.float16,
                bnb_4bit_use_double_quant=True,
            )

        self.model = Qwen2AudioForConditionalGeneration.from_pretrained(
            model_id,
            device_map="cuda",
            torch_dtype=torch.bfloat16 if bf16 else torch.float16,
            quantization_config=quantization_config,
            trust_remote_code=True,
        ).eval()

        self.model.config.use_cache = True

    def build_input_text(self, prompt):
        conversation = [
            {
                "role": "user",
                "content": [
                    {"type": "audio"},
                    {"type": "text", "text": prompt},
                ],
            }
        ]

        try:
            return self.processor.apply_chat_template(
                conversation,
                add_generation_prompt=True,
                tokenize=False,
            )
        except Exception:
            # Fallback mainly for base checkpoint if chat template fails.
            return f"<|audio_bos|><|AUDIO|><|audio_eos|>\n{prompt}\n"

    @torch.no_grad()
    def generate(self, audio, prompt, sr=16000, max_new_tokens=64):
        text = self.build_input_text(prompt)

        inputs = self.processor(
            text=text,
            audio=[audio],
            sampling_rate=sr,
            return_tensors="pt",
            padding=True,
        )

        inputs = {
            k: v.to(self.model.device) if hasattr(v, "to") else v
            for k, v in inputs.items()
        }

        input_len = inputs["input_ids"].shape[1]

        output_ids = self.model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            temperature=None,
            top_p=None,
        )

        gen_ids = output_ids[:, input_len:]

        text = self.processor.batch_decode(
            gen_ids,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )[0]

        return text.strip()

    def unload(self):
        del self.model
        del self.processor
        gc.collect()

        if torch.cuda.is_available():
            torch.cuda.empty_cache()


class AudioFlamingoNextBaseline:
    def __init__(self, model_id, bf16=True):
        self.model_id = model_id
        self.bf16 = bf16

        self.processor = AutoProcessor.from_pretrained(
            model_id,
            trust_remote_code=True,
        )

        self.model = AutoModel.from_pretrained(
            model_id,
            torch_dtype=torch.bfloat16 if bf16 else torch.float16,
            device_map="cuda",
            trust_remote_code=True,
        ).eval()

    @torch.no_grad()
    def generate(self, audio_path, prompt, max_new_tokens=64):
        conversation = [
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {"type": "audio", "path": str(audio_path)},
                    ],
                }
            ]
        ]

        batch = self.processor.apply_chat_template(
            conversation,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
        ).to(self.model.device)

        if "input_features" in batch:
            batch["input_features"] = batch["input_features"].to(self.model.dtype)

        output_ids = self.model.generate(
            **batch,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            repetition_penalty=1.1,
        )

        prompt_len = batch["input_ids"].shape[1]
        gen_ids = output_ids[:, prompt_len:]

        text = self.processor.batch_decode(
            gen_ids,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )[0]

        return text.strip()

    def unload(self):
        del self.model
        del self.processor
        gc.collect()

        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def load_baseline(model_cfg, bf16=True, use_4bit=False):
    model_type = model_cfg["type"]
    model_id = model_cfg["model_id"]

    if model_type == "qwen2_audio":
        return Qwen2AudioBaseline(
            model_id=model_id,
            bf16=bf16,
            use_4bit=use_4bit,
        )

    if model_type == "afnext":
        return AudioFlamingoNextBaseline(
            model_id=model_id,
            bf16=bf16,
        )

    raise ValueError(f"Unknown model type: {model_type}")


# ============================================================
# Metrics
# ============================================================

def compute_accuracy(items, key="emotion_correct"):
    correct = sum(int(x[key]) for x in items)
    total = len(items)

    return correct / max(total, 1), correct, total


def compute_per_emotion(items):
    d = defaultdict(lambda: {"correct": 0, "total": 0})

    for x in items:
        gold = x["gold_emotion"]
        d[gold]["total"] += 1
        d[gold]["correct"] += int(x["emotion_correct"])

    out = {}

    for em, v in sorted(d.items()):
        out[em] = {
            "accuracy": v["correct"] / max(v["total"], 1),
            "correct": v["correct"],
            "total": v["total"],
        }

    return out


def compute_macro_f1(items, labels):
    """
    Macro-F1 based on extracted pred_emotion.

    This is aligned with the main strict parsed-label accuracy.
    """
    f1s = {}

    for lab in labels:
        tp = sum(
            1 for x in items
            if x["gold_emotion"] == lab and x["pred_emotion"] == lab
        )
        fp = sum(
            1 for x in items
            if x["gold_emotion"] != lab and x["pred_emotion"] == lab
        )
        fn = sum(
            1 for x in items
            if x["gold_emotion"] == lab and x["pred_emotion"] != lab
        )

        precision = tp / max(tp + fp, 1)
        recall = tp / max(tp + fn, 1)

        if precision + recall == 0:
            f1 = 0.0
        else:
            f1 = 2 * precision * recall / (precision + recall)

        f1s[lab] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "tp": tp,
            "fp": fp,
            "fn": fn,
        }

    macro_f1 = float(np.mean([v["f1"] for v in f1s.values()])) if f1s else 0.0

    return macro_f1, f1s


def write_confusion_matrix_csv(items, labels, path):
    """
    Confusion matrix based on extracted pred_emotion, not gold-label-in-output matching.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    labels = list(labels)
    labels_with_unknown = list(labels)

    if "unknown" not in labels_with_unknown:
        labels_with_unknown.append("unknown")

    counts = Counter(
        (x["gold_emotion"], x["pred_emotion"])
        for x in items
    )

    with path.open("w", encoding="utf-8") as f:
        f.write("gold/pred," + ",".join(labels_with_unknown) + "\n")

        for gold in labels:
            row = [gold]

            for pred in labels_with_unknown:
                row.append(str(counts[(gold, pred)]))

            f.write(",".join(row) + "\n")


# ============================================================
# WandB helpers
# ============================================================

def init_wandb(args, models_config):
    try:
        import wandb

        run = wandb.init(
            project=args.wandb_project,
            name=args.wandb_run_name,
            entity=args.wandb_entity,
            config={
                "eval_config": args.eval_config,
                "models_config": models_config,
                "output_dir": args.output_dir,
                "sr": args.sr,
                "max_seconds": args.max_seconds,
                "max_samples_per_dataset": args.max_samples_per_dataset,
                "max_new_tokens": args.max_new_tokens,
                "bf16": not args.fp16,
                "use_4bit": args.use_4bit,
                "skip_bad_emotions": not args.keep_bad_emotions,
                "wandb_metric_level": args.wandb_metric_level,
                "scoring_logic": "strict_parsed_label_equals_gold",
            },
        )

        return run

    except Exception as e:
        print(f"WandB init failed: {e}")
        return None


def wandb_update_config(extra_config):
    try:
        import wandb

        if wandb.run is not None:
            wandb.config.update(
                extra_config,
                allow_val_change=True,
            )

    except Exception as e:
        print(f"WandB config update failed: {e}")


def sanitize_wandb_key(text):
    text = str(text)
    text = text.replace("/", "_").replace("\\", "_")
    text = re.sub(r"[^A-Za-z0-9_.-]+", "_", text)
    return text.strip("_") or "unknown"


def wandb_log_summary(summary, step=None, metric_level="compact"):
    """
    metric_level:
      - "compact": log only the scalar metrics you usually compare in charts.
      - "full": also log per-emotion details. This is intentionally non-default.
      - "table_only": do not log per-model scalar keys; use wandb_log_final_table().
    """
    try:
        import wandb

        if wandb.run is None or metric_level == "table_only":
            return

        model = sanitize_wandb_key(summary["model"])
        dataset = sanitize_wandb_key(summary["dataset"])
        prefix = f"eval/{model}/{dataset}"

        log_data = {
            f"{prefix}/emotion_accuracy": summary["emotion_accuracy"],
            f"{prefix}/macro_f1": summary["macro_f1"],
            f"{prefix}/loose_gold_found_accuracy": summary["loose_gold_found_accuracy"],
            f"{prefix}/num_samples": summary["num_samples"],
        }

        if metric_level == "full":
            for emotion, item in summary.get("per_emotion", {}).items():
                emotion_key = sanitize_wandb_key(emotion)
                log_data[f"{prefix}/per_emotion/{emotion_key}_accuracy"] = item["accuracy"]
                log_data[f"{prefix}/per_emotion/{emotion_key}_total"] = item["total"]

            for emotion, item in summary.get("f1_by_label", {}).items():
                emotion_key = sanitize_wandb_key(emotion)
                log_data[f"{prefix}/f1_by_label/{emotion_key}"] = item["f1"]

        if step is None:
            wandb.log(log_data)
        else:
            wandb.log(log_data, step=step)

    except Exception as e:
        print(f"WandB logging failed: {e}")


def wandb_log_final_table(all_summaries):
    """Log one compact comparison table instead of many per-label scalar metrics."""
    try:
        import wandb

        if wandb.run is None:
            return

        table = wandb.Table(
            columns=[
                "model",
                "dataset",
                "emotion_accuracy",
                "macro_f1",
                "loose_gold_found_accuracy",
                "num_samples",
                "emotion_correct",
                "emotion_total",
                "loose_gold_found_correct",
                "predictions_path",
                "confusion_matrix_path",
            ]
        )

        for s in all_summaries:
            table.add_data(
                s["model"],
                s["dataset"],
                s["emotion_accuracy"],
                s["macro_f1"],
                s["loose_gold_found_accuracy"],
                s["num_samples"],
                s["emotion_correct"],
                s["emotion_total"],
                s["loose_gold_found_correct"],
                s["predictions_path"],
                s["confusion_matrix_path"],
            )

        wandb.log({"eval/summary_table": table})

    except Exception as e:
        print(f"WandB final table logging failed: {e}")


def wandb_log_artifact(path, name, artifact_type):
    try:
        import wandb

        if wandb.run is None:
            return

        path = Path(path)

        if not path.exists():
            return

        artifact = wandb.Artifact(
            name=name,
            type=artifact_type,
        )
        artifact.add_file(str(path))

        wandb.log_artifact(artifact)

    except Exception as e:
        print(f"WandB artifact logging failed for {path}: {e}")


def finish_wandb():
    try:
        import wandb

        if wandb.run is not None:
            wandb.finish()

    except Exception:
        pass


# ============================================================
# Evaluation
# ============================================================

def evaluate_model_on_dataset(
    model_name,
    model_type,
    baseline,
    dataset,
    allowed_labels,
    output_dir,
    sr=16000,
    max_new_tokens=1024,
    print_first=3,
):
    prompt = build_emotion_prompt(allowed_labels)

    model_out_dir = Path(output_dir) / model_name
    pred_dir = model_out_dir / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)

    pred_path = pred_dir / f"{dataset.name}.jsonl"

    results = []

    with pred_path.open("w", encoding="utf-8") as f:
        for i in range(len(dataset)):
            ex = dataset[i]

            if model_type == "qwen2_audio":
                pred_text = baseline.generate(
                    audio=ex["audio"],
                    prompt=prompt,
                    sr=sr,
                    max_new_tokens=max_new_tokens,
                )

            elif model_type == "afnext":
                pred_text = baseline.generate(
                    audio_path=ex["audio_path_resolved"],
                    prompt=prompt,
                    max_new_tokens=max_new_tokens,
                )

            else:
                raise ValueError(f"Unsupported model type: {model_type}")

            gold_emotion = ex["gold_emotion"]

            # Main metric: strict parsed-label correctness.
            # The parser is robust to non-JSON / non-instruction-following outputs,
            # but it still produces one label and compares that label to gold.
            pred_emotion = extract_pred_emotion(
                pred_text,
                allowed_labels=allowed_labels,
            )
            correct = pred_emotion == gold_emotion

            # Diagnostic only: loose matching. This is useful for checking whether
            # the model mentioned the gold label somewhere, but it is not the main score.
            loose_gold_found = output_contains_gold_emotion(
                output_text=pred_text,
                gold_emotion=gold_emotion,
            )

            item = {
                "id": ex["id"],
                "dataset": dataset.name,
                "model": model_name,

                "gold_emotion": gold_emotion,
                "pred_emotion": pred_emotion,

                "emotion_correct": correct,
                "strict_parsed_label_correct": correct,
                "gold_emotion_found_in_output": loose_gold_found,

                "prediction_text": pred_text,
                "audio_path": ex["audio_path_resolved"],
                "utterance": ex.get("utterance", ""),
                "final_target_text": ex.get("final_target_text", ""),
            }

            results.append(item)
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

            if i < print_first:
                print("\n" + "-" * 80)
                print(f"[{model_name} | {dataset.name}] sample {i}: {ex['id']}")
                print("-" * 80)
                print("GOLD:", gold_emotion)
                print("EXTRACTED PRED:", pred_emotion)
                print("STRICT PARSED LABEL CORRECT:", correct)
                print("GOLD FOUND IN OUTPUT:", loose_gold_found)
                print("RAW OUTPUT:")
                print(pred_text)

    acc, correct, total = compute_accuracy(results, key="emotion_correct")
    loose_acc, loose_correct, _ = compute_accuracy(results, key="gold_emotion_found_in_output")
    macro_f1, f1_by_label = compute_macro_f1(results, allowed_labels)
    per_emotion = compute_per_emotion(results)

    cm_path = model_out_dir / "confusion_matrices" / f"{dataset.name}.csv"
    write_confusion_matrix_csv(results, allowed_labels, cm_path)

    summary = {
        "model": model_name,
        "dataset": dataset.name,
        "num_samples": total,

        # Main metric:
        "emotion_accuracy": acc,
        "emotion_correct": correct,
        "emotion_total": total,
        "scoring_logic": "strict_parsed_label_equals_gold",

        # Diagnostics:
        "macro_f1": macro_f1,
        "loose_gold_found_accuracy": loose_acc,
        "loose_gold_found_correct": loose_correct,

        "allowed_labels": allowed_labels,
        "per_emotion": per_emotion,
        "f1_by_label": f1_by_label,
        "predictions_path": str(pred_path),
        "confusion_matrix_path": str(cm_path),
    }

    return summary


def evaluate_all_models(
    eval_config,
    models_config,
    output_dir,
    sr=16000,
    max_seconds=30.0,
    max_samples_per_dataset=None,
    max_new_tokens=1024,
    bf16=True,
    use_4bit=False,
    print_first=3,
    skip_bad_emotions=True,
    use_wandb=False,
    wandb_log_artifacts=True,
    wandb_metric_level="compact",
):
    datasets = load_eval_datasets(
        config_path=eval_config,
        sr=sr,
        max_seconds=max_seconds,
        cache_dir=Path(output_dir) / "cached_eval_audio",
        max_samples_per_dataset=max_samples_per_dataset,
        skip_bad_emotions=skip_bad_emotions,
    )

    allowed_labels = collect_allowed_labels(datasets)

    print("\nAllowed labels inferred from eval datasets:")
    print(allowed_labels)

    if use_wandb:
        wandb_update_config(
            {
                "allowed_labels": allowed_labels,
                "num_eval_datasets": len(datasets),
                "eval_dataset_names": [ds.name for ds in datasets],
            }
        )

    all_summaries = []

    for model_idx, model_cfg in enumerate(models_config):
        model_name = model_cfg["name"]
        model_type = model_cfg["type"]
        model_id = model_cfg["model_id"]

        print("\n" + "=" * 100)
        print(f"Loading model: {model_name} ({model_id})")
        print("=" * 100)

        baseline = load_baseline(
            model_cfg=model_cfg,
            bf16=bf16,
            use_4bit=use_4bit if model_type == "qwen2_audio" else False,
        )

        model_summaries = []

        for dataset_idx, dataset in enumerate(datasets):
            print("\n" + "#" * 100)
            print(f"Evaluating {model_name} on {dataset.name}")
            print("#" * 100)

            summary = evaluate_model_on_dataset(
                model_name=model_name,
                model_type=model_type,
                baseline=baseline,
                dataset=dataset,
                allowed_labels=allowed_labels,
                output_dir=output_dir,
                sr=sr,
                max_new_tokens=max_new_tokens,
                print_first=print_first,
            )

            print("\nSUMMARY:")
            print(json.dumps(summary, indent=2, ensure_ascii=False))

            model_summaries.append(summary)
            all_summaries.append(summary)

            if use_wandb:
                step = model_idx * len(datasets) + dataset_idx
                wandb_log_summary(
                    summary,
                    step=step,
                    metric_level=wandb_metric_level,
                )

                if wandb_log_artifacts:
                    safe_model = model_name.replace("/", "_")
                    safe_dataset = dataset.name.replace("/", "_")

                    wandb_log_artifact(
                        path=summary["predictions_path"],
                        name=f"{safe_model}_{safe_dataset}_predictions",
                        artifact_type="predictions",
                    )

                    wandb_log_artifact(
                        path=summary["confusion_matrix_path"],
                        name=f"{safe_model}_{safe_dataset}_confusion_matrix",
                        artifact_type="confusion_matrix",
                    )

        summary_dir = Path(output_dir) / model_name / "summaries"
        summary_dir.mkdir(parents=True, exist_ok=True)

        model_summary_path = summary_dir / "summary.json"

        with model_summary_path.open("w", encoding="utf-8") as f:
            json.dump(model_summaries, f, indent=2, ensure_ascii=False)

        if use_wandb and wandb_log_artifacts:
            safe_model = model_name.replace("/", "_")

            wandb_log_artifact(
                path=model_summary_path,
                name=f"{safe_model}_summary",
                artifact_type="summary",
            )

        baseline.unload()

    final_summary_path = Path(output_dir) / "all_models_summary.json"
    final_summary_path.parent.mkdir(parents=True, exist_ok=True)

    with final_summary_path.open("w", encoding="utf-8") as f:
        json.dump(all_summaries, f, indent=2, ensure_ascii=False)

    if use_wandb:
        wandb_log_final_table(all_summaries)

    if use_wandb and wandb_log_artifacts:
        wandb_log_artifact(
            path=final_summary_path,
            name="all_models_summary",
            artifact_type="summary",
        )

    print("\n" + "=" * 100)
    print("FINAL SUMMARY")
    print("=" * 100)
    print(json.dumps(all_summaries, indent=2, ensure_ascii=False))
    print(f"\nSaved final summary to: {final_summary_path}")


# ============================================================
# CLI
# ============================================================

def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--eval_config",
        type=str,
        default="./eval_datasets.json",
        help="Path to JSON config listing eval JSONL datasets.",
    )

    parser.add_argument(
        "--models_config",
        type=str,
        default=None,
        help="Optional JSON config listing models. If omitted, uses default baselines.",
    )

    parser.add_argument(
        "--output_dir",
        type=str,
        default="./baseline_emotion_eval_outputs",
    )

    parser.add_argument("--sr", type=int, default=SR)
    parser.add_argument("--max_seconds", type=float, default=MAX_SECONDS)
    parser.add_argument("--max_samples_per_dataset", type=int, default=None)
    parser.add_argument("--max_new_tokens", type=int, default=1024)

    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--fp16", action="store_false")

    parser.add_argument(
        "--use_4bit",
        action="store_true",
        help="Use 4-bit quantization for Qwen2-Audio models only.",
    )

    parser.add_argument("--print_first", type=int, default=3)

    parser.add_argument(
        "--keep_bad_emotions",
        action="store_true",
        help="Do not skip unknown/other/xxx/oth labels.",
    )

    parser.add_argument(
        "--use_wandb",
        action="store_false",
        help="Log evaluation metrics to WandB.",
    )

    parser.add_argument(
        "--wandb_project",
        type=str,
        default=WANDB_PROJECT,
    )

    parser.add_argument(
        "--wandb_run_name",
        type=str,
        default=WANDB_RUN_NAME,
    )

    parser.add_argument(
        "--wandb_entity",
        type=str,
        default=WANDB_ENTITY,
    )

    parser.add_argument(
        "--wandb_metric_level",
        type=str,
        choices=["compact", "full", "table_only"],
        default="compact",
        help="How many scalar metrics to log to WandB.",
    )

    parser.add_argument(
        "--no_wandb_artifacts",
        action="store_true",
        help="Disable logging prediction JSONLs and confusion matrices as WandB artifacts.",
    )

    return parser.parse_args()


def main():
    args = parse_args()

    if args.bf16 and args.fp16:
        raise ValueError("Choose only one of --bf16 or --fp16.")

    # Default is bf16 because that is usually the better choice for these models.
    bf16 = not args.fp16

    if args.models_config is not None:
        with open(args.models_config, "r", encoding="utf-8") as f:
            models_config = json.load(f)
    else:
        models_config = DEFAULT_MODELS

    if args.use_wandb:
        init_wandb(
            args=args,
            models_config=models_config,
        )

    try:
        evaluate_all_models(
            eval_config=args.eval_config,
            models_config=models_config,
            output_dir=args.output_dir,
            sr=args.sr,
            max_seconds=args.max_seconds,
            max_samples_per_dataset=args.max_samples_per_dataset,
            max_new_tokens=args.max_new_tokens,
            bf16=bf16,
            use_4bit=args.use_4bit,
            print_first=args.print_first,
            skip_bad_emotions=not args.keep_bad_emotions,
            use_wandb=args.use_wandb,
            wandb_log_artifacts=not args.no_wandb_artifacts,
            wandb_metric_level=args.wandb_metric_level,
        )

    finally:
        if args.use_wandb:
            finish_wandb()


if __name__ == "__main__":
    main()