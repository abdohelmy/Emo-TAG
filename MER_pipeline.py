# from pathlib import Path
# import json
# import re
# import subprocess

# import numpy as np
# import pandas as pd
# import soundfile as sf
# import torch
# import parselmouth

# from parselmouth.praat import call as praat_call
# from transformers import AutoTokenizer, AutoModelForCausalLM


# # ============================================================
# # Generic helpers
# # ============================================================

# def make_safe_id(x: str) -> str:
#     x = str(x)
#     x = Path(x).stem
#     x = re.sub(r"[^a-zA-Z0-9_\-]+", "_", x)
#     return x


# def get_model_device(model):
#     try:
#         return model.device
#     except Exception:
#         return next(model.parameters()).device


# def safe_str(x, default=""):
#     if x is None:
#         return default
#     if isinstance(x, float) and pd.isna(x):
#         return default
#     s = str(x).strip()
#     return s if s != "" else default


# def normalize_emotion_label(x):
#     x = safe_str(x, default=None)
#     if x is None:
#         return None

#     x = x.lower().strip()

#     mapping = {
#         "neutral": "neutral",
#         "happy": "happy",
#         "angry": "angry",
#         "sad": "sad",
#         "surprise": "surprise",
#         "worried": "worried",
#     }

#     return mapping.get(x, x)


# # ============================================================
# # Audio stats / filtering
# # ============================================================

# def rms_db(y: np.ndarray, eps: float = 1e-8) -> float:
#     if y is None or len(y) == 0:
#         return -100.0
#     rms = np.sqrt(np.mean(y ** 2))
#     return float(20 * np.log10(rms + eps))


# def peak_db(y: np.ndarray, eps: float = 1e-8) -> float:
#     if y is None or len(y) == 0:
#         return -100.0
#     peak = np.max(np.abs(y))
#     return float(20 * np.log10(peak + eps))


# def summarize_speech_segments(speech_timestamps_sec, duration: float):
#     segment_durations = [
#         max(0.0, seg["end"] - seg["start"])
#         for seg in speech_timestamps_sec
#     ]

#     total_speech_duration = float(sum(segment_durations))
#     longest_speech_segment = float(max(segment_durations)) if segment_durations else 0.0
#     speech_ratio = float(total_speech_duration / duration) if duration > 0 else 0.0

#     return {
#         "num_speech_segments": len(segment_durations),
#         "total_speech_duration": round(total_speech_duration, 3),
#         "longest_speech_segment": round(longest_speech_segment, 3),
#         "speech_ratio": round(speech_ratio, 4),
#     }


# def should_keep_audio(
#     duration: float,
#     y_original: np.ndarray,
#     y_speech: np.ndarray,
#     speech_timestamps_sec,
#     min_clip_duration_sec: float = 0.7,
#     min_total_speech_sec: float = 0.8,
#     min_longest_segment_sec: float = 0.5,
#     min_speech_ratio: float = 0.08,
#     max_speech_ratio: float | None = None,
#     min_speech_rms_db: float = -45.0,
#     min_speech_peak_db: float = -35.0,
# ):
#     speech_stats = summarize_speech_segments(speech_timestamps_sec, duration)

#     energy_stats = {
#         "original_rms_db": round(rms_db(y_original), 2),
#         "speech_rms_db": round(rms_db(y_speech), 2),
#         "speech_peak_db": round(peak_db(y_speech), 2),
#     }

#     stats = {
#         **speech_stats,
#         **energy_stats,
#         "duration": round(duration, 3),
#     }

#     if duration < min_clip_duration_sec:
#         return False, "clip_too_short", stats

#     if speech_stats["total_speech_duration"] < min_total_speech_sec:
#         return False, "too_little_total_speech", stats

#     if speech_stats["longest_speech_segment"] < min_longest_segment_sec:
#         return False, "speech_too_fragmented", stats

#     if speech_stats["speech_ratio"] < min_speech_ratio:
#         return False, "speech_ratio_too_low", stats

#     if max_speech_ratio is not None and speech_stats["speech_ratio"] > max_speech_ratio:
#         return False, "speech_ratio_too_high", stats

#     if energy_stats["speech_rms_db"] < min_speech_rms_db:
#         return False, "speech_too_quiet_rms", stats

#     if energy_stats["speech_peak_db"] < min_speech_peak_db:
#         return False, "speech_too_quiet_peak", stats

#     return True, "keep", stats


# # ============================================================
# # Audio preparation
# # ============================================================

# def prepare_audio_file(
#     src_wav_path: Path,
#     src_video_path: Path,
#     dst_wav_path: Path,
#     sr: int = 16000,
#     overwrite: bool = False,
# ):
#     dst_wav_path.parent.mkdir(parents=True, exist_ok=True)

#     if dst_wav_path.exists() and not overwrite:
#         return True, "already_exists"

#     if src_wav_path.exists():
#         try:
#             y, read_sr = sf.read(src_wav_path, dtype="float32")
#             if y.ndim > 1:
#                 y = y.mean(axis=1)

#             if read_sr != sr:
#                 subprocess.run(
#                     [
#                         "ffmpeg", "-y",
#                         "-i", str(src_wav_path),
#                         "-ac", "1",
#                         "-ar", str(sr),
#                         str(dst_wav_path),
#                     ],
#                     check=True,
#                     stdout=subprocess.DEVNULL,
#                     stderr=subprocess.DEVNULL,
#                 )
#             else:
#                 sf.write(dst_wav_path, y, sr)

#             return dst_wav_path.exists(), "from_existing_audio"
#         except Exception as ex:
#             print(f"Failed to prepare audio from wav {src_wav_path}: {ex}")

#     if src_video_path.exists():
#         try:
#             subprocess.run(
#                 [
#                     "ffmpeg", "-y",
#                     "-i", str(src_video_path),
#                     "-vn",
#                     "-ac", "1",
#                     "-ar", str(sr),
#                     str(dst_wav_path),
#                 ],
#                 check=True,
#                 stdout=subprocess.DEVNULL,
#                 stderr=subprocess.DEVNULL,
#             )
#             return dst_wav_path.exists(), "from_video"
#         except Exception as ex:
#             print(f"Failed to extract audio from video {src_video_path}: {ex}")

#     return False, "missing_audio_and_video"


# # ============================================================
# # Silero VAD
# # ============================================================

# def load_silero_vad():
#     model, utils = torch.hub.load(
#         repo_or_dir="snakers4/silero-vad",
#         model="silero_vad",
#         trust_repo=True,
#     )

#     (
#         get_speech_timestamps,
#         save_audio,
#         read_audio,
#         VADIterator,
#         collect_chunks,
#     ) = utils

#     return model, get_speech_timestamps, read_audio


# def get_speech_region_silero(
#     wav_path: Path,
#     model,
#     get_speech_timestamps,
#     read_audio,
#     sr: int = 16000,
#     threshold: float = 0.35,
#     min_speech_duration_ms: int = 300,
#     min_silence_duration_ms: int = 500,
#     speech_pad_ms: int = 100,
# ):
#     wav = read_audio(str(wav_path), sampling_rate=sr)

#     speech_timestamps = get_speech_timestamps(
#         wav,
#         model,
#         sampling_rate=sr,
#         threshold=threshold,
#         min_speech_duration_ms=min_speech_duration_ms,
#         min_silence_duration_ms=min_silence_duration_ms,
#         speech_pad_ms=speech_pad_ms,
#     )

#     if len(speech_timestamps) == 0:
#         return None

#     start_sample = speech_timestamps[0]["start"]
#     end_sample = speech_timestamps[-1]["end"]
#     y_speech = wav[start_sample:end_sample]

#     if y_speech.numel() == 0:
#         return None

#     speech_timestamps_sec = [
#         {
#             "start": round(seg["start"] / sr, 3),
#             "end": round(seg["end"] / sr, 3),
#         }
#         for seg in speech_timestamps
#     ]

#     return (
#         y_speech.cpu().numpy().astype(np.float32),
#         start_sample / sr,
#         end_sample / sr,
#         speech_timestamps_sec,
#     )


# # ============================================================
# # Flamingo: tone only
# # ============================================================

# def load_flamingo_next(
#     model_id: str = "nvidia/audio-flamingo-next-think-hf",
#     dtype=torch.bfloat16,
# ):
#     from transformers import AutoModel, AutoProcessor

#     processor = AutoProcessor.from_pretrained(model_id)

#     model = AutoModel.from_pretrained(
#         model_id,
#         torch_dtype=dtype,
#         device_map="auto",
#     )
#     model.eval()
#     return model, processor


# def clean_model_output(text: str) -> str:
#     text = str(text).strip()
#     text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()

#     patterns = [
#         r"Final answer\s*:\s*(.*)",
#         r"Final\s*:\s*(.*)",
#         r"Answer\s*:\s*(.*)",
#         r"Output\s*:\s*(.*)",
#     ]

#     for p in patterns:
#         m = re.search(p, text, flags=re.IGNORECASE | re.DOTALL)
#         if m:
#             text = m.group(1).strip()
#             break

#     return " ".join(text.split())


# def strip_timestamps(text: str):
#     text = re.sub(
#         r"from\s*<\|?[\d.]+\|?>s?\s*to\s*<\|?[\d.]+\|?>s?",
#         "",
#         text,
#         flags=re.IGNORECASE,
#     )
#     text = re.sub(r"<\|[\d.]+\|>s?", "", text)
#     return text.strip(" .,\n\t")


# def extract_tone(text: str):
#     text = clean_model_output(text)

#     tone_match = re.search(
#         r"\[tone\]\s*:?\s*(.*)",
#         text,
#         flags=re.IGNORECASE | re.DOTALL,
#     )

#     if tone_match:
#         tone = tone_match.group(1).strip(" .,\n\t")
#     else:
#         tone = text.strip(" .,\n\t")

#     tone = strip_timestamps(tone)

#     if not tone:
#         tone = "unclear vocal tone"

#     return tone


# @torch.inference_mode()
# def generate_flamingo_tone(
#     audio_path: Path,
#     model,
#     processor,
#     max_new_tokens: int = 256,
# ):
#     prompt = (
#         "Reason step by step with timestamps before answering. "
#         "Listen to the first speaker and describe only the vocal tone and delivery. "
#         "Do not transcribe the speech. "
#         "Do not infer the emotion label. "
#         "Mention audible cues such as pitch, loudness, speaking rate, pauses, tension, "
#         "hesitation, laughter, sighing, breathiness, shakiness, shouting, crying, whispering, "
#         "or uncertainty only if they are actually audible. "
#         "If the tone is unclear, say [Tone]: unclear vocal tone. "
#         "Final answer after thinking must be exactly in this format: "
#         "[Tone]: description."
#     )

#     conversation = [
#         {
#             "role": "user",
#             "content": [
#                 {"type": "text", "text": prompt},
#                 {"type": "audio", "path": str(audio_path)},
#             ],
#         }
#     ]

#     device = get_model_device(model)

#     batch = processor.apply_chat_template(
#         conversation,
#         tokenize=True,
#         return_dict=True,
#     ).to(device)

#     if "input_features" in batch:
#         batch["input_features"] = batch["input_features"].to(model.dtype)

#     generated = model.generate(
#         **batch,
#         max_new_tokens=max_new_tokens,
#         repetition_penalty=1.2,
#         do_sample=False,
#     )

#     prompt_len = batch["input_ids"].shape[1]
#     completion = generated[:, prompt_len:]

#     output = processor.batch_decode(
#         completion,
#         skip_special_tokens=True,
#         clean_up_tokenization_spaces=False,
#     )[0]

#     tone = extract_tone(output)
#     return tone, output


# # ============================================================
# # Parselmouth / Praat low-level descriptors
# # ============================================================

# def safe_float(x):
#     try:
#         x = float(x)
#         if np.isnan(x) or np.isinf(x):
#             return None
#         return float(x)
#     except Exception:
#         return None


# def linear_slope(x, y):
#     if len(x) < 2 or len(y) < 2:
#         return None
#     try:
#         coeffs = np.polyfit(x, y, 1)
#         return float(coeffs[0])
#     except Exception:
#         return None


# def extract_parselmouth_features(
#     wav_path: Path,
#     pitch_floor: float = 75.0,
#     pitch_ceiling: float = 500.0,
# ):
#     sound = parselmouth.Sound(str(wav_path))
#     duration = sound.get_total_duration()

#     pitch = sound.to_pitch(
#         time_step=0.01,
#         pitch_floor=pitch_floor,
#         pitch_ceiling=pitch_ceiling,
#     )
#     pitch_values = pitch.selected_array["frequency"]
#     voiced_mask = pitch_values > 0
#     voiced_pitch = pitch_values[voiced_mask]

#     pitch_times = pitch.xs()
#     voiced_times = pitch_times[voiced_mask] if len(pitch_times) == len(pitch_values) else np.array([])

#     intensity = sound.to_intensity(time_step=0.01)
#     intensity_values = intensity.values[0]
#     intensity_values = intensity_values[np.isfinite(intensity_values)]

#     point_process = praat_call(sound, "To PointProcess (periodic, cc)", pitch_floor, pitch_ceiling)

#     try:
#         jitter_local = praat_call(
#             point_process,
#             "Get jitter (local)",
#             0, 0, 0.0001, 0.02, 1.3
#         )
#     except Exception:
#         jitter_local = None

#     try:
#         shimmer_local = praat_call(
#             [sound, point_process],
#             "Get shimmer (local)",
#             0, 0, 0.0001, 0.02, 1.3, 1.6
#         )
#     except Exception:
#         shimmer_local = None

#     try:
#         harmonicity = praat_call(sound, "To Harmonicity (cc)", 0.01, pitch_floor, 0.1, 1.0)
#         hnr_values = harmonicity.values[0]
#         hnr_values = hnr_values[np.isfinite(hnr_values)]
#         hnr_mean = float(np.mean(hnr_values)) if len(hnr_values) > 0 else None
#     except Exception:
#         hnr_mean = None

#     feats = {
#         "duration_sec": round(float(duration), 3),

#         "pitch_mean_hz": round(float(np.mean(voiced_pitch)), 3) if len(voiced_pitch) > 0 else None,
#         "pitch_std_hz": round(float(np.std(voiced_pitch)), 3) if len(voiced_pitch) > 0 else None,
#         "pitch_min_hz": round(float(np.min(voiced_pitch)), 3) if len(voiced_pitch) > 0 else None,
#         "pitch_max_hz": round(float(np.max(voiced_pitch)), 3) if len(voiced_pitch) > 0 else None,
#         "pitch_range_hz": round(float(np.max(voiced_pitch) - np.min(voiced_pitch)), 3) if len(voiced_pitch) > 0 else None,
#         "pitch_slope_hz_per_sec": round(linear_slope(voiced_times, voiced_pitch), 6) if len(voiced_pitch) > 1 and len(voiced_times) > 1 else None,

#         "intensity_mean_db": round(float(np.mean(intensity_values)), 3) if len(intensity_values) > 0 else None,
#         "intensity_std_db": round(float(np.std(intensity_values)), 3) if len(intensity_values) > 0 else None,
#         "intensity_min_db": round(float(np.min(intensity_values)), 3) if len(intensity_values) > 0 else None,
#         "intensity_max_db": round(float(np.max(intensity_values)), 3) if len(intensity_values) > 0 else None,
#         "intensity_range_db": round(float(np.max(intensity_values) - np.min(intensity_values)), 3) if len(intensity_values) > 0 else None,

#         "jitter_local": safe_float(jitter_local),
#         "shimmer_local": safe_float(shimmer_local),
#         "hnr_mean_db": round(float(hnr_mean), 3) if hnr_mean is not None else None,
#     }

#     return feats


# def build_acoustic_description(feats: dict):
#     desc = []

#     pitch_range = feats.get("pitch_range_hz")
#     pitch_std = feats.get("pitch_std_hz")
#     pitch_slope = feats.get("pitch_slope_hz_per_sec")

#     intensity_mean = feats.get("intensity_mean_db")
#     intensity_std = feats.get("intensity_std_db")

#     jitter_local = feats.get("jitter_local")
#     shimmer_local = feats.get("shimmer_local")
#     hnr_mean = feats.get("hnr_mean_db")

#     if pitch_range is not None:
#         if pitch_range >= 120:
#             desc.append("very expressive pitch variation")
#         elif pitch_range >= 70:
#             desc.append("noticeable pitch variation")
#         elif pitch_range <= 30:
#             desc.append("fairly flat pitch")

#     if pitch_std is not None:
#         if pitch_std >= 35:
#             desc.append("dynamic pitch movement")
#         elif pitch_std <= 12:
#             desc.append("stable pitch")

#     if pitch_slope is not None:
#         if pitch_slope >= 8:
#             desc.append("rising pitch contour")
#         elif pitch_slope <= -8:
#             desc.append("falling pitch contour")

#     if intensity_mean is not None:
#         if intensity_mean >= 72:
#             desc.append("loud voice")
#         elif intensity_mean <= 55:
#             desc.append("soft voice")

#     if intensity_std is not None:
#         if intensity_std >= 10:
#             desc.append("variable loudness")
#         elif intensity_std <= 4:
#             desc.append("steady loudness")

#     if jitter_local is not None:
#         if jitter_local >= 0.02:
#             desc.append("unstable phonation")
#         elif jitter_local <= 0.008:
#             desc.append("stable phonation")

#     if shimmer_local is not None:
#         if shimmer_local >= 0.08:
#             desc.append("amplitude instability")
#         elif shimmer_local <= 0.03:
#             desc.append("stable amplitude")

#     if hnr_mean is not None:
#         if hnr_mean <= 8:
#             desc.append("rough or noisy voice quality")
#         elif hnr_mean >= 18:
#             desc.append("clear harmonic voice quality")

#     if not desc:
#         desc.append("limited clear low-level acoustic cues")

#     seen = set()
#     desc = [x for x in desc if not (x in seen or seen.add(x))]

#     return ", ".join(desc)


# # ============================================================
# # LLM fusion: Flamingo + Parselmouth
# # ============================================================

# def load_tone_fuser_llm(
#     model_id: str = "Qwen/Qwen2.5-14B-Instruct",
#     dtype=torch.bfloat16,
# ):
#     tokenizer = AutoTokenizer.from_pretrained(model_id)

#     model_llm = AutoModelForCausalLM.from_pretrained(
#         model_id,
#         torch_dtype=dtype,
#         device_map="auto",
#     ).eval()

#     return model_llm, tokenizer


# @torch.inference_mode()
# def fuse_tone_with_llm(
#     flamingo_raw_output: str,
#     flamingo_tone: str,
#     acoustic_features: dict,
#     acoustic_description: str,
#     model_llm,
#     tokenizer,
#     max_new_tokens: int = 80,
# ):
#     prompt = f"""
# You are a vocal tone refiner.

# Your job is to produce one concise vocal tone description by combining:
# 1. a raw audio-model tone analysis
# 2. low-level acoustic cues extracted from Praat/Parselmouth

# Rules:
# - Describe only vocal tone and delivery.
# - Do not transcribe speech.
# - Do not infer or mention emotion labels.
# - Stay grounded in the provided evidence.
# - Do not mention feature names or raw numbers in the final answer unless truly necessary.
# - If the evidence is weak or unclear, output: [Tone]: unclear vocal tone
# - Final output must be exactly:
# [Tone]: description.

# Flamingo raw output:
# {flamingo_raw_output}

# Parsed Flamingo tone:
# {flamingo_tone}

# Acoustic description:
# {acoustic_description}

# Acoustic features:
# {json.dumps(acoustic_features, ensure_ascii=False)}

# Output:
# """

#     messages = [{"role": "user", "content": prompt}]

#     formatted_prompt = tokenizer.apply_chat_template(
#         messages,
#         tokenize=False,
#         add_generation_prompt=True,
#     )

#     device = get_model_device(model_llm)
#     inputs = tokenizer(formatted_prompt, return_tensors="pt").to(device)

#     output = model_llm.generate(
#         **inputs,
#         max_new_tokens=max_new_tokens,
#         do_sample=False,
#     )

#     completion = output[:, inputs["input_ids"].shape[1]:]
#     decoded = tokenizer.decode(completion[0], skip_special_tokens=True)

#     fused_tone = extract_tone(decoded)
#     return fused_tone, decoded


# # ============================================================
# # MER2025 loading
# # ============================================================

# def load_mer2025_track1_csv(
#     label_csv: Path,
#     subtitle_csv: Path,
# ):
#     df_label = pd.read_csv(label_csv)

#     required_cols = {"name", "discrete"}
#     missing = required_cols - set(df_label.columns)
#     if missing:
#         raise ValueError(f"Missing required label columns: {missing}")

#     df_label = df_label[["name", "discrete"]].copy()
#     df_label["name"] = df_label["name"].astype(str).str.strip()
#     df_label["discrete"] = df_label["discrete"].apply(normalize_emotion_label)

#     dup_label = df_label[df_label["name"].duplicated(keep=False)]
#     if len(dup_label) > 0:
#         raise ValueError(
#             "Duplicate sample names found in label CSV. "
#             f"Examples: {dup_label['name'].head(10).tolist()}"
#         )

#     df_sub = pd.read_csv(subtitle_csv)
#     if "name" not in df_sub.columns:
#         raise ValueError("subtitle_chieng.csv must contain a 'name' column.")

#     for col in ["chinese", "english"]:
#         if col not in df_sub.columns:
#             df_sub[col] = ""

#     df_sub = df_sub[["name", "chinese", "english"]].copy()
#     df_sub["name"] = df_sub["name"].astype(str).str.strip()
#     df_sub["chinese"] = df_sub["chinese"].fillna("").astype(str)
#     df_sub["english"] = df_sub["english"].fillna("").astype(str)

#     if df_sub["name"].duplicated().any():
#         dup_names = df_sub.loc[df_sub["name"].duplicated(keep=False), "name"].unique().tolist()
#         print(f"Warning: duplicate subtitle names found, keeping first occurrence. Examples: {dup_names[:10]}")
#         df_sub = df_sub.drop_duplicates(subset=["name"], keep="first")

#     df = df_label.merge(
#         df_sub,
#         on="name",
#         how="left",
#         validate="one_to_one",
#     )

#     df["chinese"] = df["chinese"].fillna("")
#     df["english"] = df["english"].fillna("")

#     return df


# # ============================================================
# # Target text
# # ============================================================

# def build_target_text(event):
#     tone = safe_str(event.get("tone", ""), default="")
#     tone = re.sub(r"^\[tone\]\s*:?", "", tone, flags=re.IGNORECASE).strip()
#     if not tone:
#         tone = "unclear vocal tone"

#     speech_text = safe_str(event.get("utterance", ""), default="")
#     if not speech_text:
#         speech_text = safe_str(event.get("utterance_en", ""), default="")
#     if not speech_text:
#         speech_text = "unclear speech"

#     emotion = normalize_emotion_label(event.get("emotion"))

#     text = f'[speech] <{event["speaker"]}>: "{speech_text}"'
#     text += (
#         f' from <|{event["start"]:.2f}|>s to <|{event["end"]:.2f}|>s, '
#         f'[tone] {tone}'
#     )

#     if emotion is not None:
#         text += f', [emotion] {emotion}'

#     text += "."
#     return text


# # ============================================================
# # Main pipeline
# # ============================================================

# def build_mer2025_track1_audio_timeline(
#     label_csv: Path,
#     subtitle_csv: Path,
#     dataset_root: Path,
#     output_root: Path,
#     split: str = "train",
#     sr: int = 16000,

#     max_samples: int | None = None,
#     overwrite_audio: bool = False,

#     vad_threshold: float = 0.35,
#     min_speech_duration_ms: int = 300,
#     min_silence_duration_ms: int = 500,
#     speech_pad_ms: int = 100,

#     enable_speech_filtering: bool = True,
#     min_clip_duration_sec: float = 0.7,
#     min_total_speech_sec: float = 0.8,
#     min_longest_segment_sec: float = 0.5,
#     min_speech_ratio: float = 0.08,
#     max_speech_ratio: float | None = None,
#     min_speech_rms_db: float = -45.0,
#     min_speech_peak_db: float = -35.0,

#     use_flamingo: bool = True,
#     flamingo_model_id: str = "nvidia/audio-flamingo-next-think-hf",

#     use_parselmouth_fusion: bool = True,
#     use_tone_fuser_llm: bool = True,
#     tone_fuser_model_id: str = "Qwen/Qwen2.5-14B-Instruct",
# ):
#     output_root.mkdir(parents=True, exist_ok=True)

#     output_audio_dir = output_root / "audio"
#     output_trimmed_dir = output_root / "trimmed_speech"

#     output_jsonl = output_root / f"mer2025_track1_{split}_audio_timeline.jsonl"
#     skipped_jsonl = output_root / f"mer2025_track1_{split}_skipped.jsonl"

#     output_audio_dir.mkdir(parents=True, exist_ok=True)
#     output_trimmed_dir.mkdir(parents=True, exist_ok=True)

#     df = load_mer2025_track1_csv(
#         label_csv=label_csv,
#         subtitle_csv=subtitle_csv,
#     )

#     print("Columns:", list(df.columns))
#     print("Number of rows:", len(df))

#     vad_model, get_speech_timestamps, read_audio = load_silero_vad()

#     if use_flamingo:
#         flamingo_model, flamingo_processor = load_flamingo_next(
#             model_id=flamingo_model_id,
#         )
#     else:
#         flamingo_model, flamingo_processor = None, None

#     if use_parselmouth_fusion and use_tone_fuser_llm:
#         model_llm, tokenizer_llm = load_tone_fuser_llm(
#             model_id=tone_fuser_model_id,
#         )
#     else:
#         model_llm, tokenizer_llm = None, None

#     audio_root = dataset_root / "audio"
#     video_root = dataset_root / "video"

#     n = len(df) if max_samples is None else min(max_samples, len(df))

#     kept_count = 0
#     skipped_count = 0
#     written_count = 0

#     valid_emotions = {"neutral", "happy", "angry", "sad", "surprise", "worried"}

#     with output_jsonl.open("w", encoding="utf-8") as f_out, skipped_jsonl.open("w", encoding="utf-8") as f_skip:
#         for idx in range(n):
#             row = df.iloc[idx].to_dict()

#             sample_name = safe_str(row.get("name"))
#             sample_id = make_safe_id(sample_name)
#             emotion = normalize_emotion_label(row.get("discrete"))

#             utterance_zh = safe_str(row.get("chinese", ""))
#             utterance_en = safe_str(row.get("english", ""))

#             src_wav_path = audio_root / f"{sample_name}.wav"
#             src_video_path = video_root / f"{sample_name}.mp4"

#             wav_path = output_audio_dir / f"{sample_id}.wav"
#             trimmed_wav_path = output_trimmed_dir / f"{sample_id}_speech.wav"

#             ok, audio_source = prepare_audio_file(
#                 src_wav_path=src_wav_path,
#                 src_video_path=src_video_path,
#                 dst_wav_path=wav_path,
#                 sr=sr,
#                 overwrite=overwrite_audio,
#             )

#             if not ok:
#                 skipped_count += 1
#                 skip_record = {
#                     "index": idx,
#                     "id": sample_id,
#                     "name": sample_name,
#                     "reason": audio_source,
#                     "source_audio": str(src_wav_path),
#                     "source_video": str(src_video_path),
#                     "metadata": row,
#                 }
#                 f_skip.write(json.dumps(skip_record, ensure_ascii=False) + "\n")
#                 print(f"Skipping {sample_id}: {audio_source}")
#                 continue

#             try:
#                 y_original, read_sr = sf.read(wav_path, dtype="float32")
#             except Exception as ex:
#                 skipped_count += 1
#                 skip_record = {
#                     "index": idx,
#                     "id": sample_id,
#                     "audio_path": str(wav_path),
#                     "reason": "could_not_read_wav",
#                     "error": str(ex),
#                     "metadata": row,
#                 }
#                 f_skip.write(json.dumps(skip_record, ensure_ascii=False) + "\n")
#                 print(f"Could not read wav {wav_path}: {ex}")
#                 continue

#             if y_original.ndim > 1:
#                 y_original = y_original.mean(axis=1)

#             duration = len(y_original) / sr
#             if duration <= 0:
#                 skipped_count += 1
#                 skip_record = {
#                     "index": idx,
#                     "id": sample_id,
#                     "audio_path": str(wav_path),
#                     "reason": "empty_audio",
#                     "metadata": row,
#                 }
#                 f_skip.write(json.dumps(skip_record, ensure_ascii=False) + "\n")
#                 print(f"Empty audio: {wav_path}")
#                 continue

#             speech_region = get_speech_region_silero(
#                 wav_path=wav_path,
#                 model=vad_model,
#                 get_speech_timestamps=get_speech_timestamps,
#                 read_audio=read_audio,
#                 sr=sr,
#                 threshold=vad_threshold,
#                 min_speech_duration_ms=min_speech_duration_ms,
#                 min_silence_duration_ms=min_silence_duration_ms,
#                 speech_pad_ms=speech_pad_ms,
#             )

#             if speech_region is None:
#                 skipped_count += 1
#                 skip_record = {
#                     "index": idx,
#                     "id": sample_id,
#                     "audio_path": str(wav_path),
#                     "duration": round(duration, 3),
#                     "reason": "no_speech_detected",
#                     "metadata": row,
#                 }
#                 f_skip.write(json.dumps(skip_record, ensure_ascii=False) + "\n")
#                 print(f"No speech detected, skipping: {sample_id}")
#                 continue

#             (
#                 y_speech,
#                 original_speech_start,
#                 original_speech_end,
#                 speech_timestamps_sec,
#             ) = speech_region

#             keep, filter_reason, speech_stats = should_keep_audio(
#                 duration=duration,
#                 y_original=y_original,
#                 y_speech=y_speech,
#                 speech_timestamps_sec=speech_timestamps_sec,
#                 min_clip_duration_sec=min_clip_duration_sec,
#                 min_total_speech_sec=min_total_speech_sec,
#                 min_longest_segment_sec=min_longest_segment_sec,
#                 min_speech_ratio=min_speech_ratio,
#                 max_speech_ratio=max_speech_ratio,
#                 min_speech_rms_db=min_speech_rms_db,
#                 min_speech_peak_db=min_speech_peak_db,
#             )

#             if enable_speech_filtering and not keep:
#                 skipped_count += 1
#                 skip_record = {
#                     "index": idx,
#                     "id": sample_id,
#                     "audio_path": str(wav_path),
#                     "duration": round(duration, 3),
#                     "reason": filter_reason,
#                     "speech_stats": speech_stats,
#                     "speech_timestamps_original": speech_timestamps_sec,
#                     "metadata": row,
#                 }
#                 f_skip.write(json.dumps(skip_record, ensure_ascii=False) + "\n")
#                 print(f"Skipping {sample_id}: {filter_reason} | {speech_stats}")
#                 continue

#             sf.write(trimmed_wav_path, y_speech, sr)

#             if use_flamingo:
#                 try:
#                     flamingo_tone, flamingo_raw_output = generate_flamingo_tone(
#                         audio_path=trimmed_wav_path,
#                         model=flamingo_model,
#                         processor=flamingo_processor,
#                     )
#                 except Exception as ex:
#                     print(f"Flamingo tone failed for {sample_id}: {ex}")
#                     flamingo_tone = "unclear vocal tone"
#                     flamingo_raw_output = ""
#             else:
#                 flamingo_tone = "not generated"
#                 flamingo_raw_output = ""

#             if use_parselmouth_fusion:
#                 try:
#                     acoustic_features = extract_parselmouth_features(trimmed_wav_path)
#                     acoustic_description = build_acoustic_description(acoustic_features)
#                 except Exception as ex:
#                     print(f"Parselmouth extraction failed for {sample_id}: {ex}")
#                     acoustic_features = {}
#                     acoustic_description = "limited clear low-level acoustic cues"
#             else:
#                 acoustic_features = {}
#                 acoustic_description = ""

#             if (
#                 use_parselmouth_fusion
#                 and use_tone_fuser_llm
#                 and model_llm is not None
#                 and tokenizer_llm is not None
#                 and flamingo_raw_output.strip()
#             ):
#                 try:
#                     fused_tone, llm_fused_raw_output = fuse_tone_with_llm(
#                         flamingo_raw_output=flamingo_raw_output,
#                         flamingo_tone=flamingo_tone,
#                         acoustic_features=acoustic_features,
#                         acoustic_description=acoustic_description,
#                         model_llm=model_llm,
#                         tokenizer=tokenizer_llm,
#                     )
#                 except Exception as ex:
#                     print(f"Tone fusion LLM failed for {sample_id}: {ex}")
#                     fused_tone = flamingo_tone
#                     llm_fused_raw_output = ""
#             else:
#                 fused_tone = flamingo_tone
#                 llm_fused_raw_output = ""

#             final_tone = fused_tone if use_parselmouth_fusion else flamingo_tone

#             if emotion not in valid_emotions:
#                 print(f"Warning: unexpected emotion for {sample_id}: {emotion}")

#             event = {
#                 "type": "speech_emotion",
#                 "dataset": "MER2025",
#                 "track": "track1",
#                 "split": split,

#                 "id": sample_id,
#                 "name": sample_name,
#                 "index": idx,

#                 "speaker": "speaker1",

#                 "utterance": utterance_zh,
#                 "utterance_en": utterance_en,
#                 "speech": utterance_zh if utterance_zh else utterance_en,

#                 "tone": final_tone,
#                 "tone_flamingo": flamingo_tone,
#                 "tone_fused": fused_tone,
#                 "emotion": emotion,

#                 "flamingo_raw_output": flamingo_raw_output,
#                 "llm_fused_raw_output": llm_fused_raw_output,

#                 "acoustic_features": acoustic_features,
#                 "acoustic_description": acoustic_description,

#                 "start": 0.0,
#                 "end": round(duration, 3),

#                 "original_speech_start": round(original_speech_start, 3),
#                 "original_speech_end": round(original_speech_end, 3),
#                 "speech_timestamps_original": speech_timestamps_sec,

#                 "speech_stats": speech_stats,
#                 "filter_reason": filter_reason,

#                 "audio_path": str(wav_path),
#                 "trimmed_wav": str(trimmed_wav_path),

#                 "metadata": row,
#             }

#             event["text"] = build_target_text(event)

#             record = {
#                 "id": sample_id,
#                 "name": sample_name,
#                 "dataset": "MER2025",
#                 "track": "track1",
#                 "split": split,

#                 "audio_path": str(wav_path),
#                 "trimmed_wav": str(trimmed_wav_path),

#                 "utterance": utterance_zh,
#                 "utterance_en": utterance_en,
#                 "emotion": emotion,

#                 "tone": final_tone,
#                 "tone_flamingo": flamingo_tone,
#                 "tone_fused": fused_tone,

#                 "events": [event],
#                 "target_text": event["text"],

#                 "instruction": (
#                     "Describe the timestamped speech, vocal tone, "
#                     "and affective event in the audio."
#                 ),
#             }

#             f_out.write(json.dumps(record, ensure_ascii=False) + "\n")
#             written_count += 1
#             kept_count += 1

#             if idx < 10:
#                 print(
#                     f"DEBUG | name={sample_name} | emotion={emotion} | "
#                     f"zh={utterance_zh[:40]} | en={utterance_en[:40]} | "
#                     f"target={record['target_text'][:120]}"
#                 )

#             if idx % 25 == 0:
#                 print(
#                     f"Processed {idx + 1}/{n} | "
#                     f"kept_samples={kept_count} | written_records={written_count} | "
#                     f"skipped={skipped_count} | id={sample_id}"
#                 )

#     print("=" * 80)
#     print(f"Saved JSONL: {output_jsonl}")
#     print(f"Saved skipped log: {skipped_jsonl}")
#     print(f"Saved audio to: {output_audio_dir}")
#     print(f"Saved trimmed audio to: {output_trimmed_dir}")
#     print(f"Kept samples: {kept_count}")
#     print(f"Written records: {written_count}")
#     print(f"Skipped samples: {skipped_count}")
#     print("=" * 80)


# if __name__ == "__main__":
#     build_mer2025_track1_audio_timeline(
#         label_csv=Path("./mer2025-dataset/track1_train_disdim.csv"),
#         subtitle_csv=Path("./mer2025-dataset/subtitle_chieng.csv"),
#         dataset_root=Path("./mer2025-dataset"),
#         output_root=Path("./mer2025_track1_audio_timeline"),
#         split="train",

#         sr=16000,
#         max_samples=None,
#         overwrite_audio=False,

#         vad_threshold=0.35,
#         min_speech_duration_ms=400,
#         min_silence_duration_ms=800,
#         speech_pad_ms=100,

#         enable_speech_filtering=True,
#         min_clip_duration_sec=0.7,
#         min_total_speech_sec=0.8,
#         min_longest_segment_sec=0.5,
#         min_speech_ratio=0.08,
#         min_speech_rms_db=-45.0,
#         min_speech_peak_db=-35.0,

#         use_flamingo=True,
#         flamingo_model_id="nvidia/audio-flamingo-next-think-hf",

#         use_parselmouth_fusion=True,
#         use_tone_fuser_llm=True,
#         tone_fuser_model_id="Qwen/Qwen2.5-14B-Instruct",
#     )


from pathlib import Path
import json
import re
import subprocess
import math
import difflib
import tempfile

import numpy as np
import pandas as pd
import soundfile as sf
import torch
import parselmouth

from parselmouth.praat import call as praat_call
from transformers import AutoTokenizer, AutoModelForCausalLM


# ============================================================
# Generic helpers
# ============================================================

def make_safe_id(x: str) -> str:
    x = str(x)
    x = Path(x).stem
    x = re.sub(r"[^a-zA-Z0-9_\-]+", "_", x)
    return x


def get_model_device(model):
    try:
        return model.device
    except Exception:
        return next(model.parameters()).device


def safe_str(x, default=""):
    if x is None:
        return default
    if isinstance(x, float) and pd.isna(x):
        return default
    s = str(x).strip()
    return s if s != "" else default


def safe_float(x, default=0.0):
    try:
        if x is None:
            return default
        x = float(x)
        if math.isnan(x) or math.isinf(x):
            return default
        return float(x)
    except Exception:
        return default


def strip_tone_prefix(tone: str) -> str:
    tone = re.sub(r"^\[tone\]\s*:?", "", str(tone), flags=re.IGNORECASE).strip()
    tone = re.sub(r"^tone\s*:?", "", tone, flags=re.IGNORECASE).strip()
    return tone


def normalize_emotion_label(x):
    x = safe_str(x, default=None)
    if x is None:
        return None

    x = x.lower().strip()

    mapping = {
        "neutral": "neutral",
        "happy": "happy",
        "angry": "angry",
        "sad": "sad",
        "surprise": "surprise",
        "worried": "worried",
    }

    return mapping.get(x, x)


def is_bad_emotion_label(label: str) -> bool:
    if label is None:
        return True

    x = str(label).strip().lower()
    return x in {
        "",
        "xxx",
        "unknown",
        "unk",
        "oth",
        "other",
        "undefined",
        "und",
        "nan",
        "none",
    }


# ============================================================
# Text normalization / matching
# Supports Chinese subtitles better than English-only tokenization.
# ============================================================

_CJK_RE = re.compile(r"[\u4e00-\u9fff]")


def contains_cjk(text: str) -> bool:
    return bool(_CJK_RE.search(str(text)))


def normalize_text(text: str) -> str:
    text = str(text).strip().lower()

    # Keep CJK chars, latin letters, digits, apostrophes, and spaces.
    text = re.sub(r"[^\u4e00-\u9fffA-Za-z0-9\s']", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def tokenize_text(text: str):
    """
    Mixed tokenizer:
    - Chinese characters become individual tokens.
    - Latin/digit spans become word tokens.
    This is better for Chinese subtitles than whitespace tokenization.
    """
    text = normalize_text(text)
    if not text:
        return []

    tokens = []
    buffer = []

    def flush_buffer():
        if buffer:
            tokens.append("".join(buffer))
            buffer.clear()

    for ch in text:
        if _CJK_RE.match(ch):
            flush_buffer()
            tokens.append(ch)
        elif ch.isspace():
            flush_buffer()
        else:
            buffer.append(ch)

    flush_buffer()
    return tokens


def sequence_similarity(a: str, b: str):
    a = normalize_text(a)
    b = normalize_text(b)
    if not a or not b:
        return 0.0
    return round(difflib.SequenceMatcher(None, a, b).ratio(), 4)


def token_overlap_stats(chunk_text: str, target_text: str):
    chunk_tokens = tokenize_text(chunk_text)
    target_tokens = tokenize_text(target_text)

    if len(chunk_tokens) == 0 or len(target_tokens) == 0:
        return {
            "chunk_tokens": chunk_tokens,
            "target_tokens": target_tokens,
            "matched_tokens": [],
            "precision": 0.0,
            "recall": 0.0,
            "f1": 0.0,
        }

    chunk_set = set(chunk_tokens)
    target_set = set(target_tokens)
    matched = sorted(chunk_set.intersection(target_set))

    precision = len(matched) / max(1, len(chunk_set))
    recall = len(matched) / max(1, len(target_set))
    f1 = 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)

    return {
        "chunk_tokens": chunk_tokens,
        "target_tokens": target_tokens,
        "matched_tokens": matched,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
    }


def best_substring_similarity(chunk_text: str, target_text: str, max_window_extra_tokens: int = 4):
    chunk_tokens = tokenize_text(chunk_text)
    target_tokens = tokenize_text(target_text)

    if len(chunk_tokens) == 0 or len(target_tokens) == 0:
        return {
            "best_similarity": 0.0,
            "best_substring": "",
        }

    chunk_len = len(chunk_tokens)
    min_len = max(1, chunk_len - max_window_extra_tokens)
    max_len = min(len(target_tokens), chunk_len + max_window_extra_tokens)

    best_sim = 0.0
    best_sub = ""

    for L in range(min_len, max_len + 1):
        for i in range(0, len(target_tokens) - L + 1):
            sub = "".join(target_tokens[i:i + L]) if contains_cjk(target_text) else " ".join(target_tokens[i:i + L])
            sim = sequence_similarity("".join(chunk_tokens), sub) if contains_cjk(target_text) else sequence_similarity(" ".join(chunk_tokens), sub)
            if sim > best_sim:
                best_sim = sim
                best_sub = sub

    return {
        "best_similarity": round(best_sim, 4),
        "best_substring": best_sub,
    }


def token_edit_operation_counts(target_tokens, asr_tokens):
    n = len(target_tokens)
    m = len(asr_tokens)

    dp = [[None] * (m + 1) for _ in range(n + 1)]
    dp[0][0] = (0, 0, 0, 0)

    for i in range(1, n + 1):
        cost, sub, dele, ins = dp[i - 1][0]
        dp[i][0] = (cost + 1, sub, dele + 1, ins)

    for j in range(1, m + 1):
        cost, sub, dele, ins = dp[0][j - 1]
        dp[0][j] = (cost + 1, sub, dele, ins + 1)

    def better(candidate, current):
        if current is None:
            return candidate

        if candidate[0] != current[0]:
            return candidate if candidate[0] < current[0] else current

        # prefer fewer insertions
        if candidate[3] != current[3]:
            return candidate if candidate[3] < current[3] else current

        if candidate[1] != current[1]:
            return candidate if candidate[1] < current[1] else current

        if candidate[2] != current[2]:
            return candidate if candidate[2] < current[2] else current

        return current

    for i in range(1, n + 1):
        for j in range(1, m + 1):
            best = None

            prev_cost, prev_sub, prev_del, prev_ins = dp[i - 1][j - 1]
            if target_tokens[i - 1] == asr_tokens[j - 1]:
                cand = (prev_cost, prev_sub, prev_del, prev_ins)
            else:
                cand = (prev_cost + 1, prev_sub + 1, prev_del, prev_ins)
            best = better(cand, best)

            prev_cost, prev_sub, prev_del, prev_ins = dp[i - 1][j]
            cand = (prev_cost + 1, prev_sub, prev_del + 1, prev_ins)
            best = better(cand, best)

            prev_cost, prev_sub, prev_del, prev_ins = dp[i][j - 1]
            cand = (prev_cost + 1, prev_sub, prev_del, prev_ins + 1)
            best = better(cand, best)

            dp[i][j] = best

    total, substitutions, deletions, insertions = dp[n][m]
    non_insertion_edits = substitutions + deletions

    return {
        "edit_distance": int(total),
        "substitutions": int(substitutions),
        "deletions": int(deletions),
        "insertions": int(insertions),
        "non_insertion_edits": int(non_insertion_edits),
    }


# ============================================================
# Audio I/O
# ============================================================

def load_wav_mono(wav_path: Path):
    y, sr = sf.read(wav_path, dtype="float32")
    if y.ndim > 1:
        y = y.mean(axis=1)
    return y.astype(np.float32), sr


def write_wav(wav_path: Path, y: np.ndarray, sr: int):
    wav_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(wav_path, y.astype(np.float32), sr)


def write_temp_wav(y: np.ndarray, sr: int):
    tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
    tmp_path = Path(tmp.name)
    tmp.close()
    write_wav(tmp_path, y, sr)
    return tmp_path


def prepare_audio_file(
    src_wav_path: Path,
    src_video_path: Path,
    dst_wav_path: Path,
    sr: int = 16000,
    overwrite: bool = False,
):
    dst_wav_path.parent.mkdir(parents=True, exist_ok=True)

    if dst_wav_path.exists() and not overwrite:
        return True, "already_exists"

    if src_wav_path.exists():
        try:
            y, read_sr = load_wav_mono(src_wav_path)

            if read_sr != sr:
                subprocess.run(
                    [
                        "ffmpeg", "-y",
                        "-i", str(src_wav_path),
                        "-ac", "1",
                        "-ar", str(sr),
                        str(dst_wav_path),
                    ],
                    check=True,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
            else:
                write_wav(dst_wav_path, y, sr)

            return dst_wav_path.exists(), "from_existing_audio"
        except Exception as ex:
            print(f"[WARN] Failed to prepare existing wav {src_wav_path}: {ex}")

    if src_video_path.exists():
        try:
            subprocess.run(
                [
                    "ffmpeg", "-y",
                    "-i", str(src_video_path),
                    "-vn",
                    "-ac", "1",
                    "-ar", str(sr),
                    str(dst_wav_path),
                ],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            return dst_wav_path.exists(), "from_video"
        except Exception as ex:
            print(f"[WARN] Failed to extract audio from video {src_video_path}: {ex}")

    return False, "missing_audio_and_video"


# ============================================================
# Silero VAD
# ============================================================

def load_silero_vad():
    model, utils = torch.hub.load(
        repo_or_dir="snakers4/silero-vad",
        model="silero_vad",
        trust_repo=True,
    )

    (
        get_speech_timestamps,
        save_audio,
        read_audio,
        VADIterator,
        collect_chunks,
    ) = utils

    return model, get_speech_timestamps, read_audio


def get_speech_timestamps_silero(
    wav_path: Path,
    model,
    get_speech_timestamps,
    read_audio,
    sr: int = 16000,
    threshold: float = 0.35,
    min_speech_duration_ms: int = 120,
    speech_pad_ms: int = 60,
):
    wav = read_audio(str(wav_path), sampling_rate=sr)

    speech_timestamps = get_speech_timestamps(
        wav,
        model,
        sampling_rate=sr,
        threshold=threshold,
        min_speech_duration_ms=min_speech_duration_ms,
        speech_pad_ms=speech_pad_ms,
    )

    return [
        {
            "start": round(seg["start"] / sr, 3),
            "end": round(seg["end"] / sr, 3),
        }
        for seg in speech_timestamps
    ]


def merge_intervals(intervals, gap_sec=0.10):
    if len(intervals) == 0:
        return []

    intervals = sorted(intervals, key=lambda x: x["start"])
    merged = [dict(intervals[0])]

    for seg in intervals[1:]:
        prev = merged[-1]
        if seg["start"] - prev["end"] <= gap_sec:
            prev["end"] = max(prev["end"], seg["end"])
        else:
            merged.append(dict(seg))

    return merged


def interval_duration(intervals):
    return round(sum(max(0.0, x["end"] - x["start"]) for x in intervals), 3)


# ============================================================
# Whisper
# ============================================================

def load_whisper_asr(
    model_name: str = "large-v3",
    device: str | None = None,
):
    import whisper

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    model = whisper.load_model(model_name, device=device)
    return model


def transcribe_audio_whisper(
    wav_path: Path,
    whisper_model,
    language: str = "zh",
):
    try:
        result = whisper_model.transcribe(
            str(wav_path),
            language=language,
            fp16=torch.cuda.is_available(),
            verbose=False,
            temperature=0.0,
            condition_on_previous_text=False,
            word_timestamps=False,
            no_speech_threshold=0.60,
            logprob_threshold=-1.0,
            compression_ratio_threshold=2.4,
        )
        text = result.get("text", "")
        return text.strip(), result
    except Exception:
        return "", {}


def transcribe_chunk_array_with_whisper(
    y: np.ndarray,
    sr: int,
    whisper_model,
    language: str = "zh",
):
    if y is None or len(y) == 0:
        return "", {}

    tmp_path = write_temp_wav(y, sr)
    try:
        text, result = transcribe_audio_whisper(
            wav_path=tmp_path,
            whisper_model=whisper_model,
            language=language,
        )
        return text, result
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


def full_audio_whisper_acceptance_check(
    wav_path: Path,
    utterance_text: str,
    whisper_model,
    language: str = "zh",

    min_similarity: float = 0.80,
    min_f1: float = 0.72,
    min_recall: float = 0.72,

    max_insertions_abs: int = 1,
    max_non_insertion_edits_abs: int = 3,
    max_non_insertion_edits_ratio: float = 0.30,
):
    full_asr_text, _ = transcribe_audio_whisper(
        wav_path=wav_path,
        whisper_model=whisper_model,
        language=language,
    )

    target_tokens = tokenize_text(utterance_text)
    asr_tokens = tokenize_text(full_asr_text)

    overlap = token_overlap_stats(full_asr_text, utterance_text)
    sim = sequence_similarity(full_asr_text, utterance_text)

    edit_counts = token_edit_operation_counts(target_tokens, asr_tokens)

    non_insertion_edits = edit_counts["non_insertion_edits"]
    non_insertion_edits_ratio = non_insertion_edits / max(1, len(target_tokens))
    insertions = edit_counts["insertions"]

    if len(target_tokens) <= 4:
        local_min_similarity = 0.86
        local_min_f1 = 0.80
        local_min_recall = 0.80
        local_max_insertions_abs = 0
        local_max_non_insertion_edits_abs = 1
    else:
        local_min_similarity = min_similarity
        local_min_f1 = min_f1
        local_min_recall = min_recall
        local_max_insertions_abs = max_insertions_abs
        local_max_non_insertion_edits_abs = max_non_insertion_edits_abs

    high_text_match = sim >= local_min_similarity or overlap["f1"] >= local_min_f1
    enough_target_coverage = overlap["recall"] >= local_min_recall

    insertion_ok = insertions <= local_max_insertions_abs
    edit_ok = (
        non_insertion_edits <= local_max_non_insertion_edits_abs
        or non_insertion_edits_ratio <= max_non_insertion_edits_ratio
    )

    accept = high_text_match and enough_target_coverage and insertion_ok and edit_ok

    if accept:
        reason = "full_audio_high_match"
    elif not enough_target_coverage:
        reason = "full_audio_low_recall"
    elif not insertion_ok:
        reason = "full_audio_has_insertions"
    elif not edit_ok:
        reason = "full_audio_high_edit_distance"
    else:
        reason = "full_audio_low_match"

    return {
        "accept": bool(accept),
        "reason": reason,
        "full_asr_text": full_asr_text,
        "similarity": sim,
        "precision": overlap["precision"],
        "recall": overlap["recall"],
        "f1": overlap["f1"],
        "matched_tokens": overlap["matched_tokens"],
        "target_tokens": target_tokens,
        "asr_tokens": asr_tokens,
        "token_edit_distance": edit_counts["edit_distance"],
        "token_substitutions": edit_counts["substitutions"],
        "token_deletions": edit_counts["deletions"],
        "token_insertions": edit_counts["insertions"],
        "token_non_insertion_edits": edit_counts["non_insertion_edits"],
        "token_non_insertion_edits_ratio": round(non_insertion_edits_ratio, 4),
    }


# ============================================================
# Chunk selection
# ============================================================

def select_target_chunks(
    y_full: np.ndarray,
    sr: int,
    speech_timestamps_original,
    utterance_text: str,
    whisper_model,
    language: str = "zh",

    min_chunk_sec: float = 0.20,
    min_chunk_precision: float = 0.45,
    min_chunk_recall: float = 0.18,
    min_chunk_substring_similarity: float = 0.55,
):
    selected = []
    rejected = []
    chunk_debug = []

    for seg in speech_timestamps_original:
        start = safe_float(seg["start"], 0.0)
        end = safe_float(seg["end"], 0.0)
        dur = end - start

        s = max(0, int(round(start * sr)))
        e = min(len(y_full), int(round(end * sr)))

        if e <= s or dur < min_chunk_sec:
            rec = {
                "start": round(start, 3),
                "end": round(end, 3),
                "duration": round(max(0.0, dur), 3),
                "asr_text": "",
                "label": "reject",
                "reason": "too_short",
                "precision": 0.0,
                "recall": 0.0,
                "f1": 0.0,
                "substring_similarity": 0.0,
                "matched_tokens": [],
            }
            rejected.append({"start": round(start, 3), "end": round(end, 3)})
            chunk_debug.append(rec)
            continue

        chunk_y = y_full[s:e]
        chunk_text, _ = transcribe_chunk_array_with_whisper(
            chunk_y,
            sr=sr,
            whisper_model=whisper_model,
            language=language,
        )

        overlap = token_overlap_stats(chunk_text, utterance_text)
        substring = best_substring_similarity(chunk_text, utterance_text)

        target_tokens = overlap["target_tokens"]

        if len(target_tokens) <= 4:
            keep = (
                overlap["precision"] >= 0.60
                and overlap["recall"] >= 0.35
            )
        else:
            keep = (
                (
                    overlap["precision"] >= min_chunk_precision
                    and overlap["recall"] >= min_chunk_recall
                )
                or substring["best_similarity"] >= min_chunk_substring_similarity
            )

        rec = {
            "start": round(start, 3),
            "end": round(end, 3),
            "duration": round(dur, 3),
            "asr_text": chunk_text,
            "label": "keep" if keep else "reject",
            "reason": "subtitle_match" if keep else "low_text_match",
            "precision": overlap["precision"],
            "recall": overlap["recall"],
            "f1": overlap["f1"],
            "substring_similarity": substring["best_similarity"],
            "best_substring": substring["best_substring"],
            "matched_tokens": overlap["matched_tokens"],
        }
        chunk_debug.append(rec)

        if keep:
            selected.append({
                "start": round(start, 3),
                "end": round(end, 3),
            })
        else:
            rejected.append({
                "start": round(start, 3),
                "end": round(end, 3),
            })

    return selected, rejected, chunk_debug


def verify_cleaned_audio_matches_utterance(
    cleaned_wav_path: Path,
    utterance_text: str,
    whisper_model,
    language: str = "zh",

    min_final_similarity: float = 0.65,
    min_final_f1: float = 0.50,
    min_final_recall: float = 0.50,
):
    cleaned_text, _ = transcribe_audio_whisper(
        cleaned_wav_path,
        whisper_model=whisper_model,
        language=language,
    )

    overlap = token_overlap_stats(cleaned_text, utterance_text)
    sim = sequence_similarity(cleaned_text, utterance_text)

    ok = (
        (sim >= min_final_similarity and overlap["recall"] >= min_final_recall)
        or
        (overlap["f1"] >= min_final_f1 and overlap["recall"] >= min_final_recall)
    )

    return {
        "ok": bool(ok),
        "cleaned_asr_text": cleaned_text,
        "cleaned_similarity": sim,
        "cleaned_f1": overlap["f1"],
        "cleaned_precision": overlap["precision"],
        "cleaned_recall": overlap["recall"],
        "cleaned_matched_tokens": overlap["matched_tokens"],
    }


# ============================================================
# Cleaning audio builders
# ============================================================

def accept_full_audio(
    out_wav_path: Path,
    y_full: np.ndarray,
    sr: int,
):
    write_wav(out_wav_path, y_full, sr)
    duration = len(y_full) / sr

    return {
        "audio_path": str(out_wav_path),
        "duration": round(duration, 3),
        "span_start_original_audio": 0.0,
        "span_end_original_audio": round(duration, 3),
        "speech_timestamps_final": [
            {
                "start": 0.0,
                "end": round(duration, 3),
                "source_start": 0.0,
                "source_end": round(duration, 3),
            }
        ],
        "selected_merged_source_intervals": [
            {
                "start": 0.0,
                "end": round(duration, 3),
            }
        ],
        "cleaning_mode": "full_audio_accept",
    }


def crop_continuous_audio_from_selected_span(
    y_full: np.ndarray,
    sr: int,
    selected_intervals,
    out_wav_path: Path,
    left_pad_sec: float = 0.04,
    right_pad_sec: float = 0.06,
):
    if len(selected_intervals) == 0:
        return None

    selected_intervals = sorted(selected_intervals, key=lambda x: x["start"])

    span_start = max(0.0, selected_intervals[0]["start"] - left_pad_sec)
    span_end = selected_intervals[-1]["end"] + right_pad_sec

    audio_duration = len(y_full) / sr
    span_end = min(audio_duration, span_end)

    if span_end <= span_start:
        return None

    s = max(0, int(round(span_start * sr)))
    e = min(len(y_full), int(round(span_end * sr)))

    if e <= s:
        return None

    y_crop = y_full[s:e].astype(np.float32)
    write_wav(out_wav_path, y_crop, sr)

    speech_timestamps_final = []
    for seg in selected_intervals:
        inter_start = max(seg["start"], span_start)
        inter_end = min(seg["end"], span_end)

        if inter_end <= inter_start:
            continue

        speech_timestamps_final.append({
            "start": round(inter_start - span_start, 3),
            "end": round(inter_end - span_start, 3),
            "source_start": round(inter_start, 3),
            "source_end": round(inter_end, 3),
        })

    return {
        "audio_path": str(out_wav_path),
        "duration": round(len(y_crop) / sr, 3),
        "span_start_original_audio": round(span_start, 3),
        "span_end_original_audio": round(span_end, 3),
        "speech_timestamps_final": speech_timestamps_final,
        "selected_merged_source_intervals": merge_intervals(selected_intervals, gap_sec=0.01),
        "cleaning_mode": "continuous_crop",
    }


def rebuild_audio_from_selected_chunks(
    y_full: np.ndarray,
    sr: int,
    selected_intervals,
    out_wav_path: Path,
    merge_gap_sec: float = 0.10,
    silence_between_segments_sec: float = 0.10,
):
    if len(selected_intervals) == 0:
        return None

    merged_intervals = merge_intervals(selected_intervals, gap_sec=merge_gap_sec)
    silence = np.zeros(int(round(silence_between_segments_sec * sr)), dtype=np.float32)

    chunks = []
    final_timestamps = []
    cursor = 0.0

    for seg in merged_intervals:
        s = max(0, int(round(seg["start"] * sr)))
        e = min(len(y_full), int(round(seg["end"] * sr)))

        if e <= s:
            continue

        chunk = y_full[s:e].astype(np.float32)
        chunk_dur = len(chunk) / sr

        if len(chunks) > 0 and len(silence) > 0:
            chunks.append(silence)
            cursor += len(silence) / sr

        start_final = cursor
        end_final = cursor + chunk_dur

        final_timestamps.append({
            "start": round(start_final, 3),
            "end": round(end_final, 3),
            "source_start": round(seg["start"], 3),
            "source_end": round(seg["end"], 3),
        })

        chunks.append(chunk)
        cursor = end_final

    if len(chunks) == 0:
        return None

    y_final = np.concatenate(chunks, axis=0)
    write_wav(out_wav_path, y_final, sr)

    return {
        "audio_path": str(out_wav_path),
        "duration": round(len(y_final) / sr, 3),
        "span_start_original_audio": round(merged_intervals[0]["start"], 3),
        "span_end_original_audio": round(merged_intervals[-1]["end"], 3),
        "speech_timestamps_final": final_timestamps,
        "selected_merged_source_intervals": merged_intervals,
        "cleaning_mode": "rebuild_chunks",
    }


def decide_mer_cleaning_mode(
    selected_intervals,
    continuous_max_internal_gap_sec: float = 0.35,
):
    """
    No laughter detection here.

    Logic:
    - if selected chunks are close together, use continuous_crop
    - if selected chunks are separated by large gaps, rebuild selected chunks
    """
    if len(selected_intervals) == 0:
        return "skip", {
            "reason": "no_selected_intervals",
        }

    selected_sorted = sorted(selected_intervals, key=lambda x: x["start"])

    gaps = []
    for prev, curr in zip(selected_sorted[:-1], selected_sorted[1:]):
        gap = safe_float(curr["start"]) - safe_float(prev["end"])
        gaps.append(round(max(0.0, gap), 3))

    max_gap = max(gaps) if gaps else 0.0

    if max_gap <= continuous_max_internal_gap_sec:
        return "continuous_crop", {
            "reason": "selected_chunks_are_close",
            "internal_gaps_sec": gaps,
            "max_internal_gap_sec": max_gap,
            "continuous_max_internal_gap_sec": continuous_max_internal_gap_sec,
        }

    return "rebuild_chunks", {
        "reason": "large_gap_between_selected_chunks",
        "internal_gaps_sec": gaps,
        "max_internal_gap_sec": max_gap,
        "continuous_max_internal_gap_sec": continuous_max_internal_gap_sec,
    }


# ============================================================
# Parselmouth features
# ============================================================

def summarize_level(value, low_thr, high_thr, low_text, mid_text, high_text):
    if value < low_thr:
        return low_text
    if value > high_thr:
        return high_text
    return mid_text


def extract_parselmouth_features(
    wav_path: Path,
    pitch_floor: float = 75.0,
    pitch_ceiling: float = 500.0,
):
    snd = parselmouth.Sound(str(wav_path))
    duration = safe_float(snd.get_total_duration(), 0.0)

    pitch = snd.to_pitch(
        pitch_floor=pitch_floor,
        pitch_ceiling=pitch_ceiling,
    )
    pitch_values = pitch.selected_array["frequency"]
    pitch_values = pitch_values[pitch_values > 0]

    if len(pitch_values) > 0:
        pitch_mean = safe_float(np.mean(pitch_values), 0.0)
        pitch_std = safe_float(np.std(pitch_values), 0.0)
        pitch_min = safe_float(np.min(pitch_values), 0.0)
        pitch_max = safe_float(np.max(pitch_values), 0.0)
        pitch_range = pitch_max - pitch_min
    else:
        pitch_mean = pitch_std = pitch_min = pitch_max = pitch_range = 0.0

    intensity_obj = snd.to_intensity()
    intensity_values = intensity_obj.values[0]
    intensity_values = intensity_values[np.isfinite(intensity_values)]

    if len(intensity_values) > 0:
        intensity_mean = safe_float(np.mean(intensity_values), 0.0)
        intensity_std = safe_float(np.std(intensity_values), 0.0)
        intensity_min = safe_float(np.min(intensity_values), 0.0)
        intensity_max = safe_float(np.max(intensity_values), 0.0)
        intensity_range = intensity_max - intensity_min
    else:
        intensity_mean = intensity_std = intensity_min = intensity_max = intensity_range = 0.0

    try:
        point_process = praat_call(
            snd,
            "To PointProcess (periodic, cc)",
            pitch_floor,
            pitch_ceiling,
        )
        jitter_local = safe_float(
            praat_call(
                point_process,
                "Get jitter (local)",
                0, 0, 0.0001, 0.02, 1.3,
            ),
            0.0,
        )
        shimmer_local = safe_float(
            praat_call(
                [snd, point_process],
                "Get shimmer (local)",
                0, 0, 0.0001, 0.02, 1.3, 1.6,
            ),
            0.0,
        )
    except Exception:
        jitter_local = 0.0
        shimmer_local = 0.0

    try:
        harmonicity = snd.to_harmonicity_cc()
        hnr_mean = safe_float(praat_call(harmonicity, "Get mean", 0, 0), 0.0)
    except Exception:
        hnr_mean = 0.0

    features = {
        "duration_sec": round(duration, 3),
        "pitch_mean_hz": round(pitch_mean, 3),
        "pitch_std_hz": round(pitch_std, 3),
        "pitch_min_hz": round(pitch_min, 3),
        "pitch_max_hz": round(pitch_max, 3),
        "pitch_range_hz": round(pitch_range, 3),
        "intensity_mean_db": round(intensity_mean, 3),
        "intensity_std_db": round(intensity_std, 3),
        "intensity_min_db": round(intensity_min, 3),
        "intensity_max_db": round(intensity_max, 3),
        "intensity_range_db": round(intensity_range, 3),
        "jitter_local": round(jitter_local, 6),
        "shimmer_local": round(shimmer_local, 6),
        "hnr_mean_db": round(hnr_mean, 3),
    }

    summary_parts = []

    if pitch_mean > 0:
        summary_parts.append(
            f"average pitch {pitch_mean:.1f} Hz with variation {pitch_std:.1f} Hz and range {pitch_range:.1f} Hz"
        )
        summary_parts.append(
            summarize_level(
                pitch_range,
                40.0,
                120.0,
                "relatively narrow pitch range",
                "moderate pitch variation",
                "wide pitch variation",
            )
        )
    else:
        summary_parts.append("pitch could not be reliably estimated")

    if intensity_mean > 0:
        summary_parts.append(
            f"average intensity {intensity_mean:.1f} dB with variation {intensity_std:.1f} dB"
        )
        summary_parts.append(
            summarize_level(
                intensity_range,
                8.0,
                20.0,
                "fairly steady loudness",
                "moderate loudness variation",
                "strong loudness variation",
            )
        )
    else:
        summary_parts.append("intensity could not be reliably estimated")

    summary_parts.append(
        summarize_level(
            jitter_local,
            0.01,
            0.03,
            "stable phonation",
            "some irregular pitch perturbation",
            "high pitch perturbation",
        )
    )

    summary_parts.append(
        summarize_level(
            shimmer_local,
            0.03,
            0.08,
            "stable amplitude",
            "some amplitude instability",
            "high amplitude instability",
        )
    )

    summary_parts.append(
        summarize_level(
            hnr_mean,
            10.0,
            20.0,
            "rather noisy or breathy voice quality",
            "moderately clear voice quality",
            "clear harmonic voice quality",
        )
    )

    acoustic_summary = "; ".join(summary_parts)
    return features, acoustic_summary


# ============================================================
# Flamingo tone only
# ============================================================

def load_flamingo_next(
    model_id: str = "nvidia/audio-flamingo-next-think-hf",
    dtype=torch.bfloat16,
):
    from transformers import AutoModel, AutoProcessor

    processor = AutoProcessor.from_pretrained(model_id)

    model = AutoModel.from_pretrained(
        model_id,
        torch_dtype=dtype,
        device_map="auto",
    )

    model.eval()
    return model, processor


def extract_final_answer(text: str) -> str:
    text = str(text).strip()

    text = re.sub(
        r"<think>.*?</think>",
        "",
        text,
        flags=re.DOTALL,
    ).strip()

    patterns = [
        r"Final answer\s*:\s*(.*)",
        r"Final\s*:\s*(.*)",
        r"Answer\s*:\s*(.*)",
        r"Output\s*:\s*(.*)",
    ]

    for p in patterns:
        m = re.search(p, text, flags=re.IGNORECASE | re.DOTALL)
        if m:
            text = m.group(1).strip()
            break

    return " ".join(text.split())


def clean_tone_description(text: str) -> str:
    text = extract_final_answer(text)

    text = re.sub(r"^\[tone\]\s*:?", "", text, flags=re.IGNORECASE).strip()
    text = re.sub(r"^tone\s*:?", "", text, flags=re.IGNORECASE).strip()

    text = re.sub(
        r"from\s*<\|?[\d.]+\|?>s?\s*to\s*<\|?[\d.]+\|?>s?",
        "",
        text,
        flags=re.IGNORECASE,
    )
    text = re.sub(r"<\|[\d.]+\|>s?", "", text)

    text = text.strip(" .,\n\t")

    if not text:
        text = "unclear vocal tone"

    return text


@torch.inference_mode()
def generate_flamingo_tone(
    audio_path: Path,
    model,
    processor,
    max_new_tokens: int = 1024,
):
    prompt = (
        "Reason step by step with timestamps before answering. "
        "Describe only the speaker's vocal tone and delivery. "
        "Do not transcribe the speech. "
        "Do not infer the emotion label. "
        "Mention acoustic cues like pitch, loudness, speaking rate, pauses, tension, "
        "sighing, crying, shouting, whispering, breathiness, shakiness, or uncertainty if audible. "
        "Final answer after thinking must be one phrase in the format "
        "[tone]: description."
    )

    conversation = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": prompt},
                {"type": "audio", "path": str(audio_path)},
            ],
        }
    ]

    device = get_model_device(model)

    batch = processor.apply_chat_template(
        conversation,
        tokenize=True,
        return_dict=True,
    ).to(device)

    if "input_features" in batch:
        batch["input_features"] = batch["input_features"].to(model.dtype)

    generated = model.generate(
        **batch,
        max_new_tokens=max_new_tokens,
        repetition_penalty=1.2,
        do_sample=False,
    )

    prompt_len = batch["input_ids"].shape[1]
    completion = generated[:, prompt_len:]

    output = processor.batch_decode(
        completion,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )[0]

    tone = clean_tone_description(output)
    return tone, output


# ============================================================
# LLM tone fusion
# ============================================================

def load_tone_extractor_llm(
    model_id: str = "Qwen/Qwen2.5-14B-Instruct",
    dtype=torch.bfloat16,
):
    tokenizer = AutoTokenizer.from_pretrained(model_id)

    model_llm = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=dtype,
        device_map="auto",
    ).eval()

    return model_llm, tokenizer


@torch.inference_mode()
def extract_tone_with_llm_and_acoustics(
    flamingo_raw_text: str,
    flamingo_tone: str,
    acoustic_summary: str,
    acoustic_features: dict,
    model_llm,
    tokenizer,
    max_new_tokens: int = 100,
):
    prompt = f"""
You are a tone extractor.

Your task is to extract the speaker's vocal tone from:
1. a free-text audio description produced by another model
2. low-level acoustic features from Praat/Parselmouth

Rules:
- Focus only on vocal delivery and prosody.
- Do not transcribe speech.
- Do not infer or mention emotion labels.
- Stay faithful to the evidence.
- If the free-text model and acoustic features differ, prefer the overlap between them.
- Mention cues like pitch, loudness, speaking rate, tension, breathiness, shakiness, noisiness, pauses, or instability only if supported.
- Output only one concise phrase in the format: [tone]: description.

Parsed Flamingo tone:
{flamingo_tone}

Flamingo raw description:
{flamingo_raw_text}

Acoustic summary:
{acoustic_summary}

Acoustic features:
{json.dumps(acoustic_features, ensure_ascii=False)}

Output:
"""

    messages = [{"role": "user", "content": prompt}]

    formatted_prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )

    device = get_model_device(model_llm)
    inputs = tokenizer(
        formatted_prompt,
        return_tensors="pt",
    ).to(device)

    output = model_llm.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=False,
    )

    completion = output[:, inputs["input_ids"].shape[1]:]
    decoded = tokenizer.decode(completion[0], skip_special_tokens=True)

    tone = clean_tone_description(decoded)

    if not tone.lower().startswith("[tone]"):
        tone = f"[tone]: {tone}"

    return tone, decoded


# ============================================================
# MER2025 loading
# ============================================================

def load_mer2025_track1_csv(
    label_csv: Path,
    subtitle_csv: Path,
):
    df_label = pd.read_csv(label_csv)

    required_cols = {"name", "discrete"}
    missing = required_cols - set(df_label.columns)
    if missing:
        raise ValueError(f"Missing required label columns: {missing}")

    df_label = df_label[["name", "discrete"]].copy()
    df_label["name"] = df_label["name"].astype(str).str.strip()
    df_label["discrete"] = df_label["discrete"].apply(normalize_emotion_label)

    dup_label = df_label[df_label["name"].duplicated(keep=False)]
    if len(dup_label) > 0:
        raise ValueError(
            "Duplicate sample names found in label CSV. "
            f"Examples: {dup_label['name'].head(10).tolist()}"
        )

    df_sub = pd.read_csv(subtitle_csv)
    if "name" not in df_sub.columns:
        raise ValueError("subtitle_chieng.csv must contain a 'name' column.")

    for col in ["chinese", "english"]:
        if col not in df_sub.columns:
            df_sub[col] = ""

    df_sub = df_sub[["name", "chinese", "english"]].copy()
    df_sub["name"] = df_sub["name"].astype(str).str.strip()
    df_sub["chinese"] = df_sub["chinese"].fillna("").astype(str).str.strip()
    df_sub["english"] = df_sub["english"].fillna("").astype(str).str.strip()

    if df_sub["name"].duplicated().any():
        dup_names = df_sub.loc[df_sub["name"].duplicated(keep=False), "name"].unique().tolist()
        print(f"[WARN] duplicate subtitle names found, keeping first occurrence. Examples: {dup_names[:10]}")
        df_sub = df_sub.drop_duplicates(subset=["name"], keep="first")

    df = df_label.merge(
        df_sub,
        on="name",
        how="left",
        validate="one_to_one",
    )

    df["chinese"] = df["chinese"].fillna("")
    df["english"] = df["english"].fillna("")

    return df


# ============================================================
# Target formatting
# ============================================================

def build_cut_audio_target_text(event):
    tone = strip_tone_prefix(event["tone"])

    start = safe_float(event["start"], 0.0)
    end = safe_float(event["end"], 0.0)

    emotion = normalize_emotion_label(event.get("emotion"))

    utterance = safe_str(event.get("utterance", ""))
    if not utterance:
        utterance = safe_str(event.get("utterance_en", ""))
    if not utterance:
        utterance = "unclear speech"

    text = (
        f'[speech] <speaker1>: "{utterance}" '
        f'from <|{start:.2f}|>s to <|{end:.2f}|>s, '
        f'[tone] {tone}'
    )

    if emotion is not None:
        text += f", [emotion] {emotion}"

    text += "."
    return text


# ============================================================
# Main MER2025 Track 1 pipeline
# ============================================================

def build_mer2025_track1_hybrid_audio_timeline(
    label_csv: Path,
    subtitle_csv: Path,
    dataset_root: Path,
    output_root: Path,
    split: str = "train",
    sr: int = 16000,

    max_samples: int | None = None,
    skip_bad_emotions: bool = True,
    allowed_emotions=None,

    overwrite_audio: bool = False,

    # VAD
    vad_threshold: float = 0.35,
    min_speech_duration_ms: int = 120,
    speech_pad_ms: int = 60,

    # Whisper
    whisper_model_name: str = "large-v3",
    whisper_language: str = "zh",

    # full-audio acceptance
    use_full_audio_acceptance: bool = True,
    full_accept_min_similarity: float = 0.80,
    full_accept_min_f1: float = 0.72,
    full_accept_min_recall: float = 0.72,
    full_accept_max_insertions_abs: int = 1,
    full_accept_max_non_insertion_edits_abs: int = 3,
    full_accept_max_non_insertion_edits_ratio: float = 0.30,

    # chunk selection
    min_chunk_sec: float = 0.20,
    min_chunk_precision: float = 0.45,
    min_chunk_recall: float = 0.18,
    min_chunk_substring_similarity: float = 0.55,

    # selected-text coverage
    min_selection_recall: float = 0.45,
    min_selection_f1: float = 0.35,
    min_selection_similarity: float = 0.45,

    # cleaning decision
    continuous_max_internal_gap_sec: float = 0.35,
    continuous_left_pad_sec: float = 0.04,
    continuous_right_pad_sec: float = 0.06,
    chunk_merge_gap_sec: float = 0.10,
    chunk_silence_between_segments_sec: float = 0.10,

    # final verification
    min_final_similarity: float = 0.65,
    min_final_f1: float = 0.50,
    min_final_recall: float = 0.50,

    # final audio filtering
    min_total_speech_sec: float = 0.50,
    min_speech_ratio: float = 0.08,

    # tone models
    use_flamingo: bool = True,
    flamingo_model_id: str = "nvidia/audio-flamingo-next-think-hf",

    use_tone_extractor_llm: bool = True,
    tone_extractor_model_id: str = "Qwen/Qwen2.5-14B-Instruct",
):
    output_root.mkdir(parents=True, exist_ok=True)

    output_source_audio_dir = output_root / "source_audio"
    output_clean_dir = output_root / "hybrid_cleaned_speech"

    output_jsonl = output_root / f"mer2025_track1_{split}_hybrid_audio_timeline.jsonl"
    skipped_jsonl = output_root / f"mer2025_track1_{split}_hybrid_skipped.jsonl"

    output_source_audio_dir.mkdir(parents=True, exist_ok=True)
    output_clean_dir.mkdir(parents=True, exist_ok=True)

    df = load_mer2025_track1_csv(
        label_csv=label_csv,
        subtitle_csv=subtitle_csv,
    )

    if skip_bad_emotions:
        df = df[~df["discrete"].apply(is_bad_emotion_label)].copy()

    if allowed_emotions is not None:
        allowed_emotions = {normalize_emotion_label(x) for x in allowed_emotions}
        df = df[df["discrete"].isin(allowed_emotions)].copy()

    df = df.sort_values("name").reset_index(drop=True)

    if max_samples is not None:
        df = df.iloc[:max_samples].copy()

    print("Columns:", list(df.columns))
    print("Number of rows:", len(df))

    print("Loading Silero VAD...")
    vad_model, get_speech_timestamps, read_audio = load_silero_vad()

    print("Loading Whisper...")
    whisper_model = load_whisper_asr(model_name=whisper_model_name)

    if use_flamingo:
        print("Loading Flamingo...")
        flamingo_model, flamingo_processor = load_flamingo_next(
            model_id=flamingo_model_id,
        )
    else:
        flamingo_model, flamingo_processor = None, None

    if use_tone_extractor_llm:
        print("Loading tone extractor LLM...")
        model_llm, tokenizer_llm = load_tone_extractor_llm(
            model_id=tone_extractor_model_id,
        )
    else:
        model_llm, tokenizer_llm = None, None

    audio_root = dataset_root / "audio"
    video_root = dataset_root / "video"

    valid_emotions = {"neutral", "happy", "angry", "sad", "surprise", "worried"}

    stats = {
        "num_missing_audio_video": 0,
        "num_read_failed": 0,
        "num_no_speech": 0,
        "num_full_audio_accept": 0,
        "num_no_selected_chunks": 0,
        "num_low_selection_coverage": 0,
        "num_verification_failed": 0,
        "num_low_final_speech": 0,
        "num_continuous_crop": 0,
        "num_rebuild_chunks": 0,
        "num_written": 0,
    }

    def write_skipped(fskip, row, sample_id, reason, extra=None):
        rec = {
            "id": sample_id,
            "dataset": "MER2025",
            "track": "track1",
            "split": split,
            "name": row.get("name"),
            "utterance": row.get("chinese", ""),
            "utterance_en": row.get("english", ""),
            "emotion": row.get("discrete"),
            "skip_reason": reason,
        }
        if extra is not None:
            rec["debug"] = extra
        fskip.write(json.dumps(rec, ensure_ascii=False) + "\n")

    with output_jsonl.open("w", encoding="utf-8") as f_out, skipped_jsonl.open("w", encoding="utf-8") as f_skip:
        for idx, row in df.iterrows():
            row = row.to_dict()

            sample_name = safe_str(row.get("name"))
            sample_id = make_safe_id(sample_name)
            emotion = normalize_emotion_label(row.get("discrete"))

            utterance_zh = safe_str(row.get("chinese", ""))
            utterance_en = safe_str(row.get("english", ""))

            if not utterance_zh and utterance_en:
                # Fallback, but target should usually use Chinese.
                utterance_for_matching = utterance_en
                local_whisper_language = "en"
            else:
                utterance_for_matching = utterance_zh
                local_whisper_language = whisper_language

            if emotion not in valid_emotions:
                print(f"[WARN] unexpected emotion for {sample_id}: {emotion}")

            src_wav_path = audio_root / f"{sample_name}.wav"
            src_video_path = video_root / f"{sample_name}.mp4"

            source_wav_path = output_source_audio_dir / f"{sample_id}.wav"
            cleaned_wav_path = output_clean_dir / f"{sample_id}_hybrid.wav"

            ok, audio_source = prepare_audio_file(
                src_wav_path=src_wav_path,
                src_video_path=src_video_path,
                dst_wav_path=source_wav_path,
                sr=sr,
                overwrite=overwrite_audio,
            )

            if not ok:
                print(f"[SKIP] Missing audio/video: {sample_id}")
                stats["num_missing_audio_video"] += 1
                write_skipped(f_skip, row, sample_id, audio_source, {
                    "source_audio": str(src_wav_path),
                    "source_video": str(src_video_path),
                })
                continue

            try:
                y_full, loaded_sr = load_wav_mono(source_wav_path)
                if loaded_sr != sr:
                    raise ValueError(f"Expected {sr} Hz but got {loaded_sr}")
            except Exception as ex:
                print(f"[SKIP] Could not read audio {source_wav_path}: {ex}")
                stats["num_read_failed"] += 1
                write_skipped(f_skip, row, sample_id, "read_failed", {"error": str(ex)})
                continue

            original_duration = len(y_full) / sr
            if original_duration <= 0:
                stats["num_read_failed"] += 1
                write_skipped(f_skip, row, sample_id, "empty_audio")
                continue

            speech_timestamps_original = get_speech_timestamps_silero(
                wav_path=source_wav_path,
                model=vad_model,
                get_speech_timestamps=get_speech_timestamps,
                read_audio=read_audio,
                sr=sr,
                threshold=vad_threshold,
                min_speech_duration_ms=min_speech_duration_ms,
                speech_pad_ms=speech_pad_ms,
            )

            if len(speech_timestamps_original) == 0:
                print(f"[SKIP] No speech detected: {sample_id}")
                stats["num_no_speech"] += 1
                write_skipped(f_skip, row, sample_id, "no_speech_detected", {
                    "source_wav": str(source_wav_path),
                })
                continue

            full_acceptance = {
                "accept": False,
                "reason": "full_audio_acceptance_disabled",
            }

            if use_full_audio_acceptance and utterance_for_matching:
                full_acceptance = full_audio_whisper_acceptance_check(
                    wav_path=source_wav_path,
                    utterance_text=utterance_for_matching,
                    whisper_model=whisper_model,
                    language=local_whisper_language,
                    min_similarity=full_accept_min_similarity,
                    min_f1=full_accept_min_f1,
                    min_recall=full_accept_min_recall,
                    max_insertions_abs=full_accept_max_insertions_abs,
                    max_non_insertion_edits_abs=full_accept_max_non_insertion_edits_abs,
                    max_non_insertion_edits_ratio=full_accept_max_non_insertion_edits_ratio,
                )

            if bool(full_acceptance.get("accept", False)):
                cleaned_build = accept_full_audio(
                    out_wav_path=cleaned_wav_path,
                    y_full=y_full,
                    sr=sr,
                )

                selected_intervals = [
                    {
                        "start": 0.0,
                        "end": round(original_duration, 3),
                    }
                ]
                rejected_intervals = []
                chunk_debug = [
                    {
                        "start": 0.0,
                        "end": round(original_duration, 3),
                        "duration": round(original_duration, 3),
                        "asr_text": full_acceptance.get("full_asr_text", ""),
                        "label": "keep",
                        "reason": "full_audio_high_match",
                        "precision": full_acceptance.get("precision", 0.0),
                        "recall": full_acceptance.get("recall", 0.0),
                        "f1": full_acceptance.get("f1", 0.0),
                        "substring_similarity": full_acceptance.get("similarity", 0.0),
                        "matched_tokens": full_acceptance.get("matched_tokens", []),
                    }
                ]

                selected_asr_text = full_acceptance.get("full_asr_text", "")
                selected_overlap = token_overlap_stats(selected_asr_text, utterance_for_matching)
                selected_similarity = sequence_similarity(selected_asr_text, utterance_for_matching)

                selection_debug = {
                    "selected_asr_text": selected_asr_text,
                    "selected_similarity": selected_similarity,
                    "selected_precision": selected_overlap["precision"],
                    "selected_recall": selected_overlap["recall"],
                    "selected_f1": selected_overlap["f1"],
                    "selected_matched_tokens": selected_overlap["matched_tokens"],
                    "target_tokens": selected_overlap["target_tokens"],
                    "full_acceptance": full_acceptance,
                }

                cleaning_mode = "full_audio_accept"
                cleaning_decision = {
                    "reason": "full_audio_whisper_high_match",
                    "full_acceptance": full_acceptance,
                }
                stats["num_full_audio_accept"] += 1

            else:
                selected_intervals, rejected_intervals, chunk_debug = select_target_chunks(
                    y_full=y_full,
                    sr=sr,
                    speech_timestamps_original=speech_timestamps_original,
                    utterance_text=utterance_for_matching,
                    whisper_model=whisper_model,
                    language=local_whisper_language,
                    min_chunk_sec=min_chunk_sec,
                    min_chunk_precision=min_chunk_precision,
                    min_chunk_recall=min_chunk_recall,
                    min_chunk_substring_similarity=min_chunk_substring_similarity,
                )

                if len(selected_intervals) == 0:
                    print(f"[SKIP] No selected chunks after subtitle matching: {sample_id}")
                    stats["num_no_selected_chunks"] += 1
                    write_skipped(f_skip, row, sample_id, "no_selected_chunks_after_text_matching", {
                        "full_acceptance": full_acceptance,
                        "speech_timestamps_original": speech_timestamps_original,
                        "chunk_debug": chunk_debug,
                    })
                    continue

                selected_asr_text = " ".join(
                    rec.get("asr_text", "")
                    for rec in chunk_debug
                    if rec.get("label") == "keep"
                ).strip()

                selected_overlap = token_overlap_stats(selected_asr_text, utterance_for_matching)
                selected_similarity = sequence_similarity(selected_asr_text, utterance_for_matching)

                selection_debug = {
                    "selected_asr_text": selected_asr_text,
                    "selected_similarity": selected_similarity,
                    "selected_precision": selected_overlap["precision"],
                    "selected_recall": selected_overlap["recall"],
                    "selected_f1": selected_overlap["f1"],
                    "selected_matched_tokens": selected_overlap["matched_tokens"],
                    "target_tokens": selected_overlap["target_tokens"],
                    "full_acceptance": full_acceptance,
                }

                selection_recall_ok = selected_overlap["recall"] >= min_selection_recall
                selection_f1_ok = selected_overlap["f1"] >= min_selection_f1
                selection_similarity_ok = selected_similarity >= min_selection_similarity

                if not (selection_recall_ok or selection_f1_ok or selection_similarity_ok):
                    print(
                        f"[SKIP] Low selected-text coverage: {sample_id} "
                        f"recall={selected_overlap['recall']:.2f}, "
                        f"f1={selected_overlap['f1']:.2f}, "
                        f"sim={selected_similarity:.2f}"
                    )
                    stats["num_low_selection_coverage"] += 1
                    write_skipped(f_skip, row, sample_id, "low_selected_text_coverage", {
                        "full_acceptance": full_acceptance,
                        "speech_timestamps_original": speech_timestamps_original,
                        "chunk_debug": chunk_debug,
                        "selection_debug": selection_debug,
                    })
                    continue

                cleaning_mode, cleaning_decision = decide_mer_cleaning_mode(
                    selected_intervals=selected_intervals,
                    continuous_max_internal_gap_sec=continuous_max_internal_gap_sec,
                )

                if cleaning_mode == "continuous_crop":
                    cleaned_build = crop_continuous_audio_from_selected_span(
                        y_full=y_full,
                        sr=sr,
                        selected_intervals=selected_intervals,
                        out_wav_path=cleaned_wav_path,
                        left_pad_sec=continuous_left_pad_sec,
                        right_pad_sec=continuous_right_pad_sec,
                    )
                    stats["num_continuous_crop"] += 1

                elif cleaning_mode == "rebuild_chunks":
                    cleaned_build = rebuild_audio_from_selected_chunks(
                        y_full=y_full,
                        sr=sr,
                        selected_intervals=selected_intervals,
                        out_wav_path=cleaned_wav_path,
                        merge_gap_sec=chunk_merge_gap_sec,
                        silence_between_segments_sec=chunk_silence_between_segments_sec,
                    )
                    stats["num_rebuild_chunks"] += 1

                else:
                    write_skipped(f_skip, row, sample_id, "cleaning_mode_skip", {
                        "cleaning_decision": cleaning_decision,
                    })
                    continue

                if cleaned_build is None:
                    write_skipped(f_skip, row, sample_id, "cleaned_audio_build_failed", {
                        "cleaning_mode": cleaning_mode,
                        "cleaning_decision": cleaning_decision,
                    })
                    continue

            final_audio_path = Path(cleaned_build["audio_path"])
            final_audio_duration = safe_float(cleaned_build["duration"], 0.0)
            final_speech_timestamps = cleaned_build["speech_timestamps_final"]

            verify = verify_cleaned_audio_matches_utterance(
                cleaned_wav_path=final_audio_path,
                utterance_text=utterance_for_matching,
                whisper_model=whisper_model,
                language=local_whisper_language,
                min_final_similarity=min_final_similarity,
                min_final_f1=min_final_f1,
                min_final_recall=min_final_recall,
            )

            if not verify["ok"]:
                print(
                    f"[SKIP] Final verification failed: {sample_id} "
                    f"recall={verify['cleaned_recall']:.2f}, "
                    f"f1={verify['cleaned_f1']:.2f}, "
                    f"sim={verify['cleaned_similarity']:.2f}"
                )
                stats["num_verification_failed"] += 1
                write_skipped(f_skip, row, sample_id, "final_verification_failed", {
                    "verify": verify,
                    "full_acceptance": full_acceptance,
                    "chunk_debug": chunk_debug,
                    "selection_debug": selection_debug,
                    "cleaning_decision": cleaning_decision,
                })
                continue

            speech_duration_final = interval_duration(final_speech_timestamps)
            speech_ratio_final = speech_duration_final / max(1e-6, final_audio_duration)

            if speech_duration_final < min_total_speech_sec:
                print(f"[SKIP] Final speech too short: {sample_id} speech={speech_duration_final:.2f}s")
                stats["num_low_final_speech"] += 1
                write_skipped(f_skip, row, sample_id, "final_speech_too_short", {
                    "speech_duration_final": speech_duration_final,
                    "min_total_speech_sec": min_total_speech_sec,
                })
                continue

            if speech_ratio_final < min_speech_ratio:
                print(f"[SKIP] Final speech ratio too low: {sample_id} ratio={speech_ratio_final:.2f}")
                stats["num_low_final_speech"] += 1
                write_skipped(f_skip, row, sample_id, "final_speech_ratio_too_low", {
                    "speech_ratio_final": speech_ratio_final,
                    "min_speech_ratio": min_speech_ratio,
                })
                continue

            # ------------------------------------------------
            # Tone extraction on final cleaned audio
            # ------------------------------------------------
            if use_flamingo:
                try:
                    tone_flamingo, flamingo_raw_output = generate_flamingo_tone(
                        audio_path=final_audio_path,
                        model=flamingo_model,
                        processor=flamingo_processor,
                    )
                except Exception as ex:
                    print(f"[WARN] Flamingo tone failed for {sample_id}: {ex}")
                    tone_flamingo = "unclear vocal tone"
                    flamingo_raw_output = ""
            else:
                tone_flamingo = "not generated"
                flamingo_raw_output = ""

            try:
                parselmouth_features, parselmouth_acoustic_summary = extract_parselmouth_features(
                    final_audio_path
                )
            except Exception as ex:
                print(f"[WARN] Parselmouth failed for {sample_id}: {ex}")
                parselmouth_features = {}
                parselmouth_acoustic_summary = "low-level acoustic features could not be reliably extracted"

            if (
                use_tone_extractor_llm
                and model_llm is not None
                and tokenizer_llm is not None
                and flamingo_raw_output.strip()
            ):
                try:
                    tone_llm_fused_with_acoustics, llm_fused_raw = extract_tone_with_llm_and_acoustics(
                        flamingo_raw_text=flamingo_raw_output,
                        flamingo_tone=tone_flamingo,
                        acoustic_summary=parselmouth_acoustic_summary,
                        acoustic_features=parselmouth_features,
                        model_llm=model_llm,
                        tokenizer=tokenizer_llm,
                    )
                except Exception as ex:
                    print(f"[WARN] Tone fusion LLM failed for {sample_id}: {ex}")
                    tone_llm_fused_with_acoustics = tone_flamingo
                    llm_fused_raw = ""
            else:
                tone_llm_fused_with_acoustics = tone_flamingo
                llm_fused_raw = ""

            final_tone = tone_llm_fused_with_acoustics

            event = {
                "type": "speech_emotion",
                "dataset": "MER2025",
                "track": "track1",
                "split": split,

                "id": sample_id,
                "index": int(idx),
                "name": sample_name,

                "speaker": "speaker1",

                # Chinese target speech and English stored for audit.
                "utterance": utterance_zh,
                "utterance_en": utterance_en,
                "speech": utterance_zh if utterance_zh else utterance_en,

                "emotion": emotion,

                "tone": final_tone,
                "tone_flamingo": tone_flamingo,
                "flamingo_raw_output": flamingo_raw_output,

                "parselmouth_features": parselmouth_features,
                "parselmouth_acoustic_summary": parselmouth_acoustic_summary,

                "tone_llm_fused_with_acoustics": tone_llm_fused_with_acoustics,
                "llm_fused_raw": llm_fused_raw,

                # final cleaned audio timeline
                "start": 0.0,
                "end": round(final_audio_duration, 3),
                "speech_timestamps_final": final_speech_timestamps,

                # original clip timeline
                "original_audio_start": 0.0,
                "original_audio_end": round(original_duration, 3),

                "span_start_original_audio": cleaned_build["span_start_original_audio"],
                "span_end_original_audio": cleaned_build["span_end_original_audio"],

                "speech_timestamps_original": speech_timestamps_original,

                "selected_chunk_intervals_original_audio": selected_intervals,
                "rejected_chunk_intervals_original_audio": rejected_intervals,
                "chunk_debug": chunk_debug,
                "selection_debug": selection_debug,

                "cleaning_mode": cleaned_build["cleaning_mode"],
                "cleaning_decision": cleaning_decision,
                "selected_merged_source_intervals": cleaned_build["selected_merged_source_intervals"],

                "cleaned_asr_text": verify["cleaned_asr_text"],
                "cleaned_similarity": verify["cleaned_similarity"],
                "cleaned_f1": verify["cleaned_f1"],
                "cleaned_precision": verify["cleaned_precision"],
                "cleaned_recall": verify["cleaned_recall"],
                "cleaned_matched_tokens": verify["cleaned_matched_tokens"],

                "final_audio_duration": round(final_audio_duration, 3),
                "speech_duration_final": speech_duration_final,
                "speech_ratio_final": round(speech_ratio_final, 3),
                "final_audio_ratio_vs_original": round(final_audio_duration / max(1e-6, original_duration), 3),

                "audio_path": str(final_audio_path),
                "original_audio_path": str(source_wav_path),

                "source_audio": str(src_wav_path),
                "source_video": str(src_video_path),
                "metadata": row,
            }

            event["text"] = build_cut_audio_target_text(event)
            event["pseudo_target"] = event["text"]
            event["target_timeline"] = "cropped_audio"
            event["audio_path_used_for_target"] = str(final_audio_path)

            record = {
                "id": sample_id,
                "name": sample_name,
                "dataset": "MER2025",
                "track": "track1",
                "split": split,
                "num_segments": len(final_speech_timestamps),

                # actual audio used for target_text
                "audio_path": str(final_audio_path),
                "original_audio_path": str(source_wav_path),

                "utterance": utterance_zh,
                "utterance_en": utterance_en,
                "emotion": emotion,

                "tone": final_tone,
                "tone_flamingo": tone_flamingo,
                "tone_llm_fused_with_acoustics": tone_llm_fused_with_acoustics,

                "events": [event],

                "target_text": event["text"],
                "pseudo_target": event["pseudo_target"],

                "target_timeline": "cropped_audio",
                "audio_path_used_for_target": str(final_audio_path),

                "instruction": (
                    "Describe the timestamped speech, vocal tone, "
                    "and affective event in the audio."
                ),
            }

            f_out.write(json.dumps(record, ensure_ascii=False) + "\n")
            stats["num_written"] += 1

            if stats["num_written"] <= 10:
                print(
                    f"DEBUG | name={sample_name} | emotion={emotion} | "
                    f"mode={cleaned_build['cleaning_mode']} | "
                    f"target={record['target_text'][:140]}"
                )

            if stats["num_written"] % 25 == 0:
                print(f"[OK] Written {stats['num_written']} MER2025 records")

    print("=" * 80)
    print(f"Saved JSONL: {output_jsonl}")
    print(f"Saved skipped JSONL: {skipped_jsonl}")
    print(f"Saved source audio to: {output_source_audio_dir}")
    print(f"Saved hybrid cleaned speech audio to: {output_clean_dir}")
    print(f"Written: {stats['num_written']}")
    print(f"Full audio accept: {stats['num_full_audio_accept']}")
    print(f"Continuous crop: {stats['num_continuous_crop']}")
    print(f"Rebuilt chunks: {stats['num_rebuild_chunks']}")
    print(f"Missing audio/video: {stats['num_missing_audio_video']}")
    print(f"Read failed: {stats['num_read_failed']}")
    print(f"No speech: {stats['num_no_speech']}")
    print(f"No selected chunks: {stats['num_no_selected_chunks']}")
    print(f"Low selected coverage: {stats['num_low_selection_coverage']}")
    print(f"Verification failed: {stats['num_verification_failed']}")
    print(f"Low final speech: {stats['num_low_final_speech']}")
    print("=" * 80)


if __name__ == "__main__":
    build_mer2025_track1_hybrid_audio_timeline(
        label_csv=Path("./mer2025-dataset/track1_train_disdim.csv"),
        subtitle_csv=Path("./mer2025-dataset/subtitle_chieng.csv"),
        dataset_root=Path("./mer2025-dataset"),
        output_root=Path("./mer2025_track1_hybrid_audio_timeline"),
        split="train",

        sr=16000,
        max_samples=None,
        skip_bad_emotions=True,

        overwrite_audio=False,

        # VAD
        vad_threshold=0.35,
        min_speech_duration_ms=120,
        speech_pad_ms=60,

        # Whisper
        whisper_model_name="large-v3",
        whisper_language="zh",

        # full-audio acceptance
        use_full_audio_acceptance=True,
        full_accept_min_similarity=0.80,
        full_accept_min_f1=0.72,
        full_accept_min_recall=0.72,
        full_accept_max_insertions_abs=1,
        full_accept_max_non_insertion_edits_abs=3,
        full_accept_max_non_insertion_edits_ratio=0.30,

        # chunk selection
        min_chunk_sec=0.20,
        min_chunk_precision=0.45,
        min_chunk_recall=0.18,
        min_chunk_substring_similarity=0.55,

        # selected-text coverage
        min_selection_recall=0.45,
        min_selection_f1=0.35,
        min_selection_similarity=0.45,

        # cleaning decision
        continuous_max_internal_gap_sec=0.35,
        continuous_left_pad_sec=0.04,
        continuous_right_pad_sec=0.06,
        chunk_merge_gap_sec=0.10,
        chunk_silence_between_segments_sec=0.10,

        # final verification
        min_final_similarity=0.65,
        min_final_f1=0.50,
        min_final_recall=0.50,

        # filtering
        min_total_speech_sec=0.50,
        min_speech_ratio=0.08,

        # tone models
        use_flamingo=True,
        flamingo_model_id="nvidia/audio-flamingo-next-think-hf",

        use_tone_extractor_llm=False,
        tone_extractor_model_id="Qwen/Qwen2.5-14B-Instruct",
    )