
# from pathlib import Path
# import json
# import re
# import math
# import argparse
# import tempfile
# from typing import Any, Dict, List, Optional, Tuple

# import numpy as np
# import soundfile as sf
# import torch
# import parselmouth

# from transformers import AutoModel, AutoProcessor, AutoTokenizer, AutoModelForCausalLM


# # ============================================================
# # Defaults
# # ============================================================

# DEFAULT_INPUT_JSONL = "/home/es.aau.dk/yi43jj/emo/AffectGPT/AffectGPT/my_affectgpt/emo_datasets/iemocap_insertion_rejection_final/iemocap_all_boundary_trimmed_safe_fastpath.jsonl"
# DEFAULT_OUTPUT_JSONL = "./iemocap_insertion_rejection_final/iemocap_followup_captioner_validated.jsonl"

# # You can override this with --flamingo_model_id.
# # Since this script only runs the captioner pass, captioner model is preferred.
# DEFAULT_FLAMINGO_MODEL_ID = "nvidia/audio-flamingo-next-captioner-hf"
# DEFAULT_LLM_MODEL_ID = "Qwen/Qwen2.5-14B-Instruct"


# # ============================================================
# # IEMOCAP label mapping
# # ============================================================

# IEMOCAP_EMOTION_MAP = {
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
# }

# BAD_IEMOCAP_LABELS = {
#     "",
#     "xxx",
#     "oth",
#     "other",
#     "unknown",
#     "unk",
#     "nan",
#     "none",
#     "undefined",
# }


# def normalize_iemocap_emotion(label: str) -> Tuple[str, str]:
#     raw = str(label).strip().lower()
#     readable = IEMOCAP_EMOTION_MAP.get(raw, raw)
#     return raw, readable


# def is_bad_iemocap_emotion(label: str) -> bool:
#     raw = str(label).strip().lower()
#     readable = IEMOCAP_EMOTION_MAP.get(raw, raw)
#     return raw in BAD_IEMOCAP_LABELS or readable in BAD_IEMOCAP_LABELS


# # ============================================================
# # Generic helpers
# # ============================================================
# def drop_raw_debug_fields(obj: Dict[str, Any]) -> Dict[str, Any]:
#     drop_keys = {
#         "flamingo_raw_trimmed",
#         "flamingo_raw_original",
#         "flamingo_raw",
#         "flamingo_thinker_raw",
#         "flamingo_captioner_raw",
#         "flamingo_captioner_prompt",
#         "llm_from_thinker_raw",
#         "llm_from_captioner_raw",
#         "llm_from_thinker_prompt",
#         "llm_from_captioner_prompt",
#         "followup_acoustic_features",
#         "followup_acoustic_summary",
#         "parselmouth_features",
#         "parselmouth_acoustic_summary",
#         "validation",
#         "validator_raw",
#         "followup_candidates",
#     }

#     return {k: v for k, v in obj.items() if k not in drop_keys}
    
# def safe_float(x, default: float = 0.0) -> float:
#     try:
#         if x is None:
#             return default
#         x = float(x)
#         if math.isnan(x) or math.isinf(x):
#             return default
#         return x
#     except Exception:
#         return default


# def clean_spaces(text: str) -> str:
#     return " ".join(str(text).replace("\n", " ").replace("\t", " ").split()).strip()


# def strip_tone_prefix(text: str) -> str:
#     text = str(text)
#     text = re.sub(r"^\s*\[tone\]\s*:?", "", text, flags=re.IGNORECASE).strip()
#     text = re.sub(r"^\s*\[caption\]\s*:?", "", text, flags=re.IGNORECASE).strip()
#     text = re.sub(r"^\s*tone\s*:?", "", text, flags=re.IGNORECASE).strip()
#     text = re.sub(r"^\s*caption\s*:?", "", text, flags=re.IGNORECASE).strip()
#     return clean_spaces(text.strip(" .,\n\t"))


# def is_unclear_or_empty(text: str) -> bool:
#     x = str(text).strip().lower()
#     bad = {
#         "",
#         "none",
#         "null",
#         "nan",
#         "not generated",
#         "unclear",
#         "unclear vocal delivery",
#         "unclear vocal tone",
#     }
#     return x in bad


# def load_jsonl(path: Path) -> List[Dict[str, Any]]:
#     rows = []
#     with path.open("r", encoding="utf-8") as f:
#         for line in f:
#             line = line.strip()
#             if line:
#                 rows.append(json.loads(line))
#     return rows


# def append_jsonl(path: Path, obj: Dict[str, Any]):
#     path.parent.mkdir(parents=True, exist_ok=True)
#     with path.open("a", encoding="utf-8") as f:
#         f.write(json.dumps(obj, ensure_ascii=False) + "\n")


# def load_processed_ids(path: Path) -> set:
#     if not path.exists():
#         return set()

#     done = set()
#     with path.open("r", encoding="utf-8") as f:
#         for line in f:
#             try:
#                 obj = json.loads(line)
#                 if "id" in obj and "followup_error" not in obj:
#                     done.add(obj["id"])
#             except Exception:
#                 continue

#     return done


# def extract_first_json_object(text: str) -> Optional[Dict[str, Any]]:
#     text = str(text).strip()

#     text = re.sub(r"^```(?:json)?", "", text, flags=re.IGNORECASE).strip()
#     text = re.sub(r"```$", "", text).strip()

#     try:
#         obj = json.loads(text)
#         if isinstance(obj, dict):
#             return obj
#     except Exception:
#         pass

#     start = text.find("{")
#     end = text.rfind("}")

#     if start >= 0 and end > start:
#         candidate = text[start:end + 1]
#         try:
#             obj = json.loads(candidate)
#             if isinstance(obj, dict):
#                 return obj
#         except Exception:
#             return None

#     return None


# def normalize_consistency_label(x: str) -> str:
#     x = str(x).strip().lower().replace("_", "-")

#     if x in {"consistent", "yes", "match", "matches"}:
#         return "consistent"

#     if x in {
#         "partially-consistent",
#         "partial",
#         "partially consistent",
#         "partially_consistent",
#     }:
#         return "partially_consistent"

#     if x in {
#         "non-consistent",
#         "nonconsistent",
#         "not consistent",
#         "inconsistent",
#         "no",
#         "non_consistent",
#     }:
#         return "non_consistent"

#     return "non_consistent"


# def normalize_candidate_name(x: str) -> str:
#     x = str(x).strip().lower()

#     allowed = {
#         "flamingo_thinker_cleaned",
#         "flamingo_captioner_cleaned",
#         "llm_from_thinker",
#         "llm_from_captioner",
#         "merged",
#         "none",
#     }

#     if x in allowed:
#         return x

#     return "none"


# def normalize_merge_sources(x) -> List[str]:
#     allowed = {
#         "flamingo_thinker_cleaned",
#         "flamingo_captioner_cleaned",
#         "llm_from_thinker",
#         "llm_from_captioner",
#     }

#     if x is None:
#         return []

#     if isinstance(x, str):
#         x = [x]

#     if not isinstance(x, list):
#         return []

#     out = []
#     for item in x:
#         name = str(item).strip().lower()
#         if name in allowed and name not in out:
#             out.append(name)

#     return out


# # ============================================================
# # Audio helpers
# # ============================================================

# def load_wav_mono(wav_path: Path) -> Tuple[np.ndarray, int]:
#     y, sr = sf.read(wav_path, dtype="float32")
#     if y.ndim > 1:
#         y = y.mean(axis=1)
#     return y.astype(np.float32), sr


# def write_wav(wav_path: Path, y: np.ndarray, sr: int):
#     wav_path.parent.mkdir(parents=True, exist_ok=True)
#     sf.write(wav_path, y.astype(np.float32), sr)


# def crop_event_audio_to_temp(
#     full_audio_path: Path,
#     start_sec: float,
#     end_sec: float,
#     pad_left_sec: float = 0.0,
#     pad_right_sec: float = 0.0,
# ) -> Tuple[Path, float]:
#     """
#     Crops one event span from record["audio_path"] into a temporary WAV.

#     start/end are expected to be relative to record["audio_path"].
#     """
#     y, sr = load_wav_mono(full_audio_path)
#     duration = len(y) / sr

#     start_sec = max(0.0, safe_float(start_sec) - pad_left_sec)
#     end_sec = min(duration, safe_float(end_sec) + pad_right_sec)

#     if end_sec <= start_sec:
#         start_sec = 0.0
#         end_sec = duration

#     s = max(0, int(round(start_sec * sr)))
#     e = min(len(y), int(round(end_sec * sr)))

#     if e <= s:
#         raise ValueError(
#             f"Invalid crop span: start={start_sec}, end={end_sec}, audio={full_audio_path}"
#         )

#     y_crop = y[s:e]

#     tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
#     tmp_path = Path(tmp.name)
#     tmp.close()

#     write_wav(tmp_path, y_crop, sr)

#     return tmp_path, len(y_crop) / sr


# def amp_to_db(x: float, eps: float = 1e-10) -> float:
#     return 20.0 * np.log10(max(float(x), eps))


# def summarize_level(value, low_thr, high_thr, low_text, mid_text, high_text):
#     if value < low_thr:
#         return low_text
#     if value > high_thr:
#         return high_text
#     return mid_text


# def extract_low_level_features(
#     wav_path: Path,
#     pitch_floor: float = 75.0,
#     pitch_ceiling: float = 500.0,
# ) -> Tuple[Dict[str, Any], str]:
#     """
#     Regenerates low-level acoustic features from the event-level cropped audio.
#     Features are used internally for LLM fusion but are not saved to output.
#     """
#     y, sr = load_wav_mono(wav_path)
#     duration = len(y) / max(sr, 1)

#     if len(y) == 0:
#         features = {
#             "duration_sec": 0.0,
#             "sample_rate": sr,
#             "rms_db": -120.0,
#             "peak_db": -120.0,
#             "zcr": 0.0,
#             "pitch_mean_hz": 0.0,
#             "pitch_std_hz": 0.0,
#             "pitch_min_hz": 0.0,
#             "pitch_max_hz": 0.0,
#             "pitch_range_hz": 0.0,
#             "voiced_ratio": 0.0,
#             "intensity_mean_db": 0.0,
#             "intensity_std_db": 0.0,
#             "intensity_min_db": 0.0,
#             "intensity_max_db": 0.0,
#             "intensity_range_db": 0.0,
#             "jitter_local": 0.0,
#             "shimmer_local": 0.0,
#             "hnr_mean_db": 0.0,
#         }
#         return features, "empty audio; acoustic features unavailable"

#     rms = float(np.sqrt(np.mean(np.square(y)) + 1e-12))
#     peak = float(np.max(np.abs(y)) + 1e-12)
#     rms_db = amp_to_db(rms)
#     peak_db = amp_to_db(peak)

#     if len(y) > 1:
#         zcr = float(np.mean(np.abs(np.diff(np.signbit(y).astype(np.int32)))))
#     else:
#         zcr = 0.0

#     snd = parselmouth.Sound(str(wav_path))

#     # Pitch
#     pitch = snd.to_pitch(
#         pitch_floor=pitch_floor,
#         pitch_ceiling=pitch_ceiling,
#     )
#     pitch_all = pitch.selected_array["frequency"]

#     if len(pitch_all) > 0:
#         voiced = pitch_all[pitch_all > 0]
#         voiced_ratio = len(voiced) / max(1, len(pitch_all))
#     else:
#         voiced = np.array([])
#         voiced_ratio = 0.0

#     if len(voiced) > 0:
#         pitch_mean = safe_float(np.mean(voiced), 0.0)
#         pitch_std = safe_float(np.std(voiced), 0.0)
#         pitch_min = safe_float(np.min(voiced), 0.0)
#         pitch_max = safe_float(np.max(voiced), 0.0)
#         pitch_range = pitch_max - pitch_min
#     else:
#         pitch_mean = pitch_std = pitch_min = pitch_max = pitch_range = 0.0

#     # Intensity
#     intensity_obj = snd.to_intensity()
#     intensity_values = intensity_obj.values[0]
#     intensity_values = intensity_values[np.isfinite(intensity_values)]

#     if len(intensity_values) > 0:
#         intensity_mean = safe_float(np.mean(intensity_values), 0.0)
#         intensity_std = safe_float(np.std(intensity_values), 0.0)
#         intensity_min = safe_float(np.min(intensity_values), 0.0)
#         intensity_max = safe_float(np.max(intensity_values), 0.0)
#         intensity_range = intensity_max - intensity_min
#     else:
#         intensity_mean = intensity_std = intensity_min = intensity_max = intensity_range = 0.0

#     # Jitter / shimmer
#     try:
#         point_process = parselmouth.praat.call(
#             snd,
#             "To PointProcess (periodic, cc)",
#             pitch_floor,
#             pitch_ceiling,
#         )

#         jitter_local = safe_float(
#             parselmouth.praat.call(
#                 point_process,
#                 "Get jitter (local)",
#                 0,
#                 0,
#                 pitch_floor,
#                 pitch_ceiling,
#                 1.3,
#             ),
#             0.0,
#         )

#         shimmer_local = safe_float(
#             parselmouth.praat.call(
#                 [snd, point_process],
#                 "Get shimmer (local)",
#                 0,
#                 0,
#                 pitch_floor,
#                 pitch_ceiling,
#                 1.3,
#                 1.6,
#             ),
#             0.0,
#         )
#     except Exception:
#         jitter_local = 0.0
#         shimmer_local = 0.0

#     # HNR
#     try:
#         harmonicity = snd.to_harmonicity_cc()
#         hnr_mean = safe_float(
#             parselmouth.praat.call(harmonicity, "Get mean", 0, 0),
#             0.0,
#         )
#     except Exception:
#         hnr_mean = 0.0

#     features = {
#         "duration_sec": round(duration, 3),
#         "sample_rate": sr,
#         "rms_db": round(rms_db, 3),
#         "peak_db": round(peak_db, 3),
#         "zcr": round(zcr, 5),

#         "pitch_mean_hz": round(pitch_mean, 3),
#         "pitch_std_hz": round(pitch_std, 3),
#         "pitch_min_hz": round(pitch_min, 3),
#         "pitch_max_hz": round(pitch_max, 3),
#         "pitch_range_hz": round(pitch_range, 3),
#         "voiced_ratio": round(voiced_ratio, 4),

#         "intensity_mean_db": round(intensity_mean, 3),
#         "intensity_std_db": round(intensity_std, 3),
#         "intensity_min_db": round(intensity_min, 3),
#         "intensity_max_db": round(intensity_max, 3),
#         "intensity_range_db": round(intensity_range, 3),

#         "jitter_local": round(jitter_local, 6),
#         "shimmer_local": round(shimmer_local, 6),
#         "hnr_mean_db": round(hnr_mean, 3),
#     }

#     summary_parts = []
#     summary_parts.append(f"duration {duration:.2f} s")
#     summary_parts.append(f"RMS level {rms_db:.1f} dB and peak level {peak_db:.1f} dB")

#     if pitch_mean > 0:
#         summary_parts.append(
#             f"average pitch {pitch_mean:.1f} Hz, pitch variation {pitch_std:.1f} Hz, pitch range {pitch_range:.1f} Hz"
#         )
#         summary_parts.append(
#             summarize_level(
#                 pitch_range,
#                 40.0,
#                 120.0,
#                 "narrow pitch range",
#                 "moderate pitch variation",
#                 "wide pitch variation",
#             )
#         )
#     else:
#         summary_parts.append("pitch could not be reliably estimated")

#     if intensity_mean > 0:
#         summary_parts.append(
#             f"average intensity {intensity_mean:.1f} dB, intensity variation {intensity_std:.1f} dB, intensity range {intensity_range:.1f} dB"
#         )
#         summary_parts.append(
#             summarize_level(
#                 intensity_range,
#                 8.0,
#                 20.0,
#                 "steady loudness",
#                 "moderate loudness variation",
#                 "strong loudness variation",
#             )
#         )
#     else:
#         summary_parts.append("intensity could not be reliably estimated")

#     summary_parts.append(
#         summarize_level(
#             jitter_local,
#             0.01,
#             0.03,
#             "stable pitch perturbation",
#             "some pitch perturbation",
#             "high pitch perturbation",
#         )
#     )

#     summary_parts.append(
#         summarize_level(
#             shimmer_local,
#             0.03,
#             0.08,
#             "stable amplitude",
#             "some amplitude instability",
#             "high amplitude instability",
#         )
#     )

#     summary_parts.append(
#         summarize_level(
#             hnr_mean,
#             10.0,
#             20.0,
#             "noisy or breathy voice quality",
#             "moderately clear voice quality",
#             "clear harmonic voice quality",
#         )
#     )

#     acoustic_summary = "; ".join(summary_parts)
#     return features, acoustic_summary


# # ============================================================
# # Flamingo captioner
# # ============================================================

# def load_flamingo_next(
#     model_id: str = DEFAULT_FLAMINGO_MODEL_ID,
#     dtype=torch.bfloat16,
# ):
#     processor = AutoProcessor.from_pretrained(model_id)

#     model = AutoModel.from_pretrained(
#         model_id,
#         torch_dtype=dtype,
#         device_map="auto",
#     )

#     model.eval()
#     return model, processor


# def extract_final_answer(text: str) -> str:
#     text = str(text).strip()

#     text = re.sub(
#         r"<think>.*?</think>",
#         "",
#         text,
#         flags=re.DOTALL | re.IGNORECASE,
#     ).strip()

#     patterns = [
#         r"Final answer\s*:\s*(.*)",
#         r"Final\s*:\s*(.*)",
#         r"Answer\s*:\s*(.*)",
#         r"Output\s*:\s*(.*)",
#         r"\[tone\]\s*:?\s*(.*)",
#         r"\[caption\]\s*:?\s*(.*)",
#     ]

#     for p in patterns:
#         m = re.search(p, text, flags=re.IGNORECASE | re.DOTALL)
#         if m:
#             text = m.group(1).strip()
#             break

#     text = re.sub(
#         r"from\s*<\|?[\d.]+\|?>s?\s*to\s*<\|?[\d.]+\|?>s?",
#         "",
#         text,
#         flags=re.IGNORECASE,
#     )
#     text = re.sub(r"<\|[\d.]+\|>s?", "", text)

#     text = strip_tone_prefix(text)

#     if not text:
#         return "unclear vocal delivery"

#     return clean_spaces(text)


# @torch.inference_mode()
# def generate_flamingo_captioner(
#     audio_path: Path,
#     model,
#     processor,
#     utterance: str,
#     max_new_tokens: int = 1024,
#     repetition_penalty: float = 1.1,
# ):
#     utterance_for_prompt = utterance if utterance.strip() else "no transcript available"

#     prompt = (
#         "Caption the audible vocal delivery of the speaker in the audio. "
#         "Do not reason step by step. "
#         "Do not infer or mention the emotion label. "
#         "Do not add unsupported information. "
#         "Focus only on how the utterance is spoken and mention acoustic cues: pitch, loudness, pace, pauses, tension, "
#         "breathiness, shakiness, laughter, sighing, crying, shouting, whispering, or uncertainty. "
#         f'The spoken utterance is: "{utterance_for_prompt}". '
#         "Output one concise phrase in this exact format: [tone]: description."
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

#     batch = processor.apply_chat_template(
#         conversation,
#         tokenize=True,
#         return_dict=True,
#     ).to(model.device)

#     if "input_features" in batch:
#         batch["input_features"] = batch["input_features"].to(model.dtype)

#     generated = model.generate(
#         **batch,
#         max_new_tokens=max_new_tokens,
#         repetition_penalty=repetition_penalty,
#     )

#     prompt_len = batch["input_ids"].shape[1]
#     completion = generated[:, prompt_len:]

#     raw = processor.batch_decode(
#         completion,
#         skip_special_tokens=True,
#         clean_up_tokenization_spaces=False,
#     )[0]

#     cleaned = extract_final_answer(raw)

#     return cleaned, raw


# # ============================================================
# # Existing thinker output
# # ============================================================

# def clean_llm_tone_output(text: str) -> str:
#     text = extract_final_answer(text)
#     text = strip_tone_prefix(text)

#     if is_unclear_or_empty(text):
#         text = "unclear vocal delivery"

#     return clean_spaces(text)


# def get_existing_thinker_outputs(event: Dict[str, Any]) -> Tuple[str, str]:
#     """
#     Reuse thinker outputs already produced by the first IEMOCAP pipeline.
#     This function does NOT run Flamingo thinker again.
#     """
#     thinker_cleaned = (
#         event.get("tone_trimmed_flamingo")
#         or event.get("flamingo_thinker_cleaned")
#         or event.get("tone")
#         or ""
#     )

#     thinker_raw = (
#         event.get("flamingo_raw_trimmed")
#         or event.get("flamingo_thinker_raw")
#         or event.get("flamingo_raw")
#         or thinker_cleaned
#         or ""
#     )

#     thinker_cleaned = clean_llm_tone_output(thinker_cleaned)
#     thinker_raw = str(thinker_raw).strip()

#     if is_unclear_or_empty(thinker_cleaned):
#         thinker_cleaned = "unclear vocal delivery"

#     if is_unclear_or_empty(thinker_raw):
#         thinker_raw = thinker_cleaned

#     return thinker_cleaned, thinker_raw


# # ============================================================
# # Text LLM
# # ============================================================

# def load_text_llm(
#     model_id: str = DEFAULT_LLM_MODEL_ID,
#     dtype=torch.bfloat16,
# ):
#     tokenizer = AutoTokenizer.from_pretrained(model_id)

#     model = AutoModelForCausalLM.from_pretrained(
#         model_id,
#         torch_dtype=dtype,
#         device_map="cuda" if torch.cuda.is_available() else "auto",
#     ).eval()

#     return model, tokenizer


# @torch.inference_mode()
# def generate_llm_text(
#     prompt: str,
#     model,
#     tokenizer,
#     max_new_tokens: int = 256,
#     do_sample: bool = False,
# ):
#     messages = [{"role": "user", "content": prompt}]

#     formatted_prompt = tokenizer.apply_chat_template(
#         messages,
#         tokenize=False,
#         add_generation_prompt=True,
#     )

#     inputs = tokenizer(
#         formatted_prompt,
#         return_tensors="pt",
#     ).to(model.device)

#     output = model.generate(
#         **inputs,
#         max_new_tokens=max_new_tokens,
#         do_sample=do_sample,
#     )

#     completion = output[:, inputs["input_ids"].shape[1]:]
#     decoded = tokenizer.decode(completion[0], skip_special_tokens=True)

#     return decoded.strip()


# def make_concrete_output_prompt(
#     source_name: str,
#     utterance: str,
#     model_output: str,
#     acoustic_summary: str,
#     acoustic_features: Dict[str, Any],
# ):
#     utterance_for_prompt = utterance if utterance.strip() else "no transcript available"

#     return f"""
# You are a vocal tone and acoustics expert.

# Your task:
# Convert the provided audio-model output into a more concrete, concise vocal delivery description using only:
# 1. the audio-model output
# 2. the regenerated low-level acoustic features

# Rules:
# - Do not infer or mention the emotion label.
# - Do not add information that is not supported by the audio-model output or acoustic features.
# - Do not force the description to sound emotional.
# - Prefer concrete acoustic wording over vague emotional wording.
# - If the evidence is weak or conflicting, say "unclear vocal delivery".
# - Output only one phrase in this exact format:
# [tone]: description

# Utterance:
# "{utterance_for_prompt}"

# Source:
# {source_name}

# Audio-model output:
# {model_output}

# Regenerated low-level acoustic summary:
# {acoustic_summary}

# Regenerated low-level acoustic features:
# {json.dumps(acoustic_features, ensure_ascii=False)}

# Output:
# """.strip()


# # ============================================================
# # Validator with merged support
# # ============================================================

# def make_validator_prompt(
#     utterance: str,
#     emotion_raw: str,
#     emotion_readable: str,
#     candidates: Dict[str, str],
# ):
#     utterance_for_prompt = utterance if utterance.strip() else "no transcript available"

#     return f"""
# You are a strict validator for an emotion-aware audio dataset.

# You are given:
# - the spoken utterance
# - the gold emotion label
# - several candidate vocal delivery descriptions

# Your job:
# Choose the best vocal tone description for the current utterance and gold emotion label, or reject all candidates.

# Important rules:
# - Do NOT force consistency with the label.
# - Do NOT prefer a candidate just because it matches the gold emotion.
# - Do NOT infer anything not stated in the candidates.
# - Do NOT reward generic descriptions unless they plausibly support the label.
# - A candidate is "consistent" only if its vocal cues clearly fit the emotion.
# - A candidate is "partially_consistent" if it weakly or ambiguously fits the emotion.
# - A candidate is "non_consistent" if it conflicts with the emotion, is too generic, or has unsupported cues.
# - If one candidate is clearly best, choose that candidate directly.
# - Use "merged" only when two or more candidates contain compatible, non-conflicting acoustic details.
# - For "merged", combine only details already present in the selected source candidates.
# - For "merged", do not add new cues, do not add emotional interpretations, and do not make the description stronger than the sources.
# - If no candidate is at least partially consistent, set best_candidate_name to "none", merge_sources to [], and best_output to "".

# IEMOCAP label mapping reminder:
# neu = neutral
# fru = frustration
# ang = anger
# sad = sadness
# hap = happiness
# exc = excitement
# sur = surprise
# fea = fear
# dis = disgust

# Allowed consistency values:
# - consistent
# - partially_consistent
# - non_consistent

# Allowed candidate names:
# - flamingo_thinker_cleaned
# - flamingo_captioner_cleaned
# - llm_from_thinker
# - llm_from_captioner
# - merged
# - none

# Return valid JSON only with this schema:
# {{
#   "final_consistency": "consistent | partially_consistent | non_consistent",
#   "best_candidate_name": "flamingo_thinker_cleaned | flamingo_captioner_cleaned | llm_from_thinker | llm_from_captioner | merged | none",
#   "merge_sources": ["candidate names used only if best_candidate_name is merged, otherwise empty list"],
#   "best_output": "selected candidate text, merged text, or empty string",
#   "reason": "brief explanation",
#   "candidate_judgments": {{
#     "flamingo_thinker_cleaned": "consistent | partially_consistent | non_consistent",
#     "flamingo_captioner_cleaned": "consistent | partially_consistent | non_consistent",
#     "llm_from_thinker": "consistent | partially_consistent | non_consistent",
#     "llm_from_captioner": "consistent | partially_consistent | non_consistent"
#   }}
# }}

# Utterance:
# "{utterance_for_prompt}"

# Gold IEMOCAP emotion label:
# "{emotion_raw}"

# Gold emotion meaning:
# "{emotion_readable}"

# Candidates:
# {json.dumps(candidates, ensure_ascii=False, indent=2)}

# JSON:
# """.strip()


# def choose_fallback_candidate(
#     candidates: Dict[str, str],
#     candidate_judgments: Dict[str, str],
# ) -> Tuple[str, str, str]:
#     """
#     Fallback if validator gives invalid merged output.
#     Prefer concrete LLM-refined candidates over raw captioner/thinker.
#     """
#     priority = [
#         "llm_from_thinker",
#         "llm_from_captioner",
#         "flamingo_thinker_cleaned",
#         "flamingo_captioner_cleaned",
#     ]

#     for desired_consistency in ["consistent", "partially_consistent"]:
#         for name in priority:
#             if candidate_judgments.get(name) == desired_consistency:
#                 text = candidates.get(name, "").strip()
#                 if text and not is_unclear_or_empty(text):
#                     return name, text, desired_consistency

#     return "none", "", "non_consistent"


# def validate_candidates_with_llm(
#     utterance: str,
#     emotion_raw: str,
#     emotion_readable: str,
#     candidates: Dict[str, str],
#     model,
#     tokenizer,
#     max_new_tokens: int = 512,
# ) -> Dict[str, Any]:
#     prompt = make_validator_prompt(
#         utterance=utterance,
#         emotion_raw=emotion_raw,
#         emotion_readable=emotion_readable,
#         candidates=candidates,
#     )

#     raw = generate_llm_text(
#         prompt=prompt,
#         model=model,
#         tokenizer=tokenizer,
#         max_new_tokens=max_new_tokens,
#         do_sample=False,
#     )

#     obj = extract_first_json_object(raw)

#     if obj is None:
#         return {
#             "final_consistency": "non_consistent",
#             "best_candidate_name": "none",
#             "merge_sources": [],
#             "best_output": "",
#             "reason": "validator_failed_to_return_valid_json",
#             "candidate_judgments": {
#                 "flamingo_thinker_cleaned": "non_consistent",
#                 "flamingo_captioner_cleaned": "non_consistent",
#                 "llm_from_thinker": "non_consistent",
#                 "llm_from_captioner": "non_consistent",
#             },
#         }

#     final_consistency = normalize_consistency_label(
#         obj.get("final_consistency", "non_consistent")
#     )

#     best_candidate_name = normalize_candidate_name(
#         obj.get("best_candidate_name", "none")
#     )

#     merge_sources = normalize_merge_sources(obj.get("merge_sources", []))

#     candidate_judgments = obj.get("candidate_judgments", {})
#     if not isinstance(candidate_judgments, dict):
#         candidate_judgments = {}

#     normalized_judgments = {}
#     for name in [
#         "flamingo_thinker_cleaned",
#         "flamingo_captioner_cleaned",
#         "llm_from_thinker",
#         "llm_from_captioner",
#     ]:
#         normalized_judgments[name] = normalize_consistency_label(
#             candidate_judgments.get(name, "non_consistent")
#         )

#     best_output = clean_llm_tone_output(obj.get("best_output", ""))

#     if best_candidate_name == "none":
#         return {
#             "final_consistency": "non_consistent",
#             "best_candidate_name": "none",
#             "merge_sources": [],
#             "best_output": "",
#             "reason": clean_spaces(obj.get("reason", "")),
#             "candidate_judgments": normalized_judgments,
#         }

#     if best_candidate_name == "merged":
#         valid_merge = (
#             len(merge_sources) >= 2
#             and final_consistency in {"consistent", "partially_consistent"}
#             and best_output.strip()
#             and not is_unclear_or_empty(best_output)
#         )

#         source_has_support = any(
#             normalized_judgments.get(src) in {"consistent", "partially_consistent"}
#             for src in merge_sources
#         )

#         if valid_merge and source_has_support:
#             return {
#                 "final_consistency": final_consistency,
#                 "best_candidate_name": "merged",
#                 "merge_sources": merge_sources,
#                 "best_output": best_output,
#                 "reason": clean_spaces(obj.get("reason", "")),
#                 "candidate_judgments": normalized_judgments,
#             }

#         fallback_name, fallback_output, fallback_consistency = choose_fallback_candidate(
#             candidates=candidates,
#             candidate_judgments=normalized_judgments,
#         )

#         return {
#             "final_consistency": fallback_consistency,
#             "best_candidate_name": fallback_name,
#             "merge_sources": [],
#             "best_output": fallback_output,
#             "reason": "invalid_merged_output_fell_back_to_best_single_candidate",
#             "candidate_judgments": normalized_judgments,
#         }

#     # Non-merged: best_output must exactly be the selected candidate.
#     selected_text = candidates.get(best_candidate_name, "").strip()

#     if selected_text and not is_unclear_or_empty(selected_text):
#         best_output = selected_text
#     else:
#         best_candidate_name = "none"
#         best_output = ""
#         final_consistency = "non_consistent"
#         merge_sources = []

#     if final_consistency == "non_consistent":
#         best_candidate_name = "none"
#         best_output = ""
#         merge_sources = []

#     return {
#         "final_consistency": final_consistency,
#         "best_candidate_name": best_candidate_name,
#         "merge_sources": merge_sources,
#         "best_output": best_output,
#         "reason": clean_spaces(obj.get("reason", "")),
#         "candidate_judgments": normalized_judgments,
#     }


# # ============================================================
# # Event / target helpers
# # ============================================================

# def get_event_utterance(event: Dict[str, Any]) -> str:
#     for key in ["utterance", "text", "transcript", "sentence"]:
#         value = event.get(key)
#         if value is not None:
#             return str(value).strip()
#     return ""


# def get_event_emotion(event: Dict[str, Any]) -> str:
#     for key in ["emotion", "label", "emotion_label"]:
#         value = event.get(key)
#         if value is not None:
#             return str(value).strip()
#     return ""


# def get_event_speaker(event: Dict[str, Any]) -> str:
#     speaker = event.get("speaker", "speaker1")
#     speaker = str(speaker).strip()
#     if not speaker:
#         speaker = "speaker1"
#     if speaker.startswith("<") and speaker.endswith(">"):
#         speaker = speaker[1:-1]
#     return speaker


# def get_event_times(event: Dict[str, Any], record: Dict[str, Any]) -> Tuple[float, float]:
#     """
#     Get event start/end relative to record["audio_path"].

#     Handles common field names from your IEMOCAP pipelines.
#     """
#     start_candidates = [
#         event.get("start"),
#         event.get("speech_start"),
#         event.get("start_sec"),
#         event.get("start_time"),
#     ]

#     end_candidates = [
#         event.get("end"),
#         event.get("speech_end"),
#         event.get("end_sec"),
#         event.get("end_time"),
#     ]

#     start = None
#     end = None

#     for x in start_candidates:
#         if x is not None:
#             start = safe_float(x, None)
#             break

#     for x in end_candidates:
#         if x is not None:
#             end = safe_float(x, None)
#             break

#     if start is None:
#         start = 0.0

#     if end is None or end <= start:
#         events = record.get("events", [])
#         if len(events) <= 1:
#             try:
#                 y, sr = load_wav_mono(Path(record["audio_path"]))
#                 end = len(y) / sr
#             except Exception:
#                 end = safe_float(record.get("final_audio_duration", 0.0), 0.0)
#         else:
#             end = start

#     return float(start), float(end)


# def build_event_target_text(
#     utterance: str,
#     emotion_raw: str,
#     tone_text: str,
#     start: float,
#     end: float,
#     speaker: str = "speaker1",
# ) -> str:
#     tone_text = clean_llm_tone_output(tone_text)

#     return (
#         f'[speech] <{speaker}>: "{utterance}" '
#         f'from <|{start:.2f}|>s to <|{end:.2f}|>s, '
#         f'[tone] {tone_text}, '
#         f'[emotion] {emotion_raw}.'
#     )


# # ============================================================
# # Per-event processing
# # ============================================================

# def process_event(
#     record: Dict[str, Any],
#     event: Dict[str, Any],
#     event_index: int,
#     flamingo_model,
#     flamingo_processor,
#     llm_model,
#     llm_tokenizer,
#     create_target_for_partially_consistent: bool = True,
#     skip_bad_emotions: bool = True,
# ) -> Dict[str, Any]:
#     full_audio_path = Path(record["audio_path"])
#     if not full_audio_path.exists():
#         raise FileNotFoundError(f"Missing record audio_path: {full_audio_path}")

#     utterance = get_event_utterance(event)
#     emotion_raw = get_event_emotion(event)
#     emotion_raw_norm, emotion_readable = normalize_iemocap_emotion(emotion_raw)
#     speaker = get_event_speaker(event)

#     start, end = get_event_times(event, record)

#     enriched_event = dict(event)

#     if skip_bad_emotions and is_bad_iemocap_emotion(emotion_raw):
#         enriched_event["followup_skipped"] = True
#         enriched_event["followup_skip_reason"] = f"bad_iemocap_emotion_label:{emotion_raw}"
#         enriched_event["final_consistency"] = "non_consistent"
#         enriched_event["best_tone_source"] = "none"
#         enriched_event["merge_sources"] = []
#         enriched_event["best_tone_output"] = ""
#         enriched_event["candidate_judgments"] = {}
#         enriched_event["validator_reason"] = "bad_iemocap_emotion_label"
#         enriched_event["has_validated_target"] = False
#         enriched_event["validated_target_text"] = None
#         return enriched_event

#     temp_event_audio = None

#     try:
#         temp_event_audio, event_audio_duration = crop_event_audio_to_temp(
#             full_audio_path=full_audio_path,
#             start_sec=start,
#             end_sec=end,
#             pad_left_sec=0.0,
#             pad_right_sec=0.0,
#         )

#         # 1) Regenerate low-level features from event crop.
#         acoustic_features, acoustic_summary = extract_low_level_features(temp_event_audio)

#         # 2) Reuse existing thinker output.
#         flamingo_thinker_cleaned, flamingo_thinker_raw = get_existing_thinker_outputs(event)

#         # 3) Run captioner on event crop.
#         flamingo_captioner_cleaned, flamingo_captioner_raw = generate_flamingo_captioner(
#             audio_path=temp_event_audio,
#             model=flamingo_model,
#             processor=flamingo_processor,
#             utterance=utterance,
#             max_new_tokens=1024,
#             repetition_penalty=1.1,
#         )

#         # 4) LLM concrete output from thinker + regenerated features.
#         thinker_fusion_prompt = make_concrete_output_prompt(
#             source_name="existing_flamingo_thinker",
#             utterance=utterance,
#             model_output=flamingo_thinker_raw,
#             acoustic_summary=acoustic_summary,
#             acoustic_features=acoustic_features,
#         )

#         llm_from_thinker_raw = generate_llm_text(
#             prompt=thinker_fusion_prompt,
#             model=llm_model,
#             tokenizer=llm_tokenizer,
#             max_new_tokens=160,
#             do_sample=False,
#         )
#         llm_from_thinker = clean_llm_tone_output(llm_from_thinker_raw)

#         # 5) LLM concrete output from captioner + regenerated features.
#         captioner_fusion_prompt = make_concrete_output_prompt(
#             source_name="flamingo_captioner",
#             utterance=utterance,
#             model_output=flamingo_captioner_raw,
#             acoustic_summary=acoustic_summary,
#             acoustic_features=acoustic_features,
#         )

#         llm_from_captioner_raw = generate_llm_text(
#             prompt=captioner_fusion_prompt,
#             model=llm_model,
#             tokenizer=llm_tokenizer,
#             max_new_tokens=160,
#             do_sample=False,
#         )
#         llm_from_captioner = clean_llm_tone_output(llm_from_captioner_raw)

#         # 6) Validator.
#         candidates = {
#             "flamingo_thinker_cleaned": clean_llm_tone_output(flamingo_thinker_cleaned),
#             "flamingo_captioner_cleaned": clean_llm_tone_output(flamingo_captioner_cleaned),
#             "llm_from_thinker": clean_llm_tone_output(llm_from_thinker),
#             "llm_from_captioner": clean_llm_tone_output(llm_from_captioner),
#         }

#         validation = validate_candidates_with_llm(
#             utterance=utterance,
#             emotion_raw=emotion_raw_norm,
#             emotion_readable=emotion_readable,
#             candidates=candidates,
#             model=llm_model,
#             tokenizer=llm_tokenizer,
#             max_new_tokens=512,
#         )

#         final_consistency = validation["final_consistency"]
#         best_output = validation["best_output"]

#         should_create_validated_target = (
#             final_consistency == "consistent"
#             or (
#                 create_target_for_partially_consistent
#                 and final_consistency == "partially_consistent"
#             )
#         )

#         if should_create_validated_target and best_output.strip():
#             validated_target_text = build_event_target_text(
#                 utterance=utterance,
#                 emotion_raw=emotion_raw_norm,
#                 tone_text=best_output,
#                 start=start,
#                 end=end,
#                 speaker=speaker,
#             )
#         else:
#             validated_target_text = None

#         # Compact saved fields only.
#         enriched_event["followup_skipped"] = False
#         enriched_event["flamingo_thinker_was_reused"] = True
#         enriched_event["flamingo_captioner_cleaned"] = candidates["flamingo_captioner_cleaned"]
#         enriched_event["llm_from_thinker"] = candidates["llm_from_thinker"]
#         enriched_event["llm_from_captioner"] = candidates["llm_from_captioner"]

#         enriched_event["candidate_judgments"] = validation["candidate_judgments"]
#         enriched_event["validator_reason"] = validation["reason"]
#         enriched_event["final_consistency"] = final_consistency
#         enriched_event["best_tone_source"] = validation["best_candidate_name"]
#         enriched_event["merge_sources"] = validation["merge_sources"]
#         enriched_event["best_tone_output"] = best_output
#         enriched_event["validated_target_text"] = validated_target_text
#         enriched_event["has_validated_target"] = validated_target_text is not None
#         enriched_event["emotion_readable"] = emotion_readable

#         return enriched_event

#     finally:
#         if temp_event_audio is not None and temp_event_audio.exists():
#             temp_event_audio.unlink(missing_ok=True)


# # ============================================================
# # Per-record processing
# # ============================================================

# def process_record(
#     record: Dict[str, Any],
#     flamingo_model,
#     flamingo_processor,
#     llm_model,
#     llm_tokenizer,
#     create_target_for_partially_consistent: bool = True,
#     skip_bad_emotions: bool = True,
# ) -> Dict[str, Any]:
#     events = record.get("events", [])

#     if not events:
#         raise ValueError(f"Record has no events: {record.get('id')}")

#     enriched_events = []
#     validated_event_targets = []

#     consistency_counts = {
#         "consistent": 0,
#         "partially_consistent": 0,
#         "non_consistent": 0,
#     }

#     merged_count = 0

#     for event_index, event in enumerate(events):
#         enriched_event = process_event(
#             record=record,
#             event=event,
#             event_index=event_index,
#             flamingo_model=flamingo_model,
#             flamingo_processor=flamingo_processor,
#             llm_model=llm_model,
#             llm_tokenizer=llm_tokenizer,
#             create_target_for_partially_consistent=create_target_for_partially_consistent,
#             skip_bad_emotions=skip_bad_emotions,
#         )

#         enriched_events.append(enriched_event)

#         consistency = enriched_event.get("final_consistency", "non_consistent")
#         if consistency not in consistency_counts:
#             consistency = "non_consistent"

#         consistency_counts[consistency] += 1

#         if enriched_event.get("best_tone_source") == "merged":
#             merged_count += 1

#         if enriched_event.get("validated_target_text"):
#             validated_event_targets.append(enriched_event["validated_target_text"])

#     if len(validated_event_targets) > 0:
#         final_target_text = " ".join(validated_event_targets)
#     else:
#         final_target_text = None

#     # enriched = dict(record)
#     enriched = drop_raw_debug_fields(dict(record))
#     enriched["events"] = enriched_events
#     enriched = drop_raw_debug_fields(enriched)
#     # Preserve original target from first pipeline.
#     enriched["original_target_text"] = record.get("target_text")

#     # New compact target fields.
#     enriched["validated_event_targets"] = validated_event_targets
#     enriched["validated_target_text"] = final_target_text
#     enriched["final_target_text"] = final_target_text
#     enriched["has_validated_target"] = final_target_text is not None

#     enriched["followup_consistency_counts"] = consistency_counts
#     enriched["num_events"] = len(enriched_events)
#     enriched["num_validated_events"] = len(validated_event_targets)
#     enriched["num_merged_events"] = merged_count

#     total_events = len(enriched_events)
#     valid_events = len(validated_event_targets)

#     if valid_events == 0:
#         record_consistency = "non_consistent"
#     elif consistency_counts["consistent"] == total_events:
#         record_consistency = "consistent"
#     elif consistency_counts["consistent"] + consistency_counts["partially_consistent"] > 0:
#         record_consistency = "partially_consistent"
#     else:
#         record_consistency = "non_consistent"

#     enriched["final_consistency"] = record_consistency

#     return enriched


# # ============================================================
# # Main runner
# # ============================================================

# def run_iemocap_followup_validator(
#     input_jsonl: Path,
#     output_jsonl: Path,
#     failed_jsonl: Optional[Path] = None,
#     flamingo_model_id: str = DEFAULT_FLAMINGO_MODEL_ID,
#     llm_model_id: str = DEFAULT_LLM_MODEL_ID,
#     max_samples: Optional[int] = None,
#     resume: bool = True,
#     create_target_for_partially_consistent: bool = True,
#     skip_bad_emotions: bool = True,
# ):
#     print(f"Input JSONL: {input_jsonl}")
#     print(f"Output JSONL: {output_jsonl}")

#     if failed_jsonl is None:
#         failed_jsonl = output_jsonl.with_suffix(".failed.jsonl")

#     records = load_jsonl(input_jsonl)

#     if max_samples is not None:
#         records = records[:max_samples]

#     print(f"Loaded records: {len(records)}")

#     processed_ids = load_processed_ids(output_jsonl) if resume else set()
#     if processed_ids:
#         print(f"Resume enabled. Already processed: {len(processed_ids)}")

#     print("Loading Flamingo for captioner only...")
#     flamingo_model, flamingo_processor = load_flamingo_next(
#         model_id=flamingo_model_id,
#     )

#     print("Loading text LLM...")
#     llm_model, llm_tokenizer = load_text_llm(
#         model_id=llm_model_id,
#     )

#     stats = {
#         "processed": 0,
#         "skipped_resume": 0,
#         "failed": 0,
#         "consistent": 0,
#         "partially_consistent": 0,
#         "non_consistent": 0,
#         "validated_target_created": 0,
#         "merged_events": 0,
#     }

#     for i, record in enumerate(records):
#         rid = record.get("id", f"row_{i}")

#         if resume and rid in processed_ids:
#             stats["skipped_resume"] += 1
#             continue

#         try:
#             enriched = process_record(
#                 record=record,
#                 flamingo_model=flamingo_model,
#                 flamingo_processor=flamingo_processor,
#                 llm_model=llm_model,
#                 llm_tokenizer=llm_tokenizer,
#                 create_target_for_partially_consistent=create_target_for_partially_consistent,
#                 skip_bad_emotions=skip_bad_emotions,
#             )

#             append_jsonl(output_jsonl, enriched)

#             consistency = enriched.get("final_consistency", "non_consistent")
#             if consistency in stats:
#                 stats[consistency] += 1
#             else:
#                 stats["non_consistent"] += 1

#             stats["merged_events"] += int(enriched.get("num_merged_events", 0))

#             if enriched.get("has_validated_target"):
#                 stats["validated_target_created"] += 1

#             stats["processed"] += 1

#             if stats["processed"] % 10 == 0:
#                 print(
#                     f"[OK] processed={stats['processed']} "
#                     f"consistent={stats['consistent']} "
#                     f"partial={stats['partially_consistent']} "
#                     f"non={stats['non_consistent']} "
#                     f"merged_events={stats['merged_events']} "
#                     f"validated_targets={stats['validated_target_created']}"
#                 )

#         except Exception as ex:
#             print(f"[FAIL] {rid}: {ex}")

#             failed_record = {
#                 "id": f"{rid}_FAILED",
#                 "original_id": rid,
#                 "followup_error": str(ex),
#             }
#             append_jsonl(failed_jsonl, failed_record)

#             stats["failed"] += 1

#     print("Done.")
#     print(json.dumps(stats, indent=2, ensure_ascii=False))
#     print(f"Failed records, if any, saved to: {failed_jsonl}")


# def parse_args():
#     parser = argparse.ArgumentParser()

#     parser.add_argument(
#         "--input_jsonl",
#         type=str,
#         default=DEFAULT_INPUT_JSONL,
#     )

#     parser.add_argument(
#         "--output_jsonl",
#         type=str,
#         default=DEFAULT_OUTPUT_JSONL,
#     )

#     parser.add_argument(
#         "--failed_jsonl",
#         type=str,
#         default=None,
#     )

#     parser.add_argument(
#         "--flamingo_model_id",
#         type=str,
#         default=DEFAULT_FLAMINGO_MODEL_ID,
#     )

#     parser.add_argument(
#         "--llm_model_id",
#         type=str,
#         default=DEFAULT_LLM_MODEL_ID,
#     )

#     parser.add_argument(
#         "--max_samples",
#         type=int,
#         default=10,
#     )

#     parser.add_argument(
#         "--no_resume",
#         action="store_true",
#     )

#     parser.add_argument(
#         "--only_fully_consistent_targets",
#         action="store_true",
#         help="If set, partially_consistent examples will not get final_target_text.",
#     )

#     parser.add_argument(
#         "--keep_bad_emotions",
#         action="store_true",
#         help="If set, do not skip IEMOCAP labels like xxx/oth.",
#     )

#     return parser.parse_args()


# if __name__ == "__main__":
#     args = parse_args()

#     failed_jsonl = Path(args.failed_jsonl) if args.failed_jsonl is not None else None

#     run_iemocap_followup_validator(
#         input_jsonl=Path(args.input_jsonl),
#         output_jsonl=Path(args.output_jsonl),
#         failed_jsonl=failed_jsonl,
#         flamingo_model_id=args.flamingo_model_id,
#         llm_model_id=args.llm_model_id,
#         max_samples=args.max_samples,
#         resume=not args.no_resume,
#         create_target_for_partially_consistent=not args.only_fully_consistent_targets,
#         skip_bad_emotions=not args.keep_bad_emotions,
#     )

from pathlib import Path
import json
import re
import math
import argparse
import tempfile
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import soundfile as sf
import torch
import parselmouth

from transformers import AutoTokenizer, AutoModelForCausalLM


# ============================================================
# Defaults
# ============================================================

DEFAULT_INPUT_JSONL = "/home/es.aau.dk/yi43jj/emo/AffectGPT/AffectGPT/my_affectgpt/emo_datasets/iemocap_insertion_rejection_final/iemocap_all_boundary_trimmed_safe_fastpath.jsonl"
DEFAULT_OUTPUT_JSONL = "./iemocap_insertion_rejection_final/iemocap_followup_thinker_acoustic_validated_minimal.jsonl"

DEFAULT_LLM_MODEL_ID = "Qwen/Qwen2.5-14B-Instruct"


# ============================================================
# IEMOCAP label mapping
# ============================================================

IEMOCAP_EMOTION_MAP = {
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
}

BAD_IEMOCAP_LABELS = {
    "",
    "xxx",
    "oth",
    "other",
    "unknown",
    "unk",
    "nan",
    "none",
    "undefined",
}


def normalize_iemocap_emotion(label: str) -> Tuple[str, str]:
    raw = str(label).strip().lower()
    readable = IEMOCAP_EMOTION_MAP.get(raw, raw)
    return raw, readable


def is_bad_iemocap_emotion(label: str) -> bool:
    raw = str(label).strip().lower()
    readable = IEMOCAP_EMOTION_MAP.get(raw, raw)
    return raw in BAD_IEMOCAP_LABELS or readable in BAD_IEMOCAP_LABELS


# ============================================================
# Generic helpers
# ============================================================

def safe_float(x, default: float = 0.0) -> float:
    try:
        if x is None:
            return default
        x = float(x)
        if math.isnan(x) or math.isinf(x):
            return default
        return x
    except Exception:
        return default


def clean_spaces(text: str) -> str:
    return " ".join(str(text).replace("\n", " ").replace("\t", " ").split()).strip()


def strip_tone_prefix(text: str) -> str:
    text = str(text)
    text = re.sub(r"^\s*\[tone\]\s*:?", "", text, flags=re.IGNORECASE).strip()
    text = re.sub(r"^\s*\[caption\]\s*:?", "", text, flags=re.IGNORECASE).strip()
    text = re.sub(r"^\s*tone\s*:?", "", text, flags=re.IGNORECASE).strip()
    text = re.sub(r"^\s*caption\s*:?", "", text, flags=re.IGNORECASE).strip()
    return clean_spaces(text.strip(" .,\n\t"))


def is_unclear_or_empty(text: str) -> bool:
    x = str(text).strip().lower()
    bad = {
        "",
        "none",
        "null",
        "nan",
        "not generated",
        "unclear",
        "unclear vocal delivery",
        "unclear vocal tone",
    }
    return x in bad


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def append_jsonl(path: Path, obj: Dict[str, Any]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(obj, ensure_ascii=False) + "\n")


def load_processed_ids(path: Path) -> set:
    if not path.exists():
        return set()

    done = set()
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            try:
                obj = json.loads(line)
                if "id" in obj and "followup_error" not in obj:
                    done.add(obj["id"])
            except Exception:
                continue

    return done


def extract_first_json_object(text: str) -> Optional[Dict[str, Any]]:
    text = str(text).strip()

    text = re.sub(r"^```(?:json)?", "", text, flags=re.IGNORECASE).strip()
    text = re.sub(r"```$", "", text).strip()

    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass

    start = text.find("{")
    end = text.rfind("}")

    if start >= 0 and end > start:
        candidate = text[start:end + 1]
        try:
            obj = json.loads(candidate)
            if isinstance(obj, dict):
                return obj
        except Exception:
            return None

    return None


def normalize_consistency_label(x: str) -> str:
    x = str(x).strip().lower().replace("_", "-")

    if x in {"consistent", "yes", "match", "matches"}:
        return "consistent"

    if x in {
        "partially-consistent",
        "partial",
        "partially consistent",
        "partially_consistent",
    }:
        return "partially_consistent"

    if x in {
        "non-consistent",
        "nonconsistent",
        "not consistent",
        "inconsistent",
        "no",
        "non_consistent",
    }:
        return "non_consistent"

    return "non_consistent"


def normalize_candidate_name(x: str) -> str:
    x = str(x).strip().lower()

    aliases = {
        "llm_from_thinker": "thinker_with_acoustics",
        "thinker_acoustic_llm": "thinker_with_acoustics",
        "thinker_with_low_level_acoustics": "thinker_with_acoustics",
    }
    x = aliases.get(x, x)

    allowed = {
        "flamingo_thinker_cleaned",
        "thinker_with_acoustics",
        "merged",
        "none",
    }

    return x if x in allowed else "none"


def normalize_merge_sources(x) -> List[str]:
    aliases = {
        "llm_from_thinker": "thinker_with_acoustics",
        "thinker_acoustic_llm": "thinker_with_acoustics",
        "thinker_with_low_level_acoustics": "thinker_with_acoustics",
    }

    allowed = {
        "flamingo_thinker_cleaned",
        "thinker_with_acoustics",
    }

    if x is None:
        return []

    if isinstance(x, str):
        x = [x]

    if not isinstance(x, list):
        return []

    out = []
    for item in x:
        name = str(item).strip().lower()
        name = aliases.get(name, name)
        if name in allowed and name not in out:
            out.append(name)

    return out


# ============================================================
# Audio helpers
# ============================================================

def load_wav_mono(wav_path: Path) -> Tuple[np.ndarray, int]:
    y, sr = sf.read(wav_path, dtype="float32")
    if y.ndim > 1:
        y = y.mean(axis=1)
    return y.astype(np.float32), sr


def write_wav(wav_path: Path, y: np.ndarray, sr: int):
    wav_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(wav_path, y.astype(np.float32), sr)


def crop_event_audio_to_temp(
    full_audio_path: Path,
    start_sec: float,
    end_sec: float,
    pad_left_sec: float = 0.0,
    pad_right_sec: float = 0.0,
) -> Tuple[Path, float]:
    """
    Crop one IEMOCAP event span from record["audio_path"].
    start/end are expected to be relative to record["audio_path"].
    """
    y, sr = load_wav_mono(full_audio_path)
    duration = len(y) / sr

    start_sec = max(0.0, safe_float(start_sec) - pad_left_sec)
    end_sec = min(duration, safe_float(end_sec) + pad_right_sec)

    if end_sec <= start_sec:
        start_sec = 0.0
        end_sec = duration

    s = max(0, int(round(start_sec * sr)))
    e = min(len(y), int(round(end_sec * sr)))

    if e <= s:
        raise ValueError(
            f"Invalid crop span: start={start_sec}, end={end_sec}, audio={full_audio_path}"
        )

    y_crop = y[s:e]

    tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
    tmp_path = Path(tmp.name)
    tmp.close()

    write_wav(tmp_path, y_crop, sr)

    return tmp_path, len(y_crop) / sr


def amp_to_db(x: float, eps: float = 1e-10) -> float:
    return 20.0 * np.log10(max(float(x), eps))


def summarize_level(value, low_thr, high_thr, low_text, mid_text, high_text):
    if value < low_thr:
        return low_text
    if value > high_thr:
        return high_text
    return mid_text


def extract_low_level_features(
    wav_path: Path,
    pitch_floor: float = 75.0,
    pitch_ceiling: float = 500.0,
) -> Tuple[Dict[str, Any], str]:
    y, sr = load_wav_mono(wav_path)
    duration = len(y) / max(sr, 1)

    if len(y) == 0:
        features = {
            "duration_sec": 0.0,
            "sample_rate": sr,
            "rms_db": -120.0,
            "peak_db": -120.0,
            "zcr": 0.0,
            "pitch_mean_hz": 0.0,
            "pitch_std_hz": 0.0,
            "pitch_min_hz": 0.0,
            "pitch_max_hz": 0.0,
            "pitch_range_hz": 0.0,
            "voiced_ratio": 0.0,
            "intensity_mean_db": 0.0,
            "intensity_std_db": 0.0,
            "intensity_min_db": 0.0,
            "intensity_max_db": 0.0,
            "intensity_range_db": 0.0,
            "jitter_local": 0.0,
            "shimmer_local": 0.0,
            "hnr_mean_db": 0.0,
        }
        return features, "empty audio; acoustic features unavailable"

    rms = float(np.sqrt(np.mean(np.square(y)) + 1e-12))
    peak = float(np.max(np.abs(y)) + 1e-12)
    rms_db = amp_to_db(rms)
    peak_db = amp_to_db(peak)

    if len(y) > 1:
        zcr = float(np.mean(np.abs(np.diff(np.signbit(y).astype(np.int32)))))
    else:
        zcr = 0.0

    snd = parselmouth.Sound(str(wav_path))

    pitch = snd.to_pitch(
        pitch_floor=pitch_floor,
        pitch_ceiling=pitch_ceiling,
    )
    pitch_all = pitch.selected_array["frequency"]

    if len(pitch_all) > 0:
        voiced = pitch_all[pitch_all > 0]
        voiced_ratio = len(voiced) / max(1, len(pitch_all))
    else:
        voiced = np.array([])
        voiced_ratio = 0.0

    if len(voiced) > 0:
        pitch_mean = safe_float(np.mean(voiced), 0.0)
        pitch_std = safe_float(np.std(voiced), 0.0)
        pitch_min = safe_float(np.min(voiced), 0.0)
        pitch_max = safe_float(np.max(voiced), 0.0)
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
        point_process = parselmouth.praat.call(
            snd,
            "To PointProcess (periodic, cc)",
            pitch_floor,
            pitch_ceiling,
        )

        jitter_local = safe_float(
            parselmouth.praat.call(
                point_process,
                "Get jitter (local)",
                0,
                0,
                pitch_floor,
                pitch_ceiling,
                1.3,
            ),
            0.0,
        )

        shimmer_local = safe_float(
            parselmouth.praat.call(
                [snd, point_process],
                "Get shimmer (local)",
                0,
                0,
                pitch_floor,
                pitch_ceiling,
                1.3,
                1.6,
            ),
            0.0,
        )
    except Exception:
        jitter_local = 0.0
        shimmer_local = 0.0

    try:
        harmonicity = snd.to_harmonicity_cc()
        hnr_mean = safe_float(
            parselmouth.praat.call(harmonicity, "Get mean", 0, 0),
            0.0,
        )
    except Exception:
        hnr_mean = 0.0

    features = {
        "duration_sec": round(duration, 3),
        "sample_rate": sr,
        "rms_db": round(rms_db, 3),
        "peak_db": round(peak_db, 3),
        "zcr": round(zcr, 5),

        "pitch_mean_hz": round(pitch_mean, 3),
        "pitch_std_hz": round(pitch_std, 3),
        "pitch_min_hz": round(pitch_min, 3),
        "pitch_max_hz": round(pitch_max, 3),
        "pitch_range_hz": round(pitch_range, 3),
        "voiced_ratio": round(voiced_ratio, 4),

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
    summary_parts.append(f"duration {duration:.2f} s")
    summary_parts.append(f"RMS level {rms_db:.1f} dB and peak level {peak_db:.1f} dB")

    if pitch_mean > 0:
        summary_parts.append(
            f"average pitch {pitch_mean:.1f} Hz, pitch variation {pitch_std:.1f} Hz, pitch range {pitch_range:.1f} Hz"
        )
        summary_parts.append(
            summarize_level(
                pitch_range,
                40.0,
                120.0,
                "narrow pitch range",
                "moderate pitch variation",
                "wide pitch variation",
            )
        )
    else:
        summary_parts.append("pitch could not be reliably estimated")

    if intensity_mean > 0:
        summary_parts.append(
            f"average intensity {intensity_mean:.1f} dB, intensity variation {intensity_std:.1f} dB, intensity range {intensity_range:.1f} dB"
        )
        summary_parts.append(
            summarize_level(
                intensity_range,
                8.0,
                20.0,
                "steady loudness",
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
            "stable pitch perturbation",
            "some pitch perturbation",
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
            "noisy or breathy voice quality",
            "moderately clear voice quality",
            "clear harmonic voice quality",
        )
    )

    acoustic_summary = "; ".join(summary_parts)
    return features, acoustic_summary


# ============================================================
# Text cleaning
# ============================================================

def extract_final_answer(text: str) -> str:
    text = str(text).strip()

    text = re.sub(
        r"<think>.*?</think>",
        "",
        text,
        flags=re.DOTALL | re.IGNORECASE,
    ).strip()

    patterns = [
        r"Final answer\s*:\s*(.*)",
        r"Final\s*:\s*(.*)",
        r"Answer\s*:\s*(.*)",
        r"Output\s*:\s*(.*)",
        r"\[tone\]\s*:?\s*(.*)",
        r"\[caption\]\s*:?\s*(.*)",
    ]

    for p in patterns:
        m = re.search(p, text, flags=re.IGNORECASE | re.DOTALL)
        if m:
            text = m.group(1).strip()
            break

    text = re.sub(
        r"from\s*<\|?[\d.]+\|?>s?\s*to\s*<\|?[\d.]+\|?>s?",
        "",
        text,
        flags=re.IGNORECASE,
    )
    text = re.sub(r"<\|[\d.]+\|>s?", "", text)

    text = strip_tone_prefix(text)

    if not text:
        return "unclear vocal delivery"

    return clean_spaces(text)


def clean_llm_tone_output(text: str) -> str:
    text = extract_final_answer(text)
    text = strip_tone_prefix(text)

    if is_unclear_or_empty(text):
        text = "unclear vocal delivery"

    return clean_spaces(text)


def get_existing_thinker_outputs(event: Dict[str, Any]) -> Tuple[str, str]:
    """
    Returns:
        thinker_cleaned:
            Clean thinker/tone candidate saved in output.

        thinker_raw:
            Raw thinker text used internally for LLM + acoustic feature refinement.
            This is never saved in output.
    """
    thinker_cleaned = (
        event.get("tone_trimmed_flamingo")
        or event.get("flamingo_thinker_cleaned")
        or event.get("tone")
        or ""
    )

    thinker_raw = (
        event.get("flamingo_raw_trimmed")
        or event.get("flamingo_thinker_raw")
        or event.get("flamingo_raw")
        or thinker_cleaned
        or ""
    )

    thinker_cleaned = clean_llm_tone_output(thinker_cleaned)
    thinker_raw = str(thinker_raw).strip()

    if is_unclear_or_empty(thinker_cleaned):
        thinker_cleaned = "unclear vocal delivery"

    if is_unclear_or_empty(thinker_raw):
        thinker_raw = thinker_cleaned

    return thinker_cleaned, thinker_raw


# ============================================================
# Text LLM
# ============================================================

def load_text_llm(
    model_id: str = DEFAULT_LLM_MODEL_ID,
    dtype=torch.bfloat16,
):
    tokenizer = AutoTokenizer.from_pretrained(model_id)

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=dtype,
        device_map="cuda" if torch.cuda.is_available() else "auto",
    ).eval()

    return model, tokenizer


@torch.inference_mode()
def generate_llm_text(
    prompt: str,
    model,
    tokenizer,
    max_new_tokens: int = 256,
    do_sample: bool = False,
):
    messages = [{"role": "user", "content": prompt}]

    formatted_prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )

    inputs = tokenizer(
        formatted_prompt,
        return_tensors="pt",
    ).to(model.device)

    output = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=do_sample,
    )

    completion = output[:, inputs["input_ids"].shape[1]:]
    decoded = tokenizer.decode(completion[0], skip_special_tokens=True)

    return decoded.strip()


def make_concrete_output_prompt(
    source_name: str,
    utterance: str,
    model_output: str,
    acoustic_summary: str,
    acoustic_features: Dict[str, Any],
):
    utterance_for_prompt = utterance if utterance.strip() else "no transcript available"

    return f"""
You are a vocal tone and acoustics expert.

Your task:
Convert the provided audio-model output into a more concrete, concise vocal delivery description using only:
1. the audio-model output
2. the regenerated low-level acoustic features

Rules:
- Do not infer or mention the emotion label.
- Do not add information that is not supported by the audio-model output or acoustic features.
- Do not force the description to sound emotional.
- Prefer concrete acoustic wording over vague emotional wording.
- If the evidence is weak or conflicting, say "unclear vocal delivery".
- Output only one phrase in this exact format:
[tone]: description

Utterance:
"{utterance_for_prompt}"

Source:
{source_name}

Audio-model output:
{model_output}

Regenerated low-level acoustic summary:
{acoustic_summary}

Regenerated low-level acoustic features:
{json.dumps(acoustic_features, ensure_ascii=False)}

Output:
""".strip()


# ============================================================
# Validator with merged support
# ============================================================

def make_validator_prompt(
    utterance: str,
    emotion_raw: str,
    emotion_readable: str,
    candidates: Dict[str, str],
):
    utterance_for_prompt = utterance if utterance.strip() else "no transcript available"

    return f"""
You are a strict validator for an IEMOCAP emotion-aware audio dataset.

You are given:
- the spoken utterance
- the gold emotion label
- candidate vocal delivery descriptions

Your job:
Choose the best vocal tone description for the current utterance and gold emotion label, or reject all candidates.

Important rules:
- Do NOT force consistency with the label.
- Do NOT prefer a candidate just because it matches the gold emotion.
- Do NOT infer anything not stated in the candidates.
- Do NOT reward generic descriptions unless they plausibly support the label.
- A candidate is "consistent" only if its vocal cues clearly fit the emotion.
- A candidate is "partially_consistent" if it weakly or ambiguously fits the emotion.
- A candidate is "non_consistent" if it conflicts with the emotion, is too generic, or has unsupported cues.
- If one candidate is clearly best, choose that candidate directly.
- Use "merged" only when both candidates contain compatible, non-conflicting acoustic details.
- For "merged", combine only details already present in the selected source candidates.
- For "merged", do not add new cues, do not add emotional interpretations, and do not make the description stronger than the sources.
- If no candidate is at least partially consistent, set best_candidate_name to "none", merge_sources to [], and best_output to "".

IEMOCAP label mapping reminder:
neu = neutral
fru = frustration
ang = anger
sad = sadness
hap = happiness
exc = excitement
sur = surprise
fea = fear
dis = disgust

Allowed consistency values:
- consistent
- partially_consistent
- non_consistent

Allowed candidate names:
- flamingo_thinker_cleaned
- thinker_with_acoustics
- merged
- none

Return valid JSON only with this schema:
{{
  "final_consistency": "consistent | partially_consistent | non_consistent",
  "best_candidate_name": "flamingo_thinker_cleaned | thinker_with_acoustics | merged | none",
  "merge_sources": ["candidate names used only if best_candidate_name is merged, otherwise empty list"],
  "best_output": "selected candidate text, merged text, or empty string",
  "reason": "brief explanation",
  "candidate_judgments": {{
    "flamingo_thinker_cleaned": "consistent | partially_consistent | non_consistent",
    "thinker_with_acoustics": "consistent | partially_consistent | non_consistent"
  }}
}}

Utterance:
"{utterance_for_prompt}"

Gold IEMOCAP emotion label:
"{emotion_raw}"

Gold emotion meaning:
"{emotion_readable}"

Candidates:
{json.dumps(candidates, ensure_ascii=False, indent=2)}

JSON:
""".strip()


def choose_fallback_candidate(
    candidates: Dict[str, str],
    candidate_judgments: Dict[str, str],
) -> Tuple[str, str, str]:
    priority = [
        "thinker_with_acoustics",
        "flamingo_thinker_cleaned",
    ]

    for desired_consistency in ["consistent", "partially_consistent"]:
        for name in priority:
            if candidate_judgments.get(name) == desired_consistency:
                text = candidates.get(name, "").strip()
                if text and not is_unclear_or_empty(text):
                    return name, text, desired_consistency

    return "none", "", "non_consistent"


def validate_candidates_with_llm(
    utterance: str,
    emotion_raw: str,
    emotion_readable: str,
    candidates: Dict[str, str],
    model,
    tokenizer,
    max_new_tokens: int = 512,
) -> Dict[str, Any]:
    prompt = make_validator_prompt(
        utterance=utterance,
        emotion_raw=emotion_raw,
        emotion_readable=emotion_readable,
        candidates=candidates,
    )

    raw = generate_llm_text(
        prompt=prompt,
        model=model,
        tokenizer=tokenizer,
        max_new_tokens=max_new_tokens,
        do_sample=False,
    )

    obj = extract_first_json_object(raw)

    if obj is None:
        return {
            "final_consistency": "non_consistent",
            "best_candidate_name": "none",
            "merge_sources": [],
            "best_output": "",
            "reason": "validator_failed_to_return_valid_json",
            "candidate_judgments": {
                "flamingo_thinker_cleaned": "non_consistent",
                "thinker_with_acoustics": "non_consistent",
            },
        }

    final_consistency = normalize_consistency_label(
        obj.get("final_consistency", "non_consistent")
    )

    best_candidate_name = normalize_candidate_name(
        obj.get("best_candidate_name", "none")
    )

    merge_sources = normalize_merge_sources(obj.get("merge_sources", []))

    candidate_judgments = obj.get("candidate_judgments", {})
    if not isinstance(candidate_judgments, dict):
        candidate_judgments = {}

    normalized_judgments = {}
    for name in [
        "flamingo_thinker_cleaned",
        "thinker_with_acoustics",
    ]:
        normalized_judgments[name] = normalize_consistency_label(
            candidate_judgments.get(name, "non_consistent")
        )

    best_output = clean_llm_tone_output(obj.get("best_output", ""))

    if best_candidate_name == "none":
        return {
            "final_consistency": "non_consistent",
            "best_candidate_name": "none",
            "merge_sources": [],
            "best_output": "",
            "reason": clean_spaces(obj.get("reason", "")),
            "candidate_judgments": normalized_judgments,
        }

    if best_candidate_name == "merged":
        valid_merge = (
            len(merge_sources) >= 2
            and final_consistency in {"consistent", "partially_consistent"}
            and best_output.strip()
            and not is_unclear_or_empty(best_output)
        )

        source_has_support = any(
            normalized_judgments.get(src) in {"consistent", "partially_consistent"}
            for src in merge_sources
        )

        if valid_merge and source_has_support:
            return {
                "final_consistency": final_consistency,
                "best_candidate_name": "merged",
                "merge_sources": merge_sources,
                "best_output": best_output,
                "reason": clean_spaces(obj.get("reason", "")),
                "candidate_judgments": normalized_judgments,
            }

        fallback_name, fallback_output, fallback_consistency = choose_fallback_candidate(
            candidates=candidates,
            candidate_judgments=normalized_judgments,
        )

        return {
            "final_consistency": fallback_consistency,
            "best_candidate_name": fallback_name,
            "merge_sources": [],
            "best_output": fallback_output,
            "reason": "invalid_merged_output_fell_back_to_best_single_candidate",
            "candidate_judgments": normalized_judgments,
        }

    selected_text = candidates.get(best_candidate_name, "").strip()

    if selected_text and not is_unclear_or_empty(selected_text):
        best_output = selected_text
    else:
        best_candidate_name = "none"
        best_output = ""
        final_consistency = "non_consistent"
        merge_sources = []

    if final_consistency == "non_consistent":
        best_candidate_name = "none"
        best_output = ""
        merge_sources = []

    return {
        "final_consistency": final_consistency,
        "best_candidate_name": best_candidate_name,
        "merge_sources": merge_sources,
        "best_output": best_output,
        "reason": clean_spaces(obj.get("reason", "")),
        "candidate_judgments": normalized_judgments,
    }


# ============================================================
# Event / target helpers
# ============================================================

def get_event_utterance(event: Dict[str, Any]) -> str:
    for key in ["utterance", "text", "transcript", "sentence"]:
        value = event.get(key)
        if value is not None:
            return str(value).strip()
    return ""


def get_event_emotion(event: Dict[str, Any]) -> str:
    for key in ["emotion", "label", "emotion_label"]:
        value = event.get(key)
        if value is not None:
            return str(value).strip()
    return ""


def get_event_speaker(event: Dict[str, Any]) -> str:
    speaker = event.get("speaker", "speaker1")
    speaker = str(speaker).strip()
    if not speaker:
        speaker = "speaker1"
    if speaker.startswith("<") and speaker.endswith(">"):
        speaker = speaker[1:-1]
    return speaker


def get_event_times(event: Dict[str, Any], record: Dict[str, Any]) -> Tuple[float, float]:
    start_candidates = [
        event.get("start"),
        event.get("speech_start"),
        event.get("start_sec"),
        event.get("start_time"),
    ]

    end_candidates = [
        event.get("end"),
        event.get("speech_end"),
        event.get("end_sec"),
        event.get("end_time"),
    ]

    start = None
    end = None

    for x in start_candidates:
        if x is not None:
            start = safe_float(x, None)
            break

    for x in end_candidates:
        if x is not None:
            end = safe_float(x, None)
            break

    if start is None:
        start = 0.0

    if end is None or end <= start:
        events = record.get("events", [])
        if len(events) <= 1:
            try:
                y, sr = load_wav_mono(Path(record["audio_path"]))
                end = len(y) / sr
            except Exception:
                end = safe_float(record.get("final_audio_duration", 0.0), 0.0)
        else:
            end = start

    return float(start), float(end)


def build_event_target_text(
    utterance: str,
    emotion_raw: str,
    tone_text: str,
    start: float,
    end: float,
    speaker: str = "speaker1",
) -> str:
    tone_text = clean_llm_tone_output(tone_text)

    return (
        f'[speech] <{speaker}>: "{utterance}" '
        f'from <|{start:.2f}|>s to <|{end:.2f}|>s, '
        f'[tone] {tone_text}, '
        f'[emotion] {emotion_raw}.'
    )


def build_minimal_event(
    event: Dict[str, Any],
    candidates: Dict[str, str],
    validation: Dict[str, Any],
    final_consistency: str,
    best_output: str,
    validated_target_text: Optional[str],
    emotion_readable: str,
) -> Dict[str, Any]:
    keep = {
        "type": event.get("type", "speech_emotion"),
        "dataset": event.get("dataset"),
        "split": event.get("split"),
        "id": event.get("id"),
        "index": event.get("index"),

        "session": event.get("session"),
        "dialogue_id": event.get("dialogue_id"),
        "utterance_id": event.get("utterance_id"),

        "speaker": event.get("speaker", "speaker1"),
        "speaker_code": event.get("speaker_code"),

        "utterance": get_event_utterance(event),
        "emotion": get_event_emotion(event),
        "emotion_readable": emotion_readable,

        "valence": event.get("valence"),
        "arousal": event.get("arousal"),
        "dominance": event.get("dominance"),

        # Timeline relative to record["audio_path"].
        "start": event.get("start", 0.0),
        "end": event.get("end"),

        # Candidate outputs.
        "flamingo_thinker_cleaned": candidates["flamingo_thinker_cleaned"],
        "thinker_with_acoustics": candidates["thinker_with_acoustics"],

        # Validation.
        "candidate_judgments": validation["candidate_judgments"],
        "validator_reason": validation["reason"],
        "final_consistency": final_consistency,
        "best_tone_source": validation["best_candidate_name"],
        "merge_sources": validation["merge_sources"],
        "best_tone_output": best_output,
        "validated_target_text": validated_target_text,
        "has_validated_target": validated_target_text is not None,
    }

    return {k: v for k, v in keep.items() if v is not None}


# ============================================================
# Per-event processing
# ============================================================

def process_event(
    record: Dict[str, Any],
    event: Dict[str, Any],
    event_index: int,
    llm_model,
    llm_tokenizer,
    create_target_for_partially_consistent: bool = True,
    skip_bad_emotions: bool = True,
) -> Dict[str, Any]:
    full_audio_path = Path(record["audio_path"])
    if not full_audio_path.exists():
        raise FileNotFoundError(f"Missing record audio_path: {full_audio_path}")

    utterance = get_event_utterance(event)
    emotion_raw = get_event_emotion(event)
    emotion_raw_norm, emotion_readable = normalize_iemocap_emotion(emotion_raw)
    speaker = get_event_speaker(event)

    start, end = get_event_times(event, record)

    if skip_bad_emotions and is_bad_iemocap_emotion(emotion_raw):
        skipped_event = {
            "type": event.get("type", "speech_emotion"),
            "dataset": event.get("dataset"),
            "split": event.get("split"),
            "id": event.get("id"),
            "index": event.get("index"),
            "session": event.get("session"),
            "dialogue_id": event.get("dialogue_id"),
            "utterance_id": event.get("utterance_id"),
            "speaker": event.get("speaker", "speaker1"),
            "speaker_code": event.get("speaker_code"),
            "utterance": utterance,
            "emotion": emotion_raw,
            "emotion_readable": emotion_readable,
            "start": event.get("start", 0.0),
            "end": event.get("end"),
            "followup_skipped": True,
            "followup_skip_reason": f"bad_iemocap_emotion_label:{emotion_raw}",
            "final_consistency": "non_consistent",
            "best_tone_source": "none",
            "merge_sources": [],
            "best_tone_output": "",
            "candidate_judgments": {},
            "validator_reason": "bad_iemocap_emotion_label",
            "has_validated_target": False,
            "validated_target_text": None,
        }
        return {k: v for k, v in skipped_event.items() if v is not None}

    temp_event_audio = None

    try:
        temp_event_audio, _ = crop_event_audio_to_temp(
            full_audio_path=full_audio_path,
            start_sec=start,
            end_sec=end,
            pad_left_sec=0.0,
            pad_right_sec=0.0,
        )

        # Regenerate low-level features from the event crop.
        acoustic_features, acoustic_summary = extract_low_level_features(temp_event_audio)

        # Reuse thinker. Raw thinker is used internally only.
        flamingo_thinker_cleaned, flamingo_thinker_raw = get_existing_thinker_outputs(event)

        # New thinker + low-level acoustic candidate.
        thinker_fusion_prompt = make_concrete_output_prompt(
            source_name="existing_flamingo_thinker",
            utterance=utterance,
            model_output=flamingo_thinker_raw,
            acoustic_summary=acoustic_summary,
            acoustic_features=acoustic_features,
        )

        thinker_with_acoustics_raw = generate_llm_text(
            prompt=thinker_fusion_prompt,
            model=llm_model,
            tokenizer=llm_tokenizer,
            max_new_tokens=160,
            do_sample=False,
        )

        thinker_with_acoustics = clean_llm_tone_output(thinker_with_acoustics_raw)

        candidates = {
            "flamingo_thinker_cleaned": clean_llm_tone_output(flamingo_thinker_cleaned),
            "thinker_with_acoustics": clean_llm_tone_output(thinker_with_acoustics),
        }

        validation = validate_candidates_with_llm(
            utterance=utterance,
            emotion_raw=emotion_raw_norm,
            emotion_readable=emotion_readable,
            candidates=candidates,
            model=llm_model,
            tokenizer=llm_tokenizer,
            max_new_tokens=512,
        )

        final_consistency = validation["final_consistency"]
        best_output = validation["best_output"]

        should_create_validated_target = (
            final_consistency == "consistent"
            or (
                create_target_for_partially_consistent
                and final_consistency == "partially_consistent"
            )
        )

        if should_create_validated_target and best_output.strip():
            validated_target_text = build_event_target_text(
                utterance=utterance,
                emotion_raw=emotion_raw_norm,
                tone_text=best_output,
                start=start,
                end=end,
                speaker=speaker,
            )
        else:
            validated_target_text = None

        minimal_event = build_minimal_event(
            event=event,
            candidates=candidates,
            validation=validation,
            final_consistency=final_consistency,
            best_output=best_output,
            validated_target_text=validated_target_text,
            emotion_readable=emotion_readable,
        )

        return minimal_event

    finally:
        if temp_event_audio is not None and temp_event_audio.exists():
            temp_event_audio.unlink(missing_ok=True)


# ============================================================
# Per-record processing
# ============================================================

def process_record(
    record: Dict[str, Any],
    llm_model,
    llm_tokenizer,
    create_target_for_partially_consistent: bool = True,
    skip_bad_emotions: bool = True,
) -> Dict[str, Any]:
    events = record.get("events", [])

    if not events:
        raise ValueError(f"Record has no events: {record.get('id')}")

    enriched_events = []
    validated_event_targets = []

    consistency_counts = {
        "consistent": 0,
        "partially_consistent": 0,
        "non_consistent": 0,
    }

    merged_count = 0

    for event_index, event in enumerate(events):
        enriched_event = process_event(
            record=record,
            event=event,
            event_index=event_index,
            llm_model=llm_model,
            llm_tokenizer=llm_tokenizer,
            create_target_for_partially_consistent=create_target_for_partially_consistent,
            skip_bad_emotions=skip_bad_emotions,
        )

        enriched_events.append(enriched_event)

        consistency = enriched_event.get("final_consistency", "non_consistent")
        if consistency not in consistency_counts:
            consistency = "non_consistent"

        consistency_counts[consistency] += 1

        if enriched_event.get("best_tone_source") == "merged":
            merged_count += 1

        if enriched_event.get("validated_target_text"):
            validated_event_targets.append(enriched_event["validated_target_text"])

    final_target_text = " ".join(validated_event_targets) if validated_event_targets else None

    total_events = len(enriched_events)
    valid_events = len(validated_event_targets)

    if valid_events == 0:
        record_consistency = "non_consistent"
    elif consistency_counts["consistent"] == total_events:
        record_consistency = "consistent"
    elif consistency_counts["consistent"] + consistency_counts["partially_consistent"] > 0:
        record_consistency = "partially_consistent"
    else:
        record_consistency = "non_consistent"

    # Minimal record-level output. Nothing is copied wholesale from the old record.
    enriched = {
        "id": record.get("id"),
        "dataset": record.get("dataset"),
        "split": record.get("split"),
        "session": record.get("session"),
        "num_segments": record.get("num_segments"),
        "audio_path": record.get("audio_path"),
        "original_audio_path": record.get("original_audio_path"),
        "dialogue_wav": record.get("dialogue_wav"),
        "source_record_ids": record.get("source_record_ids"),
        "speaker_mapping": record.get("speaker_mapping"),

        "events": enriched_events,

        # Optional comparison field.
        "original_target_text": record.get("target_text"),

        # Final training target.
        "validated_event_targets": validated_event_targets,
        "validated_target_text": final_target_text,
        "final_target_text": final_target_text,
        "has_validated_target": final_target_text is not None,

        # Compact record-level summary.
        "followup_consistency_counts": consistency_counts,
        "num_events": total_events,
        "num_validated_events": valid_events,
        "num_merged_events": merged_count,
        "final_consistency": record_consistency,
    }

    return {k: v for k, v in enriched.items() if v is not None}


# ============================================================
# Main runner
# ============================================================

def run_iemocap_followup_validator(
    input_jsonl: Path,
    output_jsonl: Path,
    failed_jsonl: Optional[Path] = None,
    llm_model_id: str = DEFAULT_LLM_MODEL_ID,
    max_samples: Optional[int] = None,
    resume: bool = True,
    create_target_for_partially_consistent: bool = True,
    skip_bad_emotions: bool = True,
):
    print(f"Input JSONL: {input_jsonl}")
    print(f"Output JSONL: {output_jsonl}")

    if failed_jsonl is None:
        failed_jsonl = output_jsonl.with_suffix(".failed.jsonl")

    records = load_jsonl(input_jsonl)

    if max_samples is not None:
        records = records[:max_samples]

    print(f"Loaded records: {len(records)}")

    processed_ids = load_processed_ids(output_jsonl) if resume else set()
    if processed_ids:
        print(f"Resume enabled. Already processed: {len(processed_ids)}")

    print("Loading text LLM...")
    llm_model, llm_tokenizer = load_text_llm(
        model_id=llm_model_id,
    )

    stats = {
        "processed": 0,
        "skipped_resume": 0,
        "failed": 0,
        "consistent": 0,
        "partially_consistent": 0,
        "non_consistent": 0,
        "validated_target_created": 0,
        "merged_events": 0,
    }

    for i, record in enumerate(records):
        rid = record.get("id", f"row_{i}")

        if resume and rid in processed_ids:
            stats["skipped_resume"] += 1
            continue

        try:
            enriched = process_record(
                record=record,
                llm_model=llm_model,
                llm_tokenizer=llm_tokenizer,
                create_target_for_partially_consistent=create_target_for_partially_consistent,
                skip_bad_emotions=skip_bad_emotions,
            )

            append_jsonl(output_jsonl, enriched)

            consistency = enriched.get("final_consistency", "non_consistent")
            if consistency in stats:
                stats[consistency] += 1
            else:
                stats["non_consistent"] += 1

            stats["merged_events"] += int(enriched.get("num_merged_events", 0))

            if enriched.get("has_validated_target"):
                stats["validated_target_created"] += 1

            stats["processed"] += 1

            if stats["processed"] % 10 == 0:
                print(
                    f"[OK] processed={stats['processed']} "
                    f"consistent={stats['consistent']} "
                    f"partial={stats['partially_consistent']} "
                    f"non={stats['non_consistent']} "
                    f"merged_events={stats['merged_events']} "
                    f"validated_targets={stats['validated_target_created']}"
                )

        except Exception as ex:
            print(f"[FAIL] {rid}: {ex}")

            failed_record = {
                "id": f"{rid}_FAILED",
                "original_id": rid,
                "followup_error": str(ex),
            }
            append_jsonl(failed_jsonl, failed_record)

            stats["failed"] += 1

    print("Done.")
    print(json.dumps(stats, indent=2, ensure_ascii=False))
    print(f"Failed records, if any, saved to: {failed_jsonl}")


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--input_jsonl",
        type=str,
        default=DEFAULT_INPUT_JSONL,
    )

    parser.add_argument(
        "--output_jsonl",
        type=str,
        default=DEFAULT_OUTPUT_JSONL,
    )

    parser.add_argument(
        "--failed_jsonl",
        type=str,
        default=None,
    )

    parser.add_argument(
        "--llm_model_id",
        type=str,
        default=DEFAULT_LLM_MODEL_ID,
    )

    parser.add_argument(
        "--max_samples",
        type=int,
        default=None,
    )

    parser.add_argument(
        "--no_resume",
        action="store_true",
    )

    parser.add_argument(
        "--only_fully_consistent_targets",
        action="store_true",
        help="If set, partially_consistent examples will not get final_target_text.",
    )

    parser.add_argument(
        "--keep_bad_emotions",
        action="store_true",
        help="If set, do not skip IEMOCAP labels like xxx/oth.",
    )

    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    failed_jsonl = Path(args.failed_jsonl) if args.failed_jsonl is not None else None

    run_iemocap_followup_validator(
        input_jsonl=Path(args.input_jsonl),
        output_jsonl=Path(args.output_jsonl),
        failed_jsonl=failed_jsonl,
        llm_model_id=args.llm_model_id,
        max_samples=args.max_samples,
        resume=not args.no_resume,
        create_target_for_partially_consistent=not args.only_fully_consistent_targets,
        skip_bad_emotions=not args.keep_bad_emotions,
    )