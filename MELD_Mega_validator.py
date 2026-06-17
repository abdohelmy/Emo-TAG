# from pathlib import Path
# import json
# import re
# import math
# import argparse
# from typing import Any, Dict, List, Optional, Tuple

# import numpy as np
# import soundfile as sf
# import torch
# import parselmouth

# from transformers import AutoModel, AutoProcessor, AutoTokenizer, AutoModelForCausalLM


# # ============================================================
# # Defaults
# # ============================================================

# DEFAULT_INPUT_JSONL = "/home/es.aau.dk/yi43jj/emo/AffectGPT/AffectGPT/my_affectgpt/emo_datasets/meld_hybrid_final_refined_v2/meld_hybrid_pause_aware_audio_timeline.jsonl"
# DEFAULT_OUTPUT_JSONL = "./meld_hybrid_final_refined_v2/meld_followup_captioner_validated.jsonl"

# DEFAULT_FLAMINGO_MODEL_ID = "nvidia/audio-flamingo-next-captioner-hf"
# DEFAULT_LLM_MODEL_ID = "Qwen/Qwen2.5-14B-Instruct"


# # ============================================================
# # Generic helpers
# # ============================================================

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
#                 if "id" in obj:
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
#         "none",
#     }

#     if x in allowed:
#         return x

#     return "none"


# # ============================================================
# # Audio and low-level features
# # ============================================================

# def load_wav_mono(wav_path: Path) -> Tuple[np.ndarray, int]:
#     y, sr = sf.read(wav_path, dtype="float32")
#     if y.ndim > 1:
#         y = y.mean(axis=1)
#     return y.astype(np.float32), sr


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
#     Regenerates low-level acoustic features from the final cropped/rebuilt audio.
#     This intentionally does NOT reuse features stored in the original record.
#     """
#     y, sr = load_wav_mono(wav_path)
#     duration = len(y) / max(sr, 1)

#     if len(y) == 0:
#         features = {
#             "duration_sec": 0.0,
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
#             "sample_rate": sr,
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
#     prompt = (
#         "Caption the audible vocal delivery of the speaker in the audio. "
#         "Do not infer or mention the emotion label. "
#         "Do not add unsupported information. "
#         "Focus only on how the utterance is spoken and mention acoustic cue: pitch, loudness, pace, pauses, tension, "
#         "breathiness, shakiness, laughter, sighing, crying, shouting, whispering, or uncertainty. "
#         f'The spoken utterance is: "{utterance}". '
#         "Output one concise phrase in this exact format: [Tone]: description."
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

#     return cleaned, raw, prompt


# # ============================================================
# # Existing thinker output
# # ============================================================

# def clean_llm_tone_output(text: str) -> str:
#     text = extract_final_answer(text)
#     text = strip_tone_prefix(text)

#     if not text:
#         text = "unclear vocal delivery"

#     return clean_spaces(text)


# def get_existing_thinker_outputs(event: Dict[str, Any]) -> Tuple[str, str]:
#     """
#     Reuse thinker outputs already produced by the first MELD pipeline.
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
#         or thinker_cleaned
#         or ""
#     )

#     thinker_cleaned = clean_llm_tone_output(thinker_cleaned)
#     thinker_raw = str(thinker_raw).strip()

#     if not thinker_cleaned:
#         thinker_cleaned = "unclear vocal delivery"

#     if not thinker_raw:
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
#     return f"""
# You are tone emotions understanding and vocal-delivery expert.

# Your task:
# Convert the provided audio-model output into a more concrete, concise vocal delivery description using only:
# 1. the audio-model output
# 2. the generated low-level acoustic features

# Rules:
# - Do not infer or mention the emotion label.
# - Do not add information that is not supported by the audio-model output or acoustic features.
# - Do not force the description to sound emotional.
# - Prefer concrete acoustic wording over vague emotional wording.
# - If the evidence is weak or conflicting, say "unclear vocal delivery".
# - Output only one phrase in this exact format:
# [tone]: description

# Utterance:
# "{utterance}"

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
# # Final validator
# # ============================================================

# def make_validator_prompt(
#     utterance: str,
#     emotion: str,
#     candidates: Dict[str, str],
# ):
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
# - If no candidate is at least partially consistent, set best_candidate_name to "none" and best_output to "".
# - Use "merged" only if multiple candidates share compatible acoustic details and you can combine them without adding new information.

# Allowed consistency values:
# - consistent
# - partially_consistent
# - non_consistent

# Allowed candidate names:
# - flamingo_thinker_cleaned
# - flamingo_captioner_cleaned
# - llm_from_thinker
# - llm_from_captioner
# - merged (only if you can merge multiple candidates without adding new info)
# - none (if no candidate is at least partially consistent)

# Return valid JSON only with this schema:
# {{
#   "final_consistency": "consistent | partially_consistent | non_consistent",
#   "best_candidate_name": "flamingo_thinker_cleaned | flamingo_captioner_cleaned | llm_from_thinker | llm_from_captioner | merged | none",
#   "best_output": "selected candidate text or empty string",
#   "reason": "brief explanation",
#   "candidate_judgments": {{
#     "flamingo_thinker_cleaned": "consistent | partially_consistent | non_consistent",
#     "flamingo_captioner_cleaned": "consistent | partially_consistent | non_consistent",
#     "llm_from_thinker": "consistent | partially_consistent | non_consistent",
#     "llm_from_captioner": "consistent | partially_consistent | non_consistent"
#   }}
# }}

# Utterance:
# "{utterance}"

# Gold emotion label:
# "{emotion}"

# Candidates:
# {json.dumps(candidates, ensure_ascii=False, indent=2)}

# JSON:
# """.strip()


# def validate_candidates_with_llm(
#     utterance: str,
#     emotion: str,
#     candidates: Dict[str, str],
#     model,
#     tokenizer,
#     max_new_tokens: int = 512,
# ) -> Dict[str, Any]:
#     prompt = make_validator_prompt(
#         utterance=utterance,
#         emotion=emotion,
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
#             "best_output": "",
#             "reason": "validator_failed_to_return_valid_json",
#             "candidate_judgments": {
#                 "flamingo_thinker_cleaned": "non_consistent",
#                 "flamingo_captioner_cleaned": "non_consistent",
#                 "llm_from_thinker": "non_consistent",
#                 "llm_from_captioner": "non_consistent",
#             },
#             "validator_raw": raw,
#         }

#     final_consistency = normalize_consistency_label(
#         obj.get("final_consistency", "non_consistent")
#     )
#     best_candidate_name = normalize_candidate_name(
#         obj.get("best_candidate_name", "none")
#     )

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

#     best_output = str(obj.get("best_output", "")).strip()

#     # Safety: selected output must exactly be the selected candidate.
#     # If the validator rewrites it, we replace it with the selected candidate text.
#     if best_candidate_name != "none":
#         selected_text = candidates.get(best_candidate_name, "").strip()
#         if selected_text:
#             best_output = selected_text
#         else:
#             best_candidate_name = "none"
#             best_output = ""
#             final_consistency = "non_consistent"

#     if best_candidate_name == "none":
#         best_output = ""
#         final_consistency = "non_consistent"

#     return {
#         "final_consistency": final_consistency,
#         "best_candidate_name": best_candidate_name,
#         "best_output": best_output,
#         "reason": clean_spaces(obj.get("reason", "")),
#         "candidate_judgments": normalized_judgments,
#         "validator_raw": raw,
#     }


# # ============================================================
# # Target builders
# # ============================================================

# def get_main_event(record: Dict[str, Any]) -> Dict[str, Any]:
#     events = record.get("events", [])
#     if not events:
#         raise ValueError(f"Record has no events: {record.get('id')}")
#     return events[0]


# def get_target_times_from_event(event: Dict[str, Any], record: Dict[str, Any]) -> Tuple[float, float]:
#     """
#     Use timestamps relative to the actual cropped/rebuilt record["audio_path"].
#     """
#     start = safe_float(event.get("start", 0.0), 0.0)
#     end = safe_float(event.get("end", 0.0), 0.0)

#     if end <= start:
#         end = safe_float(record.get("final_audio_duration", 0.0), 0.0)

#     if end <= start and "audio_path" in record:
#         try:
#             y, sr = load_wav_mono(Path(record["audio_path"]))
#             end = len(y) / sr
#         except Exception:
#             pass

#     return start, end


# def build_target_text_from_output(
#     utterance: str,
#     emotion: str,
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
#         f'[emotion] {emotion}.'
#     )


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
# ) -> Dict[str, Any]:
#     event = get_main_event(record)

#     audio_path = Path(record["audio_path"])
#     if not audio_path.exists():
#         raise FileNotFoundError(f"Missing audio_path: {audio_path}")

#     utterance = str(event.get("utterance", "")).strip()
#     emotion = str(event.get("emotion", "")).strip()
#     speaker = str(event.get("speaker", "speaker1")).strip() or "speaker1"

#     start, end = get_target_times_from_event(event, record)

#     # 1) Always regenerate low-level acoustic features from cropped/rebuilt audio.
#     acoustic_features, acoustic_summary = extract_low_level_features(audio_path)

#     # 2) Reuse existing Flamingo thinker output.
#     flamingo_thinker_cleaned, flamingo_thinker_raw = get_existing_thinker_outputs(event)

#     # 3) Run only Flamingo captioner.
#     flamingo_captioner_cleaned, flamingo_captioner_raw, captioner_prompt = generate_flamingo_captioner(
#         audio_path=audio_path,
#         model=flamingo_model,
#         processor=flamingo_processor,
#         utterance=utterance,
#         max_new_tokens=1024,
#         repetition_penalty=1.1,
#     )

#     # 4) LLM concrete output from reused thinker + regenerated low-level features.
#     thinker_fusion_prompt = make_concrete_output_prompt(
#         source_name="existing_flamingo_thinker",
#         utterance=utterance,
#         model_output=flamingo_thinker_raw,
#         acoustic_summary=acoustic_summary,
#         acoustic_features=acoustic_features,
#     )

#     llm_from_thinker_raw = generate_llm_text(
#         prompt=thinker_fusion_prompt,
#         model=llm_model,
#         tokenizer=llm_tokenizer,
#         max_new_tokens=160,
#         do_sample=False,
#     )
#     llm_from_thinker = clean_llm_tone_output(llm_from_thinker_raw)

#     # 5) LLM concrete output from captioner + regenerated low-level features.
#     captioner_fusion_prompt = make_concrete_output_prompt(
#         source_name="flamingo_captioner",
#         utterance=utterance,
#         model_output=flamingo_captioner_raw,
#         acoustic_summary=acoustic_summary,
#         acoustic_features=acoustic_features,
#     )

#     llm_from_captioner_raw = generate_llm_text(
#         prompt=captioner_fusion_prompt,
#         model=llm_model,
#         tokenizer=llm_tokenizer,
#         max_new_tokens=160,
#         do_sample=False,
#     )
#     llm_from_captioner = clean_llm_tone_output(llm_from_captioner_raw)

#     # 6) Final validation.
#     candidates = {
#         "flamingo_thinker_cleaned": clean_llm_tone_output(flamingo_thinker_cleaned),
#         "flamingo_captioner_cleaned": clean_llm_tone_output(flamingo_captioner_cleaned),
#         "llm_from_thinker": clean_llm_tone_output(llm_from_thinker),
#         "llm_from_captioner": clean_llm_tone_output(llm_from_captioner),
#     }

#     validation = validate_candidates_with_llm(
#         utterance=utterance,
#         emotion=emotion,
#         candidates=candidates,
#         model=llm_model,
#         tokenizer=llm_tokenizer,
#         max_new_tokens=512,
#     )

#     final_consistency = validation["final_consistency"]
#     best_output = validation["best_output"]

#     should_create_validated_target = (
#         final_consistency == "consistent"
#         or (
#             create_target_for_partially_consistent
#             and final_consistency == "partially_consistent"
#         )
#     )

#     if should_create_validated_target and best_output.strip():
#         validated_target_text = build_target_text_from_output(
#             utterance=utterance,
#             emotion=emotion,
#             tone_text=best_output,
#             start=start,
#             end=end,
#             speaker=speaker,
#         )
#     else:
#         validated_target_text = None

#     # 7) Enrich record.
#     enriched = dict(record)
#     enriched_event = dict(event)

#     enriched_event["followup_low_level_features_regenerated"] = True
#     # enriched_event["followup_acoustic_features"] = acoustic_features
#     # enriched_event["followup_acoustic_summary"] = acoustic_summary

#     enriched_event["flamingo_thinker_was_reused"] = True
#     # enriched_event["flamingo_thinker_cleaned"] = candidates["flamingo_thinker_cleaned"]
#     # enriched_event["flamingo_thinker_raw"] = flamingo_thinker_raw

#     enriched_event["flamingo_captioner_prompt"] = captioner_prompt
#     enriched_event["flamingo_captioner_cleaned"] = candidates["flamingo_captioner_cleaned"]
#     enriched_event["flamingo_captioner_raw"] = flamingo_captioner_raw

#     # enriched_event["llm_from_thinker"] = candidates["llm_from_thinker"]
#     # enriched_event["llm_from_thinker_raw"] = llm_from_thinker_raw
#     enriched_event["llm_from_thinker_prompt"] = thinker_fusion_prompt

#     # enriched_event["llm_from_captioner"] = candidates["llm_from_captioner"]
#     # enriched_event["llm_from_captioner_raw"] = llm_from_captioner_raw
#     enriched_event["llm_from_captioner_prompt"] = captioner_fusion_prompt

#     enriched_event["validation"] = validation
#     enriched_event["final_consistency"] = final_consistency
#     enriched_event["best_tone_source"] = validation["best_candidate_name"]
#     enriched_event["best_tone_output"] = best_output
#     enriched_event["validated_target_text"] = validated_target_text
#     enriched_event["has_validated_target"] = validated_target_text is not None

#     enriched["events"] = [enriched_event]

#     enriched["followup_low_level_features_regenerated"] = True
#     enriched["followup_candidates"] = candidates
#     enriched["validation"] = validation
#     enriched["final_consistency"] = final_consistency
#     enriched["best_tone_source"] = validation["best_candidate_name"]
#     enriched["best_tone_output"] = best_output

#     # Original target from first pipeline is preserved.
#     enriched["original_target_text"] = record.get("target_text")

#     # New target only if at least partially consistent.
#     enriched["validated_target_text"] = validated_target_text
#     enriched["final_target_text"] = validated_target_text
#     enriched["has_validated_target"] = validated_target_text is not None

#     return enriched


# # ============================================================
# # Main runner
# # ============================================================

# def run_followup_processing(
#     input_jsonl: Path,
#     output_jsonl: Path,
#     flamingo_model_id: str = DEFAULT_FLAMINGO_MODEL_ID,
#     llm_model_id: str = DEFAULT_LLM_MODEL_ID,
#     max_samples: Optional[int] = None,
#     resume: bool = True,
#     create_target_for_partially_consistent: bool = True,
# ):
#     print(f"Input JSONL: {input_jsonl}")
#     print(f"Output JSONL: {output_jsonl}")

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
#             )

#             append_jsonl(output_jsonl, enriched)

#             consistency = enriched.get("final_consistency", "non_consistent")
#             if consistency in stats:
#                 stats[consistency] += 1
#             else:
#                 stats["non_consistent"] += 1

#             if enriched.get("has_validated_target"):
#                 stats["validated_target_created"] += 1

#             stats["processed"] += 1

#             if stats["processed"] % 10 == 0:
#                 print(
#                     f"[OK] processed={stats['processed']} "
#                     f"consistent={stats['consistent']} "
#                     f"partial={stats['partially_consistent']} "
#                     f"non={stats['non_consistent']} "
#                     f"validated_targets={stats['validated_target_created']}"
#                 )

#         except Exception as ex:
#             print(f"[FAIL] {rid}: {ex}")

#             failed_record = dict(record)
#             failed_record["followup_error"] = str(ex)
#             append_jsonl(output_jsonl, failed_record)

#             stats["failed"] += 1

#     print("Done.")
#     print(json.dumps(stats, indent=2, ensure_ascii=False))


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

#     return parser.parse_args()


# if __name__ == "__main__":
#     args = parse_args()

#     run_followup_processing(
#         input_jsonl=Path(args.input_jsonl),
#         output_jsonl=Path(args.output_jsonl),
#         flamingo_model_id=args.flamingo_model_id,
#         llm_model_id=args.llm_model_id,
#         max_samples=args.max_samples,
#         resume=not args.no_resume,
#         create_target_for_partially_consistent=not args.only_fully_consistent_targets,
#     )

from pathlib import Path
import json
import re
import math
import argparse
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import soundfile as sf
import torch
import parselmouth

from transformers import AutoTokenizer, AutoModelForCausalLM


# ============================================================
# Defaults
# ============================================================

DEFAULT_INPUT_JSONL = "/home/es.aau.dk/yi43jj/emo/AffectGPT/AffectGPT/my_affectgpt/emo_datasets/meld_hybrid_final_refined_v2/meld_hybrid_pause_aware_audio_timeline.jsonl"
DEFAULT_OUTPUT_JSONL = "./meld_hybrid_final_refined_v2/meld_followup_thinker_acoustic_validated_minimal.jsonl"

DEFAULT_LLM_MODEL_ID = "Qwen/Qwen2.5-14B-Instruct"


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

    if x in allowed:
        return x

    return "none"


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
# Audio and low-level features
# ============================================================

def load_wav_mono(wav_path: Path) -> Tuple[np.ndarray, int]:
    y, sr = sf.read(wav_path, dtype="float32")
    if y.ndim > 1:
        y = y.mean(axis=1)
    return y.astype(np.float32), sr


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
            Clean thinker/tone candidate saved in the final output.

        thinker_raw:
            Raw thinker text used internally for LLM + acoustic feature refinement.
            This is never saved in the final output.
    """
    thinker_cleaned = (
        event.get("tone_trimmed_flamingo")
        or event.get("tone_llm_extracted")
        or event.get("tone_flamingo")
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
    utterance: str,
    model_output: str,
    acoustic_summary: str,
    acoustic_features: Dict[str, Any],
):
    return f"""
You are a vocal tone and acoustics expert.

Your task:
Convert the provided audio-model output into a more concrete, concise vocal delivery description using only:
1. the audio-model output
2. the generated low-level acoustic features

Rules:
- Do not infer or mention the emotion label.
- Do not add information that is not supported by the audio-model output or acoustic features.
- Do not force the description to sound emotional.
- Prefer concrete acoustic wording over vague emotional wording.
- If the evidence is weak or conflicting, say "unclear vocal delivery".
- Output only one phrase in this exact format:
[tone]: description

Utterance:
"{utterance}"

Audio-model output:
{model_output}

Generated low-level acoustic summary:
{acoustic_summary}

Generated low-level acoustic features:
{json.dumps(acoustic_features, ensure_ascii=False)}

Output:
""".strip()


# ============================================================
# Final validator
# ============================================================

def make_validator_prompt(
    utterance: str,
    emotion: str,
    candidates: Dict[str, str],
):
    return f"""
You are a strict validator for an emotion-aware audio dataset.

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
"{utterance}"

Gold emotion label:
"{emotion}"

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
    emotion: str,
    candidates: Dict[str, str],
    model,
    tokenizer,
    max_new_tokens: int = 512,
) -> Dict[str, Any]:
    prompt = make_validator_prompt(
        utterance=utterance,
        emotion=emotion,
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
# Target builders
# ============================================================

def get_main_event(record: Dict[str, Any]) -> Dict[str, Any]:
    events = record.get("events", [])
    if not events:
        raise ValueError(f"Record has no events: {record.get('id')}")
    return events[0]


def get_target_times_from_event(event: Dict[str, Any], record: Dict[str, Any]) -> Tuple[float, float]:
    start = safe_float(event.get("start", 0.0), 0.0)
    end = safe_float(event.get("end", 0.0), 0.0)

    if end <= start:
        end = safe_float(record.get("final_audio_duration", 0.0), 0.0)

    if end <= start and "audio_path" in record:
        try:
            y, sr = load_wav_mono(Path(record["audio_path"]))
            end = len(y) / sr
        except Exception:
            pass

    return start, end


def build_target_text_from_output(
    utterance: str,
    emotion: str,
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
        f'[emotion] {emotion}.'
    )


def build_minimal_event(
    event: Dict[str, Any],
    candidates: Dict[str, str],
    validation: Dict[str, Any],
    final_consistency: str,
    best_output: str,
    validated_target_text: Optional[str],
) -> Dict[str, Any]:
    keep = {
        "type": event.get("type", "speech_emotion"),
        "dataset": event.get("dataset"),
        "split": event.get("split"),
        "id": event.get("id"),
        "index": event.get("index"),
        "dialogue_id": event.get("dialogue_id"),
        "utterance_id": event.get("utterance_id"),

        "speaker": event.get("speaker", "speaker1"),
        "speaker_name": event.get("speaker_name"),

        "utterance": event.get("utterance"),
        "emotion": event.get("emotion"),
        "sentiment": event.get("sentiment"),

        # Timeline relative to record["audio_path"].
        "start": event.get("start", 0.0),
        "end": event.get("end"),
        "speech_timestamps_final": event.get("speech_timestamps_final"),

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
# Per-record processing
# ============================================================

def process_record(
    record: Dict[str, Any],
    llm_model,
    llm_tokenizer,
    create_target_for_partially_consistent: bool = True,
) -> Dict[str, Any]:
    event = get_main_event(record)

    audio_path = Path(record["audio_path"])
    if not audio_path.exists():
        raise FileNotFoundError(f"Missing audio_path: {audio_path}")

    utterance = str(event.get("utterance", "")).strip()
    emotion = str(event.get("emotion", "")).strip()
    speaker = str(event.get("speaker", "speaker1")).strip() or "speaker1"

    start, end = get_target_times_from_event(event, record)

    # Regenerate low-level features from the final cropped/rebuilt audio.
    acoustic_features, acoustic_summary = extract_low_level_features(audio_path)

    # Reuse thinker. Raw thinker is used internally only.
    flamingo_thinker_cleaned, flamingo_thinker_raw = get_existing_thinker_outputs(event)

    # New thinker + low-level acoustic candidate.
    thinker_fusion_prompt = make_concrete_output_prompt(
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
        emotion=emotion,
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
        validated_target_text = build_target_text_from_output(
            utterance=utterance,
            emotion=emotion,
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
    )

    # Minimal record-level output. Nothing is copied wholesale from the old record.
    enriched = {
        "id": record.get("id"),
        "dataset": record.get("dataset"),
        "split": record.get("split"),
        "num_segments": record.get("num_segments"),
        "audio_path": record.get("audio_path"),
        "original_audio_path": record.get("original_audio_path"),
        "events": [minimal_event],

        # Optional comparison field.
        "original_target_text": record.get("target_text"),

        # Final training target.
        "validated_target_text": validated_target_text,
        "final_target_text": validated_target_text,
        "has_validated_target": validated_target_text is not None,

        # Compact record-level validation summary.
        "final_consistency": final_consistency,
        "best_tone_source": validation["best_candidate_name"],
        "merge_sources": validation["merge_sources"],
        "best_tone_output": best_output,
        "candidate_judgments": validation["candidate_judgments"],
        "validator_reason": validation["reason"],
    }

    return {k: v for k, v in enriched.items() if v is not None}


# ============================================================
# Main runner
# ============================================================

def run_followup_processing(
    input_jsonl: Path,
    output_jsonl: Path,
    failed_jsonl: Optional[Path] = None,
    llm_model_id: str = DEFAULT_LLM_MODEL_ID,
    max_samples: Optional[int] = None,
    resume: bool = True,
    create_target_for_partially_consistent: bool = True,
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
        "merged": 0,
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
            )

            append_jsonl(output_jsonl, enriched)

            consistency = enriched.get("final_consistency", "non_consistent")
            if consistency in stats:
                stats[consistency] += 1
            else:
                stats["non_consistent"] += 1

            if enriched.get("best_tone_source") == "merged":
                stats["merged"] += 1

            if enriched.get("has_validated_target"):
                stats["validated_target_created"] += 1

            stats["processed"] += 1

            if stats["processed"] % 10 == 0:
                print(
                    f"[OK] processed={stats['processed']} "
                    f"consistent={stats['consistent']} "
                    f"partial={stats['partially_consistent']} "
                    f"non={stats['non_consistent']} "
                    f"merged={stats['merged']} "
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

    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    failed_jsonl = Path(args.failed_jsonl) if args.failed_jsonl is not None else None

    run_followup_processing(
        input_jsonl=Path(args.input_jsonl),
        output_jsonl=Path(args.output_jsonl),
        failed_jsonl=failed_jsonl,
        llm_model_id=args.llm_model_id,
        max_samples=args.max_samples,
        resume=not args.no_resume,
        create_target_for_partially_consistent=not args.only_fully_consistent_targets,
    )