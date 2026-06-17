# from pathlib import Path
# import json
# import re
# import math
# import tempfile

# import numpy as np
# import soundfile as sf
# import torch
# import parselmouth

# from transformers import AutoProcessor, AutoTokenizer, AutoModelForCausalLM


# # =========================
# # Generic helpers
# # =========================

# def make_safe_id(x: str) -> str:
#     x = str(x)
#     x = Path(x).stem
#     x = re.sub(r"[^a-zA-Z0-9_\-]+", "_", x)
#     return x


# def load_wav_mono(wav_path: Path):
#     """
#     Load audio as mono float32 using soundfile.
#     Keeps the original sampling rate.
#     """
#     wav_path = Path(wav_path)

#     y, sr = sf.read(str(wav_path), dtype="float32", always_2d=False)

#     if y is None:
#         return np.asarray([], dtype=np.float32), 0

#     y = np.asarray(y, dtype=np.float32)

#     # soundfile returns shape [num_samples, num_channels] for multi-channel audio
#     if y.ndim == 2:
#         y = np.mean(y, axis=1)

#     # safety against NaN/Inf
#     y = np.nan_to_num(y, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

#     return y, int(sr)


# def write_temp_wav(y, sr: int) -> Path:
#     """
#     Write a temporary mono WAV file and return its path.
#     The caller is responsible for deleting it.
#     """
#     y = np.asarray(y, dtype=np.float32)
#     y = np.nan_to_num(y, nan=0.0, posinf=0.0, neginf=0.0)

#     tmp = tempfile.NamedTemporaryFile(
#         suffix=".wav",
#         delete=False,
#     )
#     tmp_path = Path(tmp.name)
#     tmp.close()

#     sf.write(str(tmp_path), y, int(sr))
#     return tmp_path

# def strip_tone_prefix(tone: str) -> str:
#     tone = re.sub(r"^\[tone\]\s*:?", "", str(tone), flags=re.IGNORECASE).strip()
#     tone = re.sub(r"^tone\s*:?", "", tone, flags=re.IGNORECASE).strip()
#     return tone


# def safe_float(x, default=0.0):
#     try:
#         if x is None:
#             return default
#         x = float(x)
#         if math.isnan(x) or math.isinf(x):
#             return default
#         return x
#     except Exception:
#         return default


# def amp_to_db(x, eps: float = 1e-10):
#     return 20.0 * np.log10(max(float(x), eps))


# def is_bad_emotion_label(label: str) -> bool:
#     if label is None:
#         return True

#     x = str(label).strip().lower()
#     bad = {
#         "",
#         "xxx",
#         "unknown",
#         "unk",
#         "oth",
#         "other",
#         "undefined",
#         "und",
#         "nan",
#         "none",
#     }
#     return x in bad


# def normalize_text(text: str) -> str:
#     text = str(text).lower()
#     text = re.sub(r"[^a-z0-9\s']", " ", text)
#     text = re.sub(r"\s+", " ", text).strip()
#     return text


# def tokenize_text(text: str):
#     text = normalize_text(text)
#     return [] if not text else text.split()


# def merge_intervals(intervals, gap_sec=0.10):
#     if len(intervals) == 0:
#         return []

#     intervals = sorted(intervals, key=lambda x: x["start"])
#     merged = [dict(intervals[0])]

#     for seg in intervals[1:]:
#         prev = merged[-1]
#         if seg["start"] - prev["end"] <= gap_sec:
#             prev["end"] = max(prev["end"], seg["end"])
#             prev.setdefault("merged_from", []).append({
#                 "start": seg["start"],
#                 "end": seg["end"],
#             })
#         else:
#             merged.append(dict(seg))

#     return merged


# def interval_overlap(a_start, a_end, b_start, b_end):
#     return max(0.0, min(a_end, b_end) - max(a_start, b_start))


# def interval_duration(intervals):
#     return round(sum(max(0.0, x["end"] - x["start"]) for x in intervals), 3)


# def pad_word_intervals(word_intervals, audio_duration, left_pad_sec=0.01, right_pad_sec=0.03):
#     """
#     Pads word-level alignment spans slightly to avoid cutting phoneme boundaries.
#     """
#     padded = []

#     for w in word_intervals:
#         start = max(0.0, safe_float(w.get("start"), 0.0) - left_pad_sec)
#         end = min(audio_duration, safe_float(w.get("end"), 0.0) + right_pad_sec)

#         if end <= start:
#             continue

#         padded.append({
#             "word": w.get("word", ""),
#             "start": round(start, 3),
#             "end": round(end, 3),
#         })

#     return padded



# # =========================
# # Parselmouth features
# # =========================

# def summarize_level(value, low_thr, high_thr, low_text, mid_text, high_text):
#     if value < low_thr:
#         return low_text
#     if value > high_thr:
#         return high_text
#     return mid_text


# def extract_parselmouth_features(
#     wav_path: Path,
#     pitch_floor: float = 75.0,
#     pitch_ceiling: float = 500.0,
# ):
#     snd = parselmouth.Sound(str(wav_path))
#     duration = safe_float(snd.get_total_duration(), 0.0)

#     pitch = snd.to_pitch(
#         pitch_floor=pitch_floor,
#         pitch_ceiling=pitch_ceiling,
#     )
#     pitch_values = pitch.selected_array["frequency"]
#     pitch_values = pitch_values[pitch_values > 0]

#     if len(pitch_values) > 0:
#         pitch_mean = safe_float(np.mean(pitch_values), 0.0)
#         pitch_std = safe_float(np.std(pitch_values), 0.0)
#         pitch_min = safe_float(np.min(pitch_values), 0.0)
#         pitch_max = safe_float(np.max(pitch_values), 0.0)
#         pitch_range = pitch_max - pitch_min
#     else:
#         pitch_mean = pitch_std = pitch_min = pitch_max = pitch_range = 0.0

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

#     try:
#         point_process = parselmouth.praat.call(
#             snd, "To PointProcess (periodic, cc)", pitch_floor, pitch_ceiling
#         )
#         jitter_local = safe_float(
#             parselmouth.praat.call(
#                 point_process,
#                 "Get jitter (local)",
#                 0, 0, pitch_floor, pitch_ceiling, 1.3
#             ),
#             0.0,
#         )
#         shimmer_local = safe_float(
#             parselmouth.praat.call(
#                 [snd, point_process],
#                 "Get shimmer (local)",
#                 0, 0, pitch_floor, pitch_ceiling, 1.3, 1.6
#             ),
#             0.0,
#         )
#     except Exception:
#         jitter_local = 0.0
#         shimmer_local = 0.0

#     try:
#         harmonicity = snd.to_harmonicity_cc()
#         hnr_mean = safe_float(parselmouth.praat.call(harmonicity, "Get mean", 0, 0), 0.0)
#     except Exception:
#         hnr_mean = 0.0

#     features = {
#         "duration_sec": round(duration, 3),
#         "pitch_mean_hz": round(pitch_mean, 3),
#         "pitch_std_hz": round(pitch_std, 3),
#         "pitch_min_hz": round(pitch_min, 3),
#         "pitch_max_hz": round(pitch_max, 3),
#         "pitch_range_hz": round(pitch_range, 3),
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

#     if pitch_mean > 0:
#         summary_parts.append(
#             f"average pitch {pitch_mean:.1f} Hz with variation {pitch_std:.1f} Hz and range {pitch_range:.1f} Hz"
#         )
#         summary_parts.append(
#             summarize_level(
#                 pitch_range,
#                 40.0,
#                 120.0,
#                 "relatively narrow pitch range",
#                 "moderate pitch variation",
#                 "wide pitch variation",
#             )
#         )
#     else:
#         summary_parts.append("pitch could not be reliably estimated")

#     if intensity_mean > 0:
#         summary_parts.append(
#             f"average intensity {intensity_mean:.1f} dB with variation {intensity_std:.1f} dB"
#         )
#         summary_parts.append(
#             summarize_level(
#                 intensity_range,
#                 8.0,
#                 20.0,
#                 "fairly steady loudness",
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
#             "stable phonation",
#             "some irregular pitch perturbation",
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
#             "rather noisy or breathy voice quality",
#             "moderately clear voice quality",
#             "clear harmonic voice quality",
#         )
#     )

#     acoustic_summary = "; ".join(summary_parts)
#     return features, acoustic_summary



# def extract_parselmouth_features_by_thirds(
#     wav_path: Path,
#     n_parts: int = 3,
#     pitch_floor: float = 75.0,
#     pitch_ceiling: float = 500.0,
# ):
#     """
#     Extract Parselmouth low-level acoustic features separately for each
#     temporal third of the final cleaned audio.

#     This intentionally does NOT use Flamingo or any audio-language model.
#     The acoustic-tone LLM later sees only these low-level features and the
#     compact temporal summary derived from them.
#     """
#     y, sr = load_wav_mono(wav_path)
#     duration = len(y) / sr if sr > 0 else 0.0

#     if duration <= 0 or len(y) == 0:
#         return {
#             "mode": "temporal_thirds",
#             "num_parts": n_parts,
#             "duration_sec": 0.0,
#             "valid": False,
#             "reason": "empty_audio",
#             "parts": [],
#         }, "acoustic features unavailable because the audio is empty"

#     parts = []
#     default_names = ["first_third", "middle_third", "final_third"]

#     for i in range(n_parts):
#         start_sample = int(round(i * len(y) / n_parts))
#         end_sample = int(round((i + 1) * len(y) / n_parts))

#         part_name = default_names[i] if n_parts == 3 and i < 3 else f"part_{i + 1}"
#         part_start_sec = start_sample / sr
#         part_end_sec = end_sample / sr

#         if end_sample <= start_sample:
#             parts.append({
#                 "part_index": i,
#                 "part_name": part_name,
#                 "relative_start_sec": round(part_start_sec, 3),
#                 "relative_end_sec": round(part_end_sec, 3),
#                 "duration_sec": 0.0,
#                 "features": {},
#                 "summary": "features unavailable because this part is empty",
#                 "valid": False,
#             })
#             continue

#         part_y = y[start_sample:end_sample].astype(np.float32)
#         tmp_path = None

#         try:
#             tmp_path = write_temp_wav(part_y, sr)
#             feats, summary = extract_parselmouth_features(
#                 wav_path=tmp_path,
#                 pitch_floor=pitch_floor,
#                 pitch_ceiling=pitch_ceiling,
#             )

#             parts.append({
#                 "part_index": i,
#                 "part_name": part_name,
#                 "relative_start_sec": round(part_start_sec, 3),
#                 "relative_end_sec": round(part_end_sec, 3),
#                 "duration_sec": round(part_end_sec - part_start_sec, 3),
#                 "features": feats,
#                 "summary": summary,
#                 "valid": True,
#             })

#         except Exception as ex:
#             parts.append({
#                 "part_index": i,
#                 "part_name": part_name,
#                 "relative_start_sec": round(part_start_sec, 3),
#                 "relative_end_sec": round(part_end_sec, 3),
#                 "duration_sec": round(part_end_sec - part_start_sec, 3),
#                 "features": {},
#                 "summary": "features unavailable",
#                 "valid": False,
#                 "error": str(ex),
#             })

#         finally:
#             if tmp_path is not None and tmp_path.exists():
#                 tmp_path.unlink(missing_ok=True)

#     acoustic_features = {
#         "mode": "temporal_thirds",
#         "num_parts": n_parts,
#         "duration_sec": round(duration, 3),
#         "valid": any(p.get("valid", False) for p in parts),
#         "parts": parts,
#     }

#     acoustic_summary = build_temporal_acoustic_summary(acoustic_features)
#     return acoustic_features, acoustic_summary


# def _trend_word(delta: float, threshold: float, up_word: str, down_word: str, stable_word: str):
#     if abs(delta) < threshold:
#         return stable_word
#     return up_word if delta > 0 else down_word


# def _fmt_feature_value(feats: dict, key: str, unit: str = "", decimals: int = 2, missing: str = "NA"):
#     value = feats.get(key, None)
#     try:
#         if value is None:
#             return missing
#         value = float(value)
#         if math.isnan(value) or math.isinf(value):
#             return missing
#         if decimals == 0:
#             text = f"{value:.0f}"
#         else:
#             text = f"{value:.{decimals}f}"
#         return f"{text}{unit}"
#     except Exception:
#         return missing


# def _format_part_feature_values(feats: dict):
#     """
#     Create a compact numeric feature string for one temporal third.
#     This is the only acoustic evidence passed to Qwen for acoustic_tone.
#     """
#     if not isinstance(feats, dict) or not feats:
#         return "numeric features unavailable"

#     return (
#         f"duration={_fmt_feature_value(feats, 'duration_sec', 's', 2)}, "
#         f"pitch_mean={_fmt_feature_value(feats, 'pitch_mean_hz', ' Hz', 1)}, "
#         f"pitch_std={_fmt_feature_value(feats, 'pitch_std_hz', ' Hz', 1)}, "
#         f"pitch_min={_fmt_feature_value(feats, 'pitch_min_hz', ' Hz', 1)}, "
#         f"pitch_max={_fmt_feature_value(feats, 'pitch_max_hz', ' Hz', 1)}, "
#         f"pitch_range={_fmt_feature_value(feats, 'pitch_range_hz', ' Hz', 1)}, "
#         f"intensity_mean={_fmt_feature_value(feats, 'intensity_mean_db', ' dB', 1)}, "
#         f"intensity_std={_fmt_feature_value(feats, 'intensity_std_db', ' dB', 1)}, "
#         f"intensity_min={_fmt_feature_value(feats, 'intensity_min_db', ' dB', 1)}, "
#         f"intensity_max={_fmt_feature_value(feats, 'intensity_max_db', ' dB', 1)}, "
#         f"intensity_range={_fmt_feature_value(feats, 'intensity_range_db', ' dB', 1)}, "
#         f"jitter_local={_fmt_feature_value(feats, 'jitter_local', '', 5)}, "
#         f"shimmer_local={_fmt_feature_value(feats, 'shimmer_local', '', 5)}, "
#         f"hnr_mean={_fmt_feature_value(feats, 'hnr_mean_db', ' dB', 1)}"
#     )


# def _numeric_delta_line(first_name: str, first_feats: dict, last_name: str, last_feats: dict):
#     """
#     Add explicit numeric first-to-final deltas so Qwen can reason from the
#     summary alone without receiving the raw acoustic_features JSON.
#     """
#     keys = [
#         ("pitch_mean_hz", "pitch_mean", " Hz", 1),
#         ("pitch_range_hz", "pitch_range", " Hz", 1),
#         ("intensity_mean_db", "intensity_mean", " dB", 1),
#         ("intensity_range_db", "intensity_range", " dB", 1),
#         ("jitter_local", "jitter_local", "", 5),
#         ("shimmer_local", "shimmer_local", "", 5),
#         ("hnr_mean_db", "hnr_mean", " dB", 1),
#     ]

#     deltas = []
#     for key, label, unit, decimals in keys:
#         a = safe_float(first_feats.get(key), 0.0)
#         b = safe_float(last_feats.get(key), 0.0)
#         if a == 0.0 and b == 0.0:
#             continue
#         delta = b - a
#         sign = "+" if delta >= 0 else ""
#         deltas.append(f"{label}_delta={sign}{delta:.{decimals}f}{unit}")

#     if not deltas:
#         return "Numeric first-to-final deltas unavailable."

#     return f"Numeric change from {first_name} to {last_name}: " + ", ".join(deltas)


# def build_temporal_acoustic_summary(acoustic_features: dict):
#     """
#     Convert the per-third acoustic feature dictionary into a compact text
#     summary for the LLM.

#     Important: this summary now includes the numeric values from each third.
#     Therefore Qwen no longer needs to receive the full acoustic_features JSON
#     again when generating acoustic_tone.
#     """
#     parts = acoustic_features.get("parts", [])
#     if not parts:
#         return "acoustic features unavailable"

#     lines = []
#     valid_parts = []

#     total_duration = safe_float(acoustic_features.get("duration_sec"), 0.0)
#     n_parts = acoustic_features.get("num_parts", len(parts))
#     lines.append(
#         f"Temporal low-level acoustic features over {n_parts} parts; "
#         f"total_duration={total_duration:.2f}s."
#     )

#     for p in parts:
#         name = p.get("part_name", f"part_{p.get('part_index', 0) + 1}")
#         start = safe_float(p.get("relative_start_sec"), 0.0)
#         end = safe_float(p.get("relative_end_sec"), 0.0)
#         summary = str(p.get("summary", "features unavailable"))
#         feats = p.get("features", {})
#         numeric_values = _format_part_feature_values(feats)

#         lines.append(
#             f"{name} ({start:.2f}-{end:.2f}s): "
#             f"{numeric_values}. Interpretation: {summary}."
#         )

#         if isinstance(feats, dict) and feats:
#             valid_parts.append((name, feats))

#     if len(valid_parts) >= 2:
#         first_name, first_feats = valid_parts[0]
#         last_name, last_feats = valid_parts[-1]

#         first_pitch = safe_float(first_feats.get("pitch_mean_hz"), 0.0)
#         last_pitch = safe_float(last_feats.get("pitch_mean_hz"), 0.0)
#         first_intensity = safe_float(first_feats.get("intensity_mean_db"), 0.0)
#         last_intensity = safe_float(last_feats.get("intensity_mean_db"), 0.0)
#         first_jitter = safe_float(first_feats.get("jitter_local"), 0.0)
#         last_jitter = safe_float(last_feats.get("jitter_local"), 0.0)
#         first_shimmer = safe_float(first_feats.get("shimmer_local"), 0.0)
#         last_shimmer = safe_float(last_feats.get("shimmer_local"), 0.0)
#         first_hnr = safe_float(first_feats.get("hnr_mean_db"), 0.0)
#         last_hnr = safe_float(last_feats.get("hnr_mean_db"), 0.0)

#         trends = []
#         if first_pitch > 0 and last_pitch > 0:
#             trends.append(_trend_word(
#                 last_pitch - first_pitch,
#                 20.0,
#                 "pitch rises toward the end",
#                 "pitch falls toward the end",
#                 "pitch stays relatively steady",
#             ))

#         if first_intensity > 0 and last_intensity > 0:
#             trends.append(_trend_word(
#                 last_intensity - first_intensity,
#                 3.0,
#                 "loudness increases toward the end",
#                 "loudness decreases toward the end",
#                 "loudness stays relatively steady",
#             ))

#         if first_jitter > 0 and last_jitter > 0:
#             trends.append(_trend_word(
#                 last_jitter - first_jitter,
#                 0.01,
#                 "pitch perturbation increases",
#                 "pitch perturbation decreases",
#                 "pitch perturbation stays relatively steady",
#             ))

#         if first_shimmer > 0 and last_shimmer > 0:
#             trends.append(_trend_word(
#                 last_shimmer - first_shimmer,
#                 0.03,
#                 "amplitude instability increases",
#                 "amplitude instability decreases",
#                 "amplitude instability stays relatively steady",
#             ))

#         # if first_hnr > 0 and last_hnr > 0:
#         #     trends.append(_trend_word(
#         #         last_hnr - first_hnr,
#         #         3.0,
#         #         "voice becomes more harmonic/clearer",
#         #         "voice becomes noisier or breathier",
#         #         "harmonic clarity stays relatively steady",
#         #     ))

#         lines.append(_numeric_delta_line(first_name, first_feats, last_name, last_feats))

#         if trends:
#             lines.append(
#                 "Interpreted temporal trend from first valid third to final valid third: "
#                 + "; ".join(trends)
#                 + "."
#             )

#     return "\n".join(lines)


# # =========================
# # Flamingo Next Think
# # =========================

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


# def extract_final_answer(text: str) -> str:
#     text = text.strip()

#     text = re.sub(
#         r"<think>.*?</think>",
#         "",
#         text,
#         flags=re.DOTALL,
#     ).strip()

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


# def clean_tone_description(text: str) -> str:
#     text = extract_final_answer(text)

#     text = re.sub(r"^\[tone\]\s*:?", "", text, flags=re.IGNORECASE).strip()
#     text = re.sub(r"^tone\s*:?", "", text, flags=re.IGNORECASE).strip()

#     text = re.sub(
#         r"from\s*<\|?[\d.]+\|?>s?\s*to\s*<\|?[\d.]+\|?>s?",
#         "",
#         text,
#     )
#     text = re.sub(r"<\|[\d.]+\|>s?", "", text)

#     text = text.strip(" .,\n\t")

#     if not text:
#         text = "unclear vocal tone"

#     return text


# @torch.inference_mode()
# def generate_flamingo_tone(
#     audio_path: Path,
#     model,
#     processor,
#     max_new_tokens: int = 4096,
# ):
#     prompt = (
#         "Reason step by step with timestamps before answering. "
#         "Listen to the speech and extract the spoken words and vocal tone. "
#         "Do not infer the emotion label. "
#         "For the tone be descreptive, mention emotional cues such as pitch, loudness, speaking rate, pauses, tension, laughter, pace, delivery,"
#         "sighing, uncertainty, crying, shouting, whispering, or breathiness if audible. "
#         "Be descriptive but do not add details not supported by the audio. "
#         # "Final answer after thinking must be one phrase in the format "
#         # "[tone]: description."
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
#         repetition_penalty=1.2,
#     )

#     prompt_len = batch["input_ids"].shape[1]
#     completion = generated[:, prompt_len:]

#     output = processor.batch_decode(
#         completion,
#         skip_special_tokens=True,
#         clean_up_tokenization_spaces=False,
#     )[0]

#     tone = clean_tone_description(output)
#     return tone, output


# # =========================
# # Qwen tone extractor
# # =========================

# def load_tone_extractor_llm(
#     model_id: str = "Qwen/Qwen3-14B",
#     dtype=torch.bfloat16,
# ):
#     tokenizer = AutoTokenizer.from_pretrained(model_id)

#     model_llm = AutoModelForCausalLM.from_pretrained(
#         model_id,
#         torch_dtype=dtype,
#         device_map="cuda" if torch.cuda.is_available() else "auto",
#     ).eval()

#     return model_llm, tokenizer


# def _extract_first_json_object(text: str):
#     """
#     Extract the first valid JSON object from a model output.
#     Handles outputs with extra text, markdown fences, or Qwen thinking text.
#     """
#     text = str(text or "").strip()

#     text = re.sub(r"^```(?:json)?", "", text.strip(), flags=re.IGNORECASE).strip()
#     text = re.sub(r"```$", "", text.strip()).strip()

#     decoder = json.JSONDecoder()

#     for i, ch in enumerate(text):
#         if ch != "{":
#             continue
#         try:
#             obj, _ = decoder.raw_decode(text[i:])
#             if isinstance(obj, dict):
#                 return obj
#         except json.JSONDecodeError:
#             continue

#     return None


# def _normalize_extracted_field(x) -> str:
#     if x is None:
#         return ""
#     x = str(x).strip()
#     x = re.sub(r"\s+", " ", x)
#     return x.strip()


# def is_wrong_tone_output(tone: str) -> bool:
#     """
#     True only when the Qwen extractor explicitly outputs wrong tone.
#     This is intentionally strict so normal descriptions containing the words
#     wrong/tone are not skipped accidentally.
#     """
#     x = strip_tone_prefix(str(tone or "")).strip().lower()
#     x = re.sub(r"[\s\.!,;:]+$", "", x).strip()
#     return x == "wrong tone"


# @torch.inference_mode()
# def extract_speech_tone_from_flamingo_raw_with_qwen(
#     flamingo_raw: str,
#     emotion: str,
#     model,
#     tokenizer,
#     max_new_tokens: int = 256,
# ):
#     flamingo_raw = str(flamingo_raw or "").strip()
#     emotion = str(emotion or "").strip()

#     if not flamingo_raw:
#         return {
#             "speech": "",
#             "tone": "",
#             "ok": False,
#             "reason": "empty_flamingo_raw",
#             "qwen_raw": "",
#         }

#     system_prompt = (
#         "You are an affective and emotionally aware extraction model. "
#         "Do not invent missing tone or speech."
#     )

#     user_prompt = f"""
# Extract the spoken speech and vocal tone from below.

# Return ONLY valid JSON with exactly these keys:
# {{
#   "speech": "...",
#   "tone": "..."
# }}

# Rules:
# - Use the full text, including any <think> trace and final answer.
# - The speech is the transcript/spoken words if present.
# - The speech is usually scattered in segments between quotation marks; concatenate quoted speech spans without repetition.
# - Extract the tone from the full text.
# - Be descriptive, but without unnecessary explaination or preamble, focus on the tone descreption. Mention all emotional/acoustic cues, including pitch, loudness, pace, pauses, tension, laughter, sighing, crying, shouting, whispering, breathiness, or uncertainty if present.
# - Do not add details not supported by the text.
# - The extracted tone should be consistent with the given emotion, but not necessarily identical.
# - If the tone is clearly inconsistent with the given emotion, output "wrong tone" as the tone.

# Emotion:
# {emotion}

# Text:
# {flamingo_raw}
# """.strip()

#     messages = [
#         {"role": "system", "content": system_prompt},
#         {"role": "user", "content": user_prompt},
#     ]

#     # Qwen3 supports enable_thinking=True in recent Transformers versions.
#     # The fallback keeps the script compatible with older tokenizer wrappers.
#     try:
#         text = tokenizer.apply_chat_template(
#             messages,
#             tokenize=False,
#             add_generation_prompt=True,
#             enable_thinking=True,
#         )
#     except TypeError:
#         text = tokenizer.apply_chat_template(
#             messages,
#             tokenize=False,
#             add_generation_prompt=True,
#         )

#     model_inputs = tokenizer(
#         [text],
#         return_tensors="pt",
#     )

#     model_inputs = {
#         k: v.to(model.device)
#         for k, v in model_inputs.items()
#     }

#     generated_ids = model.generate(
#         **model_inputs,
#         max_new_tokens=max_new_tokens,
#         do_sample=True,
#         temperature=0.6,
#         top_p=0.95,
#         top_k=20,
#     )

#     completion_ids = [
#         output_ids[len(input_ids):]
#         for input_ids, output_ids in zip(model_inputs["input_ids"], generated_ids)
#     ]

#     qwen_raw = tokenizer.batch_decode(
#         completion_ids,
#         skip_special_tokens=True,
#         clean_up_tokenization_spaces=False,
#     )[0].strip()

#     obj = _extract_first_json_object(qwen_raw)

#     if not isinstance(obj, dict):
#         return {
#             "speech": "",
#             "tone": "",
#             "ok": False,
#             "reason": "qwen_output_not_valid_json",
#             "qwen_raw": qwen_raw,
#         }

#     speech = _normalize_extracted_field(obj.get("speech", ""))
#     tone = _normalize_extracted_field(obj.get("tone", ""))

#     return {
#         "speech": speech,
#         "tone": tone,
#         "ok": True,
#         "reason": "ok",
#         "qwen_raw": qwen_raw,
#     }


# @torch.inference_mode()
# def extract_acoustic_tone_from_low_level_features(
#     acoustic_summary: str,
#     model_llm,
#     tokenizer,
#     max_new_tokens: int = 4000,
# ):
#     """
#     Generate the final acoustic tone using ONLY low-level acoustic features.

#     Inputs intentionally excluded:
#     - Flamingo raw output
#     - Flamingo tone
#     - emotion label
#     - utterance text

#     This prevents the tone description from being contaminated by semantic or
#     emotion-label priors. The LLM is used only to verbalize the low-level
#     temporal acoustic evidence.
#     """
#     prompt = f"""
# You are an acoustic tone verbalizer.

# Your task is to write the speaker's vocal tone using the low-level acoustic features descreption extracted from the cleaned audio.
# The features are extracted separately for the first, middle, and final third of the audio.

# Rules:
# - Do not infer the emotion label.
# - Focus on vocal delivery and prosody: pitch level/variation, loudness/energy, loudness variation, steadiness, perturbation, shimmer, jitter, harmonicity/noisiness, breathiness/noisy quality if supported, and temporal changes across thirds.
# - Mention temporal changes only if supported by the thirds, such as rising/falling pitch, increasing/decreasing loudness, growing instability, or becoming noisier/clearer.
# - Sumamrize the tone into one coherent sentence.
# - The final output should follow this format: [tone] descreption

# Temporal acoustic summary:
# {acoustic_summary}

# Output:
# """.strip()
#     # messages = [{"role": "user", "content": prompt}]

#     # try:
#     #     formatted_prompt = tokenizer.apply_chat_template(
#     #         messages,
#     #         tokenize=False,
#     #         add_generation_prompt=True,
#     #         enable_thinking=True,
#     #     )
#     # except TypeError:
#     #     formatted_prompt = tokenizer.apply_chat_template(
#     #         messages,
#     #         tokenize=False,
#     #         add_generation_prompt=True,
#     #     )

#     # inputs = tokenizer(
#     #     formatted_prompt,
#     #     return_tensors="pt",
#     # ).to(model_llm.device)

#     # output = model_llm.generate(
#     #     **inputs,
#     #     max_new_tokens=max_new_tokens,
#     #     do_sample=False,
#     # )

#     # completion = output[:, inputs["input_ids"].shape[1]:]
#     # decoded = tokenizer.decode(
#     #     completion[0],
#     #     skip_special_tokens=True,
#     #     clean_up_tokenization_spaces=False,
#     # ).strip()

#     # tone = clean_tone_description(decoded)
#     tone = acoustic_summary
#     decoded = acoustic_summary
#     return tone, decoded


# # =========================
# # Target formatting
# # =========================

# def build_target_text(event, timestamp_mode: str = "final_audio"):
#     tone = strip_tone_prefix(event["tone"])

#     if timestamp_mode == "original_window_audio":
#         start = event["speech_start_window_audio"]
#         end = event["speech_end_window_audio"]
#     else:
#         start = event["speech_start_final_audio"]
#         end = event["speech_end_final_audio"]

#     text = (
#         f'[speech] <{event["speaker"]}>: "{event["utterance"]}" '
#         f'from <|{start:.2f}|>s to <|{end:.2f}|>s, '
#         f'[tone] {tone}, '
#         f'[emotion] {event["emotion"]}.'
#     )

#     return text



# # =========================
# # Main tone annotation pipeline
# # =========================

# def read_jsonl(path: Path):
#     rows = []
#     if path is None or not Path(path).exists():
#         return rows
#     with Path(path).open("r", encoding="utf-8") as f:
#         for line in f:
#             line = line.strip()
#             if not line:
#                 continue
#             rows.append(json.loads(line))
#     return rows


# def load_jsonl_by_id(path: Path):
#     out = {}
#     for row in read_jsonl(path):
#         row_id = row.get("id")
#         if row_id is not None:
#             out[str(row_id)] = row
#     return out


# def ensure_event_from_record(record: dict):
#     """
#     Prefer the full event written by script 1. This fallback is only here so the
#     tone script can still run on older/minimal records if needed.
#     """
#     event = dict(record.get("event") or {})
#     if event:
#         return event

#     sample_id = record.get("id", "")
#     return {
#         "type": "speech_emotion",
#         "dataset": record.get("dataset", "IEMOCAP"),
#         "split": record.get("split", "all"),
#         "id": sample_id,
#         "speaker": record.get("speaker", "speaker1"),
#         "speaker_code": record.get("speaker_code", ""),
#         "utterance": record.get("utterance", ""),
#         "emotion": record.get("emotion", ""),
#         "tone": "[tone]: pending tone annotation",
#         "speech_start_final_audio": record.get("speech_start_final_audio", 0.0),
#         "speech_end_final_audio": record.get("speech_end_final_audio", record.get("duration", 0.0)),
#         "speech_start_window_audio": record.get("speech_start_window_audio", 0.0),
#         "speech_end_window_audio": record.get("speech_end_window_audio", record.get("duration", 0.0)),
#         "cleaning_mode": record.get("cleaning_mode", "unknown"),
#         "trimmed_wav": record.get("audio_path", ""),
#         "window_audio_path": record.get("window_audio_path", ""),
#     }


# def annotate_iemocap_tones(
#     audio_ready_jsonl: Path,
#     output_root: Path,
#     split: str = "all",
#     audio_debug_jsonl: Path | None = None,
#     max_samples: int | None = None,

#     # Flamingo tone description
#     use_flamingo: bool = True,
#     flamingo_model_id: str = "nvidia/audio-flamingo-next-think-hf",
#     generate_source_window_flamingo_audit: bool = True,

#     # Qwen extraction from Flamingo + acoustic verbalization
#     use_tone_extractor_llm: bool = True,
#     tone_extractor_model_id: str = "Qwen/Qwen3-14B",
#     qwen_max_new_tokens: int = 512,

#     # output names
#     final_jsonl_name: str | None = None,
#     final_debug_jsonl_name: str | None = None,
#     wrong_tone_jsonl_name: str | None = None,
# ):
#     """
#     Script 2 responsibility only:
#     - read audio-ready records from script 1
#     - run Flamingo on the final cleaned audio
#     - offload Flamingo
#     - run Qwen to extract the final target-text tone
#     - compute/store the low-level acoustic tone field
#     - write the final training JSONL and tone/debug JSONLs
#     """
#     output_root.mkdir(parents=True, exist_ok=True)

#     if final_jsonl_name is None:
#         final_jsonl_name = f"iemocap_{split}_hybrid_pause_aware_audio_timeline.jsonl"
#     if final_debug_jsonl_name is None:
#         final_debug_jsonl_name = f"iemocap_{split}_hybrid_pause_aware_tone_debug.jsonl"
#     if wrong_tone_jsonl_name is None:
#         wrong_tone_jsonl_name = f"iemocap_{split}_hybrid_pause_aware_wrong_tone_skipped.jsonl"

#     output_jsonl = output_root / final_jsonl_name
#     output_debug_jsonl = output_root / final_debug_jsonl_name
#     output_wrong_tone_jsonl = output_root / wrong_tone_jsonl_name

#     records = read_jsonl(audio_ready_jsonl)
#     if max_samples is not None:
#         records = records[:max_samples]

#     if len(records) == 0:
#         print(f"[WARN] No audio-ready records found in: {audio_ready_jsonl}")
#         return

#     if audio_debug_jsonl is None:
#         guessed = Path(str(audio_ready_jsonl).replace("_audio_ready_for_tone.jsonl", "_audio_cleaning_debug.jsonl"))
#         audio_debug_jsonl = guessed if guessed.exists() else None

#     audio_debug_by_id = load_jsonl_by_id(audio_debug_jsonl) if audio_debug_jsonl else {}

#     stats = {
#         "num_input": len(records),
#         "num_flamingo_failed": 0,
#         "num_qwen_failed": 0,
#         "num_skipped_wrong_tone": 0,
#         "num_written": 0,
#     }

#     # ------------------------------------------------------------
#     # First pass: Flamingo only.
#     # ------------------------------------------------------------
#     if use_flamingo:
#         print("Loading Flamingo...")
#         flamingo_model, flamingo_processor = load_flamingo_next(model_id=flamingo_model_id)
#     else:
#         flamingo_model, flamingo_processor = None, None

#     pending_qwen_records = []

#     for i, record in enumerate(records):
#         sample_id = str(record.get("id", f"sample_{i}"))
#         event = ensure_event_from_record(record)
#         final_audio_path = Path(record.get("audio_path") or event.get("trimmed_wav") or "")
#         source_wav_path = Path(record.get("window_audio_path") or event.get("window_audio_path") or "")

#         if not final_audio_path.exists():
#             print(f"[SKIP] Missing final audio for tone annotation: {final_audio_path}")
#             continue

#         if use_flamingo:
#             try:
#                 tone_trimmed_flamingo, flamingo_raw_trimmed = generate_flamingo_tone(
#                     audio_path=final_audio_path,
#                     model=flamingo_model,
#                     processor=flamingo_processor,
#                 )
#                 tone_trimmed_flamingo = strip_tone_prefix(tone_trimmed_flamingo)
#             except Exception as ex:
#                 print(f"[WARN] Flamingo final-audio failed for {sample_id}: {ex}")
#                 stats["num_flamingo_failed"] += 1
#                 tone_trimmed_flamingo = "unclear vocal tone"
#                 flamingo_raw_trimmed = ""

#             if generate_source_window_flamingo_audit and source_wav_path.exists():
#                 try:
#                     tone_original_flamingo_cleaned, flamingo_raw_original = generate_flamingo_tone(
#                         audio_path=source_wav_path,
#                         model=flamingo_model,
#                         processor=flamingo_processor,
#                     )
#                     tone_original_flamingo_cleaned = strip_tone_prefix(tone_original_flamingo_cleaned)
#                 except Exception as ex:
#                     print(f"[WARN] Flamingo source/window-audio failed for {sample_id}: {ex}")
#                     tone_original_flamingo_cleaned = "not generated"
#                     flamingo_raw_original = ""
#             else:
#                 tone_original_flamingo_cleaned = "not generated"
#                 flamingo_raw_original = ""
#         else:
#             tone_trimmed_flamingo = strip_tone_prefix(event.get("tone", "unclear vocal tone"))
#             flamingo_raw_trimmed = ""
#             tone_original_flamingo_cleaned = "not generated"
#             flamingo_raw_original = ""

#         try:
#             acoustic_features, acoustic_summary = extract_parselmouth_features_by_thirds(final_audio_path)
#         except Exception as ex:
#             print(f"[WARN] Temporal Parselmouth feature extraction failed for {sample_id}: {ex}")
#             acoustic_features = {
#                 "mode": "temporal_thirds",
#                 "valid": False,
#                 "reason": "exception",
#                 "error": str(ex),
#                 "parts": [],
#             }
#             acoustic_summary = "acoustic features unavailable"

#         pending_qwen_records.append({
#             "record": record,
#             "event": event,
#             "sample_id": sample_id,
#             "final_audio_path": str(final_audio_path),
#             "source_wav_path": str(source_wav_path),
#             "flamingo_raw_trimmed": flamingo_raw_trimmed,
#             "tone_trimmed_flamingo": tone_trimmed_flamingo,
#             "flamingo_raw_original": flamingo_raw_original,
#             "tone_original_flamingo_cleaned": tone_original_flamingo_cleaned,
#             "acoustic_features": acoustic_features,
#             "acoustic_summary": acoustic_summary,
#         })

#         if (i + 1) % 25 == 0:
#             print(f"[OK] Flamingo processed {i + 1}/{len(records)} records")

#     if flamingo_model is not None:
#         print("Offloading Flamingo before loading Qwen...")
#         del flamingo_model
#         flamingo_model = None
#     if flamingo_processor is not None:
#         del flamingo_processor
#         flamingo_processor = None
#     if torch.cuda.is_available():
#         torch.cuda.empty_cache()
#         torch.cuda.ipc_collect()

#     # ------------------------------------------------------------
#     # Second pass: Qwen only.
#     # ------------------------------------------------------------
#     if use_tone_extractor_llm:
#         print("Loading Qwen tone extractor LLM...")
#         model_llm, tokenizer_llm = load_tone_extractor_llm(model_id=tone_extractor_model_id)
#     else:
#         model_llm, tokenizer_llm = None, None

#     with output_jsonl.open("w", encoding="utf-8") as f, \
#          output_debug_jsonl.open("w", encoding="utf-8") as fdebug, \
#          output_wrong_tone_jsonl.open("w", encoding="utf-8") as fwrong:
#         for pending in pending_qwen_records:
#             record = dict(pending["record"])
#             event = dict(pending["event"])
#             sample_id = pending["sample_id"]

#             if use_tone_extractor_llm:
#                 try:
#                     qwen_extraction = extract_speech_tone_from_flamingo_raw_with_qwen(
#                         flamingo_raw=pending["flamingo_raw_trimmed"],
#                         emotion=event.get("emotion", record.get("emotion", "")),
#                         model=model_llm,
#                         tokenizer=tokenizer_llm,
#                         max_new_tokens=qwen_max_new_tokens,
#                     )
#                 except Exception as ex:
#                     print(f"[WARN] Qwen Flamingo speech/tone extraction failed for {sample_id}: {ex}")
#                     stats["num_qwen_failed"] += 1
#                     qwen_extraction = {
#                         "speech": "",
#                         "tone": "",
#                         "ok": False,
#                         "reason": "exception",
#                         "error": str(ex),
#                         "qwen_raw": "",
#                     }
#             else:
#                 qwen_extraction = {
#                     "speech": "",
#                     "tone": "",
#                     "ok": False,
#                     "reason": "disabled",
#                     "qwen_raw": "",
#                 }

#             extracted_speech_from_flamingo = qwen_extraction.get("speech", "")
#             extracted_tone_from_flamingo = qwen_extraction.get("tone", "")

#             if is_wrong_tone_output(extracted_tone_from_flamingo):
#                 stats["num_skipped_wrong_tone"] += 1
#                 wrong_rec = {
#                     "id": sample_id,
#                     "dataset": record.get("dataset", "IEMOCAP"),
#                     "split": record.get("split", split),
#                     "session": event.get("session"),
#                     "dialogue_id": event.get("dialogue_id"),
#                     "utterance_id": event.get("utterance_id"),
#                     "utterance": event.get("utterance", record.get("utterance")),
#                     "emotion": event.get("emotion", record.get("emotion")),
#                     "audio_path": pending["final_audio_path"],
#                     "flamingo_raw_trimmed": pending.get("flamingo_raw_trimmed", ""),
#                     "qwen_speech_tone_extraction": qwen_extraction,
#                     "reason": "qwen_extracted_wrong_tone",
#                 }
#                 fwrong.write(json.dumps(wrong_rec, ensure_ascii=False) + "\n")
#                 continue

#             if qwen_extraction.get("ok") and extracted_tone_from_flamingo:
#                 final_tone = f"[tone]: {strip_tone_prefix(extracted_tone_from_flamingo)}"
#             elif pending.get("tone_trimmed_flamingo"):
#                 final_tone = f"[tone]: {strip_tone_prefix(pending['tone_trimmed_flamingo'])}"
#             else:
#                 final_tone = "[tone]: unclear vocal tone"

#             event["tone"] = final_tone
#             event["tone_annotation_status"] = "done"
#             event["tone_trimmed_flamingo"] = pending["tone_trimmed_flamingo"]
#             event["flamingo_raw_trimmed"] = pending["flamingo_raw_trimmed"]
#             event["tone_original_flamingo_cleaned"] = pending["tone_original_flamingo_cleaned"]
#             event["flamingo_raw_original"] = pending["flamingo_raw_original"]
#             event["tone_original_llm_extracted"] = "not generated"
#             event["parselmouth_features"] = pending["acoustic_features"]
#             event["parselmouth_acoustic_summary"] = pending["acoustic_summary"]
#             event["tone_llm_fused_with_acoustics"] = "not used"
#             event["llm_fused_raw"] = ""

#             event["text"] = build_target_text(event, timestamp_mode="final_audio")
#             if event.get("cleaning_mode") in {
#                 "continuous_crop",
#                 "annotation_fast_path_boundary_trimmed",
#             }:
#                 event["alternative_text_original_clip_timestamps"] = build_target_text(
#                     event,
#                     timestamp_mode="original_window_audio",
#                 )
#             else:
#                 event["alternative_text_original_clip_timestamps"] = None

#             if use_tone_extractor_llm:
#                 try:
#                     acoustic_tone, acoustic_tone_raw = extract_acoustic_tone_from_low_level_features(
#                         acoustic_summary=pending["acoustic_summary"],
#                         model_llm=model_llm,
#                         tokenizer=tokenizer_llm,
#                         max_new_tokens=qwen_max_new_tokens,
#                     )
#                     qwen_acoustic_tone_extraction = {
#                         "tone": strip_tone_prefix(acoustic_tone),
#                         "ok": True,
#                         "reason": "low_level_acoustic_features_only",
#                         "qwen_raw": acoustic_tone_raw,
#                     }
#                 except Exception as ex:
#                     print(f"[WARN] Low-level acoustic tone extractor failed for {sample_id}: {ex}")
#                     acoustic_tone = "[tone]: unclear acoustic tone"
#                     acoustic_tone_raw = ""
#                     qwen_acoustic_tone_extraction = {
#                         "tone": "unclear acoustic tone",
#                         "ok": False,
#                         "reason": "exception",
#                         "error": str(ex),
#                         "qwen_raw": "",
#                     }
#             else:
#                 acoustic_tone = pending["acoustic_summary"]
#                 acoustic_tone_raw = pending["acoustic_summary"]
#                 qwen_acoustic_tone_extraction = {
#                     "tone": strip_tone_prefix(acoustic_tone),
#                     "ok": False,
#                     "reason": "qwen_disabled_low_level_summary_only",
#                     "qwen_raw": acoustic_tone_raw,
#                 }

#             final_record = {
#                 "id": sample_id,
#                 "dataset": record.get("dataset", "IEMOCAP"),
#                 "split": record.get("split", split),
#                 "audio_path": pending["final_audio_path"],
#                 "target_text": event["text"],
#                 "alternative_original_timeline_target": event["alternative_text_original_clip_timestamps"],
#                 "qwen_extracted_speech": extracted_speech_from_flamingo,
#                 "qwen_extracted_tone": strip_tone_prefix(extracted_tone_from_flamingo),
#                 "acoustic_tone": strip_tone_prefix(acoustic_tone),
#             }

#             debug_record = dict(audio_debug_by_id.get(sample_id, {}))
#             debug_record.update({
#                 "id": sample_id,
#                 "dataset": record.get("dataset", "IEMOCAP"),
#                 "split": record.get("split", split),
#                 "audio_path": pending["final_audio_path"],
#                 "window_audio_path": str(record.get("window_audio_path") or event.get("window_audio_path", "")),
#                 "event": event,
#                 "target_text": event["text"],
#                 "alternative_original_timeline_target": event["alternative_text_original_clip_timestamps"],
#                 "flamingo_raw_trimmed": pending["flamingo_raw_trimmed"],
#                 "tone_trimmed_flamingo": pending["tone_trimmed_flamingo"],
#                 "flamingo_raw_original": pending["flamingo_raw_original"],
#                 "tone_original_flamingo_cleaned": pending["tone_original_flamingo_cleaned"],
#                 "qwen_speech_tone_extraction": qwen_extraction,
#                 "qwen_acoustic_tone_extraction": qwen_acoustic_tone_extraction,
#                 "acoustic_features": pending["acoustic_features"],
#                 "acoustic_summary": pending["acoustic_summary"],
#                 "acoustic_tone": strip_tone_prefix(acoustic_tone),
#                 "acoustic_tone_raw": acoustic_tone_raw,
#                 "tone_annotation_status": "done",
#             })

#             f.write(json.dumps(final_record, ensure_ascii=False) + "\n")
#             fdebug.write(json.dumps(debug_record, ensure_ascii=False) + "\n")
#             stats["num_written"] += 1

#             if stats["num_written"] % 25 == 0:
#                 print(f"[OK] Written {stats['num_written']} final tone-annotated records")

#     if model_llm is not None:
#         del model_llm
#         model_llm = None
#     if tokenizer_llm is not None:
#         del tokenizer_llm
#         tokenizer_llm = None
#     if torch.cuda.is_available():
#         torch.cuda.empty_cache()
#         torch.cuda.ipc_collect()

#     print(f"Saved final JSONL: {output_jsonl}")
#     print(f"Saved tone/debug JSONL: {output_debug_jsonl}")
#     print(f"Saved wrong-tone skipped JSONL: {output_wrong_tone_jsonl}")
#     print(f"Input audio-ready records: {stats['num_input']}")
#     print(f"Written final records: {stats['num_written']}")
#     print(f"Flamingo failures: {stats['num_flamingo_failed']}")
#     print(f"Qwen failures: {stats['num_qwen_failed']}")
#     print(f"Skipped wrong tone: {stats['num_skipped_wrong_tone']}")


# if __name__ == "__main__":
#     OUTPUT_ROOT = Path("./home/es.aau.dk/yi43jj/emo/AffectGPT/AffectGPT/my_affectgpt/emo_datasets/iemocap_final_audio_cleaned")
#     SPLIT = "train"

#     annotate_iemocap_tones(
#         audio_ready_jsonl="/home/es.aau.dk/yi43jj/emo/AffectGPT/AffectGPT/my_affectgpt/emo_datasets/iemocap_final_audio_cleaned/iemocap_train_audio_ready_for_tone.jsonl",
#         audio_debug_jsonl="/home/es.aau.dk/yi43jj/emo/AffectGPT/AffectGPT/my_affectgpt/emo_datasets/iemocap_final_audio_cleaned/iemocap_train_audio_cleaning_debug.jsonl",
#         output_root=OUTPUT_ROOT,
#         split="train",
#         max_samples=20,

#         use_flamingo=True,
#         flamingo_model_id="nvidia/audio-flamingo-next-think-hf",
#         generate_source_window_flamingo_audit=True,

#         use_tone_extractor_llm=True,
#         tone_extractor_model_id="Qwen/Qwen3-14B",
#         qwen_max_new_tokens=4096,
#     )

from pathlib import Path
import json
import re
import math

import numpy as np
import torch

from transformers import AutoProcessor, AutoTokenizer, AutoModelForCausalLM


# =========================
# Generic helpers
# =========================

def make_safe_id(x: str) -> str:
    x = str(x)
    x = Path(x).stem
    x = re.sub(r"[^a-zA-Z0-9_\-]+", "_", x)
    return x


def strip_tone_prefix(tone: str) -> str:
    tone = re.sub(r"^\[tone\]\s*:?", "", str(tone), flags=re.IGNORECASE).strip()
    tone = re.sub(r"^tone\s*:?", "", tone, flags=re.IGNORECASE).strip()
    return tone


def safe_float(x, default=0.0):
    try:
        if x is None:
            return default
        x = float(x)
        if math.isnan(x) or math.isinf(x):
            return default
        return x
    except Exception:
        return default


def amp_to_db(x, eps: float = 1e-10):
    return 20.0 * np.log10(max(float(x), eps))


def is_bad_emotion_label(label: str) -> bool:
    if label is None:
        return True

    x = str(label).strip().lower()
    bad = {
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
    return x in bad


def normalize_text(text: str) -> str:
    text = str(text).lower()
    text = re.sub(r"[^a-z0-9\s']", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def tokenize_text(text: str):
    text = normalize_text(text)
    return [] if not text else text.split()


def merge_intervals(intervals, gap_sec=0.10):
    if len(intervals) == 0:
        return []

    intervals = sorted(intervals, key=lambda x: x["start"])
    merged = [dict(intervals[0])]

    for seg in intervals[1:]:
        prev = merged[-1]
        if seg["start"] - prev["end"] <= gap_sec:
            prev["end"] = max(prev["end"], seg["end"])
            prev.setdefault("merged_from", []).append({
                "start": seg["start"],
                "end": seg["end"],
            })
        else:
            merged.append(dict(seg))

    return merged


def interval_overlap(a_start, a_end, b_start, b_end):
    return max(0.0, min(a_end, b_end) - max(a_start, b_start))


def interval_duration(intervals):
    return round(sum(max(0.0, x["end"] - x["start"]) for x in intervals), 3)


def pad_word_intervals(word_intervals, audio_duration, left_pad_sec=0.01, right_pad_sec=0.03):
    """
    Pads word-level alignment spans slightly to avoid cutting phoneme boundaries.
    """
    padded = []

    for w in word_intervals:
        start = max(0.0, safe_float(w.get("start"), 0.0) - left_pad_sec)
        end = min(audio_duration, safe_float(w.get("end"), 0.0) + right_pad_sec)

        if end <= start:
            continue

        padded.append({
            "word": w.get("word", ""),
            "start": round(start, 3),
            "end": round(end, 3),
        })

    return padded


# =========================
# Acoustic features disabled
# =========================

def disabled_acoustic_features():
    """
    Parselmouth/acoustic low-level feature extraction is disabled for now.

    We keep this placeholder so:
    - the final JSON schema remains stable
    - debug files still have acoustic_features/acoustic_summary fields
    - no Parselmouth dependency is required
    """
    acoustic_features = {
        "mode": "disabled",
        "valid": False,
        "reason": "parselmouth_disabled",
        "parts": [],
    }
    acoustic_summary = ""
    return acoustic_features, acoustic_summary


# =========================
# Flamingo Next Think
# =========================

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
    text = text.strip()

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
    max_new_tokens: int = 4096,
):
    prompt = (
        "Reason step by step with timestamps before answering. "
        "Listen to the speech and extract the spoken words and vocal tone. "
        "Do not infer the emotion label. "
        "For the tone be descreptive, mention emotional cues such as pitch, loudness, speaking rate, pauses, tension, laughter, pace, delivery,"
        "sighing, uncertainty, crying, shouting, whispering, or breathiness if audible. "
        "Focus on how the words are spoken, not just what is spoken. "
        "Be descriptive but do not add details not supported by the audio. "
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

    batch = processor.apply_chat_template(
        conversation,
        tokenize=True,
        return_dict=True,
    ).to(model.device)

    if "input_features" in batch:
        batch["input_features"] = batch["input_features"].to(model.dtype)

    generated = model.generate(
        **batch,
        max_new_tokens=max_new_tokens,
        repetition_penalty=1.2,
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


# =========================
# Qwen tone extractor
# =========================

def load_tone_extractor_llm(
    model_id: str = "Qwen/Qwen3-14B",
    dtype=torch.bfloat16,
):
    tokenizer = AutoTokenizer.from_pretrained(model_id)

    model_llm = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=dtype,
        device_map="cuda" if torch.cuda.is_available() else "auto",
    ).eval()

    return model_llm, tokenizer


def _extract_first_json_object(text: str):
    """
    Extract the first valid JSON object from a model output.
    Handles outputs with extra text, markdown fences, or Qwen thinking text.
    """
    text = str(text or "").strip()

    text = re.sub(r"^```(?:json)?", "", text.strip(), flags=re.IGNORECASE).strip()
    text = re.sub(r"```$", "", text.strip()).strip()

    decoder = json.JSONDecoder()

    for i, ch in enumerate(text):
        if ch != "{":
            continue
        try:
            obj, _ = decoder.raw_decode(text[i:])
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            continue

    return None


def _normalize_extracted_field(x) -> str:
    if x is None:
        return ""
    x = str(x).strip()
    x = re.sub(r"\s+", " ", x)
    return x.strip()


def is_wrong_tone_output(tone: str) -> bool:
    """
    True only when the Qwen extractor explicitly outputs wrong tone.
    This is intentionally strict so normal descriptions containing the words
    wrong/tone are not skipped accidentally.
    """
    x = strip_tone_prefix(str(tone or "")).strip().lower()
    x = re.sub(r"[\s\.!,;:]+$", "", x).strip()
    return x == "wrong tone"


@torch.inference_mode()
def extract_speech_tone_from_flamingo_raw_with_qwen(
    flamingo_raw: str,
    emotion: str,
    model,
    tokenizer,
    max_new_tokens: int = 256,
):
    flamingo_raw = str(flamingo_raw or "").strip()
    emotion = str(emotion or "").strip()

    if not flamingo_raw:
        return {
            "speech": "",
            "tone": "",
            "ok": False,
            "reason": "empty_flamingo_raw",
            "qwen_raw": "",
        }

    system_prompt = (
        "You are an affective and emotionally aware extraction model. "
        "Do not invent missing tone or speech."
    )

    user_prompt = f"""
Extract the spoken speech and vocal tone from below.

Return ONLY valid JSON with exactly these keys:
{{
  "speech": "...",
  "tone": "..."
}}

Rules:
- Use the full text, including any <think> trace.
- The speech is the transcript/spoken words if present.
- The speech is usually scattered in segments between quotation marks; concatenate quoted speech spans without repetition.
- Focus on the main speaker only, ignore background laughter or other speakers if present.
- The tone should summarize the vocal/acoustic delivery, not the semantic content.
- The tone description should be one or two concise sentences, strictly around 10 to 30 words in total.
- Focus on the emotional and acoustic cues, including pitch, loudness, pace, pauses, tension, laughter, sighing, crying, shouting, whispering, breathiness, hesitation, trembling, or vocal strain, if present.
- Do not add unnecessary explanation or preamble.
- Do not add details that are not supported by the text.
- If the tone is clearly inconsistent with the given emotion, output "wrong tone" as the tone.

Emotion:
{emotion}

Text:
{flamingo_raw}
""".strip()

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]

    try:
        text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=True,
        )
    except TypeError:
        text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )

    model_inputs = tokenizer(
        [text],
        return_tensors="pt",
    )

    model_inputs = {
        k: v.to(model.device)
        for k, v in model_inputs.items()
    }

    generated_ids = model.generate(
        **model_inputs,
        max_new_tokens=max_new_tokens,
        do_sample=True,
        temperature=0.6,
        top_p=0.95,
        top_k=20,
    )

    completion_ids = [
        output_ids[len(input_ids):]
        for input_ids, output_ids in zip(model_inputs["input_ids"], generated_ids)
    ]

    qwen_raw = tokenizer.batch_decode(
        completion_ids,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )[0].strip()

    obj = _extract_first_json_object(qwen_raw)

    if not isinstance(obj, dict):
        return {
            "speech": "",
            "tone": "",
            "ok": False,
            "reason": "qwen_output_not_valid_json",
            "qwen_raw": qwen_raw,
        }

    speech = _normalize_extracted_field(obj.get("speech", ""))
    tone = _normalize_extracted_field(obj.get("tone", ""))

    return {
        "speech": speech,
        "tone": tone,
        "ok": True,
        "reason": "ok",
        "qwen_raw": qwen_raw,
    }


# =========================
# Target formatting
# =========================

def build_target_text(event, timestamp_mode: str = "final_audio"):
    tone = strip_tone_prefix(event["tone"])

    if timestamp_mode == "original_window_audio":
        start = event["speech_start_window_audio"]
        end = event["speech_end_window_audio"]
    else:
        start = event["speech_start_final_audio"]
        end = event["speech_end_final_audio"]

    text = (
        f'[speech] <{event["speaker"]}>: "{event["utterance"]}" '
        f'from <|{start:.2f}|>s to <|{end:.2f}|>s, '
        f'[tone] {tone}, '
        f'[emotion] {event["emotion"]}.'
    )

    return text


# =========================
# Main tone annotation pipeline
# =========================

def read_jsonl(path: Path):
    rows = []
    if path is None or not Path(path).exists():
        return rows
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def load_jsonl_by_id(path: Path):
    out = {}
    for row in read_jsonl(path):
        row_id = row.get("id")
        if row_id is not None:
            out[str(row_id)] = row
    return out


def ensure_event_from_record(record: dict):
    """
    Prefer the full event written by script 1. This fallback is only here so the
    tone script can still run on older/minimal records if needed.
    """
    event = dict(record.get("event") or {})
    if event:
        return event

    sample_id = record.get("id", "")
    return {
        "type": "speech_emotion",
        "dataset": record.get("dataset", "IEMOCAP"),
        "split": record.get("split", "all"),
        "id": sample_id,
        "speaker": record.get("speaker", "speaker1"),
        "speaker_code": record.get("speaker_code", ""),
        "utterance": record.get("utterance", ""),
        "emotion": record.get("emotion", ""),
        "tone": "[tone]: pending tone annotation",
        "speech_start_final_audio": record.get("speech_start_final_audio", 0.0),
        "speech_end_final_audio": record.get("speech_end_final_audio", record.get("duration", 0.0)),
        "speech_start_window_audio": record.get("speech_start_window_audio", 0.0),
        "speech_end_window_audio": record.get("speech_end_window_audio", record.get("duration", 0.0)),
        "cleaning_mode": record.get("cleaning_mode", "unknown"),
        "trimmed_wav": record.get("audio_path", ""),
        "window_audio_path": record.get("window_audio_path", ""),
    }


def annotate_iemocap_tones(
    audio_ready_jsonl: Path,
    output_root: Path,
    split: str = "all",
    audio_debug_jsonl: Path | None = None,
    max_samples: int | None = None,

    # Flamingo tone description
    use_flamingo: bool = True,
    flamingo_model_id: str = "nvidia/audio-flamingo-next-think-hf",
    generate_source_window_flamingo_audit: bool = True,

    # Qwen extraction from Flamingo
    use_tone_extractor_llm: bool = True,
    tone_extractor_model_id: str = "Qwen/Qwen3-14B",
    qwen_max_new_tokens: int = 512,

    # output names
    final_jsonl_name: str | None = None,
    final_debug_jsonl_name: str | None = None,
    wrong_tone_jsonl_name: str | None = None,
):
    """
    Script 2 responsibility only:
    - read audio-ready records from script 1
    - run Flamingo on the final cleaned audio
    - optionally run Flamingo on source/window audio for audit
    - offload Flamingo
    - run Qwen to extract the final target-text tone
    - keep acoustic_tone field empty because Parselmouth is disabled
    - write the final training JSONL and tone/debug JSONLs
    """
    output_root.mkdir(parents=True, exist_ok=True)

    if final_jsonl_name is None:
        final_jsonl_name = f"iemocap_{split}_GOLD_tone.jsonl"
    if final_debug_jsonl_name is None:
        final_debug_jsonl_name = f"iemocap_{split}_GOLD_debug.jsonl"
    if wrong_tone_jsonl_name is None:
        wrong_tone_jsonl_name = f"iemocap_{split}_GOLD_wrong_tone.jsonl"

    output_jsonl = output_root / final_jsonl_name
    output_debug_jsonl = output_root / final_debug_jsonl_name
    output_wrong_tone_jsonl = output_root / wrong_tone_jsonl_name

    records = read_jsonl(audio_ready_jsonl)
    if max_samples is not None:
        records = records[:max_samples]

    if len(records) == 0:
        print(f"[WARN] No audio-ready records found in: {audio_ready_jsonl}")
        return

    if audio_debug_jsonl is None:
        guessed = Path(str(audio_ready_jsonl).replace("_audio_ready_for_tone.jsonl", "_audio_cleaning_debug.jsonl"))
        audio_debug_jsonl = guessed if guessed.exists() else None

    audio_debug_by_id = load_jsonl_by_id(audio_debug_jsonl) if audio_debug_jsonl else {}

    stats = {
        "num_input": len(records),
        "num_flamingo_failed": 0,
        "num_qwen_failed": 0,
        "num_skipped_wrong_tone": 0,
        "num_written": 0,
    }

    # ------------------------------------------------------------
    # First pass: Flamingo only.
    # ------------------------------------------------------------
    if use_flamingo:
        print("Loading Flamingo...")
        flamingo_model, flamingo_processor = load_flamingo_next(model_id=flamingo_model_id)
    else:
        flamingo_model, flamingo_processor = None, None

    pending_qwen_records = []

    for i, record in enumerate(records):
        sample_id = str(record.get("id", f"sample_{i}"))
        event = ensure_event_from_record(record)

        final_audio_path = Path(record.get("audio_path") or event.get("trimmed_wav") or "")
        source_wav_path = Path(record.get("window_audio_path") or event.get("window_audio_path") or "")

        if not final_audio_path.exists():
            print(f"[SKIP] Missing final audio for tone annotation: {final_audio_path}")
            continue

        if use_flamingo:
            try:
                tone_trimmed_flamingo, flamingo_raw_trimmed = generate_flamingo_tone(
                    audio_path=final_audio_path,
                    model=flamingo_model,
                    processor=flamingo_processor,
                )
                tone_trimmed_flamingo = strip_tone_prefix(tone_trimmed_flamingo)
            except Exception as ex:
                print(f"[WARN] Flamingo final-audio failed for {sample_id}: {ex}")
                stats["num_flamingo_failed"] += 1
                tone_trimmed_flamingo = "unclear vocal tone"
                flamingo_raw_trimmed = ""

            if generate_source_window_flamingo_audit and source_wav_path.exists():
                try:
                    tone_original_flamingo_cleaned, flamingo_raw_original = generate_flamingo_tone(
                        audio_path=source_wav_path,
                        model=flamingo_model,
                        processor=flamingo_processor,
                    )
                    tone_original_flamingo_cleaned = strip_tone_prefix(tone_original_flamingo_cleaned)
                except Exception as ex:
                    print(f"[WARN] Flamingo source/window-audio failed for {sample_id}: {ex}")
                    tone_original_flamingo_cleaned = "not generated"
                    flamingo_raw_original = ""
            else:
                tone_original_flamingo_cleaned = "not generated"
                flamingo_raw_original = ""
        else:
            tone_trimmed_flamingo = strip_tone_prefix(event.get("tone", "unclear vocal tone"))
            flamingo_raw_trimmed = ""
            tone_original_flamingo_cleaned = "not generated"
            flamingo_raw_original = ""

        # Parselmouth is disabled here.
        acoustic_features, acoustic_summary = disabled_acoustic_features()

        pending_qwen_records.append({
            "record": record,
            "event": event,
            "sample_id": sample_id,
            "final_audio_path": str(final_audio_path),
            "source_wav_path": str(source_wav_path),
            "flamingo_raw_trimmed": flamingo_raw_trimmed,
            "tone_trimmed_flamingo": tone_trimmed_flamingo,
            "flamingo_raw_original": flamingo_raw_original,
            "tone_original_flamingo_cleaned": tone_original_flamingo_cleaned,
            "acoustic_features": acoustic_features,
            "acoustic_summary": acoustic_summary,
        })

        if (i + 1) % 25 == 0:
            print(f"[OK] Flamingo processed {i + 1}/{len(records)} records")

    if flamingo_model is not None:
        print("Offloading Flamingo before loading Qwen...")
        del flamingo_model
        flamingo_model = None

    if flamingo_processor is not None:
        del flamingo_processor
        flamingo_processor = None

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()

    # ------------------------------------------------------------
    # Second pass: Qwen only.
    # ------------------------------------------------------------
    if use_tone_extractor_llm:
        print("Loading Qwen tone extractor LLM...")
        model_llm, tokenizer_llm = load_tone_extractor_llm(model_id=tone_extractor_model_id)
    else:
        model_llm, tokenizer_llm = None, None

    with output_jsonl.open("w", encoding="utf-8") as f, \
         output_debug_jsonl.open("w", encoding="utf-8") as fdebug, \
         output_wrong_tone_jsonl.open("w", encoding="utf-8") as fwrong:

        for pending in pending_qwen_records:
            record = dict(pending["record"])
            event = dict(pending["event"])
            sample_id = pending["sample_id"]

            if use_tone_extractor_llm:
                try:
                    qwen_extraction = extract_speech_tone_from_flamingo_raw_with_qwen(
                        flamingo_raw=pending["flamingo_raw_trimmed"],
                        emotion=event.get("emotion", record.get("emotion", "")),
                        model=model_llm,
                        tokenizer=tokenizer_llm,
                        max_new_tokens=qwen_max_new_tokens,
                    )
                except Exception as ex:
                    print(f"[WARN] Qwen Flamingo speech/tone extraction failed for {sample_id}: {ex}")
                    stats["num_qwen_failed"] += 1
                    qwen_extraction = {
                        "speech": "",
                        "tone": "",
                        "ok": False,
                        "reason": "exception",
                        "error": str(ex),
                        "qwen_raw": "",
                    }
            else:
                qwen_extraction = {
                    "speech": "",
                    "tone": "",
                    "ok": False,
                    "reason": "disabled",
                    "qwen_raw": "",
                }

            extracted_speech_from_flamingo = qwen_extraction.get("speech", "")
            extracted_tone_from_flamingo = qwen_extraction.get("tone", "")

            if is_wrong_tone_output(extracted_tone_from_flamingo):
                stats["num_skipped_wrong_tone"] += 1

                wrong_rec = {
                    "id": sample_id,
                    "dataset": record.get("dataset", "IEMOCAP"),
                    "split": record.get("split", split),
                    "session": event.get("session"),
                    "dialogue_id": event.get("dialogue_id"),
                    "utterance_id": event.get("utterance_id"),
                    "utterance": event.get("utterance", record.get("utterance")),
                    "emotion": event.get("emotion", record.get("emotion")),
                    "audio_path": pending["final_audio_path"],
                    "flamingo_raw_trimmed": pending.get("flamingo_raw_trimmed", ""),
                    "qwen_speech_tone_extraction": qwen_extraction,
                    "reason": "qwen_extracted_wrong_tone",
                }

                fwrong.write(json.dumps(wrong_rec, ensure_ascii=False) + "\n")
                continue

            if qwen_extraction.get("ok") and extracted_tone_from_flamingo:
                final_tone = f"[tone]: {strip_tone_prefix(extracted_tone_from_flamingo)}"
            elif pending.get("tone_trimmed_flamingo"):
                final_tone = f"[tone]: {strip_tone_prefix(pending['tone_trimmed_flamingo'])}"
            else:
                final_tone = "[tone]: unclear vocal tone"

            event["tone"] = final_tone
            event["tone_annotation_status"] = "done"

            event["tone_trimmed_flamingo"] = pending["tone_trimmed_flamingo"]
            event["flamingo_raw_trimmed"] = pending["flamingo_raw_trimmed"]
            event["tone_original_flamingo_cleaned"] = pending["tone_original_flamingo_cleaned"]
            event["flamingo_raw_original"] = pending["flamingo_raw_original"]
            event["tone_original_llm_extracted"] = "not generated"

            # Parselmouth disabled placeholders.
            event["parselmouth_features"] = pending["acoustic_features"]
            event["parselmouth_acoustic_summary"] = pending["acoustic_summary"]
            event["tone_llm_fused_with_acoustics"] = "not used"
            event["llm_fused_raw"] = ""

            event["text"] = build_target_text(event, timestamp_mode="final_audio")

            if event.get("cleaning_mode") in {
                "continuous_crop",
                "annotation_fast_path_boundary_trimmed",
            }:
                event["alternative_text_original_clip_timestamps"] = build_target_text(
                    event,
                    timestamp_mode="original_window_audio",
                )
            else:
                event["alternative_text_original_clip_timestamps"] = None

            # Acoustic tone disabled.
            acoustic_tone = ""
            acoustic_tone_raw = ""

            qwen_acoustic_tone_extraction = {
                "tone": "",
                "ok": False,
                "reason": "parselmouth_disabled",
                "qwen_raw": "",
            }

            final_record = {
                "id": sample_id,
                "dataset": record.get("dataset", "IEMOCAP"),
                "split": record.get("split", split),
                "audio_path": pending["final_audio_path"],
                "target_text": event["text"],
                "alternative_original_timeline_target": event["alternative_text_original_clip_timestamps"],
                "qwen_extracted_speech": extracted_speech_from_flamingo,
                "qwen_extracted_tone": strip_tone_prefix(extracted_tone_from_flamingo),
                "acoustic_tone": strip_tone_prefix(acoustic_tone),
            }

            debug_record = dict(audio_debug_by_id.get(sample_id, {}))
            debug_record.update({
                "id": sample_id,
                "dataset": record.get("dataset", "IEMOCAP"),
                "split": record.get("split", split),
                "audio_path": pending["final_audio_path"],
                "window_audio_path": str(record.get("window_audio_path") or event.get("window_audio_path", "")),
                "event": event,
                "target_text": event["text"],
                "alternative_original_timeline_target": event["alternative_text_original_clip_timestamps"],
                "flamingo_raw_trimmed": pending["flamingo_raw_trimmed"],
                "tone_trimmed_flamingo": pending["tone_trimmed_flamingo"],
                "flamingo_raw_original": pending["flamingo_raw_original"],
                "tone_original_flamingo_cleaned": pending["tone_original_flamingo_cleaned"],
                "qwen_speech_tone_extraction": qwen_extraction,
                "qwen_acoustic_tone_extraction": qwen_acoustic_tone_extraction,
                "acoustic_features": pending["acoustic_features"],
                "acoustic_summary": pending["acoustic_summary"],
                "acoustic_tone": strip_tone_prefix(acoustic_tone),
                "acoustic_tone_raw": acoustic_tone_raw,
                "tone_annotation_status": "done",
            })

            f.write(json.dumps(final_record, ensure_ascii=False) + "\n")
            fdebug.write(json.dumps(debug_record, ensure_ascii=False) + "\n")
            stats["num_written"] += 1

            if stats["num_written"] % 25 == 0:
                print(f"[OK] Written {stats['num_written']} final tone-annotated records")

    if model_llm is not None:
        del model_llm
        model_llm = None

    if tokenizer_llm is not None:
        del tokenizer_llm
        tokenizer_llm = None

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()

    print(f"Saved final JSONL: {output_jsonl}")
    print(f"Saved tone/debug JSONL: {output_debug_jsonl}")
    print(f"Saved wrong-tone skipped JSONL: {output_wrong_tone_jsonl}")
    print(f"Input audio-ready records: {stats['num_input']}")
    print(f"Written final records: {stats['num_written']}")
    print(f"Flamingo failures: {stats['num_flamingo_failed']}")
    print(f"Qwen failures: {stats['num_qwen_failed']}")
    print(f"Skipped wrong tone: {stats['num_skipped_wrong_tone']}")


if __name__ == "__main__":
    OUTPUT_ROOT = Path("/home/es.aau.dk/yi43jj/emo/AffectGPT/AffectGPT/my_affectgpt/emo_datasets/iemocap_final_Gold")
    SPLIT = "train"

    annotate_iemocap_tones(
        audio_ready_jsonl="/home/es.aau.dk/yi43jj/emo/AffectGPT/AffectGPT/my_affectgpt/emo_datasets/iemocap_final_Gold/iemocap_train_audio_ready_for_tone.jsonl",
        audio_debug_jsonl="/home/es.aau.dk/yi43jj/emo/AffectGPT/AffectGPT/my_affectgpt/emo_datasets/iemocap_final_Gold/iemocap_train_audio_cleaning_debug.jsonl",
        output_root=OUTPUT_ROOT,
        split="train",
        max_samples=None,

        use_flamingo=True,
        flamingo_model_id="nvidia/audio-flamingo-next-think-hf",
        generate_source_window_flamingo_audit=False,

        use_tone_extractor_llm=True,
        tone_extractor_model_id="Qwen/Qwen3-14B",
        qwen_max_new_tokens=2048,
    )