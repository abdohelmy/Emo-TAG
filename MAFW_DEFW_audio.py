# # from pathlib import Path
# # import json
# # import re
# # import subprocess
# # import math

# # import numpy as np
# # import pandas as pd
# # import soundfile as sf
# # import torch
# # import parselmouth


# # # ============================================================
# # # This script is Pass 1 only:
# # #   video/audio extraction + VAD + Whisper + Flamingo + acoustic features
# # # It writes the intermediate JSONL consumed by tone_annotation_pipeline.py.
# # # No Qwen/text LLM is loaded here.
# # # ============================================================


# # # ============================================================
# # # Emotion label normalization
# # # ============================================================

# # DFEW_EMOTION_MAP = {
# #     "1": "happy",
# #     "2": "sad",
# #     "3": "neutral",
# #     "4": "angry",
# #     "5": "surprise",
# #     "6": "disgust",
# #     "7": "fear",
# # }

# # EMOTION_NORMALIZATION_MAP = {
# #     "happiness": "happy",
# #     "sadness": "sad",
# #     "anger": "angry",
# #     "surprised": "surprise",
# #     "neutrality": "neutral",
# # }

# # def make_safe_id(x: str) -> str:
# #     x = str(x)
# #     x = Path(x).stem
# #     x = re.sub(r"[^a-zA-Z0-9_\-]+", "_", x)
# #     return x


# # def safe_get(row, possible_keys, default=None):
# #     for key in possible_keys:
# #         if key in row and pd.notna(row[key]):
# #             return row[key]
# #     return default


# # def safe_float(x, default=0.0):
# #     try:
# #         if x is None:
# #             return default
# #         x = float(x)
# #         if math.isnan(x) or math.isinf(x):
# #             return default
# #         return x
# #     except Exception:
# #         return default


# # def normalize_text(text: str) -> str:
# #     """
# #     Unicode-aware normalization.

# #     The old version kept only [a-z0-9], which erased valid non-English
# #     Whisper transcripts and made them look empty. This keeps letters and
# #     numbers from any language.
# #     """
# #     text = str(text or "").lower()
# #     text = re.sub(r"[^\w\s']", " ", text, flags=re.UNICODE)
# #     text = re.sub(r"_+", " ", text)
# #     text = re.sub(r"\s+", " ", text).strip()
# #     return text


# # def tokenize_text(text: str):
# #     text = normalize_text(text)
# #     return [] if not text else text.split()


# # def find_video_path(video_root: Path, video_name: str):
# #     video_name = str(video_name)

# #     candidates = [
# #         video_root / video_name,
# #         video_root / f"{video_name}.mp4",
# #         video_root / f"{video_name}.avi",
# #         video_root / f"{video_name}.mov",
# #         video_root / f"{video_name}.mkv",
# #         video_root / f"{video_name}.webm",
# #     ]

# #     for path in candidates:
# #         if path.exists():
# #             return path

# #     stem = Path(video_name).stem
# #     video_exts = {".mp4", ".avi", ".mov", ".mkv", ".webm"}

# #     for m in video_root.rglob(f"{stem}.*"):
# #         if m.suffix.lower() in video_exts:
# #             return m

# #     return None


# # def extract_audio(video_path: Path, wav_path: Path, sr: int = 16000, overwrite: bool = False):
# #     wav_path.parent.mkdir(parents=True, exist_ok=True)

# #     if wav_path.exists() and not overwrite:
# #         return True

# #     cmd = [
# #         "ffmpeg", "-y",
# #         "-i", str(video_path),
# #         "-vn",
# #         "-ac", "1",
# #         "-ar", str(sr),
# #         str(wav_path),
# #     ]

# #     try:
# #         subprocess.run(
# #             cmd,
# #             check=True,
# #             stdout=subprocess.DEVNULL,
# #             stderr=subprocess.DEVNULL,
# #         )
# #         return wav_path.exists()
# #     except subprocess.CalledProcessError:
# #         return False


# # def load_wav_mono(wav_path: Path):
# #     y, sr = sf.read(wav_path, dtype="float32")
# #     if y.ndim > 1:
# #         y = y.mean(axis=1)
# #     return y, sr


# # def write_wav(wav_path: Path, y: np.ndarray, sr: int):
# #     wav_path.parent.mkdir(parents=True, exist_ok=True)
# #     sf.write(wav_path, y.astype(np.float32), sr)


# # def rms_db(y: np.ndarray, eps: float = 1e-8) -> float:
# #     if y is None or len(y) == 0:
# #         return -100.0
# #     rms = np.sqrt(np.mean(y ** 2))
# #     return float(20 * np.log10(rms + eps))


# # def peak_db(y: np.ndarray, eps: float = 1e-8) -> float:
# #     if y is None or len(y) == 0:
# #         return -100.0
# #     peak = np.max(np.abs(y))
# #     return float(20 * np.log10(peak + eps))


# # def merge_intervals(intervals, gap_sec=0.10):
# #     if len(intervals) == 0:
# #         return []

# #     intervals = sorted(intervals, key=lambda x: x["start"])
# #     merged = [dict(intervals[0])]

# #     for seg in intervals[1:]:
# #         prev = merged[-1]
# #         if seg["start"] - prev["end"] <= gap_sec:
# #             prev["end"] = max(prev["end"], seg["end"])
# #             prev.setdefault("merged_from", []).append({
# #                 "start": seg["start"],
# #                 "end": seg["end"],
# #             })
# #         else:
# #             merged.append(dict(seg))

# #     return merged


# # def json_dumps(x):
# #     return json.dumps(x, ensure_ascii=False)


# # def normalize_emotion_label(x, dataset_name: str):
# #     """
# #     Normalize emotion labels while preserving unknown/custom labels.

# #     For DFEW numeric labels:
# #         1 happy, 2 sad, 3 neutral, 4 angry, 5 surprise, 6 disgust, 7 fear
# #     """
# #     if x is None:
# #         return None

# #     try:
# #         if pd.isna(x):
# #             return None
# #     except Exception:
# #         pass

# #     label = str(x).strip()
# #     if not label:
# #         return None

# #     try:
# #         f = float(label)
# #         if f.is_integer():
# #             label_numeric = str(int(f))
# #         else:
# #             label_numeric = label
# #     except Exception:
# #         label_numeric = label

# #     if str(dataset_name).upper() == "DFEW" and label_numeric in DFEW_EMOTION_MAP:
# #         return DFEW_EMOTION_MAP[label_numeric]

# #     low = label.lower().strip()
# #     return EMOTION_NORMALIZATION_MAP.get(low, low)


# # def looks_like_bad_transcript(text: str):
# #     """
# #     Lightweight transcript sanity check.

# #     Unicode-safe: does not reject valid non-English transcripts simply because
# #     they contain non-Latin characters. It only catches empty strings, common
# #     boilerplate/noise phrases, and single English filler tokens.
# #     """
# #     raw = str(text or "").strip()
# #     if not raw:
# #         return True

# #     text_norm = normalize_text(raw)
# #     tokens = tokenize_text(raw)

# #     if len(tokens) == 0:
# #         return True

# #     bad_phrases = {
# #         "thank you for watching",
# #         "thanks for watching",
# #         "thanks for watching this video",
# #         "subscribe",
# #         "like and subscribe",
# #         "music",
# #         "applause",
# #         "subtitle",
# #         "caption",
# #         "inaudible",
# #         "no speech",
# #         "unclear speech",
# #         "not generated",
# #     }

# #     if any(p in text_norm for p in bad_phrases):
# #         return True

# #     # Only reject one-token filler words when that token is Latin/English-like.
# #     # This avoids treating valid one-token non-English utterances as bad.
# #     if len(tokens) == 1 and re.fullmatch(r"[a-z']+", tokens[0]):
# #         if tokens[0] in {"uh", "um", "ah", "oh", "hmm", "hm"}:
# #             return True

# #     return False


# # def is_english_language_code(lang):
# #     if lang is None:
# #         return False
# #     lang = str(lang).strip().lower()
# #     return lang in {"en", "eng", "english"}


# # def summarize_speech_segments(speech_timestamps_sec, duration: float):
# #     segment_durations = [
# #         max(0.0, seg["end"] - seg["start"])
# #         for seg in speech_timestamps_sec
# #     ]

# #     total_speech_duration = float(sum(segment_durations))
# #     longest_speech_segment = float(max(segment_durations)) if segment_durations else 0.0
# #     speech_ratio = float(total_speech_duration / duration) if duration > 0 else 0.0

# #     gaps = []
# #     if speech_timestamps_sec:
# #         sorted_segs = sorted(speech_timestamps_sec, key=lambda x: x["start"])
# #         prev_end = 0.0
# #         for seg in sorted_segs:
# #             if seg["start"] > prev_end:
# #                 gaps.append(seg["start"] - prev_end)
# #             prev_end = max(prev_end, seg["end"])
# #         if duration > prev_end:
# #             gaps.append(duration - prev_end)

# #     return {
# #         "num_speech_segments": len(segment_durations),
# #         "total_speech_duration": round(total_speech_duration, 3),
# #         "longest_speech_segment": round(longest_speech_segment, 3),
# #         "speech_ratio": round(speech_ratio, 4),
# #         "max_non_speech_gap": round(max(gaps), 3) if gaps else 0.0,
# #     }


# # def should_keep_audio(
# #     duration: float,
# #     y_original: np.ndarray,
# #     y_speech_concat: np.ndarray,
# #     speech_timestamps_sec,
# #     min_clip_duration_sec: float = 0.7,
# #     min_total_speech_sec: float = 0.6,
# #     min_longest_segment_sec: float = 0.35,
# #     min_speech_ratio: float = 0.05,
# #     max_speech_ratio: float | None = None,
# #     min_speech_rms_db: float = -48.0,
# #     min_speech_peak_db: float = -38.0,
# # ):
# #     speech_stats = summarize_speech_segments(speech_timestamps_sec, duration)

# #     energy_stats = {
# #         "original_rms_db": round(rms_db(y_original), 2),
# #         "speech_rms_db": round(rms_db(y_speech_concat), 2),
# #         "speech_peak_db": round(peak_db(y_speech_concat), 2),
# #     }

# #     stats = {
# #         **speech_stats,
# #         **energy_stats,
# #         "duration": round(duration, 3),
# #     }

# #     if duration < min_clip_duration_sec:
# #         return False, "clip_too_short", stats

# #     if speech_stats["total_speech_duration"] < min_total_speech_sec:
# #         return False, "too_little_total_speech", stats

# #     if speech_stats["longest_speech_segment"] < min_longest_segment_sec:
# #         return False, "speech_too_fragmented", stats

# #     if speech_stats["speech_ratio"] < min_speech_ratio:
# #         return False, "speech_ratio_too_low", stats

# #     if max_speech_ratio is not None and speech_stats["speech_ratio"] > max_speech_ratio:
# #         return False, "speech_ratio_too_high", stats

# #     if energy_stats["speech_rms_db"] < min_speech_rms_db:
# #         return False, "speech_too_quiet_rms", stats

# #     if energy_stats["speech_peak_db"] < min_speech_peak_db:
# #         return False, "speech_too_quiet_peak", stats

# #     return True, "keep", stats


# # def load_silero_vad():
# #     model, utils = torch.hub.load(
# #         repo_or_dir="snakers4/silero-vad",
# #         model="silero_vad",
# #         trust_repo=True,
# #     )

# #     (
# #         get_speech_timestamps,
# #         save_audio,
# #         read_audio,
# #         VADIterator,
# #         collect_chunks,
# #     ) = utils

# #     return model, get_speech_timestamps, read_audio


# # def get_speech_timestamps_silero(
# #     wav_path: Path,
# #     model,
# #     get_speech_timestamps,
# #     read_audio,
# #     sr: int = 16000,
# #     threshold: float = 0.30,
# #     min_speech_duration_ms: int = 150,
# #     min_silence_duration_ms: int = 300,
# #     speech_pad_ms: int = 80,
# # ):
# #     wav = read_audio(str(wav_path), sampling_rate=sr)

# #     speech_timestamps = get_speech_timestamps(
# #         wav,
# #         model,
# #         sampling_rate=sr,
# #         threshold=threshold,
# #         min_speech_duration_ms=min_speech_duration_ms,
# #         min_silence_duration_ms=min_silence_duration_ms,
# #         speech_pad_ms=speech_pad_ms,
# #     )

# #     return [
# #         {
# #             "start": round(seg["start"] / sr, 3),
# #             "end": round(seg["end"] / sr, 3),
# #         }
# #         for seg in speech_timestamps
# #     ]


# # def build_speech_concat_array(y_full: np.ndarray, sr: int, speech_timestamps_sec):
# #     chunks = []

# #     for seg in speech_timestamps_sec:
# #         s = max(0, int(round(seg["start"] * sr)))
# #         e = min(len(y_full), int(round(seg["end"] * sr)))
# #         if e > s:
# #             chunks.append(y_full[s:e].astype(np.float32))

# #     if not chunks:
# #         return np.zeros(0, dtype=np.float32)

# #     return np.concatenate(chunks, axis=0)


# # def build_continuous_speech_crop(
# #     y_full: np.ndarray,
# #     sr: int,
# #     speech_timestamps_sec,
# #     out_wav_path: Path,
# #     left_pad_sec: float = 0.05,
# #     right_pad_sec: float = 0.08,
# # ):
# #     if len(speech_timestamps_sec) == 0:
# #         return None

# #     speech_timestamps_sec = sorted(speech_timestamps_sec, key=lambda x: x["start"])

# #     audio_duration = len(y_full) / sr
# #     crop_start = max(0.0, speech_timestamps_sec[0]["start"] - left_pad_sec)
# #     crop_end = min(audio_duration, speech_timestamps_sec[-1]["end"] + right_pad_sec)

# #     if crop_end <= crop_start:
# #         return None

# #     s = max(0, int(round(crop_start * sr)))
# #     e = min(len(y_full), int(round(crop_end * sr)))
# #     if e <= s:
# #         return None

# #     y_crop = y_full[s:e].astype(np.float32)
# #     write_wav(out_wav_path, y_crop, sr)

# #     speech_timestamps_crop = []
# #     for seg in speech_timestamps_sec:
# #         inter_start = max(seg["start"], crop_start)
# #         inter_end = min(seg["end"], crop_end)
# #         if inter_end <= inter_start:
# #             continue

# #         speech_timestamps_crop.append({
# #             "start": round(inter_start - crop_start, 3),
# #             "end": round(inter_end - crop_start, 3),
# #             "source_start": round(inter_start, 3),
# #             "source_end": round(inter_end, 3),
# #         })

# #     return {
# #         "audio_path": str(out_wav_path),
# #         "duration": round(len(y_crop) / sr, 3),
# #         "crop_start_original_audio": round(crop_start, 3),
# #         "crop_end_original_audio": round(crop_end, 3),
# #         "speech_timestamps_crop": speech_timestamps_crop,
# #     }


# # def build_wide_interval_crop(
# #     y_full: np.ndarray,
# #     sr: int,
# #     crop_start_sec: float,
# #     crop_end_sec: float,
# #     speech_timestamps_sec,
# #     out_wav_path: Path,
# # ):
# #     """
# #     Build a continuous crop around a chosen interval.

# #     Safer than tight VAD cropping:
# #     - keeps context and soft speech around the selected segment
# #     - avoids keeping the entire clip
# #     """
# #     audio_duration = len(y_full) / sr

# #     crop_start = max(0.0, min(audio_duration, safe_float(crop_start_sec, 0.0)))
# #     crop_end = max(0.0, min(audio_duration, safe_float(crop_end_sec, audio_duration)))

# #     if crop_end <= crop_start:
# #         return None

# #     s = max(0, int(round(crop_start * sr)))
# #     e = min(len(y_full), int(round(crop_end * sr)))

# #     if e <= s:
# #         return None

# #     y_crop = y_full[s:e].astype(np.float32)
# #     write_wav(out_wav_path, y_crop, sr)

# #     speech_timestamps_crop = []
# #     for seg in speech_timestamps_sec:
# #         seg_start = safe_float(seg["start"], 0.0)
# #         seg_end = safe_float(seg["end"], 0.0)

# #         inter_start = max(seg_start, crop_start)
# #         inter_end = min(seg_end, crop_end)

# #         if inter_end <= inter_start:
# #             continue

# #         speech_timestamps_crop.append({
# #             "start": round(inter_start - crop_start, 3),
# #             "end": round(inter_end - crop_start, 3),
# #             "source_start": round(inter_start, 3),
# #             "source_end": round(inter_end, 3),
# #         })

# #     return {
# #         "audio_path": str(out_wav_path),
# #         "duration": round(len(y_crop) / sr, 3),
# #         "crop_start_original_audio": round(crop_start, 3),
# #         "crop_end_original_audio": round(crop_end, 3),
# #         "speech_timestamps_crop": speech_timestamps_crop,
# #     }


# # def build_speech_only_rebuild(
# #     y_full: np.ndarray,
# #     sr: int,
# #     speech_timestamps_sec,
# #     out_wav_path: Path,
# #     merge_gap_sec: float = 0.10,
# #     silence_between_segments_sec: float = 0.08,
# # ):
# #     if len(speech_timestamps_sec) == 0:
# #         return None

# #     intervals = merge_intervals(speech_timestamps_sec, gap_sec=merge_gap_sec)
# #     silence = np.zeros(int(round(silence_between_segments_sec * sr)), dtype=np.float32)

# #     chunks = []
# #     final_timestamps = []
# #     cursor = 0.0

# #     for seg in intervals:
# #         s = max(0, int(round(seg["start"] * sr)))
# #         e = min(len(y_full), int(round(seg["end"] * sr)))
# #         if e <= s:
# #             continue

# #         chunk = y_full[s:e].astype(np.float32)
# #         chunk_dur = len(chunk) / sr

# #         if chunks and len(silence) > 0:
# #             chunks.append(silence)
# #             cursor += len(silence) / sr

# #         start_final = cursor
# #         end_final = cursor + chunk_dur

# #         final_timestamps.append({
# #             "start": round(start_final, 3),
# #             "end": round(end_final, 3),
# #             "source_start": round(seg["start"], 3),
# #             "source_end": round(seg["end"], 3),
# #         })

# #         chunks.append(chunk)
# #         cursor = end_final

# #     if not chunks:
# #         return None

# #     y_final = np.concatenate(chunks, axis=0)
# #     write_wav(out_wav_path, y_final, sr)

# #     return {
# #         "audio_path": str(out_wav_path),
# #         "duration": round(len(y_final) / sr, 3),
# #         "speech_timestamps_rebuilt": final_timestamps,
# #         "source_intervals": intervals,
# #     }


# # def load_whisper_asr(model_name: str = "large-v3", device: str | None = None):
# #     import whisper

# #     if device is None:
# #         device = "cuda" if torch.cuda.is_available() else "cpu"

# #     return whisper.load_model(model_name, device=device)


# # def transcribe_audio_whisper(
# #     wav_path: Path,
# #     whisper_model,
# #     language: str | None = None,
# # ):
# #     """
# #     Transcribe with Whisper.

# #     If language=None, Whisper auto-detects the spoken language.
# #     This is important for DFEW/MAFW because the speech is not always English.
# #     """
# #     if whisper_model is None:
# #         return "", {}

# #     try:
# #         kwargs = {
# #             "fp16": torch.cuda.is_available(),
# #             "verbose": False,
# #             "task": "transcribe",
# #         }

# #         if language is not None:
# #             kwargs["language"] = language

# #         result = whisper_model.transcribe(
# #             str(wav_path),
# #             **kwargs,
# #         )

# #         text = result.get("text", "")
# #         return text.strip(), result

# #     except Exception as ex:
# #         print(f"[WARN] Whisper failed on {wav_path}: {ex}")
# #         return "", {}


# # def select_main_whisper_segment_text(
# #     whisper_result: dict,
# #     min_segment_duration_sec: float = 0.35,
# #     min_segment_tokens: int = 2,
# # ):
# #     """
# #     Select a stronger speech reference from Whisper segments.

# #     Motivation:
# #     In DFEW/MAFW, a short extra utterance can appear at the beginning.
# #     If we use the whole transcript or the first recognized phrase blindly,
# #     a tiny early utterance may dominate. This function picks the longest
# #     reasonable Whisper segment as a safer "main utterance" reference.
# #     """
# #     if not isinstance(whisper_result, dict):
# #         return {
# #             "main_text": "",
# #             "main_start": None,
# #             "main_end": None,
# #             "main_duration": 0.0,
# #             "selection_reason": "missing_whisper_result",
# #         }

# #     segments = whisper_result.get("segments", [])
# #     if not isinstance(segments, list) or len(segments) == 0:
# #         return {
# #             "main_text": str(whisper_result.get("text", "")).strip(),
# #             "main_start": None,
# #             "main_end": None,
# #             "main_duration": 0.0,
# #             "selection_reason": "fallback_full_whisper_text_no_segments",
# #         }

# #     candidates = []
# #     for seg in segments:
# #         text = str(seg.get("text", "")).strip()
# #         start = safe_float(seg.get("start"), 0.0)
# #         end = safe_float(seg.get("end"), start)
# #         duration = max(0.0, end - start)
# #         tokens = tokenize_text(text)

# #         if not text:
# #             continue

# #         if duration < min_segment_duration_sec and len(tokens) < min_segment_tokens:
# #             continue

# #         candidates.append({
# #             "text": text,
# #             "start": round(start, 3),
# #             "end": round(end, 3),
# #             "duration": round(duration, 3),
# #             "num_tokens": len(tokens),
# #         })

# #     if not candidates:
# #         return {
# #             "main_text": str(whisper_result.get("text", "")).strip(),
# #             "main_start": None,
# #             "main_end": None,
# #             "main_duration": 0.0,
# #             "selection_reason": "fallback_full_whisper_text_no_valid_segments",
# #         }

# #     # Prefer longer segment; token count breaks ties.
# #     best = sorted(
# #         candidates,
# #         key=lambda x: (x["duration"], x["num_tokens"]),
# #         reverse=True,
# #     )[0]

# #     return {
# #         "main_text": best["text"],
# #         "main_start": best["start"],
# #         "main_end": best["end"],
# #         "main_duration": best["duration"],
# #         "num_tokens": best["num_tokens"],
# #         "selection_reason": "longest_reasonable_whisper_segment",
# #         "candidate_segments": candidates,
# #     }


# # def summarize_level(value, low_thr, high_thr, low_text, mid_text, high_text):
# #     if value < low_thr:
# #         return low_text
# #     if value > high_thr:
# #         return high_text
# #     return mid_text


# # def extract_parselmouth_features(
# #     wav_path: Path,
# #     pitch_floor: float = 75.0,
# #     pitch_ceiling: float = 500.0,
# # ):
# #     snd = parselmouth.Sound(str(wav_path))
# #     duration = safe_float(snd.get_total_duration(), 0.0)

# #     pitch = snd.to_pitch(
# #         pitch_floor=pitch_floor,
# #         pitch_ceiling=pitch_ceiling,
# #     )
# #     pitch_values = pitch.selected_array["frequency"]
# #     pitch_values = pitch_values[pitch_values > 0]

# #     if len(pitch_values) > 0:
# #         pitch_mean = safe_float(np.mean(pitch_values), 0.0)
# #         pitch_std = safe_float(np.std(pitch_values), 0.0)
# #         pitch_min = safe_float(np.min(pitch_values), 0.0)
# #         pitch_max = safe_float(np.max(pitch_values), 0.0)
# #         pitch_range = pitch_max - pitch_min
# #         voiced_ratio = len(pitch_values) / max(1, len(pitch.selected_array["frequency"]))
# #     else:
# #         pitch_mean = pitch_std = pitch_min = pitch_max = pitch_range = 0.0
# #         voiced_ratio = 0.0

# #     intensity_obj = snd.to_intensity()
# #     intensity_values = intensity_obj.values[0]
# #     intensity_values = intensity_values[np.isfinite(intensity_values)]

# #     if len(intensity_values) > 0:
# #         intensity_mean = safe_float(np.mean(intensity_values), 0.0)
# #         intensity_std = safe_float(np.std(intensity_values), 0.0)
# #         intensity_min = safe_float(np.min(intensity_values), 0.0)
# #         intensity_max = safe_float(np.max(intensity_values), 0.0)
# #         intensity_range = intensity_max - intensity_min
# #     else:
# #         intensity_mean = intensity_std = intensity_min = intensity_max = intensity_range = 0.0

# #     try:
# #         point_process = parselmouth.praat.call(
# #             snd, "To PointProcess (periodic, cc)", pitch_floor, pitch_ceiling
# #         )
# #         jitter_local = safe_float(
# #             parselmouth.praat.call(
# #                 point_process,
# #                 "Get jitter (local)",
# #                 0, 0, pitch_floor, pitch_ceiling, 1.3
# #             ),
# #             0.0,
# #         )
# #         shimmer_local = safe_float(
# #             parselmouth.praat.call(
# #                 [snd, point_process],
# #                 "Get shimmer (local)",
# #                 0, 0, pitch_floor, pitch_ceiling, 1.3, 1.6
# #             ),
# #             0.0,
# #         )
# #     except Exception:
# #         jitter_local = 0.0
# #         shimmer_local = 0.0

# #     try:
# #         harmonicity = snd.to_harmonicity_cc()
# #         hnr_mean = safe_float(parselmouth.praat.call(harmonicity, "Get mean", 0, 0), 0.0)
# #     except Exception:
# #         hnr_mean = 0.0

# #     features = {
# #         "duration_sec": round(duration, 3),

# #         "pitch_mean_hz": round(pitch_mean, 3),
# #         "pitch_std_hz": round(pitch_std, 3),
# #         "pitch_min_hz": round(pitch_min, 3),
# #         "pitch_max_hz": round(pitch_max, 3),
# #         "pitch_range_hz": round(pitch_range, 3),
# #         "voiced_ratio": round(voiced_ratio, 4),

# #         "intensity_mean_db": round(intensity_mean, 3),
# #         "intensity_std_db": round(intensity_std, 3),
# #         "intensity_min_db": round(intensity_min, 3),
# #         "intensity_max_db": round(intensity_max, 3),
# #         "intensity_range_db": round(intensity_range, 3),

# #         "jitter_local": round(jitter_local, 6),
# #         "shimmer_local": round(shimmer_local, 6),
# #         "hnr_mean_db": round(hnr_mean, 3),
# #     }

# #     summary_parts = []

# #     if pitch_mean > 0:
# #         summary_parts.append(
# #             f"average pitch {pitch_mean:.1f} Hz, pitch variation {pitch_std:.1f} Hz, range {pitch_range:.1f} Hz"
# #         )
# #         summary_parts.append(
# #             summarize_level(
# #                 pitch_range,
# #                 40.0,
# #                 120.0,
# #                 "relatively narrow pitch range",
# #                 "moderate pitch variation",
# #                 "wide pitch variation",
# #             )
# #         )
# #     else:
# #         summary_parts.append("pitch could not be reliably estimated")

# #     if intensity_mean > 0:
# #         summary_parts.append(
# #             f"average intensity {intensity_mean:.1f} dB, intensity variation {intensity_std:.1f} dB"
# #         )
# #         summary_parts.append(
# #             summarize_level(
# #                 intensity_range,
# #                 8.0,
# #                 20.0,
# #                 "fairly steady loudness",
# #                 "moderate loudness variation",
# #                 "strong loudness variation",
# #             )
# #         )
# #     else:
# #         summary_parts.append("intensity could not be reliably estimated")

# #     summary_parts.append(
# #         summarize_level(
# #             jitter_local,
# #             0.01,
# #             0.03,
# #             "stable phonation",
# #             "some irregular pitch perturbation",
# #             "high pitch perturbation",
# #         )
# #     )

# #     summary_parts.append(
# #         summarize_level(
# #             shimmer_local,
# #             0.03,
# #             0.08,
# #             "stable amplitude",
# #             "some amplitude instability",
# #             "high amplitude instability",
# #         )
# #     )

# #     summary_parts.append(
# #         summarize_level(
# #             hnr_mean,
# #             10.0,
# #             20.0,
# #             "rather noisy or breathy voice quality",
# #             "moderately clear voice quality",
# #             "clear harmonic voice quality",
# #         )
# #     )

# #     acoustic_summary = "; ".join(summary_parts)
# #     return features, acoustic_summary


# # def load_flamingo_next(
# #     model_id: str = "nvidia/audio-flamingo-next-think-hf",
# #     dtype=torch.bfloat16,
# # ):
# #     from transformers import AutoModel, AutoProcessor

# #     processor = AutoProcessor.from_pretrained(model_id)

# #     model = AutoModel.from_pretrained(
# #         model_id,
# #         torch_dtype=dtype,
# #         device_map="auto",
# #     )

# #     model.eval()
# #     return model, processor


# # def clean_model_output(text: str) -> str:
# #     text = str(text).strip()

# #     text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()

# #     patterns = [
# #         r"Final answer\s*:\s*(.*)",
# #         r"Final\s*:\s*(.*)",
# #         r"Answer\s*:\s*(.*)",
# #         r"Output\s*:\s*(.*)",
# #     ]

# #     for p in patterns:
# #         m = re.search(p, text, flags=re.IGNORECASE | re.DOTALL)
# #         if m:
# #             text = m.group(1).strip()
# #             break

# #     return " ".join(text.split())


# # def strip_timestamps(text: str) -> str:
# #     text = re.sub(
# #         r"from\s*<\|?[\d.]+\|?>s?\s*to\s*<\|?[\d.]+\|?>s?",
# #         "",
# #         text,
# #         flags=re.IGNORECASE,
# #     )
# #     text = re.sub(r"<\|[\d.]+\|>s?", "", text)
# #     return text.strip(" .,\n\t")


# # def extract_speech_and_tone(text: str):
# #     text = clean_model_output(text)

# #     speech = ""
# #     tone = ""

# #     speech_match = re.search(
# #         r"\[speech\]\s*:?\s*(.*?)(?=\[tone\]\s*:?|$)",
# #         text,
# #         flags=re.IGNORECASE | re.DOTALL,
# #     )

# #     tone_match = re.search(
# #         r"\[tone\]\s*:?\s*(.*)",
# #         text,
# #         flags=re.IGNORECASE | re.DOTALL,
# #     )

# #     if speech_match:
# #         speech = speech_match.group(1).strip(" .,\n\t")

# #     if tone_match:
# #         tone = tone_match.group(1).strip(" .,\n\t")

# #     speech = strip_timestamps(speech)
# #     tone = strip_timestamps(tone)

# #     if not speech:
# #         speech = "unclear speech"

# #     if not tone:
# #         tone = "unclear vocal tone"

# #     return speech, tone


# # def generate_flamingo_speech_and_tone(
# #     audio_path: Path,
# #     model,
# #     processor,
# #     max_new_tokens: int = 1024,
# # ):
# #     prompt = (

# #         "Reason step by step with timestamps before answering. "
# #         "Listen to the speech and extract the spoken words and vocal tone. "
# #         "Do not infer the emotion label. "
# #         "For [Tone], mention emotional cues such as pitch, loudness, speaking rate, pauses, tension, laughter, "
# #         "sighing, uncertainty, crying, shouting, whispering, or breathiness if audible. "
# #         "Final answer after thinking must be exactly in this format: "
# #         '[Speech]: transcript, [Tone]: description.'
# #     )
# #         # "Reason step by step with timestamps before answering. "
# #         # "Listen to the main foreground speaker's speech, extract the speech transcript, vocal tone and delivery. "
# #         # "If there are multiple speakers or overlapping voices, say so in the tone or speech field. "
# #         # "Do not infer the emotion label. "
# #         # "For [Tone], mention pitch, loudness, speaking rate, pauses, tension, laughter, "
# #         # "sighing, uncertainty, crying, shouting, whispering, or breathiness if audible. "
# #         # "If speech is not clear, say [Speech]: unclear speech. "
# #         # "If there is no clear tone, say [Tone]: unclear vocal tone. "
# #         # "Final answer after thinking must be exactly in this format: "
# #         # "[Speech]: transcript, [Tone]: description."
# #     conversation = [
# #         {
# #             "role": "user",
# #             "content": [
# #                 {"type": "text", "text": prompt},
# #                 {"type": "audio", "path": str(audio_path)},
# #             ],
# #         }
# #     ]

# #     batch = processor.apply_chat_template(
# #         conversation,
# #         tokenize=True,
# #         return_dict=True,
# #     ).to(model.device)

# #     if "input_features" in batch:
# #         batch["input_features"] = batch["input_features"].to(model.dtype)

# #     generated = model.generate(
# #         **batch,
# #         max_new_tokens=max_new_tokens,
# #         repetition_penalty=1.2,
# #     )

# #     prompt_len = batch["input_ids"].shape[1]
# #     completion = generated[:, prompt_len:]

# #     output = processor.batch_decode(
# #         completion,
# #         skip_special_tokens=True,
# #         clean_up_tokenization_spaces=False,
# #     )[0]

# #     speech, tone = extract_speech_and_tone(output)
# #     return speech, tone, output


# # def load_annotations(annotation_path: Path):
# #     """
# #     Robust annotation loader.

# #     Supports:
# #     1. MAFW-style TXT rows:
# #        03747.mp4 anger

# #     2. CSV with headers:
# #        video,emotion
# #        video,label
# #        file,category

# #     3. CSV without headers:
# #        03747.mp4,anger

# #     4. Whitespace-separated non-TXT files when needed.
# #     """
# #     suffix = annotation_path.suffix.lower()

# #     if suffix == ".txt":
# #         df = pd.read_csv(
# #             annotation_path,
# #             sep=r"\s+",
# #             header=None,
# #             names=["video", "emotion"],
# #             engine="python",
# #         )
# #         df.columns = [str(c).strip() for c in df.columns]
# #         return df

# #     # First try a normal headered CSV.
# #     df = pd.read_csv(annotation_path)
# #     df.columns = [str(c).strip() for c in df.columns]

# #     lower_cols = {str(c).strip().lower() for c in df.columns}
# #     known_cols = {
# #         "video", "video_name", "file", "file_name", "path", "clip", "clip_name",
# #         "id", "video_id", "clip_id", "name",
# #         "emotion", "label", "expression", "category", "single_label", "compound_label",
# #         "text", "caption", "description", "utterance", "transcript",
# #     }

# #     has_known_col = len(lower_cols.intersection(known_cols)) > 0

# #     # If no recognizable headers, retry as headerless CSV.
# #     if not has_known_col:
# #         try:
# #             df_no_header = pd.read_csv(annotation_path, header=None)
# #             if df_no_header.shape[1] >= 2:
# #                 df_no_header = df_no_header.iloc[:, :2]
# #                 df_no_header.columns = ["video", "emotion"]
# #                 return df_no_header
# #         except Exception:
# #             pass

# #         # Last fallback: whitespace separated headerless.
# #         try:
# #             df_ws = pd.read_csv(
# #                 annotation_path,
# #                 sep=r"\s+",
# #                 header=None,
# #                 names=["video", "emotion"],
# #                 engine="python",
# #             )
# #             if df_ws.shape[1] >= 2:
# #                 df_ws = df_ws.iloc[:, :2]
# #                 df_ws.columns = ["video", "emotion"]
# #                 return df_ws
# #         except Exception:
# #             pass

# #     return df


# # def cleanup_torch_models(*objs):
# #     """
# #     Delete large model objects and clear CUDA cache before loading the next model.

# #     Use this between:
# #         1. Whisper + Flamingo pass
# #         2. Qwen final pass
# #     """
# #     import gc

# #     for obj in objs:
# #         try:
# #             del obj
# #         except Exception:
# #             pass

# #     gc.collect()

# #     if torch.cuda.is_available():
# #         torch.cuda.empty_cache()
# #         torch.cuda.ipc_collect()


# # def build_dfew_mafw_intermediate_pass(
# #     dataset_name: str,
# #     annotation_csv: Path,
# #     video_root: Path,
# #     output_root: Path,
# #     split: str = "train",
# #     sr: int = 16000,

# #     video_column_candidates=(
# #         "video",
# #         "video_name",
# #         "file",
# #         "file_name",
# #         "path",
# #         "clip",
# #         "clip_name",
# #         "Video",
# #         "Video_Name",
# #         "File",
# #         "File_Name",
# #         "Path",
# #         "Clip",
# #         "Clip_Name",
# #     ),
# #     id_column_candidates=(
# #         "id",
# #         "video_id",
# #         "clip_id",
# #         "name",
# #         "video_name",
# #         "ID",
# #         "Video_ID",
# #         "Clip_ID",
# #         "Name",
# #         "Video_Name",
# #     ),
# #     text_column_candidates=(
# #         "text",
# #         "caption",
# #         "description",
# #         "utterance",
# #         "transcript",
# #         "english_description",
# #         "description_en",
# #     ),
# #     emotion_column_candidates=(
# #         "emotion",
# #         "label",
# #         "expression",
# #         "category",
# #         "single_label",
# #         "compound_label",
# #         "Emotion",
# #         "Label",
# #         "Expression",
# #         "Category",
# #         "emotion_label",
# #         "Emotion_Label",
# #     ),

# #     max_samples: int | None = None,

# #     # VAD
# #     vad_threshold: float = 0.30,
# #     min_speech_duration_ms: int = 150,
# #     min_silence_duration_ms: int = 300,
# #     speech_pad_ms: int = 80,

# #     # Main audio selection
# #     # "full_audio" is safest for DFEW/MAFW because VAD may remove soft/emotional speech.
# #     # The VAD continuous crop is still saved as an audit file.
# #     # Other option: "vad_continuous_crop".
# #     main_audio_mode: str = "wide_whisper_segment_crop",

# #     # Cropping
# #     continuous_left_pad_sec: float = 0.05,
# #     continuous_right_pad_sec: float = 0.08,

# #     # Wide crop modes:
# #     # - wide_whisper_segment_crop: crop around the longest reasonable Whisper segment.
# #     # - wide_vad_crop: crop around first-to-last VAD speech with larger padding.
# #     # - full_audio: keep full extracted audio.
# #     # - vad_continuous_crop: use tight VAD crop.
# #     wide_crop_left_pad_sec: float = 0.50,
# #     wide_crop_right_pad_sec: float = 0.50,
# #     whisper_segment_crop_left_pad_sec: float = 0.30,
# #     whisper_segment_crop_right_pad_sec: float = 0.50,
# #     fallback_to_wide_vad_crop: bool = False,

# #     build_speech_only_audit_audio: bool = True,
# #     speech_only_merge_gap_sec: float = 0.10,
# #     speech_only_silence_between_segments_sec: float = 0.08,

# #     # Filtering
# #     enable_speech_filtering: bool = True,
# #     min_clip_duration_sec: float = 0.7,
# #     min_total_speech_sec: float = 0.6,
# #     min_longest_segment_sec: float = 0.35,
# #     min_speech_ratio: float = 0.05,
# #     max_speech_ratio: float | None = None,
# #     min_speech_rms_db: float = -48.0,
# #     min_speech_peak_db: float = -38.0,

# #     # Whisper
# #     use_whisper: bool = True,
# #     whisper_model_name: str = "large-v3",

# #     # If True, pass 1 skips any sample whose selected-audio Whisper language
# #     # is not English. This happens before Flamingo/Qwen final processing.
# #     skip_non_english: bool = True,

# #     # Main Whisper segment reference.
# #     # Useful when a tiny extra utterance appears at the beginning.
# #     use_main_whisper_segment_reference: bool = True,
# #     min_main_whisper_segment_duration_sec: float = 0.35,
# #     min_main_whisper_segment_tokens: int = 2,

# #     # Flamingo
# #     use_flamingo: bool = True,
# #     flamingo_model_id: str = "nvidia/audio-flamingo-next-think-hf",

# #     overwrite_audio: bool = False,
# # ):
# #     """
# #     First pass:
# #     - extracts audio
# #     - runs VAD
# #     - builds continuous crop as the main audio
# #     - optionally builds speech-only audit audio
# #     - runs Whisper
# #     - extracts Parselmouth features
# #     - runs Flamingo
# #     - writes intermediate JSONL

# #     No Qwen model is loaded in this pass.
# #     """
# #     output_root.mkdir(parents=True, exist_ok=True)

# #     output_audio_dir = output_root / "audio"
# #     output_continuous_dir = output_root / "continuous_speech_crop"
# #     output_speech_only_dir = output_root / "speech_only_audit"

# #     intermediate_jsonl = output_root / f"{dataset_name.lower()}_{split}_intermediate_no_qwen.jsonl"
# #     pass1_skipped_jsonl = output_root / f"{dataset_name.lower()}_{split}_pass1_skipped.jsonl"

# #     output_audio_dir.mkdir(parents=True, exist_ok=True)
# #     output_continuous_dir.mkdir(parents=True, exist_ok=True)
# #     output_speech_only_dir.mkdir(parents=True, exist_ok=True)

# #     df = load_annotations(annotation_csv)

# #     print("Columns:", list(df.columns))
# #     print("Number of rows:", len(df))

# #     print("Loading Silero VAD...")
# #     vad_model, get_speech_timestamps, read_audio = load_silero_vad()

# #     if use_whisper:
# #         print("Loading Whisper...")
# #         whisper_model = load_whisper_asr(model_name=whisper_model_name)
# #     else:
# #         whisper_model = None

# #     if use_flamingo:
# #         print("Loading Flamingo...")
# #         flamingo_model, flamingo_processor = load_flamingo_next(
# #             model_id=flamingo_model_id,
# #         )
# #     else:
# #         flamingo_model, flamingo_processor = None, None

# #     n = len(df) if max_samples is None else min(max_samples, len(df))

# #     written_count = 0
# #     skipped_count = 0

# #     with (
# #         intermediate_jsonl.open("w", encoding="utf-8") as f_out,
# #         pass1_skipped_jsonl.open("w", encoding="utf-8") as f_skip,
# #     ):
# #         for idx in range(n):
# #             row = df.iloc[idx].to_dict()

# #             video_name = safe_get(row, video_column_candidates, default=None)
# #             if video_name is None:
# #                 video_name = safe_get(
# #                     row,
# #                     id_column_candidates,
# #                     default=f"sample_{idx}",
# #                 )

# #             video_path = find_video_path(video_root, str(video_name))
# #             if video_path is None:
# #                 skipped_count += 1
# #                 skip_record = {
# #                     "index": idx,
# #                     "id": str(video_name),
# #                     "reason": "missing_video",
# #                     "metadata": row,
# #                 }
# #                 f_skip.write(json_dumps(skip_record) + "\n")
# #                 print(f"[SKIP] Missing video for row {idx}: {video_name}")
# #                 continue

# #             sample_id_raw = safe_get(
# #                 row,
# #                 id_column_candidates,
# #                 default=Path(video_path).stem,
# #             )
# #             sample_id = make_safe_id(sample_id_raw)

# #             utterance = safe_get(row, text_column_candidates, default="")
# #             utterance = "" if utterance is None else str(utterance).strip()

# #             emotion = safe_get(row, emotion_column_candidates, default=None)
# #             emotion = normalize_emotion_label(emotion, dataset_name)

# #             wav_path = output_audio_dir / f"{sample_id}.wav"
# #             continuous_wav_path = output_continuous_dir / f"{sample_id}_continuous.wav"
# #             speech_only_wav_path = output_speech_only_dir / f"{sample_id}_speech_only.wav"

# #             ok = extract_audio(
# #                 video_path=video_path,
# #                 wav_path=wav_path,
# #                 sr=sr,
# #                 overwrite=overwrite_audio,
# #             )

# #             if not ok:
# #                 skipped_count += 1
# #                 skip_record = {
# #                     "index": idx,
# #                     "id": sample_id,
# #                     "source_video": str(video_path),
# #                     "reason": "audio_extraction_failed",
# #                     "metadata": row,
# #                 }
# #                 f_skip.write(json_dumps(skip_record) + "\n")
# #                 print(f"[SKIP] Audio extraction failed: {video_path}")
# #                 continue

# #             try:
# #                 y_original, read_sr = load_wav_mono(wav_path)
# #                 if read_sr != sr:
# #                     raise ValueError(f"Expected {sr} Hz but found {read_sr}")
# #             except Exception as ex:
# #                 skipped_count += 1
# #                 skip_record = {
# #                     "index": idx,
# #                     "id": sample_id,
# #                     "source_video": str(video_path),
# #                     "audio_path": str(wav_path),
# #                     "reason": "could_not_read_wav",
# #                     "error": str(ex),
# #                     "metadata": row,
# #                 }
# #                 f_skip.write(json_dumps(skip_record) + "\n")
# #                 print(f"[SKIP] Could not read wav {wav_path}: {ex}")
# #                 continue

# #             duration = len(y_original) / sr

# #             if duration <= 0:
# #                 skipped_count += 1
# #                 skip_record = {
# #                     "index": idx,
# #                     "id": sample_id,
# #                     "source_video": str(video_path),
# #                     "audio_path": str(wav_path),
# #                     "reason": "empty_audio",
# #                     "metadata": row,
# #                 }
# #                 f_skip.write(json_dumps(skip_record) + "\n")
# #                 print(f"[SKIP] Empty audio: {wav_path}")
# #                 continue

# #             speech_timestamps_original = get_speech_timestamps_silero(
# #                 wav_path=wav_path,
# #                 model=vad_model,
# #                 get_speech_timestamps=get_speech_timestamps,
# #                 read_audio=read_audio,
# #                 sr=sr,
# #                 threshold=vad_threshold,
# #                 min_speech_duration_ms=min_speech_duration_ms,
# #                 min_silence_duration_ms=min_silence_duration_ms,
# #                 speech_pad_ms=speech_pad_ms,
# #             )

# #             if len(speech_timestamps_original) == 0:
# #                 skipped_count += 1
# #                 skip_record = {
# #                     "index": idx,
# #                     "id": sample_id,
# #                     "source_video": str(video_path),
# #                     "audio_path": str(wav_path),
# #                     "duration": round(duration, 3),
# #                     "reason": "no_speech_detected",
# #                     "metadata": row,
# #                 }
# #                 f_skip.write(json_dumps(skip_record) + "\n")
# #                 print(f"[SKIP] No speech detected: {sample_id}")
# #                 continue

# #             y_speech_concat = build_speech_concat_array(
# #                 y_full=y_original,
# #                 sr=sr,
# #                 speech_timestamps_sec=speech_timestamps_original,
# #             )

# #             keep, filter_reason, speech_stats = should_keep_audio(
# #                 duration=duration,
# #                 y_original=y_original,
# #                 y_speech_concat=y_speech_concat,
# #                 speech_timestamps_sec=speech_timestamps_original,
# #                 min_clip_duration_sec=min_clip_duration_sec,
# #                 min_total_speech_sec=min_total_speech_sec,
# #                 min_longest_segment_sec=min_longest_segment_sec,
# #                 min_speech_ratio=min_speech_ratio,
# #                 max_speech_ratio=max_speech_ratio,
# #                 min_speech_rms_db=min_speech_rms_db,
# #                 min_speech_peak_db=min_speech_peak_db,
# #             )

# #             if enable_speech_filtering and not keep:
# #                 skipped_count += 1
# #                 skip_record = {
# #                     "index": idx,
# #                     "id": sample_id,
# #                     "source_video": str(video_path),
# #                     "audio_path": str(wav_path),
# #                     "duration": round(duration, 3),
# #                     "reason": filter_reason,
# #                     "speech_stats": speech_stats,
# #                     "speech_timestamps_original": speech_timestamps_original,
# #                     "metadata": row,
# #                 }
# #                 f_skip.write(json_dumps(skip_record) + "\n")
# #                 print(f"[SKIP] {sample_id}: {filter_reason} | {speech_stats}")
# #                 continue

# #             continuous_build = build_continuous_speech_crop(
# #                 y_full=y_original,
# #                 sr=sr,
# #                 speech_timestamps_sec=speech_timestamps_original,
# #                 out_wav_path=continuous_wav_path,
# #                 left_pad_sec=continuous_left_pad_sec,
# #                 right_pad_sec=continuous_right_pad_sec,
# #             )

# #             if continuous_build is None:
# #                 skipped_count += 1
# #                 skip_record = {
# #                     "index": idx,
# #                     "id": sample_id,
# #                     "source_video": str(video_path),
# #                     "audio_path": str(wav_path),
# #                     "reason": "continuous_crop_failed",
# #                     "speech_stats": speech_stats,
# #                     "metadata": row,
# #                 }
# #                 f_skip.write(json_dumps(skip_record) + "\n")
# #                 print(f"[SKIP] Continuous crop failed: {sample_id}")
# #                 continue

# #             if build_speech_only_audit_audio:
# #                 speech_only_build = build_speech_only_rebuild(
# #                     y_full=y_original,
# #                     sr=sr,
# #                     speech_timestamps_sec=speech_timestamps_original,
# #                     out_wav_path=speech_only_wav_path,
# #                     merge_gap_sec=speech_only_merge_gap_sec,
# #                     silence_between_segments_sec=speech_only_silence_between_segments_sec,
# #                 )
# #             else:
# #                 speech_only_build = None

# #             # ------------------------------------------------------------
# #             # Main audio policy
# #             # ------------------------------------------------------------
# #             # First run Whisper on the full extracted audio. This lets us select
# #             # the main utterance using Whisper segments before deciding the final
# #             # crop. This avoids the failure mode where a tiny early utterance is
# #             # kept while the main utterance is removed by VAD.
# #             whisper_asr_text_full = ""
# #             whisper_raw_full = {}
# #             whisper_main_segment = {
# #                 "main_text": "",
# #                 "main_start": None,
# #                 "main_end": None,
# #                 "main_duration": 0.0,
# #                 "selection_reason": "whisper_disabled",
# #             }

# #             if use_whisper:
# #                 whisper_asr_text_full, whisper_raw_full = transcribe_audio_whisper(
# #                     wav_path=wav_path,
# #                     whisper_model=whisper_model,
# #                     language=None,
# #                 )

# #                 if use_main_whisper_segment_reference:
# #                     whisper_main_segment = select_main_whisper_segment_text(
# #                         whisper_result=whisper_raw_full,
# #                         min_segment_duration_sec=min_main_whisper_segment_duration_sec,
# #                         min_segment_tokens=min_main_whisper_segment_tokens,
# #                     )

# #             wide_vad_wav_path = output_continuous_dir / f"{sample_id}_wide_vad.wav"
# #             wide_whisper_wav_path = output_continuous_dir / f"{sample_id}_wide_whisper.wav"

# #             wide_vad_build = build_wide_interval_crop(
# #                 y_full=y_original,
# #                 sr=sr,
# #                 crop_start_sec=speech_timestamps_original[0]["start"] - wide_crop_left_pad_sec,
# #                 crop_end_sec=speech_timestamps_original[-1]["end"] + wide_crop_right_pad_sec,
# #                 speech_timestamps_sec=speech_timestamps_original,
# #                 out_wav_path=wide_vad_wav_path,
# #             )

# #             wide_whisper_build = None
# #             if (
# #                 whisper_main_segment.get("main_start") is not None
# #                 and whisper_main_segment.get("main_end") is not None
# #                 and safe_float(whisper_main_segment.get("main_end")) > safe_float(whisper_main_segment.get("main_start"))
# #             ):
# #                 wide_whisper_build = build_wide_interval_crop(
# #                     y_full=y_original,
# #                     sr=sr,
# #                     crop_start_sec=safe_float(whisper_main_segment["main_start"]) - whisper_segment_crop_left_pad_sec,
# #                     crop_end_sec=safe_float(whisper_main_segment["main_end"]) + whisper_segment_crop_right_pad_sec,
# #                     speech_timestamps_sec=speech_timestamps_original,
# #                     out_wav_path=wide_whisper_wav_path,
# #                 )

# #             if main_audio_mode == "wide_whisper_segment_crop":
# #                 if wide_whisper_build is not None:
# #                     chosen_build = wide_whisper_build
# #                     main_audio_selection_reason = "wide_crop_around_longest_reasonable_whisper_segment"
# #                 elif fallback_to_wide_vad_crop and wide_vad_build is not None:
# #                     chosen_build = wide_vad_build
# #                     main_audio_selection_reason = "fallback_wide_vad_crop_because_whisper_segment_missing"
# #                 else:
# #                     chosen_build = None
# #                     main_audio_selection_reason = "failed_wide_whisper_segment_crop"

# #                 if chosen_build is None:
# #                     skipped_count += 1
# #                     skip_record = {
# #                         "index": idx,
# #                         "id": sample_id,
# #                         "source_video": str(video_path),
# #                         "audio_path": str(wav_path),
# #                         "reason": "main_audio_crop_failed",
# #                         "main_audio_mode": main_audio_mode,
# #                         "main_audio_selection_reason": main_audio_selection_reason,
# #                         "whisper_main_segment": whisper_main_segment,
# #                         "speech_stats": speech_stats,
# #                         "metadata": row,
# #                     }
# #                     f_skip.write(json_dumps(skip_record) + "\n")
# #                     print(f"[SKIP] Main audio crop failed: {sample_id}")
# #                     continue

# #                 final_audio_path = Path(chosen_build["audio_path"])
# #                 final_audio_duration = chosen_build["duration"]
# #                 final_speech_timestamps = chosen_build["speech_timestamps_crop"]
# #                 final_crop_start_original_audio = chosen_build["crop_start_original_audio"]
# #                 final_crop_end_original_audio = chosen_build["crop_end_original_audio"]

# #             elif main_audio_mode == "wide_vad_crop":
# #                 if wide_vad_build is None:
# #                     skipped_count += 1
# #                     skip_record = {
# #                         "index": idx,
# #                         "id": sample_id,
# #                         "source_video": str(video_path),
# #                         "audio_path": str(wav_path),
# #                         "reason": "wide_vad_crop_failed",
# #                         "speech_stats": speech_stats,
# #                         "metadata": row,
# #                     }
# #                     f_skip.write(json_dumps(skip_record) + "\n")
# #                     print(f"[SKIP] Wide VAD crop failed: {sample_id}")
# #                     continue

# #                 final_audio_path = Path(wide_vad_build["audio_path"])
# #                 final_audio_duration = wide_vad_build["duration"]
# #                 final_speech_timestamps = wide_vad_build["speech_timestamps_crop"]
# #                 final_crop_start_original_audio = wide_vad_build["crop_start_original_audio"]
# #                 final_crop_end_original_audio = wide_vad_build["crop_end_original_audio"]
# #                 main_audio_selection_reason = "wide_crop_around_first_to_last_vad_speech"

# #             elif main_audio_mode == "full_audio":
# #                 final_audio_path = wav_path
# #                 final_audio_duration = round(duration, 3)
# #                 final_speech_timestamps = [
# #                     {
# #                         "start": seg["start"],
# #                         "end": seg["end"],
# #                         "source_start": seg["start"],
# #                         "source_end": seg["end"],
# #                     }
# #                     for seg in speech_timestamps_original
# #                 ]
# #                 final_crop_start_original_audio = 0.0
# #                 final_crop_end_original_audio = round(duration, 3)
# #                 main_audio_selection_reason = "full_audio_preserves_all_speech_vad_used_for_filtering_only"

# #             elif main_audio_mode == "vad_continuous_crop":
# #                 final_audio_path = Path(continuous_build["audio_path"])
# #                 final_audio_duration = continuous_build["duration"]
# #                 final_speech_timestamps = continuous_build["speech_timestamps_crop"]
# #                 final_crop_start_original_audio = continuous_build["crop_start_original_audio"]
# #                 final_crop_end_original_audio = continuous_build["crop_end_original_audio"]
# #                 main_audio_selection_reason = "tight_vad_continuous_crop"

# #             else:
# #                 raise ValueError(
# #                     f"Unknown main_audio_mode={main_audio_mode}. "
# #                     "Use 'wide_whisper_segment_crop', 'wide_vad_crop', "
# #                     "'full_audio', or 'vad_continuous_crop'."
# #                 )

# #             # Re-run Whisper on the chosen final audio crop so the transcript
# #             # matches the actual training audio. If final audio is full audio,
# #             # reuse the full-audio result.
# #             if use_whisper and str(final_audio_path) == str(wav_path):
# #                 whisper_asr_text = whisper_asr_text_full
# #                 whisper_raw = whisper_raw_full
# #             elif use_whisper:
# #                 whisper_asr_text, whisper_raw = transcribe_audio_whisper(
# #                     wav_path=final_audio_path,
# #                     whisper_model=whisper_model,
# #                     language=None,
# #                 )
# #             else:
# #                 whisper_asr_text = ""
# #                 whisper_raw = {}

# #             whisper_language = whisper_raw.get("language") if isinstance(whisper_raw, dict) else None

# #             if use_whisper and skip_non_english and not is_english_language_code(whisper_language):
# #                 skipped_count += 1
# #                 skip_record = {
# #                     "index": idx,
# #                     "id": sample_id,
# #                     "source_video": str(video_path),
# #                     "audio_path": str(wav_path),
# #                     "selected_audio_path": str(final_audio_path),
# #                     "reason": "non_english_whisper_language",
# #                     "whisper_asr_text": whisper_asr_text,
# #                     "whisper_language": whisper_language,
# #                     "main_audio_mode": main_audio_mode,
# #                     "main_audio_selection_reason": main_audio_selection_reason,
# #                     "whisper_main_segment": whisper_main_segment,
# #                     "speech_stats": speech_stats,
# #                     "metadata": row,
# #                 }
# #                 f_skip.write(json_dumps(skip_record) + "\n")
# #                 print(f"[SKIP] Non-English Whisper language: {sample_id} | lang={whisper_language}")
# #                 continue

# #             if use_whisper and looks_like_bad_transcript(whisper_asr_text):
# #                 skipped_count += 1
# #                 skip_record = {
# #                     "index": idx,
# #                     "id": sample_id,
# #                     "source_video": str(video_path),
# #                     "audio_path": str(wav_path),
# #                     "selected_audio_path": str(final_audio_path),
# #                     "reason": "empty_or_invalid_whisper_asr",
# #                     "whisper_asr_text": whisper_asr_text,
# #                     "whisper_language": whisper_language,
# #                     "main_audio_mode": main_audio_mode,
# #                     "main_audio_selection_reason": main_audio_selection_reason,
# #                     "whisper_main_segment": whisper_main_segment,
# #                     "speech_stats": speech_stats,
# #                     "metadata": row,
# #                 }
# #                 f_skip.write(json_dumps(skip_record) + "\n")
# #                 print(f"[SKIP] Empty/invalid Whisper ASR: {sample_id}")
# #                 continue

# #             try:
# #                 acoustic_features, acoustic_summary = extract_parselmouth_features(final_audio_path)
# #             except Exception as ex:
# #                 print(f"[WARN] Parselmouth failed for {sample_id}: {ex}")
# #                 acoustic_features = {}
# #                 acoustic_summary = "acoustic features unavailable"

# #             if use_flamingo:
# #                 try:
# #                     speech_flamingo, tone_flamingo, flamingo_raw = generate_flamingo_speech_and_tone(
# #                         audio_path=final_audio_path,
# #                         model=flamingo_model,
# #                         processor=flamingo_processor,
# #                     )
# #                 except Exception as ex:
# #                     print(f"[WARN] Flamingo failed for {sample_id}: {ex}")
# #                     speech_flamingo = "unclear speech"
# #                     tone_flamingo = "unclear vocal tone"
# #                     flamingo_raw = ""
# #             else:
# #                 speech_flamingo = "not generated"
# #                 tone_flamingo = "not generated"
# #                 flamingo_raw = ""

# #             intermediate_record = {
# #                 "id": sample_id,
# #                 "dataset": dataset_name,
# #                 "split": split,
# #                 "index": idx,

# #                 "source_video": str(video_path),
# #                 "audio_path": str(final_audio_path),
# #                 "original_audio_path": str(wav_path),

# #                 # Audit files. These are not the main training audio when main_audio_mode="full_audio".
# #                 "vad_continuous_audio_path": continuous_build["audio_path"],
# #                 "speech_only_audio_path": None if speech_only_build is None else speech_only_build["audio_path"],

# #                 "main_audio_mode": main_audio_mode,
# #                 "main_audio_selection_reason": main_audio_selection_reason,
# #                 "wide_vad_audio_path": None if wide_vad_build is None else wide_vad_build["audio_path"],
# #                 "wide_whisper_audio_path": None if wide_whisper_build is None else wide_whisper_build["audio_path"],

# #                 "utterance": utterance,
# #                 "emotion": emotion,

# #                 "whisper_asr_text": whisper_asr_text,
# #                 "whisper_main_segment_text": whisper_main_segment.get("main_text", ""),
# #                 "whisper_main_segment": whisper_main_segment,

# #                 # Avoid storing full Whisper segment-level output by default because it can be large.
# #                 "whisper_raw_language": whisper_language,

# #                 "speech_flamingo": speech_flamingo,
# #                 "tone_flamingo": tone_flamingo,
# #                 "flamingo_raw": flamingo_raw,

# #                 "parselmouth_features": acoustic_features,
# #                 "parselmouth_acoustic_summary": acoustic_summary,

# #                 "start": 0.0,
# #                 "end": round(final_audio_duration, 3),
# #                 "speech_timestamps_final": final_speech_timestamps,

# #                 "original_audio_start": 0.0,
# #                 "original_audio_end": round(duration, 3),
# #                 "crop_start_original_audio": final_crop_start_original_audio,
# #                 "crop_end_original_audio": final_crop_end_original_audio,

# #                 # VAD crop audit boundaries.
# #                 "vad_crop_start_original_audio": continuous_build["crop_start_original_audio"],
# #                 "vad_crop_end_original_audio": continuous_build["crop_end_original_audio"],
# #                 "vad_speech_timestamps_crop": continuous_build["speech_timestamps_crop"],
# #                 "speech_timestamps_original": speech_timestamps_original,

# #                 "speech_stats": speech_stats,
# #                 "filter_reason": filter_reason,

# #                 "metadata": row,
# #             }

# #             f_out.write(json_dumps(intermediate_record) + "\n")
# #             written_count += 1

# #             if written_count % 25 == 0:
# #                 print(
# #                     f"[PASS 1] Written {written_count} intermediate records | "
# #                     f"skipped={skipped_count} | id={sample_id}"
# #                 )

# #     print("=" * 80)
# #     print("Pass 1 complete.")
# #     print(f"Intermediate JSONL: {intermediate_jsonl}")
# #     print(f"Pass-1 skipped JSONL: {pass1_skipped_jsonl}")
# #     print(f"Intermediate records written: {written_count}")
# #     print(f"Pass-1 skipped: {skipped_count}")
# #     print("=" * 80)

# #     # Important memory cleanup before Qwen.
# #     cleanup_torch_models(
# #         whisper_model,
# #         flamingo_model,
# #         flamingo_processor,
# #         vad_model,
# #     )

# #     return intermediate_jsonl, pass1_skipped_jsonl


# # # ============================================================
# # # Run configuration
# # # ============================================================

# # if __name__ == "__main__":
# #     build_dfew_mafw_intermediate_pass(
# #         dataset_name="MAFW", #DFEW
# #         annotation_csv=Path("./MAFW/train.txt"),
# #         video_root=Path("./MAFW"),
# #         output_root=Path("./mafw_validated_audio_timeline_final_final"),
# #         split="train",

# #         video_column_candidates=("video", "video_name", "file", "file_name", "path", "clip", "Video", "File"),
# #         emotion_column_candidates=("emotion", "label", "expression", "category", "Emotion", "Label"),

# #         sr=16000,
# #         max_samples=None,

# #         # Main audio selection.
# #         main_audio_mode="wide_whisper_segment_crop",
# #         wide_crop_left_pad_sec=0.50,
# #         wide_crop_right_pad_sec=0.50,
# #         whisper_segment_crop_left_pad_sec=0.30,
# #         whisper_segment_crop_right_pad_sec=0.50,
# #         fallback_to_wide_vad_crop=False,

# #         # VAD.
# #         vad_threshold=0.30,
# #         min_speech_duration_ms=150,
# #         min_silence_duration_ms=300,
# #         speech_pad_ms=80,

# #         # Continuous crop audit.
# #         continuous_left_pad_sec=0.05,
# #         continuous_right_pad_sec=0.08,

# #         # Optional audit audio only.
# #         build_speech_only_audit_audio=True,
# #         speech_only_merge_gap_sec=0.10,
# #         speech_only_silence_between_segments_sec=0.08,

# #         # Filtering.
# #         enable_speech_filtering=True,
# #         min_clip_duration_sec=0.7,
# #         min_total_speech_sec=0.6,
# #         min_longest_segment_sec=0.35,
# #         min_speech_ratio=0.05,
# #         max_speech_ratio=None,
# #         min_speech_rms_db=-48.0,
# #         min_speech_peak_db=-38.0,

# #         # Pass 1 models.
# #         use_whisper=True,
# #         whisper_model_name="large-v3",
# #         skip_non_english=True,
# #         use_main_whisper_segment_reference=True,
# #         min_main_whisper_segment_duration_sec=0.35,
# #         min_main_whisper_segment_tokens=2,

# #         use_flamingo=True,
# #         flamingo_model_id="nvidia/audio-flamingo-next-think-hf",

# #         overwrite_audio=False,
# #     )
# from pathlib import Path
# import json
# import re
# import subprocess
# import math

# import numpy as np
# import pandas as pd
# import soundfile as sf
# import torch
# import parselmouth


# # ============================================================
# # This script is Pass 1 only:
# #   video/audio extraction + VAD + Whisper + Flamingo + acoustic features
# # It writes the intermediate JSONL consumed by tone_annotation_pipeline.py.
# # No Qwen/text LLM is loaded here.
# #
# # Cleaned version for DFEW/MAFW without golden utterances:
# # - keeps the original wide-Whisper / wide-VAD / full-audio selection logic
# # - does NOT include MELD-style gold-utterance chunk matching, insertion
# #   rejection, text-guided boundary trimming, text-guided verification,
# #   or WhisperX gold-text refinement
# # - adds conservative VAD gap merging for silence/breath-like gaps before
# #   building speech-only audit/rebuild chunks; the default main audio policy
# #   remains unchanged
# # ============================================================


# # ============================================================
# # Emotion label normalization
# # ============================================================

# DFEW_EMOTION_MAP = {
#     "1": "happy",
#     "2": "sad",
#     "3": "neutral",
#     "4": "angry",
#     "5": "surprise",
#     "6": "disgust",
#     "7": "fear",
# }

# EMOTION_NORMALIZATION_MAP = {
#     "happiness": "happy",
#     "sadness": "sad",
#     "anger": "angry",
#     "surprised": "surprise",
#     "neutrality": "neutral",
# }

# def make_safe_id(x: str) -> str:
#     x = str(x)
#     x = Path(x).stem
#     x = re.sub(r"[^a-zA-Z0-9_\-]+", "_", x)
#     return x


# def safe_get(row, possible_keys, default=None):
#     for key in possible_keys:
#         if key in row and pd.notna(row[key]):
#             return row[key]
#     return default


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


# def normalize_text(text: str) -> str:
#     """
#     Unicode-aware normalization.

#     The old version kept only [a-z0-9], which erased valid non-English
#     Whisper transcripts and made them look empty. This keeps letters and
#     numbers from any language.
#     """
#     text = str(text or "").lower()
#     text = re.sub(r"[^\w\s']", " ", text, flags=re.UNICODE)
#     text = re.sub(r"_+", " ", text)
#     text = re.sub(r"\s+", " ", text).strip()
#     return text


# def tokenize_text(text: str):
#     text = normalize_text(text)
#     return [] if not text else text.split()


# def find_video_path(video_root: Path, video_name: str):
#     video_name = str(video_name)

#     candidates = [
#         video_root / video_name,
#         video_root / f"{video_name}.mp4",
#         video_root / f"{video_name}.avi",
#         video_root / f"{video_name}.mov",
#         video_root / f"{video_name}.mkv",
#         video_root / f"{video_name}.webm",
#     ]

#     for path in candidates:
#         if path.exists():
#             return path

#     stem = Path(video_name).stem
#     video_exts = {".mp4", ".avi", ".mov", ".mkv", ".webm"}

#     for m in video_root.rglob(f"{stem}.*"):
#         if m.suffix.lower() in video_exts:
#             return m

#     return None


# def extract_audio(video_path: Path, wav_path: Path, sr: int = 16000, overwrite: bool = False):
#     wav_path.parent.mkdir(parents=True, exist_ok=True)

#     if wav_path.exists() and not overwrite:
#         return True

#     cmd = [
#         "ffmpeg", "-y",
#         "-i", str(video_path),
#         "-vn",
#         "-ac", "1",
#         "-ar", str(sr),
#         str(wav_path),
#     ]

#     try:
#         subprocess.run(
#             cmd,
#             check=True,
#             stdout=subprocess.DEVNULL,
#             stderr=subprocess.DEVNULL,
#         )
#         return wav_path.exists()
#     except subprocess.CalledProcessError:
#         return False


# def load_wav_mono(wav_path: Path):
#     y, sr = sf.read(wav_path, dtype="float32")
#     if y.ndim > 1:
#         y = y.mean(axis=1)
#     return y, sr


# def write_wav(wav_path: Path, y: np.ndarray, sr: int):
#     wav_path.parent.mkdir(parents=True, exist_ok=True)
#     sf.write(wav_path, y.astype(np.float32), sr)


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



# def extract_gap_energy_features(
#     y_full: np.ndarray,
#     sr: int,
#     start_sec: float,
#     end_sec: float,
#     frame_sec: float = 0.05,
#     hop_sec: float = 0.025,
# ):
#     """
#     Lightweight acoustic features for a VAD gap.

#     This intentionally avoids text/Whisper/gold-utterance assumptions. It is
#     used only to decide whether the gap between two VAD speech chunks is safe
#     to keep as part of a continuous source interval.
#     """
#     audio_duration = len(y_full) / sr if sr > 0 else 0.0
#     start_sec = max(0.0, min(audio_duration, safe_float(start_sec, 0.0)))
#     end_sec = max(0.0, min(audio_duration, safe_float(end_sec, 0.0)))

#     s = max(0, int(round(start_sec * sr)))
#     e = min(len(y_full), int(round(end_sec * sr)))

#     if e <= s:
#         return {
#             "duration": 0.0,
#             "rms_db": -100.0,
#             "peak_db": -100.0,
#             "zcr": 0.0,
#             "frame_rms_mean_db": -100.0,
#             "frame_rms_std_db": 0.0,
#             "frame_rms_range_db": 0.0,
#             "valid_audio": False,
#         }

#     y = y_full[s:e].astype(np.float32)
#     duration = len(y) / sr

#     gap_rms_db = rms_db(y)
#     gap_peak_db = peak_db(y)

#     if len(y) > 1:
#         zcr = float(np.mean(np.abs(np.diff(np.signbit(y).astype(np.int32)))))
#     else:
#         zcr = 0.0

#     frame_len = max(1, int(round(frame_sec * sr)))
#     hop_len = max(1, int(round(hop_sec * sr)))

#     frame_rms_values = []
#     if len(y) <= frame_len:
#         frame_rms_values.append(rms_db(y))
#     else:
#         for frame_start in range(0, len(y) - frame_len + 1, hop_len):
#             frame = y[frame_start:frame_start + frame_len]
#             if len(frame) > 0:
#                 frame_rms_values.append(rms_db(frame))

#     if frame_rms_values:
#         arr = np.asarray(frame_rms_values, dtype=np.float32)
#         frame_rms_mean_db = float(np.mean(arr))
#         frame_rms_std_db = float(np.std(arr))
#         frame_rms_range_db = float(np.max(arr) - np.min(arr))
#     else:
#         frame_rms_mean_db = gap_rms_db
#         frame_rms_std_db = 0.0
#         frame_rms_range_db = 0.0

#     return {
#         "duration": round(duration, 3),
#         "rms_db": round(float(gap_rms_db), 3),
#         "peak_db": round(float(gap_peak_db), 3),
#         "zcr": round(float(zcr), 5),
#         "frame_rms_mean_db": round(float(frame_rms_mean_db), 3),
#         "frame_rms_std_db": round(float(frame_rms_std_db), 3),
#         "frame_rms_range_db": round(float(frame_rms_range_db), 3),
#         "valid_audio": True,
#     }


# def classify_gap_as_silence_or_breath(
#     y_full: np.ndarray,
#     sr: int,
#     start_sec: float,
#     end_sec: float,
#     silence_rms_db: float = -45.0,
#     silence_peak_db: float = -35.0,
#     breath_rms_db: float = -32.0,
#     breath_peak_db: float = -22.0,
#     max_breath_frame_std_db: float = 8.0,
#     max_breath_frame_range_db: float = 20.0,
# ):
#     """
#     Classify a gap between VAD chunks.

#     keep_in_merge=True means the gap is low-energy enough to treat as silence,
#     breath, or a quiet pause. This function deliberately does NOT include a
#     laughter detector and does not use text matching.
#     """
#     feats = extract_gap_energy_features(
#         y_full=y_full,
#         sr=sr,
#         start_sec=start_sec,
#         end_sec=end_sec,
#     )

#     if not feats["valid_audio"]:
#         label = "empty_gap"
#         keep = True
#         reason = "empty_or_invalid_gap"
#     elif feats["rms_db"] <= silence_rms_db and feats["peak_db"] <= silence_peak_db:
#         label = "silence"
#         keep = True
#         reason = "very_low_energy_gap"
#     elif (
#         feats["rms_db"] <= breath_rms_db
#         and feats["peak_db"] <= breath_peak_db
#         and feats["frame_rms_std_db"] <= max_breath_frame_std_db
#         and feats["frame_rms_range_db"] <= max_breath_frame_range_db
#     ):
#         label = "breath_or_quiet_pause"
#         keep = True
#         reason = "low_energy_stable_gap"
#     else:
#         label = "active_or_voiced_gap"
#         keep = False
#         reason = "gap_energy_too_active_to_merge"

#     return {
#         "start": round(safe_float(start_sec, 0.0), 3),
#         "end": round(safe_float(end_sec, 0.0), 3),
#         "duration": round(max(0.0, safe_float(end_sec, 0.0) - safe_float(start_sec, 0.0)), 3),
#         "class": label,
#         "keep_in_merge": bool(keep),
#         "reason": reason,
#         "features": feats,
#     }


# def merge_vad_intervals_across_silence_breath_gaps(
#     y_full: np.ndarray,
#     sr: int,
#     speech_timestamps_sec,
#     close_gap_merge_sec: float = 0.10,
#     max_silence_breath_gap_sec: float = 0.60,
#     silence_rms_db: float = -45.0,
#     silence_peak_db: float = -35.0,
#     breath_rms_db: float = -32.0,
#     breath_peak_db: float = -22.0,
#     max_breath_frame_std_db: float = 8.0,
#     max_breath_frame_range_db: float = 20.0,
# ):
#     """
#     Merge adjacent VAD intervals when the gap between them is safe to keep.

#     Two merge cases:
#     1. Very small VAD fragmentation gaps are merged directly, matching the old
#        merge_intervals(..., gap_sec=...) behavior.
#     2. Larger gaps are merged only if they are classified as silence or
#        breath/quiet-pause using low-level energy features.

#     This affects chunk rebuilding/audit audio only. It does not use gold text,
#     Whisper text, or laughter detection.
#     """
#     if not speech_timestamps_sec:
#         return [], {
#             "enabled": True,
#             "num_input_intervals": 0,
#             "num_output_intervals": 0,
#             "gap_decisions": [],
#             "reason": "no_input_intervals",
#         }

#     intervals = sorted(
#         [
#             {
#                 "start": round(safe_float(seg.get("start", 0.0), 0.0), 3),
#                 "end": round(safe_float(seg.get("end", 0.0), 0.0), 3),
#             }
#             for seg in speech_timestamps_sec
#             if safe_float(seg.get("end", 0.0), 0.0) > safe_float(seg.get("start", 0.0), 0.0)
#         ],
#         key=lambda x: x["start"],
#     )

#     if not intervals:
#         return [], {
#             "enabled": True,
#             "num_input_intervals": len(speech_timestamps_sec),
#             "num_output_intervals": 0,
#             "gap_decisions": [],
#             "reason": "no_valid_input_intervals",
#         }

#     close_gap_merge_sec = max(0.0, safe_float(close_gap_merge_sec, 0.0))
#     max_silence_breath_gap_sec = max(0.0, safe_float(max_silence_breath_gap_sec, 0.0))

#     merged = [dict(intervals[0])]
#     gap_decisions = []

#     for seg in intervals[1:]:
#         prev = merged[-1]
#         gap_start = safe_float(prev["end"], 0.0)
#         gap_end = safe_float(seg["start"], 0.0)
#         gap_dur = gap_end - gap_start

#         if gap_dur <= close_gap_merge_sec:
#             decision = {
#                 "start": round(gap_start, 3),
#                 "end": round(gap_end, 3),
#                 "duration": round(max(0.0, gap_dur), 3),
#                 "class": "tiny_or_overlapping_gap",
#                 "keep_in_merge": True,
#                 "reason": "gap_within_close_gap_merge_sec",
#                 "features": None,
#             }
#             should_merge = True
#         elif gap_dur <= max_silence_breath_gap_sec:
#             decision = classify_gap_as_silence_or_breath(
#                 y_full=y_full,
#                 sr=sr,
#                 start_sec=gap_start,
#                 end_sec=gap_end,
#                 silence_rms_db=silence_rms_db,
#                 silence_peak_db=silence_peak_db,
#                 breath_rms_db=breath_rms_db,
#                 breath_peak_db=breath_peak_db,
#                 max_breath_frame_std_db=max_breath_frame_std_db,
#                 max_breath_frame_range_db=max_breath_frame_range_db,
#             )
#             should_merge = bool(decision["keep_in_merge"])
#         else:
#             decision = {
#                 "start": round(gap_start, 3),
#                 "end": round(gap_end, 3),
#                 "duration": round(max(0.0, gap_dur), 3),
#                 "class": "long_gap_not_checked",
#                 "keep_in_merge": False,
#                 "reason": "gap_longer_than_max_silence_breath_gap_sec",
#                 "features": None,
#             }
#             should_merge = False

#         gap_decisions.append(decision)

#         if should_merge:
#             old_end = prev["end"]
#             prev["end"] = max(prev["end"], seg["end"])
#             prev.setdefault("merged_from", []).append({
#                 "start": seg["start"],
#                 "end": seg["end"],
#             })
#             prev.setdefault("kept_gaps", []).append({
#                 **decision,
#                 "previous_interval_end_before_merge": round(old_end, 3),
#                 "next_interval_start": round(seg["start"], 3),
#             })
#         else:
#             merged.append(dict(seg))

#     debug = {
#         "enabled": True,
#         "num_input_intervals": len(intervals),
#         "num_output_intervals": len(merged),
#         "num_gaps_checked": len(gap_decisions),
#         "num_gaps_merged": sum(1 for d in gap_decisions if d.get("keep_in_merge")),
#         "close_gap_merge_sec": round(close_gap_merge_sec, 3),
#         "max_silence_breath_gap_sec": round(max_silence_breath_gap_sec, 3),
#         "silence_rms_db": round(silence_rms_db, 3),
#         "silence_peak_db": round(silence_peak_db, 3),
#         "breath_rms_db": round(breath_rms_db, 3),
#         "breath_peak_db": round(breath_peak_db, 3),
#         "max_breath_frame_std_db": round(max_breath_frame_std_db, 3),
#         "max_breath_frame_range_db": round(max_breath_frame_range_db, 3),
#         "gap_decisions": gap_decisions,
#         "reason": "completed",
#     }

#     return merged, debug


# def json_dumps(x):
#     return json.dumps(x, ensure_ascii=False)


# def normalize_emotion_label(x, dataset_name: str):
#     """
#     Normalize emotion labels while preserving unknown/custom labels.

#     For DFEW numeric labels:
#         1 happy, 2 sad, 3 neutral, 4 angry, 5 surprise, 6 disgust, 7 fear
#     """
#     if x is None:
#         return None

#     try:
#         if pd.isna(x):
#             return None
#     except Exception:
#         pass

#     label = str(x).strip()
#     if not label:
#         return None

#     try:
#         f = float(label)
#         if f.is_integer():
#             label_numeric = str(int(f))
#         else:
#             label_numeric = label
#     except Exception:
#         label_numeric = label

#     if str(dataset_name).upper() == "DFEW" and label_numeric in DFEW_EMOTION_MAP:
#         return DFEW_EMOTION_MAP[label_numeric]

#     low = label.lower().strip()
#     return EMOTION_NORMALIZATION_MAP.get(low, low)


# def looks_like_bad_transcript(text: str):
#     """
#     Lightweight transcript sanity check.

#     Unicode-safe: does not reject valid non-English transcripts simply because
#     they contain non-Latin characters. It only catches empty strings, common
#     boilerplate/noise phrases, and single English filler tokens.
#     """
#     raw = str(text or "").strip()
#     if not raw:
#         return True

#     text_norm = normalize_text(raw)
#     tokens = tokenize_text(raw)

#     if len(tokens) == 0:
#         return True

#     bad_phrases = {
#         "thank you for watching",
#         "thanks for watching",
#         "thanks for watching this video",
#         "subscribe",
#         "like and subscribe",
#         "music",
#         "applause",
#         "subtitle",
#         "caption",
#         "inaudible",
#         "no speech",
#         "unclear speech",
#         "not generated",
#     }

#     if any(p in text_norm for p in bad_phrases):
#         return True

#     # Only reject one-token filler words when that token is Latin/English-like.
#     # This avoids treating valid one-token non-English utterances as bad.
#     if len(tokens) == 1 and re.fullmatch(r"[a-z']+", tokens[0]):
#         if tokens[0] in {"uh", "um", "ah", "oh", "hmm", "hm"}:
#             return True

#     return False


# def is_english_language_code(lang):
#     if lang is None:
#         return False
#     lang = str(lang).strip().lower()
#     return lang in {"en", "eng", "english"}


# def summarize_speech_segments(speech_timestamps_sec, duration: float):
#     segment_durations = [
#         max(0.0, seg["end"] - seg["start"])
#         for seg in speech_timestamps_sec
#     ]

#     total_speech_duration = float(sum(segment_durations))
#     longest_speech_segment = float(max(segment_durations)) if segment_durations else 0.0
#     speech_ratio = float(total_speech_duration / duration) if duration > 0 else 0.0

#     gaps = []
#     if speech_timestamps_sec:
#         sorted_segs = sorted(speech_timestamps_sec, key=lambda x: x["start"])
#         prev_end = 0.0
#         for seg in sorted_segs:
#             if seg["start"] > prev_end:
#                 gaps.append(seg["start"] - prev_end)
#             prev_end = max(prev_end, seg["end"])
#         if duration > prev_end:
#             gaps.append(duration - prev_end)

#     return {
#         "num_speech_segments": len(segment_durations),
#         "total_speech_duration": round(total_speech_duration, 3),
#         "longest_speech_segment": round(longest_speech_segment, 3),
#         "speech_ratio": round(speech_ratio, 4),
#         "max_non_speech_gap": round(max(gaps), 3) if gaps else 0.0,
#     }


# def should_keep_audio(
#     duration: float,
#     y_original: np.ndarray,
#     y_speech_concat: np.ndarray,
#     speech_timestamps_sec,
#     min_clip_duration_sec: float = 0.7,
#     min_total_speech_sec: float = 0.6,
#     min_longest_segment_sec: float = 0.35,
#     min_speech_ratio: float = 0.05,
#     max_speech_ratio: float | None = None,
#     min_speech_rms_db: float = -48.0,
#     min_speech_peak_db: float = -38.0,
# ):
#     speech_stats = summarize_speech_segments(speech_timestamps_sec, duration)

#     energy_stats = {
#         "original_rms_db": round(rms_db(y_original), 2),
#         "speech_rms_db": round(rms_db(y_speech_concat), 2),
#         "speech_peak_db": round(peak_db(y_speech_concat), 2),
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


# def load_silero_vad(use_onnx: bool = False):
#     """
#     Load Silero VAD.

#     Preferred path: installed `silero-vad` package:
#         pip install silero-vad

#     Fallback path: Torch Hub, matching the original script behavior.

#     This does not change the downstream VAD logic: the function still returns
#     exactly: model, get_speech_timestamps, read_audio.
#     """
#     try:
#         from silero_vad import (
#             load_silero_vad as _load_silero_vad,
#             read_audio,
#             get_speech_timestamps,
#         )

#         model = _load_silero_vad(onnx=use_onnx)
#         return model, get_speech_timestamps, read_audio

#     except ImportError:
#         model, utils = torch.hub.load(
#             repo_or_dir="snakers4/silero-vad",
#             model="silero_vad",
#             trust_repo=True,
#         )

#         (
#             get_speech_timestamps,
#             save_audio,
#             read_audio,
#             VADIterator,
#             collect_chunks,
#         ) = utils

#         return model, get_speech_timestamps, read_audio


# def get_speech_timestamps_silero(
#     wav_path: Path,
#     model,
#     get_speech_timestamps,
#     read_audio,
#     sr: int = 16000,
#     threshold: float = 0.30,
#     min_speech_duration_ms: int = 150,
#     min_silence_duration_ms: int = 300,
#     speech_pad_ms: int = 80,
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

#     return [
#         {
#             "start": round(seg["start"] / sr, 3),
#             "end": round(seg["end"] / sr, 3),
#         }
#         for seg in speech_timestamps
#     ]


# def build_speech_concat_array(y_full: np.ndarray, sr: int, speech_timestamps_sec):
#     chunks = []

#     for seg in speech_timestamps_sec:
#         s = max(0, int(round(seg["start"] * sr)))
#         e = min(len(y_full), int(round(seg["end"] * sr)))
#         if e > s:
#             chunks.append(y_full[s:e].astype(np.float32))

#     if not chunks:
#         return np.zeros(0, dtype=np.float32)

#     return np.concatenate(chunks, axis=0)


# def build_continuous_speech_crop(
#     y_full: np.ndarray,
#     sr: int,
#     speech_timestamps_sec,
#     out_wav_path: Path,
#     left_pad_sec: float = 0.05,
#     right_pad_sec: float = 0.08,
# ):
#     if len(speech_timestamps_sec) == 0:
#         return None

#     speech_timestamps_sec = sorted(speech_timestamps_sec, key=lambda x: x["start"])

#     audio_duration = len(y_full) / sr
#     crop_start = max(0.0, speech_timestamps_sec[0]["start"] - left_pad_sec)
#     crop_end = min(audio_duration, speech_timestamps_sec[-1]["end"] + right_pad_sec)

#     if crop_end <= crop_start:
#         return None

#     s = max(0, int(round(crop_start * sr)))
#     e = min(len(y_full), int(round(crop_end * sr)))
#     if e <= s:
#         return None

#     y_crop = y_full[s:e].astype(np.float32)
#     write_wav(out_wav_path, y_crop, sr)

#     speech_timestamps_crop = []
#     for seg in speech_timestamps_sec:
#         inter_start = max(seg["start"], crop_start)
#         inter_end = min(seg["end"], crop_end)
#         if inter_end <= inter_start:
#             continue

#         speech_timestamps_crop.append({
#             "start": round(inter_start - crop_start, 3),
#             "end": round(inter_end - crop_start, 3),
#             "source_start": round(inter_start, 3),
#             "source_end": round(inter_end, 3),
#         })

#     return {
#         "audio_path": str(out_wav_path),
#         "duration": round(len(y_crop) / sr, 3),
#         "crop_start_original_audio": round(crop_start, 3),
#         "crop_end_original_audio": round(crop_end, 3),
#         "speech_timestamps_crop": speech_timestamps_crop,
#     }


# def build_wide_interval_crop(
#     y_full: np.ndarray,
#     sr: int,
#     crop_start_sec: float,
#     crop_end_sec: float,
#     speech_timestamps_sec,
#     out_wav_path: Path,
# ):
#     """
#     Build a continuous crop around a chosen interval.

#     Safer than tight VAD cropping:
#     - keeps context and soft speech around the selected segment
#     - avoids keeping the entire clip
#     """
#     audio_duration = len(y_full) / sr

#     crop_start = max(0.0, min(audio_duration, safe_float(crop_start_sec, 0.0)))
#     crop_end = max(0.0, min(audio_duration, safe_float(crop_end_sec, audio_duration)))

#     if crop_end <= crop_start:
#         return None

#     s = max(0, int(round(crop_start * sr)))
#     e = min(len(y_full), int(round(crop_end * sr)))

#     if e <= s:
#         return None

#     y_crop = y_full[s:e].astype(np.float32)
#     write_wav(out_wav_path, y_crop, sr)

#     speech_timestamps_crop = []
#     for seg in speech_timestamps_sec:
#         seg_start = safe_float(seg["start"], 0.0)
#         seg_end = safe_float(seg["end"], 0.0)

#         inter_start = max(seg_start, crop_start)
#         inter_end = min(seg_end, crop_end)

#         if inter_end <= inter_start:
#             continue

#         speech_timestamps_crop.append({
#             "start": round(inter_start - crop_start, 3),
#             "end": round(inter_end - crop_start, 3),
#             "source_start": round(inter_start, 3),
#             "source_end": round(inter_end, 3),
#         })

#     return {
#         "audio_path": str(out_wav_path),
#         "duration": round(len(y_crop) / sr, 3),
#         "crop_start_original_audio": round(crop_start, 3),
#         "crop_end_original_audio": round(crop_end, 3),
#         "speech_timestamps_crop": speech_timestamps_crop,
#     }


# def build_speech_only_rebuild(
#     y_full: np.ndarray,
#     sr: int,
#     speech_timestamps_sec,
#     out_wav_path: Path,
#     merge_gap_sec: float = 0.10,
#     silence_between_segments_sec: float = 0.08,
# ):
#     if len(speech_timestamps_sec) == 0:
#         return None

#     intervals = merge_intervals(speech_timestamps_sec, gap_sec=merge_gap_sec)
#     silence = np.zeros(int(round(silence_between_segments_sec * sr)), dtype=np.float32)

#     chunks = []
#     final_timestamps = []
#     cursor = 0.0

#     for seg in intervals:
#         s = max(0, int(round(seg["start"] * sr)))
#         e = min(len(y_full), int(round(seg["end"] * sr)))
#         if e <= s:
#             continue

#         chunk = y_full[s:e].astype(np.float32)
#         chunk_dur = len(chunk) / sr

#         if chunks and len(silence) > 0:
#             chunks.append(silence)
#             cursor += len(silence) / sr

#         start_final = cursor
#         end_final = cursor + chunk_dur

#         final_timestamps.append({
#             "start": round(start_final, 3),
#             "end": round(end_final, 3),
#             "source_start": round(seg["start"], 3),
#             "source_end": round(seg["end"], 3),
#         })

#         chunks.append(chunk)
#         cursor = end_final

#     if not chunks:
#         return None

#     y_final = np.concatenate(chunks, axis=0)
#     write_wav(out_wav_path, y_final, sr)

#     return {
#         "audio_path": str(out_wav_path),
#         "duration": round(len(y_final) / sr, 3),
#         "speech_timestamps_rebuilt": final_timestamps,
#         "source_intervals": intervals,
#     }


# def load_whisper_asr(model_name: str = "large-v3", device: str | None = None):
#     import whisper

#     if device is None:
#         device = "cuda" if torch.cuda.is_available() else "cpu"

#     return whisper.load_model(model_name, device=device)


# def transcribe_audio_whisper(
#     wav_path: Path,
#     whisper_model,
#     language: str | None = None,
# ):
#     """
#     Transcribe with Whisper.

#     If language=None, Whisper auto-detects the spoken language.
#     This is important for DFEW/MAFW because the speech is not always English.
#     """
#     if whisper_model is None:
#         return "", {}

#     try:
#         kwargs = {
#             "fp16": torch.cuda.is_available(),
#             "verbose": False,
#             "task": "transcribe",
#         }

#         if language is not None:
#             kwargs["language"] = language

#         result = whisper_model.transcribe(
#             str(wav_path),
#             **kwargs,
#         )

#         text = result.get("text", "")
#         return text.strip(), result

#     except Exception as ex:
#         print(f"[WARN] Whisper failed on {wav_path}: {ex}")
#         return "", {}


# def select_main_whisper_segment_text(
#     whisper_result: dict,
#     min_segment_duration_sec: float = 0.35,
#     min_segment_tokens: int = 2,
# ):
#     """
#     Select a stronger speech reference from Whisper segments.

#     Motivation:
#     In DFEW/MAFW, a short extra utterance can appear at the beginning.
#     If we use the whole transcript or the first recognized phrase blindly,
#     a tiny early utterance may dominate. This function picks the longest
#     reasonable Whisper segment as a safer "main utterance" reference.
#     """
#     if not isinstance(whisper_result, dict):
#         return {
#             "main_text": "",
#             "main_start": None,
#             "main_end": None,
#             "main_duration": 0.0,
#             "selection_reason": "missing_whisper_result",
#         }

#     segments = whisper_result.get("segments", [])
#     if not isinstance(segments, list) or len(segments) == 0:
#         return {
#             "main_text": str(whisper_result.get("text", "")).strip(),
#             "main_start": None,
#             "main_end": None,
#             "main_duration": 0.0,
#             "selection_reason": "fallback_full_whisper_text_no_segments",
#         }

#     candidates = []
#     for seg in segments:
#         text = str(seg.get("text", "")).strip()
#         start = safe_float(seg.get("start"), 0.0)
#         end = safe_float(seg.get("end"), start)
#         duration = max(0.0, end - start)
#         tokens = tokenize_text(text)

#         if not text:
#             continue

#         if duration < min_segment_duration_sec and len(tokens) < min_segment_tokens:
#             continue

#         candidates.append({
#             "text": text,
#             "start": round(start, 3),
#             "end": round(end, 3),
#             "duration": round(duration, 3),
#             "num_tokens": len(tokens),
#         })

#     if not candidates:
#         return {
#             "main_text": str(whisper_result.get("text", "")).strip(),
#             "main_start": None,
#             "main_end": None,
#             "main_duration": 0.0,
#             "selection_reason": "fallback_full_whisper_text_no_valid_segments",
#         }

#     # Prefer longer segment; token count breaks ties.
#     best = sorted(
#         candidates,
#         key=lambda x: (x["duration"], x["num_tokens"]),
#         reverse=True,
#     )[0]

#     return {
#         "main_text": best["text"],
#         "main_start": best["start"],
#         "main_end": best["end"],
#         "main_duration": best["duration"],
#         "num_tokens": best["num_tokens"],
#         "selection_reason": "longest_reasonable_whisper_segment",
#         "candidate_segments": candidates,
#     }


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
#         voiced_ratio = len(pitch_values) / max(1, len(pitch.selected_array["frequency"]))
#     else:
#         pitch_mean = pitch_std = pitch_min = pitch_max = pitch_range = 0.0
#         voiced_ratio = 0.0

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

#     if pitch_mean > 0:
#         summary_parts.append(
#             f"average pitch {pitch_mean:.1f} Hz, pitch variation {pitch_std:.1f} Hz, range {pitch_range:.1f} Hz"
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
#             f"average intensity {intensity_mean:.1f} dB, intensity variation {intensity_std:.1f} dB"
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


# def strip_timestamps(text: str) -> str:
#     text = re.sub(
#         r"from\s*<\|?[\d.]+\|?>s?\s*to\s*<\|?[\d.]+\|?>s?",
#         "",
#         text,
#         flags=re.IGNORECASE,
#     )
#     text = re.sub(r"<\|[\d.]+\|>s?", "", text)
#     return text.strip(" .,\n\t")


# def extract_speech_and_tone(text: str):
#     text = clean_model_output(text)

#     speech = ""
#     tone = ""

#     speech_match = re.search(
#         r"\[speech\]\s*:?\s*(.*?)(?=\[tone\]\s*:?|$)",
#         text,
#         flags=re.IGNORECASE | re.DOTALL,
#     )

#     tone_match = re.search(
#         r"\[tone\]\s*:?\s*(.*)",
#         text,
#         flags=re.IGNORECASE | re.DOTALL,
#     )

#     if speech_match:
#         speech = speech_match.group(1).strip(" .,\n\t")

#     if tone_match:
#         tone = tone_match.group(1).strip(" .,\n\t")

#     speech = strip_timestamps(speech)
#     tone = strip_timestamps(tone)

#     if not speech:
#         speech = "unclear speech"

#     if not tone:
#         tone = "unclear vocal tone"

#     return speech, tone


# def generate_flamingo_speech_and_tone(
#     audio_path: Path,
#     model,
#     processor,
#     max_new_tokens: int = 1024,
# ):
#     prompt = (

#         "Reason step by step with timestamps before answering. "
#         "Listen to the speech and extract the spoken words and vocal tone. "
#         "Do not infer the emotion label. "
#         "For [Tone], mention emotional cues such as pitch, loudness, speaking rate, pauses, tension, laughter, "
#         "sighing, uncertainty, crying, shouting, whispering, or breathiness if audible. "
#         "Final answer after thinking must be exactly in this format: "
#         '[Speech]: transcript, [Tone]: description.'
#     )
#         # "Reason step by step with timestamps before answering. "
#         # "Listen to the main foreground speaker's speech, extract the speech transcript, vocal tone and delivery. "
#         # "If there are multiple speakers or overlapping voices, say so in the tone or speech field. "
#         # "Do not infer the emotion label. "
#         # "For [Tone], mention pitch, loudness, speaking rate, pauses, tension, laughter, "
#         # "sighing, uncertainty, crying, shouting, whispering, or breathiness if audible. "
#         # "If speech is not clear, say [Speech]: unclear speech. "
#         # "If there is no clear tone, say [Tone]: unclear vocal tone. "
#         # "Final answer after thinking must be exactly in this format: "
#         # "[Speech]: transcript, [Tone]: description."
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

#     speech, tone = extract_speech_and_tone(output)
#     return speech, tone, output


# def load_annotations(annotation_path: Path):
#     """
#     Robust annotation loader.

#     Supports:
#     1. MAFW-style TXT rows:
#        03747.mp4 anger

#     2. CSV with headers:
#        video,emotion
#        video,label
#        file,category

#     3. CSV without headers:
#        03747.mp4,anger

#     4. Whitespace-separated non-TXT files when needed.
#     """
#     suffix = annotation_path.suffix.lower()

#     if suffix == ".txt":
#         df = pd.read_csv(
#             annotation_path,
#             sep=r"\s+",
#             header=None,
#             names=["video", "emotion"],
#             engine="python",
#         )
#         df.columns = [str(c).strip() for c in df.columns]
#         return df

#     # First try a normal headered CSV.
#     df = pd.read_csv(annotation_path)
#     df.columns = [str(c).strip() for c in df.columns]

#     lower_cols = {str(c).strip().lower() for c in df.columns}
#     known_cols = {
#         "video", "video_name", "file", "file_name", "path", "clip", "clip_name",
#         "id", "video_id", "clip_id", "name",
#         "emotion", "label", "expression", "category", "single_label", "compound_label",
#         "text", "caption", "description", "utterance", "transcript",
#     }

#     has_known_col = len(lower_cols.intersection(known_cols)) > 0

#     # If no recognizable headers, retry as headerless CSV.
#     if not has_known_col:
#         try:
#             df_no_header = pd.read_csv(annotation_path, header=None)
#             if df_no_header.shape[1] >= 2:
#                 df_no_header = df_no_header.iloc[:, :2]
#                 df_no_header.columns = ["video", "emotion"]
#                 return df_no_header
#         except Exception:
#             pass

#         # Last fallback: whitespace separated headerless.
#         try:
#             df_ws = pd.read_csv(
#                 annotation_path,
#                 sep=r"\s+",
#                 header=None,
#                 names=["video", "emotion"],
#                 engine="python",
#             )
#             if df_ws.shape[1] >= 2:
#                 df_ws = df_ws.iloc[:, :2]
#                 df_ws.columns = ["video", "emotion"]
#                 return df_ws
#         except Exception:
#             pass

#     return df


# def cleanup_torch_models(*objs):
#     """
#     Delete large model objects and clear CUDA cache before loading the next model.

#     Use this between:
#         1. Whisper + Flamingo pass
#         2. Qwen final pass
#     """
#     import gc

#     for obj in objs:
#         try:
#             del obj
#         except Exception:
#             pass

#     gc.collect()

#     if torch.cuda.is_available():
#         torch.cuda.empty_cache()
#         torch.cuda.ipc_collect()


# def build_dfew_mafw_intermediate_pass(
#     dataset_name: str,
#     annotation_csv: Path,
#     video_root: Path,
#     output_root: Path,
#     split: str = "train",
#     sr: int = 16000,

#     video_column_candidates=(
#         "video",
#         "video_name",
#         "file",
#         "file_name",
#         "path",
#         "clip",
#         "clip_name",
#         "Video",
#         "Video_Name",
#         "File",
#         "File_Name",
#         "Path",
#         "Clip",
#         "Clip_Name",
#     ),
#     id_column_candidates=(
#         "id",
#         "video_id",
#         "clip_id",
#         "name",
#         "video_name",
#         "ID",
#         "Video_ID",
#         "Clip_ID",
#         "Name",
#         "Video_Name",
#     ),
#     text_column_candidates=(
#         "text",
#         "caption",
#         "description",
#         "utterance",
#         "transcript",
#         "english_description",
#         "description_en",
#     ),
#     emotion_column_candidates=(
#         "emotion",
#         "label",
#         "expression",
#         "category",
#         "single_label",
#         "compound_label",
#         "Emotion",
#         "Label",
#         "Expression",
#         "Category",
#         "emotion_label",
#         "Emotion_Label",
#     ),

#     max_samples: int | None = None,

#     # VAD
#     vad_threshold: float = 0.30,
#     min_speech_duration_ms: int = 150,
#     min_silence_duration_ms: int = 300,
#     speech_pad_ms: int = 80,
#     silero_use_onnx: bool = False,

#     # Main audio selection
#     # "full_audio" is safest for DFEW/MAFW because VAD may remove soft/emotional speech.
#     # The VAD continuous crop is still saved as an audit file.
#     # Other option: "vad_continuous_crop".
#     main_audio_mode: str = "wide_whisper_segment_crop",

#     # Cropping
#     continuous_left_pad_sec: float = 0.05,
#     continuous_right_pad_sec: float = 0.08,

#     # Wide crop modes:
#     # - wide_whisper_segment_crop: crop around the longest reasonable Whisper segment.
#     # - wide_vad_crop: crop around first-to-last VAD speech with larger padding.
#     # - full_audio: keep full extracted audio.
#     # - vad_continuous_crop: use tight VAD crop.
#     wide_crop_left_pad_sec: float = 0.50,
#     wide_crop_right_pad_sec: float = 0.50,
#     whisper_segment_crop_left_pad_sec: float = 0.30,
#     whisper_segment_crop_right_pad_sec: float = 0.50,
#     fallback_to_wide_vad_crop: bool = False,

#     build_speech_only_audit_audio: bool = True,
#     speech_only_merge_gap_sec: float = 0.10,
#     speech_only_silence_between_segments_sec: float = 0.08,

#     # Gap merging between VAD chunks for speech-only rebuild/audit audio.
#     # This keeps silence/breath-like gaps inside a continuous source interval
#     # instead of cutting them out and inserting artificial silence.
#     enable_silence_breath_gap_merge: bool = True,
#     gap_merge_max_silence_breath_gap_sec: float = 0.60,
#     gap_merge_silence_rms_db: float = -45.0,
#     gap_merge_silence_peak_db: float = -35.0,
#     gap_merge_breath_rms_db: float = -32.0,
#     gap_merge_breath_peak_db: float = -22.0,
#     gap_merge_max_breath_frame_std_db: float = 8.0,
#     gap_merge_max_breath_frame_range_db: float = 20.0,

#     # Filtering
#     enable_speech_filtering: bool = True,
#     min_clip_duration_sec: float = 0.7,
#     min_total_speech_sec: float = 0.6,
#     min_longest_segment_sec: float = 0.35,
#     min_speech_ratio: float = 0.05,
#     max_speech_ratio: float | None = None,
#     min_speech_rms_db: float = -48.0,
#     min_speech_peak_db: float = -38.0,

#     # Whisper
#     use_whisper: bool = True,
#     whisper_model_name: str = "large-v3",

#     # If True, pass 1 skips any sample whose selected-audio Whisper language
#     # is not English. This happens before Flamingo/Qwen final processing.
#     skip_non_english: bool = True,

#     # Main Whisper segment reference.
#     # Useful when a tiny extra utterance appears at the beginning.
#     use_main_whisper_segment_reference: bool = True,
#     min_main_whisper_segment_duration_sec: float = 0.35,
#     min_main_whisper_segment_tokens: int = 2,

#     # Flamingo
#     use_flamingo: bool = True,
#     flamingo_model_id: str = "nvidia/audio-flamingo-next-think-hf",

#     overwrite_audio: bool = False,
# ):
#     """
#     First pass:
#     - extracts audio
#     - runs VAD
#     - builds continuous crop as the main audio
#     - optionally builds speech-only audit audio
#     - runs Whisper
#     - extracts Parselmouth features
#     - runs Flamingo
#     - writes intermediate JSONL

#     No Qwen model is loaded in this pass.
#     """
#     output_root.mkdir(parents=True, exist_ok=True)

#     output_audio_dir = output_root / "audio"
#     output_continuous_dir = output_root / "continuous_speech_crop"
#     output_speech_only_dir = output_root / "speech_only_audit"

#     intermediate_jsonl = output_root / f"{dataset_name.lower()}_{split}_intermediate_no_qwen.jsonl"
#     pass1_skipped_jsonl = output_root / f"{dataset_name.lower()}_{split}_pass1_skipped.jsonl"

#     output_audio_dir.mkdir(parents=True, exist_ok=True)
#     output_continuous_dir.mkdir(parents=True, exist_ok=True)
#     output_speech_only_dir.mkdir(parents=True, exist_ok=True)

#     df = load_annotations(annotation_csv)

#     print("Columns:", list(df.columns))
#     print("Number of rows:", len(df))

#     print("Loading Silero VAD...")
#     vad_model, get_speech_timestamps, read_audio = load_silero_vad(
#         use_onnx=silero_use_onnx,
#     )

#     if use_whisper:
#         print("Loading Whisper...")
#         whisper_model = load_whisper_asr(model_name=whisper_model_name)
#     else:
#         whisper_model = None

#     if use_flamingo:
#         print("Loading Flamingo...")
#         flamingo_model, flamingo_processor = load_flamingo_next(
#             model_id=flamingo_model_id,
#         )
#     else:
#         flamingo_model, flamingo_processor = None, None

#     n = len(df) if max_samples is None else min(max_samples, len(df))

#     written_count = 0
#     skipped_count = 0

#     with (
#         intermediate_jsonl.open("w", encoding="utf-8") as f_out,
#         pass1_skipped_jsonl.open("w", encoding="utf-8") as f_skip,
#     ):
#         for idx in range(n):
#             row = df.iloc[idx].to_dict()

#             video_name = safe_get(row, video_column_candidates, default=None)
#             if video_name is None:
#                 video_name = safe_get(
#                     row,
#                     id_column_candidates,
#                     default=f"sample_{idx}",
#                 )

#             video_path = find_video_path(video_root, str(video_name))
#             if video_path is None:
#                 skipped_count += 1
#                 skip_record = {
#                     "index": idx,
#                     "id": str(video_name),
#                     "reason": "missing_video",
#                     "metadata": row,
#                 }
#                 f_skip.write(json_dumps(skip_record) + "\n")
#                 print(f"[SKIP] Missing video for row {idx}: {video_name}")
#                 continue

#             sample_id_raw = safe_get(
#                 row,
#                 id_column_candidates,
#                 default=Path(video_path).stem,
#             )
#             sample_id = make_safe_id(sample_id_raw)

#             utterance = safe_get(row, text_column_candidates, default="")
#             utterance = "" if utterance is None else str(utterance).strip()

#             emotion = safe_get(row, emotion_column_candidates, default=None)
#             emotion = normalize_emotion_label(emotion, dataset_name)

#             wav_path = output_audio_dir / f"{sample_id}.wav"
#             continuous_wav_path = output_continuous_dir / f"{sample_id}_continuous.wav"
#             speech_only_wav_path = output_speech_only_dir / f"{sample_id}_speech_only.wav"

#             ok = extract_audio(
#                 video_path=video_path,
#                 wav_path=wav_path,
#                 sr=sr,
#                 overwrite=overwrite_audio,
#             )

#             if not ok:
#                 skipped_count += 1
#                 skip_record = {
#                     "index": idx,
#                     "id": sample_id,
#                     "source_video": str(video_path),
#                     "reason": "audio_extraction_failed",
#                     "metadata": row,
#                 }
#                 f_skip.write(json_dumps(skip_record) + "\n")
#                 print(f"[SKIP] Audio extraction failed: {video_path}")
#                 continue

#             try:
#                 y_original, read_sr = load_wav_mono(wav_path)
#                 if read_sr != sr:
#                     raise ValueError(f"Expected {sr} Hz but found {read_sr}")
#             except Exception as ex:
#                 skipped_count += 1
#                 skip_record = {
#                     "index": idx,
#                     "id": sample_id,
#                     "source_video": str(video_path),
#                     "audio_path": str(wav_path),
#                     "reason": "could_not_read_wav",
#                     "error": str(ex),
#                     "metadata": row,
#                 }
#                 f_skip.write(json_dumps(skip_record) + "\n")
#                 print(f"[SKIP] Could not read wav {wav_path}: {ex}")
#                 continue

#             duration = len(y_original) / sr

#             if duration <= 0:
#                 skipped_count += 1
#                 skip_record = {
#                     "index": idx,
#                     "id": sample_id,
#                     "source_video": str(video_path),
#                     "audio_path": str(wav_path),
#                     "reason": "empty_audio",
#                     "metadata": row,
#                 }
#                 f_skip.write(json_dumps(skip_record) + "\n")
#                 print(f"[SKIP] Empty audio: {wav_path}")
#                 continue

#             speech_timestamps_original = get_speech_timestamps_silero(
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

#             if len(speech_timestamps_original) == 0:
#                 skipped_count += 1
#                 skip_record = {
#                     "index": idx,
#                     "id": sample_id,
#                     "source_video": str(video_path),
#                     "audio_path": str(wav_path),
#                     "duration": round(duration, 3),
#                     "reason": "no_speech_detected",
#                     "metadata": row,
#                 }
#                 f_skip.write(json_dumps(skip_record) + "\n")
#                 print(f"[SKIP] No speech detected: {sample_id}")
#                 continue

#             if enable_silence_breath_gap_merge:
#                 speech_timestamps_gap_merged, gap_merge_debug = merge_vad_intervals_across_silence_breath_gaps(
#                     y_full=y_original,
#                     sr=sr,
#                     speech_timestamps_sec=speech_timestamps_original,
#                     close_gap_merge_sec=speech_only_merge_gap_sec,
#                     max_silence_breath_gap_sec=gap_merge_max_silence_breath_gap_sec,
#                     silence_rms_db=gap_merge_silence_rms_db,
#                     silence_peak_db=gap_merge_silence_peak_db,
#                     breath_rms_db=gap_merge_breath_rms_db,
#                     breath_peak_db=gap_merge_breath_peak_db,
#                     max_breath_frame_std_db=gap_merge_max_breath_frame_std_db,
#                     max_breath_frame_range_db=gap_merge_max_breath_frame_range_db,
#                 )
#             else:
#                 speech_timestamps_gap_merged = speech_timestamps_original
#                 gap_merge_debug = {
#                     "enabled": False,
#                     "num_input_intervals": len(speech_timestamps_original),
#                     "num_output_intervals": len(speech_timestamps_original),
#                     "gap_decisions": [],
#                     "reason": "disabled",
#                 }

#             y_speech_concat = build_speech_concat_array(
#                 y_full=y_original,
#                 sr=sr,
#                 speech_timestamps_sec=speech_timestamps_original,
#             )

#             keep, filter_reason, speech_stats = should_keep_audio(
#                 duration=duration,
#                 y_original=y_original,
#                 y_speech_concat=y_speech_concat,
#                 speech_timestamps_sec=speech_timestamps_original,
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
#                     "source_video": str(video_path),
#                     "audio_path": str(wav_path),
#                     "duration": round(duration, 3),
#                     "reason": filter_reason,
#                     "speech_stats": speech_stats,
#                     "speech_timestamps_original": speech_timestamps_original,
#                     "speech_timestamps_gap_merged": speech_timestamps_gap_merged,
#                     "gap_merge_debug": gap_merge_debug,
#                     "metadata": row,
#                 }
#                 f_skip.write(json_dumps(skip_record) + "\n")
#                 print(f"[SKIP] {sample_id}: {filter_reason} | {speech_stats}")
#                 continue

#             continuous_build = build_continuous_speech_crop(
#                 y_full=y_original,
#                 sr=sr,
#                 speech_timestamps_sec=speech_timestamps_original,
#                 out_wav_path=continuous_wav_path,
#                 left_pad_sec=continuous_left_pad_sec,
#                 right_pad_sec=continuous_right_pad_sec,
#             )

#             if continuous_build is None:
#                 skipped_count += 1
#                 skip_record = {
#                     "index": idx,
#                     "id": sample_id,
#                     "source_video": str(video_path),
#                     "audio_path": str(wav_path),
#                     "reason": "continuous_crop_failed",
#                     "speech_stats": speech_stats,
#                     "metadata": row,
#                 }
#                 f_skip.write(json_dumps(skip_record) + "\n")
#                 print(f"[SKIP] Continuous crop failed: {sample_id}")
#                 continue

#             if build_speech_only_audit_audio:
#                 speech_only_build = build_speech_only_rebuild(
#                     y_full=y_original,
#                     sr=sr,
#                     speech_timestamps_sec=speech_timestamps_gap_merged,
#                     out_wav_path=speech_only_wav_path,
#                     merge_gap_sec=speech_only_merge_gap_sec,
#                     silence_between_segments_sec=speech_only_silence_between_segments_sec,
#                 )
#             else:
#                 speech_only_build = None

#             # ------------------------------------------------------------
#             # Main audio policy
#             # ------------------------------------------------------------
#             # First run Whisper on the full extracted audio. This lets us select
#             # the main utterance using Whisper segments before deciding the final
#             # crop. This avoids the failure mode where a tiny early utterance is
#             # kept while the main utterance is removed by VAD.
#             whisper_asr_text_full = ""
#             whisper_raw_full = {}
#             whisper_main_segment = {
#                 "main_text": "",
#                 "main_start": None,
#                 "main_end": None,
#                 "main_duration": 0.0,
#                 "selection_reason": "whisper_disabled",
#             }

#             if use_whisper:
#                 whisper_asr_text_full, whisper_raw_full = transcribe_audio_whisper(
#                     wav_path=wav_path,
#                     whisper_model=whisper_model,
#                     language=None,
#                 )

#                 if use_main_whisper_segment_reference:
#                     whisper_main_segment = select_main_whisper_segment_text(
#                         whisper_result=whisper_raw_full,
#                         min_segment_duration_sec=min_main_whisper_segment_duration_sec,
#                         min_segment_tokens=min_main_whisper_segment_tokens,
#                     )

#             wide_vad_wav_path = output_continuous_dir / f"{sample_id}_wide_vad.wav"
#             wide_whisper_wav_path = output_continuous_dir / f"{sample_id}_wide_whisper.wav"

#             wide_vad_build = build_wide_interval_crop(
#                 y_full=y_original,
#                 sr=sr,
#                 crop_start_sec=speech_timestamps_original[0]["start"] - wide_crop_left_pad_sec,
#                 crop_end_sec=speech_timestamps_original[-1]["end"] + wide_crop_right_pad_sec,
#                 speech_timestamps_sec=speech_timestamps_original,
#                 out_wav_path=wide_vad_wav_path,
#             )

#             wide_whisper_build = None
#             if (
#                 whisper_main_segment.get("main_start") is not None
#                 and whisper_main_segment.get("main_end") is not None
#                 and safe_float(whisper_main_segment.get("main_end")) > safe_float(whisper_main_segment.get("main_start"))
#             ):
#                 wide_whisper_build = build_wide_interval_crop(
#                     y_full=y_original,
#                     sr=sr,
#                     crop_start_sec=safe_float(whisper_main_segment["main_start"]) - whisper_segment_crop_left_pad_sec,
#                     crop_end_sec=safe_float(whisper_main_segment["main_end"]) + whisper_segment_crop_right_pad_sec,
#                     speech_timestamps_sec=speech_timestamps_original,
#                     out_wav_path=wide_whisper_wav_path,
#                 )

#             if main_audio_mode == "wide_whisper_segment_crop":
#                 if wide_whisper_build is not None:
#                     chosen_build = wide_whisper_build
#                     main_audio_selection_reason = "wide_crop_around_longest_reasonable_whisper_segment"
#                 elif fallback_to_wide_vad_crop and wide_vad_build is not None:
#                     chosen_build = wide_vad_build
#                     main_audio_selection_reason = "fallback_wide_vad_crop_because_whisper_segment_missing"
#                 else:
#                     chosen_build = None
#                     main_audio_selection_reason = "failed_wide_whisper_segment_crop"

#                 if chosen_build is None:
#                     skipped_count += 1
#                     skip_record = {
#                         "index": idx,
#                         "id": sample_id,
#                         "source_video": str(video_path),
#                         "audio_path": str(wav_path),
#                         "reason": "main_audio_crop_failed",
#                         "main_audio_mode": main_audio_mode,
#                         "main_audio_selection_reason": main_audio_selection_reason,
#                         "whisper_main_segment": whisper_main_segment,
#                         "speech_stats": speech_stats,
#                         "metadata": row,
#                     }
#                     f_skip.write(json_dumps(skip_record) + "\n")
#                     print(f"[SKIP] Main audio crop failed: {sample_id}")
#                     continue

#                 final_audio_path = Path(chosen_build["audio_path"])
#                 final_audio_duration = chosen_build["duration"]
#                 final_speech_timestamps = chosen_build["speech_timestamps_crop"]
#                 final_crop_start_original_audio = chosen_build["crop_start_original_audio"]
#                 final_crop_end_original_audio = chosen_build["crop_end_original_audio"]

#             elif main_audio_mode == "wide_vad_crop":
#                 if wide_vad_build is None:
#                     skipped_count += 1
#                     skip_record = {
#                         "index": idx,
#                         "id": sample_id,
#                         "source_video": str(video_path),
#                         "audio_path": str(wav_path),
#                         "reason": "wide_vad_crop_failed",
#                         "speech_stats": speech_stats,
#                         "metadata": row,
#                     }
#                     f_skip.write(json_dumps(skip_record) + "\n")
#                     print(f"[SKIP] Wide VAD crop failed: {sample_id}")
#                     continue

#                 final_audio_path = Path(wide_vad_build["audio_path"])
#                 final_audio_duration = wide_vad_build["duration"]
#                 final_speech_timestamps = wide_vad_build["speech_timestamps_crop"]
#                 final_crop_start_original_audio = wide_vad_build["crop_start_original_audio"]
#                 final_crop_end_original_audio = wide_vad_build["crop_end_original_audio"]
#                 main_audio_selection_reason = "wide_crop_around_first_to_last_vad_speech"

#             elif main_audio_mode == "full_audio":
#                 final_audio_path = wav_path
#                 final_audio_duration = round(duration, 3)
#                 final_speech_timestamps = [
#                     {
#                         "start": seg["start"],
#                         "end": seg["end"],
#                         "source_start": seg["start"],
#                         "source_end": seg["end"],
#                     }
#                     for seg in speech_timestamps_original
#                 ]
#                 final_crop_start_original_audio = 0.0
#                 final_crop_end_original_audio = round(duration, 3)
#                 main_audio_selection_reason = "full_audio_preserves_all_speech_vad_used_for_filtering_only"

#             elif main_audio_mode == "vad_continuous_crop":
#                 final_audio_path = Path(continuous_build["audio_path"])
#                 final_audio_duration = continuous_build["duration"]
#                 final_speech_timestamps = continuous_build["speech_timestamps_crop"]
#                 final_crop_start_original_audio = continuous_build["crop_start_original_audio"]
#                 final_crop_end_original_audio = continuous_build["crop_end_original_audio"]
#                 main_audio_selection_reason = "tight_vad_continuous_crop"

#             else:
#                 raise ValueError(
#                     f"Unknown main_audio_mode={main_audio_mode}. "
#                     "Use 'wide_whisper_segment_crop', 'wide_vad_crop', "
#                     "'full_audio', or 'vad_continuous_crop'."
#                 )

#             # Re-run Whisper on the chosen final audio crop so the transcript
#             # matches the actual training audio. If final audio is full audio,
#             # reuse the full-audio result.
#             if use_whisper and str(final_audio_path) == str(wav_path):
#                 whisper_asr_text = whisper_asr_text_full
#                 whisper_raw = whisper_raw_full
#             elif use_whisper:
#                 whisper_asr_text, whisper_raw = transcribe_audio_whisper(
#                     wav_path=final_audio_path,
#                     whisper_model=whisper_model,
#                     language=None,
#                 )
#             else:
#                 whisper_asr_text = ""
#                 whisper_raw = {}

#             whisper_language = whisper_raw.get("language") if isinstance(whisper_raw, dict) else None

#             if use_whisper and skip_non_english and not is_english_language_code(whisper_language):
#                 skipped_count += 1
#                 skip_record = {
#                     "index": idx,
#                     "id": sample_id,
#                     "source_video": str(video_path),
#                     "audio_path": str(wav_path),
#                     "selected_audio_path": str(final_audio_path),
#                     "reason": "non_english_whisper_language",
#                     "whisper_asr_text": whisper_asr_text,
#                     "whisper_language": whisper_language,
#                     "main_audio_mode": main_audio_mode,
#                     "main_audio_selection_reason": main_audio_selection_reason,
#                     "whisper_main_segment": whisper_main_segment,
#                     "speech_stats": speech_stats,
#                     "metadata": row,
#                 }
#                 f_skip.write(json_dumps(skip_record) + "\n")
#                 print(f"[SKIP] Non-English Whisper language: {sample_id} | lang={whisper_language}")
#                 continue

#             if use_whisper and looks_like_bad_transcript(whisper_asr_text):
#                 skipped_count += 1
#                 skip_record = {
#                     "index": idx,
#                     "id": sample_id,
#                     "source_video": str(video_path),
#                     "audio_path": str(wav_path),
#                     "selected_audio_path": str(final_audio_path),
#                     "reason": "empty_or_invalid_whisper_asr",
#                     "whisper_asr_text": whisper_asr_text,
#                     "whisper_language": whisper_language,
#                     "main_audio_mode": main_audio_mode,
#                     "main_audio_selection_reason": main_audio_selection_reason,
#                     "whisper_main_segment": whisper_main_segment,
#                     "speech_stats": speech_stats,
#                     "metadata": row,
#                 }
#                 f_skip.write(json_dumps(skip_record) + "\n")
#                 print(f"[SKIP] Empty/invalid Whisper ASR: {sample_id}")
#                 continue

#             try:
#                 acoustic_features, acoustic_summary = extract_parselmouth_features(final_audio_path)
#             except Exception as ex:
#                 print(f"[WARN] Parselmouth failed for {sample_id}: {ex}")
#                 acoustic_features = {}
#                 acoustic_summary = "acoustic features unavailable"

#             if use_flamingo:
#                 try:
#                     speech_flamingo, tone_flamingo, flamingo_raw = generate_flamingo_speech_and_tone(
#                         audio_path=final_audio_path,
#                         model=flamingo_model,
#                         processor=flamingo_processor,
#                     )
#                 except Exception as ex:
#                     print(f"[WARN] Flamingo failed for {sample_id}: {ex}")
#                     speech_flamingo = "unclear speech"
#                     tone_flamingo = "unclear vocal tone"
#                     flamingo_raw = ""
#             else:
#                 speech_flamingo = "not generated"
#                 tone_flamingo = "not generated"
#                 flamingo_raw = ""

#             intermediate_record = {
#                 "id": sample_id,
#                 "dataset": dataset_name,
#                 "split": split,
#                 "index": idx,

#                 "source_video": str(video_path),
#                 "audio_path": str(final_audio_path),
#                 "original_audio_path": str(wav_path),

#                 # Audit files. These are not the main training audio when main_audio_mode="full_audio".
#                 "vad_continuous_audio_path": continuous_build["audio_path"],
#                 "speech_only_audio_path": None if speech_only_build is None else speech_only_build["audio_path"],

#                 "main_audio_mode": main_audio_mode,
#                 "main_audio_selection_reason": main_audio_selection_reason,
#                 "wide_vad_audio_path": None if wide_vad_build is None else wide_vad_build["audio_path"],
#                 "wide_whisper_audio_path": None if wide_whisper_build is None else wide_whisper_build["audio_path"],

#                 "utterance": utterance,
#                 "emotion": emotion,

#                 "whisper_asr_text": whisper_asr_text,
#                 "whisper_main_segment_text": whisper_main_segment.get("main_text", ""),
#                 "whisper_main_segment": whisper_main_segment,

#                 # Avoid storing full Whisper segment-level output by default because it can be large.
#                 "whisper_raw_language": whisper_language,

#                 "speech_flamingo": speech_flamingo,
#                 "tone_flamingo": tone_flamingo,
#                 "flamingo_raw": flamingo_raw,

#                 "parselmouth_features": acoustic_features,
#                 "parselmouth_acoustic_summary": acoustic_summary,

#                 "start": 0.0,
#                 "end": round(final_audio_duration, 3),
#                 "speech_timestamps_final": final_speech_timestamps,

#                 "original_audio_start": 0.0,
#                 "original_audio_end": round(duration, 3),
#                 "crop_start_original_audio": final_crop_start_original_audio,
#                 "crop_end_original_audio": final_crop_end_original_audio,

#                 # VAD crop audit boundaries.
#                 "vad_crop_start_original_audio": continuous_build["crop_start_original_audio"],
#                 "vad_crop_end_original_audio": continuous_build["crop_end_original_audio"],
#                 "vad_speech_timestamps_crop": continuous_build["speech_timestamps_crop"],
#                 "speech_timestamps_original": speech_timestamps_original,
#                 "speech_timestamps_gap_merged": speech_timestamps_gap_merged,
#                 "gap_merge_debug": gap_merge_debug,

#                 "speech_stats": speech_stats,
#                 "filter_reason": filter_reason,

#                 "metadata": row,
#             }

#             f_out.write(json_dumps(intermediate_record) + "\n")
#             written_count += 1

#             if written_count % 25 == 0:
#                 print(
#                     f"[PASS 1] Written {written_count} intermediate records | "
#                     f"skipped={skipped_count} | id={sample_id}"
#                 )

#     print("=" * 80)
#     print("Pass 1 complete.")
#     print(f"Intermediate JSONL: {intermediate_jsonl}")
#     print(f"Pass-1 skipped JSONL: {pass1_skipped_jsonl}")
#     print(f"Intermediate records written: {written_count}")
#     print(f"Pass-1 skipped: {skipped_count}")
#     print("=" * 80)

#     # Important memory cleanup before Qwen.
#     cleanup_torch_models(
#         whisper_model,
#         flamingo_model,
#         flamingo_processor,
#         vad_model,
#     )

#     return intermediate_jsonl, pass1_skipped_jsonl


# # ============================================================
# # Run configuration
# # ============================================================

# if __name__ == "__main__":
#     build_dfew_mafw_intermediate_pass(
#         dataset_name="MAFW", #DFEW
#         annotation_csv=Path("./MAFW/train.txt"),
#         video_root=Path("./MAFW"),
#         output_root=Path("./mafw_testing"),
#         split="train",

#         video_column_candidates=("video", "video_name", "file", "file_name", "path", "clip", "Video", "File"),
#         emotion_column_candidates=("emotion", "label", "expression", "category", "Emotion", "Label"),

#         sr=16000,
#         max_samples=25,

#         # Main audio selection.
#         main_audio_mode="wide_whisper_segment_crop",
#         wide_crop_left_pad_sec=0.50,
#         wide_crop_right_pad_sec=0.50,
#         whisper_segment_crop_left_pad_sec=0.30,
#         whisper_segment_crop_right_pad_sec=0.50,
#         fallback_to_wide_vad_crop=False,

#         # VAD.
#         vad_threshold=0.30,
#         min_speech_duration_ms=150,
#         min_silence_duration_ms=300,
#         speech_pad_ms=80,
#         silero_use_onnx=False,

#         # Continuous crop audit.
#         continuous_left_pad_sec=0.05,
#         continuous_right_pad_sec=0.08,

#         # Optional audit audio only.
#         build_speech_only_audit_audio=True,
#         speech_only_merge_gap_sec=0.10,
#         speech_only_silence_between_segments_sec=0.08,

#         # Gap merging for speech-only audit/rebuild chunks.
#         # Main wide-Whisper crop logic is unchanged.
#         enable_silence_breath_gap_merge=True,
#         gap_merge_max_silence_breath_gap_sec=0.60,
#         gap_merge_silence_rms_db=-45.0,
#         gap_merge_silence_peak_db=-35.0,
#         gap_merge_breath_rms_db=-32.0,
#         gap_merge_breath_peak_db=-22.0,
#         gap_merge_max_breath_frame_std_db=8.0,
#         gap_merge_max_breath_frame_range_db=20.0,

#         # Filtering.
#         enable_speech_filtering=True,
#         min_clip_duration_sec=0.7,
#         min_total_speech_sec=0.6,
#         min_longest_segment_sec=0.35,
#         min_speech_ratio=0.05,
#         max_speech_ratio=None,
#         min_speech_rms_db=-48.0,
#         min_speech_peak_db=-38.0,

#         # Pass 1 models.
#         use_whisper=True,
#         whisper_model_name="large-v3",
#         skip_non_english=True,
#         use_main_whisper_segment_reference=True,
#         min_main_whisper_segment_duration_sec=0.35,
#         min_main_whisper_segment_tokens=2,

#         use_flamingo=False,
#         flamingo_model_id="nvidia/audio-flamingo-next-think-hf",

#         overwrite_audio=False,
#     )


from pathlib import Path
import json
import re
import subprocess
import math

import numpy as np
import pandas as pd
import soundfile as sf
import torch
import parselmouth


# ============================================================
# This script is Pass 1 only:
#   video/audio extraction + VAD + Whisper + acoustic features
# It writes the intermediate JSONL for later processing.
# No Flamingo/Qwen/text LLM is loaded here.
#
# Cleaned version for DFEW/MAFW without golden utterances:
# - keeps the original wide-Whisper / wide-VAD / full-audio selection logic
# - does NOT include MELD-style gold-utterance chunk matching, insertion
#   rejection, text-guided boundary trimming, text-guided verification,
#   or WhisperX gold-text refinement
# - adds conservative VAD gap merging for silence/breath-like gaps before
#   building speech-only audit/rebuild chunks; the default main audio policy
#   remains unchanged
# ============================================================


# ============================================================
# Emotion label normalization
# ============================================================

DFEW_EMOTION_MAP = {
    "1": "happy",
    "2": "sad",
    "3": "neutral",
    "4": "angry",
    "5": "surprise",
    "6": "disgust",
    "7": "fear",
}

EMOTION_NORMALIZATION_MAP = {
    "happiness": "happy",
    "sadness": "sad",
    "anger": "angry",
    "surprised": "surprise",
    "neutrality": "neutral",
}

def make_safe_id(x: str) -> str:
    x = str(x)
    x = Path(x).stem
    x = re.sub(r"[^a-zA-Z0-9_\-]+", "_", x)
    return x


def safe_get(row, possible_keys, default=None):
    for key in possible_keys:
        if key in row and pd.notna(row[key]):
            return row[key]
    return default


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


def normalize_text(text: str) -> str:
    """
    Unicode-aware normalization.

    The old version kept only [a-z0-9], which erased valid non-English
    Whisper transcripts and made them look empty. This keeps letters and
    numbers from any language.
    """
    text = str(text or "").lower()
    text = re.sub(r"[^\w\s']", " ", text, flags=re.UNICODE)
    text = re.sub(r"_+", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def tokenize_text(text: str):
    text = normalize_text(text)
    return [] if not text else text.split()


def find_video_path(video_root: Path, video_name: str):
    video_name = str(video_name)

    candidates = [
        video_root / video_name,
        video_root / f"{video_name}.mp4",
        video_root / f"{video_name}.avi",
        video_root / f"{video_name}.mov",
        video_root / f"{video_name}.mkv",
        video_root / f"{video_name}.webm",
    ]

    for path in candidates:
        if path.exists():
            return path

    stem = Path(video_name).stem
    video_exts = {".mp4", ".avi", ".mov", ".mkv", ".webm"}

    for m in video_root.rglob(f"{stem}.*"):
        if m.suffix.lower() in video_exts:
            return m

    return None


def extract_audio(video_path: Path, wav_path: Path, sr: int = 16000, overwrite: bool = False):
    wav_path.parent.mkdir(parents=True, exist_ok=True)

    if wav_path.exists() and not overwrite:
        return True

    cmd = [
        "ffmpeg", "-y",
        "-i", str(video_path),
        "-vn",
        "-ac", "1",
        "-ar", str(sr),
        str(wav_path),
    ]

    try:
        subprocess.run(
            cmd,
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        return wav_path.exists()
    except subprocess.CalledProcessError:
        return False


def load_wav_mono(wav_path: Path):
    y, sr = sf.read(wav_path, dtype="float32")
    if y.ndim > 1:
        y = y.mean(axis=1)
    return y, sr


def write_wav(wav_path: Path, y: np.ndarray, sr: int):
    wav_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(wav_path, y.astype(np.float32), sr)


def rms_db(y: np.ndarray, eps: float = 1e-8) -> float:
    if y is None or len(y) == 0:
        return -100.0
    rms = np.sqrt(np.mean(y ** 2))
    return float(20 * np.log10(rms + eps))


def peak_db(y: np.ndarray, eps: float = 1e-8) -> float:
    if y is None or len(y) == 0:
        return -100.0
    peak = np.max(np.abs(y))
    return float(20 * np.log10(peak + eps))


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



def extract_gap_energy_features(
    y_full: np.ndarray,
    sr: int,
    start_sec: float,
    end_sec: float,
    frame_sec: float = 0.05,
    hop_sec: float = 0.025,
):
    """
    Lightweight acoustic features for a VAD gap.

    This intentionally avoids text/Whisper/gold-utterance assumptions. It is
    used only to decide whether the gap between two VAD speech chunks is safe
    to keep as part of a continuous source interval.
    """
    audio_duration = len(y_full) / sr if sr > 0 else 0.0
    start_sec = max(0.0, min(audio_duration, safe_float(start_sec, 0.0)))
    end_sec = max(0.0, min(audio_duration, safe_float(end_sec, 0.0)))

    s = max(0, int(round(start_sec * sr)))
    e = min(len(y_full), int(round(end_sec * sr)))

    if e <= s:
        return {
            "duration": 0.0,
            "rms_db": -100.0,
            "peak_db": -100.0,
            "zcr": 0.0,
            "frame_rms_mean_db": -100.0,
            "frame_rms_std_db": 0.0,
            "frame_rms_range_db": 0.0,
            "valid_audio": False,
        }

    y = y_full[s:e].astype(np.float32)
    duration = len(y) / sr

    gap_rms_db = rms_db(y)
    gap_peak_db = peak_db(y)

    if len(y) > 1:
        zcr = float(np.mean(np.abs(np.diff(np.signbit(y).astype(np.int32)))))
    else:
        zcr = 0.0

    frame_len = max(1, int(round(frame_sec * sr)))
    hop_len = max(1, int(round(hop_sec * sr)))

    frame_rms_values = []
    if len(y) <= frame_len:
        frame_rms_values.append(rms_db(y))
    else:
        for frame_start in range(0, len(y) - frame_len + 1, hop_len):
            frame = y[frame_start:frame_start + frame_len]
            if len(frame) > 0:
                frame_rms_values.append(rms_db(frame))

    if frame_rms_values:
        arr = np.asarray(frame_rms_values, dtype=np.float32)
        frame_rms_mean_db = float(np.mean(arr))
        frame_rms_std_db = float(np.std(arr))
        frame_rms_range_db = float(np.max(arr) - np.min(arr))
    else:
        frame_rms_mean_db = gap_rms_db
        frame_rms_std_db = 0.0
        frame_rms_range_db = 0.0

    return {
        "duration": round(duration, 3),
        "rms_db": round(float(gap_rms_db), 3),
        "peak_db": round(float(gap_peak_db), 3),
        "zcr": round(float(zcr), 5),
        "frame_rms_mean_db": round(float(frame_rms_mean_db), 3),
        "frame_rms_std_db": round(float(frame_rms_std_db), 3),
        "frame_rms_range_db": round(float(frame_rms_range_db), 3),
        "valid_audio": True,
    }


def classify_gap_as_silence_or_breath(
    y_full: np.ndarray,
    sr: int,
    start_sec: float,
    end_sec: float,
    silence_rms_db: float = -45.0,
    silence_peak_db: float = -35.0,
    breath_rms_db: float = -32.0,
    breath_peak_db: float = -22.0,
    max_breath_frame_std_db: float = 8.0,
    max_breath_frame_range_db: float = 20.0,
):
    """
    Classify a gap between VAD chunks.

    keep_in_merge=True means the gap is low-energy enough to treat as silence,
    breath, or a quiet pause. This function deliberately does NOT include a
    laughter detector and does not use text matching.
    """
    feats = extract_gap_energy_features(
        y_full=y_full,
        sr=sr,
        start_sec=start_sec,
        end_sec=end_sec,
    )

    if not feats["valid_audio"]:
        label = "empty_gap"
        keep = True
        reason = "empty_or_invalid_gap"
    elif feats["rms_db"] <= silence_rms_db and feats["peak_db"] <= silence_peak_db:
        label = "silence"
        keep = True
        reason = "very_low_energy_gap"
    elif (
        feats["rms_db"] <= breath_rms_db
        and feats["peak_db"] <= breath_peak_db
        and feats["frame_rms_std_db"] <= max_breath_frame_std_db
        and feats["frame_rms_range_db"] <= max_breath_frame_range_db
    ):
        label = "breath_or_quiet_pause"
        keep = True
        reason = "low_energy_stable_gap"
    else:
        label = "active_or_voiced_gap"
        keep = False
        reason = "gap_energy_too_active_to_merge"

    return {
        "start": round(safe_float(start_sec, 0.0), 3),
        "end": round(safe_float(end_sec, 0.0), 3),
        "duration": round(max(0.0, safe_float(end_sec, 0.0) - safe_float(start_sec, 0.0)), 3),
        "class": label,
        "keep_in_merge": bool(keep),
        "reason": reason,
        "features": feats,
    }


def merge_vad_intervals_across_silence_breath_gaps(
    y_full: np.ndarray,
    sr: int,
    speech_timestamps_sec,
    close_gap_merge_sec: float = 0.10,
    max_silence_breath_gap_sec: float = 0.60,
    silence_rms_db: float = -45.0,
    silence_peak_db: float = -35.0,
    breath_rms_db: float = -32.0,
    breath_peak_db: float = -22.0,
    max_breath_frame_std_db: float = 8.0,
    max_breath_frame_range_db: float = 20.0,
):
    """
    Merge adjacent VAD intervals when the gap between them is safe to keep.

    Two merge cases:
    1. Very small VAD fragmentation gaps are merged directly, matching the old
       merge_intervals(..., gap_sec=...) behavior.
    2. Larger gaps are merged only if they are classified as silence or
       breath/quiet-pause using low-level energy features.

    This affects chunk rebuilding/audit audio only. It does not use gold text,
    Whisper text, or laughter detection.
    """
    if not speech_timestamps_sec:
        return [], {
            "enabled": True,
            "num_input_intervals": 0,
            "num_output_intervals": 0,
            "gap_decisions": [],
            "reason": "no_input_intervals",
        }

    intervals = sorted(
        [
            {
                "start": round(safe_float(seg.get("start", 0.0), 0.0), 3),
                "end": round(safe_float(seg.get("end", 0.0), 0.0), 3),
            }
            for seg in speech_timestamps_sec
            if safe_float(seg.get("end", 0.0), 0.0) > safe_float(seg.get("start", 0.0), 0.0)
        ],
        key=lambda x: x["start"],
    )

    if not intervals:
        return [], {
            "enabled": True,
            "num_input_intervals": len(speech_timestamps_sec),
            "num_output_intervals": 0,
            "gap_decisions": [],
            "reason": "no_valid_input_intervals",
        }

    close_gap_merge_sec = max(0.0, safe_float(close_gap_merge_sec, 0.0))
    max_silence_breath_gap_sec = max(0.0, safe_float(max_silence_breath_gap_sec, 0.0))

    merged = [dict(intervals[0])]
    gap_decisions = []

    for seg in intervals[1:]:
        prev = merged[-1]
        gap_start = safe_float(prev["end"], 0.0)
        gap_end = safe_float(seg["start"], 0.0)
        gap_dur = gap_end - gap_start

        if gap_dur <= close_gap_merge_sec:
            decision = {
                "start": round(gap_start, 3),
                "end": round(gap_end, 3),
                "duration": round(max(0.0, gap_dur), 3),
                "class": "tiny_or_overlapping_gap",
                "keep_in_merge": True,
                "reason": "gap_within_close_gap_merge_sec",
                "features": None,
            }
            should_merge = True
        elif gap_dur <= max_silence_breath_gap_sec:
            decision = classify_gap_as_silence_or_breath(
                y_full=y_full,
                sr=sr,
                start_sec=gap_start,
                end_sec=gap_end,
                silence_rms_db=silence_rms_db,
                silence_peak_db=silence_peak_db,
                breath_rms_db=breath_rms_db,
                breath_peak_db=breath_peak_db,
                max_breath_frame_std_db=max_breath_frame_std_db,
                max_breath_frame_range_db=max_breath_frame_range_db,
            )
            should_merge = bool(decision["keep_in_merge"])
        else:
            decision = {
                "start": round(gap_start, 3),
                "end": round(gap_end, 3),
                "duration": round(max(0.0, gap_dur), 3),
                "class": "long_gap_not_checked",
                "keep_in_merge": False,
                "reason": "gap_longer_than_max_silence_breath_gap_sec",
                "features": None,
            }
            should_merge = False

        gap_decisions.append(decision)

        if should_merge:
            old_end = prev["end"]
            prev["end"] = max(prev["end"], seg["end"])
            prev.setdefault("merged_from", []).append({
                "start": seg["start"],
                "end": seg["end"],
            })
            prev.setdefault("kept_gaps", []).append({
                **decision,
                "previous_interval_end_before_merge": round(old_end, 3),
                "next_interval_start": round(seg["start"], 3),
            })
        else:
            merged.append(dict(seg))

    debug = {
        "enabled": True,
        "num_input_intervals": len(intervals),
        "num_output_intervals": len(merged),
        "num_gaps_checked": len(gap_decisions),
        "num_gaps_merged": sum(1 for d in gap_decisions if d.get("keep_in_merge")),
        "close_gap_merge_sec": round(close_gap_merge_sec, 3),
        "max_silence_breath_gap_sec": round(max_silence_breath_gap_sec, 3),
        "silence_rms_db": round(silence_rms_db, 3),
        "silence_peak_db": round(silence_peak_db, 3),
        "breath_rms_db": round(breath_rms_db, 3),
        "breath_peak_db": round(breath_peak_db, 3),
        "max_breath_frame_std_db": round(max_breath_frame_std_db, 3),
        "max_breath_frame_range_db": round(max_breath_frame_range_db, 3),
        "gap_decisions": gap_decisions,
        "reason": "completed",
    }

    return merged, debug


def json_dumps(x):
    return json.dumps(x, ensure_ascii=False)


def normalize_emotion_label(x, dataset_name: str):
    """
    Normalize emotion labels while preserving unknown/custom labels.

    For DFEW numeric labels:
        1 happy, 2 sad, 3 neutral, 4 angry, 5 surprise, 6 disgust, 7 fear
    """
    if x is None:
        return None

    try:
        if pd.isna(x):
            return None
    except Exception:
        pass

    label = str(x).strip()
    if not label:
        return None

    try:
        f = float(label)
        if f.is_integer():
            label_numeric = str(int(f))
        else:
            label_numeric = label
    except Exception:
        label_numeric = label

    if str(dataset_name).upper() == "DFEW" and label_numeric in DFEW_EMOTION_MAP:
        return DFEW_EMOTION_MAP[label_numeric]

    low = label.lower().strip()
    return EMOTION_NORMALIZATION_MAP.get(low, low)


def looks_like_bad_transcript(text: str):
    """
    Lightweight transcript sanity check.

    Unicode-safe: does not reject valid non-English transcripts simply because
    they contain non-Latin characters. It only catches empty strings, common
    boilerplate/noise phrases, and single English filler tokens.
    """
    raw = str(text or "").strip()
    if not raw:
        return True

    text_norm = normalize_text(raw)
    tokens = tokenize_text(raw)

    if len(tokens) == 0:
        return True

    bad_phrases = {
        "thank you for watching",
        "thanks for watching",
        "thanks for watching this video",
        "subscribe",
        "like and subscribe",
        "music",
        "applause",
        "subtitle",
        "caption",
        "inaudible",
        "no speech",
        "unclear speech",
        "not generated",
    }

    if any(p in text_norm for p in bad_phrases):
        return True

    # Only reject one-token filler words when that token is Latin/English-like.
    # This avoids treating valid one-token non-English utterances as bad.
    if len(tokens) == 1 and re.fullmatch(r"[a-z']+", tokens[0]):
        if tokens[0] in {"uh", "um", "ah", "oh", "hmm", "hm"}:
            return True

    return False


def is_english_language_code(lang):
    if lang is None:
        return False
    lang = str(lang).strip().lower()
    return lang in {"en", "eng", "english"}


def summarize_speech_segments(speech_timestamps_sec, duration: float):
    segment_durations = [
        max(0.0, seg["end"] - seg["start"])
        for seg in speech_timestamps_sec
    ]

    total_speech_duration = float(sum(segment_durations))
    longest_speech_segment = float(max(segment_durations)) if segment_durations else 0.0
    speech_ratio = float(total_speech_duration / duration) if duration > 0 else 0.0

    gaps = []
    if speech_timestamps_sec:
        sorted_segs = sorted(speech_timestamps_sec, key=lambda x: x["start"])
        prev_end = 0.0
        for seg in sorted_segs:
            if seg["start"] > prev_end:
                gaps.append(seg["start"] - prev_end)
            prev_end = max(prev_end, seg["end"])
        if duration > prev_end:
            gaps.append(duration - prev_end)

    return {
        "num_speech_segments": len(segment_durations),
        "total_speech_duration": round(total_speech_duration, 3),
        "longest_speech_segment": round(longest_speech_segment, 3),
        "speech_ratio": round(speech_ratio, 4),
        "max_non_speech_gap": round(max(gaps), 3) if gaps else 0.0,
    }


def should_keep_audio(
    duration: float,
    y_original: np.ndarray,
    y_speech_concat: np.ndarray,
    speech_timestamps_sec,
    min_clip_duration_sec: float = 0.7,
    min_total_speech_sec: float = 0.6,
    min_longest_segment_sec: float = 0.35,
    min_speech_ratio: float = 0.05,
    max_speech_ratio: float | None = None,
    min_speech_rms_db: float = -48.0,
    min_speech_peak_db: float = -38.0,
):
    speech_stats = summarize_speech_segments(speech_timestamps_sec, duration)

    energy_stats = {
        "original_rms_db": round(rms_db(y_original), 2),
        "speech_rms_db": round(rms_db(y_speech_concat), 2),
        "speech_peak_db": round(peak_db(y_speech_concat), 2),
    }

    stats = {
        **speech_stats,
        **energy_stats,
        "duration": round(duration, 3),
    }

    if duration < min_clip_duration_sec:
        return False, "clip_too_short", stats

    if speech_stats["total_speech_duration"] < min_total_speech_sec:
        return False, "too_little_total_speech", stats

    if speech_stats["longest_speech_segment"] < min_longest_segment_sec:
        return False, "speech_too_fragmented", stats

    if speech_stats["speech_ratio"] < min_speech_ratio:
        return False, "speech_ratio_too_low", stats

    if max_speech_ratio is not None and speech_stats["speech_ratio"] > max_speech_ratio:
        return False, "speech_ratio_too_high", stats

    if energy_stats["speech_rms_db"] < min_speech_rms_db:
        return False, "speech_too_quiet_rms", stats

    if energy_stats["speech_peak_db"] < min_speech_peak_db:
        return False, "speech_too_quiet_peak", stats

    return True, "keep", stats


def load_silero_vad(use_onnx: bool = False):
    """
    Load Silero VAD.

    Preferred path: installed `silero-vad` package:
        pip install silero-vad

    Fallback path: Torch Hub, matching the original script behavior.

    This does not change the downstream VAD logic: the function still returns
    exactly: model, get_speech_timestamps, read_audio.
    """
    try:
        from silero_vad import (
            load_silero_vad as _load_silero_vad,
            read_audio,
            get_speech_timestamps,
        )

        model = _load_silero_vad(onnx=use_onnx)
        return model, get_speech_timestamps, read_audio

    except ImportError:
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
    threshold: float = 0.30,
    min_speech_duration_ms: int = 150,
    min_silence_duration_ms: int = 300,
    speech_pad_ms: int = 80,
):
    wav = read_audio(str(wav_path), sampling_rate=sr)

    speech_timestamps = get_speech_timestamps(
        wav,
        model,
        sampling_rate=sr,
        threshold=threshold,
        min_speech_duration_ms=min_speech_duration_ms,
        min_silence_duration_ms=min_silence_duration_ms,
        speech_pad_ms=speech_pad_ms,
    )

    return [
        {
            "start": round(seg["start"] / sr, 3),
            "end": round(seg["end"] / sr, 3),
        }
        for seg in speech_timestamps
    ]


def build_speech_concat_array(y_full: np.ndarray, sr: int, speech_timestamps_sec):
    chunks = []

    for seg in speech_timestamps_sec:
        s = max(0, int(round(seg["start"] * sr)))
        e = min(len(y_full), int(round(seg["end"] * sr)))
        if e > s:
            chunks.append(y_full[s:e].astype(np.float32))

    if not chunks:
        return np.zeros(0, dtype=np.float32)

    return np.concatenate(chunks, axis=0)


def build_continuous_speech_crop(
    y_full: np.ndarray,
    sr: int,
    speech_timestamps_sec,
    out_wav_path: Path,
    left_pad_sec: float = 0.05,
    right_pad_sec: float = 0.08,
):
    if len(speech_timestamps_sec) == 0:
        return None

    speech_timestamps_sec = sorted(speech_timestamps_sec, key=lambda x: x["start"])

    audio_duration = len(y_full) / sr
    crop_start = max(0.0, speech_timestamps_sec[0]["start"] - left_pad_sec)
    crop_end = min(audio_duration, speech_timestamps_sec[-1]["end"] + right_pad_sec)

    if crop_end <= crop_start:
        return None

    s = max(0, int(round(crop_start * sr)))
    e = min(len(y_full), int(round(crop_end * sr)))
    if e <= s:
        return None

    y_crop = y_full[s:e].astype(np.float32)
    write_wav(out_wav_path, y_crop, sr)

    speech_timestamps_crop = []
    for seg in speech_timestamps_sec:
        inter_start = max(seg["start"], crop_start)
        inter_end = min(seg["end"], crop_end)
        if inter_end <= inter_start:
            continue

        speech_timestamps_crop.append({
            "start": round(inter_start - crop_start, 3),
            "end": round(inter_end - crop_start, 3),
            "source_start": round(inter_start, 3),
            "source_end": round(inter_end, 3),
        })

    return {
        "audio_path": str(out_wav_path),
        "duration": round(len(y_crop) / sr, 3),
        "crop_start_original_audio": round(crop_start, 3),
        "crop_end_original_audio": round(crop_end, 3),
        "speech_timestamps_crop": speech_timestamps_crop,
    }


def build_wide_interval_crop(
    y_full: np.ndarray,
    sr: int,
    crop_start_sec: float,
    crop_end_sec: float,
    speech_timestamps_sec,
    out_wav_path: Path,
):
    """
    Build a continuous crop around a chosen interval.

    Safer than tight VAD cropping:
    - keeps context and soft speech around the selected segment
    - avoids keeping the entire clip
    """
    audio_duration = len(y_full) / sr

    crop_start = max(0.0, min(audio_duration, safe_float(crop_start_sec, 0.0)))
    crop_end = max(0.0, min(audio_duration, safe_float(crop_end_sec, audio_duration)))

    if crop_end <= crop_start:
        return None

    s = max(0, int(round(crop_start * sr)))
    e = min(len(y_full), int(round(crop_end * sr)))

    if e <= s:
        return None

    y_crop = y_full[s:e].astype(np.float32)
    write_wav(out_wav_path, y_crop, sr)

    speech_timestamps_crop = []
    for seg in speech_timestamps_sec:
        seg_start = safe_float(seg["start"], 0.0)
        seg_end = safe_float(seg["end"], 0.0)

        inter_start = max(seg_start, crop_start)
        inter_end = min(seg_end, crop_end)

        if inter_end <= inter_start:
            continue

        speech_timestamps_crop.append({
            "start": round(inter_start - crop_start, 3),
            "end": round(inter_end - crop_start, 3),
            "source_start": round(inter_start, 3),
            "source_end": round(inter_end, 3),
        })

    return {
        "audio_path": str(out_wav_path),
        "duration": round(len(y_crop) / sr, 3),
        "crop_start_original_audio": round(crop_start, 3),
        "crop_end_original_audio": round(crop_end, 3),
        "speech_timestamps_crop": speech_timestamps_crop,
    }


def build_speech_only_rebuild(
    y_full: np.ndarray,
    sr: int,
    speech_timestamps_sec,
    out_wav_path: Path,
    merge_gap_sec: float = 0.10,
    silence_between_segments_sec: float = 0.08,
):
    if len(speech_timestamps_sec) == 0:
        return None

    intervals = merge_intervals(speech_timestamps_sec, gap_sec=merge_gap_sec)
    silence = np.zeros(int(round(silence_between_segments_sec * sr)), dtype=np.float32)

    chunks = []
    final_timestamps = []
    cursor = 0.0

    for seg in intervals:
        s = max(0, int(round(seg["start"] * sr)))
        e = min(len(y_full), int(round(seg["end"] * sr)))
        if e <= s:
            continue

        chunk = y_full[s:e].astype(np.float32)
        chunk_dur = len(chunk) / sr

        if chunks and len(silence) > 0:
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

    if not chunks:
        return None

    y_final = np.concatenate(chunks, axis=0)
    write_wav(out_wav_path, y_final, sr)

    return {
        "audio_path": str(out_wav_path),
        "duration": round(len(y_final) / sr, 3),
        "speech_timestamps_rebuilt": final_timestamps,
        "source_intervals": intervals,
    }


def load_whisper_asr(model_name: str = "large-v3", device: str | None = None):
    import whisper

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    return whisper.load_model(model_name, device=device)


def transcribe_audio_whisper(
    wav_path: Path,
    whisper_model,
    language: str | None = None,
):
    """
    Transcribe with Whisper.

    If language=None, Whisper auto-detects the spoken language.
    This is important for DFEW/MAFW because the speech is not always English.
    """
    if whisper_model is None:
        return "", {}

    try:
        kwargs = {
            "fp16": torch.cuda.is_available(),
            "verbose": False,
            "task": "transcribe",
        }

        if language is not None:
            kwargs["language"] = language

        result = whisper_model.transcribe(
            str(wav_path),
            **kwargs,
        )

        text = result.get("text", "")
        return text.strip(), result

    except Exception as ex:
        print(f"[WARN] Whisper failed on {wav_path}: {ex}")
        return "", {}


def select_main_whisper_segment_text(
    whisper_result: dict,
    min_segment_duration_sec: float = 0.35,
    min_segment_tokens: int = 2,
):
    """
    Select a stronger speech reference from Whisper segments.

    Motivation:
    In DFEW/MAFW, a short extra utterance can appear at the beginning.
    If we use the whole transcript or the first recognized phrase blindly,
    a tiny early utterance may dominate. This function picks the longest
    reasonable Whisper segment as a safer "main utterance" reference.
    """
    if not isinstance(whisper_result, dict):
        return {
            "main_text": "",
            "main_start": None,
            "main_end": None,
            "main_duration": 0.0,
            "selection_reason": "missing_whisper_result",
        }

    segments = whisper_result.get("segments", [])
    if not isinstance(segments, list) or len(segments) == 0:
        return {
            "main_text": str(whisper_result.get("text", "")).strip(),
            "main_start": None,
            "main_end": None,
            "main_duration": 0.0,
            "selection_reason": "fallback_full_whisper_text_no_segments",
        }

    candidates = []
    for seg in segments:
        text = str(seg.get("text", "")).strip()
        start = safe_float(seg.get("start"), 0.0)
        end = safe_float(seg.get("end"), start)
        duration = max(0.0, end - start)
        tokens = tokenize_text(text)

        if not text:
            continue

        if duration < min_segment_duration_sec and len(tokens) < min_segment_tokens:
            continue

        candidates.append({
            "text": text,
            "start": round(start, 3),
            "end": round(end, 3),
            "duration": round(duration, 3),
            "num_tokens": len(tokens),
        })

    if not candidates:
        return {
            "main_text": str(whisper_result.get("text", "")).strip(),
            "main_start": None,
            "main_end": None,
            "main_duration": 0.0,
            "selection_reason": "fallback_full_whisper_text_no_valid_segments",
        }

    # Prefer longer segment; token count breaks ties.
    best = sorted(
        candidates,
        key=lambda x: (x["duration"], x["num_tokens"]),
        reverse=True,
    )[0]

    return {
        "main_text": best["text"],
        "main_start": best["start"],
        "main_end": best["end"],
        "main_duration": best["duration"],
        "num_tokens": best["num_tokens"],
        "selection_reason": "longest_reasonable_whisper_segment",
        "candidate_segments": candidates,
    }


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
        voiced_ratio = len(pitch_values) / max(1, len(pitch.selected_array["frequency"]))
    else:
        pitch_mean = pitch_std = pitch_min = pitch_max = pitch_range = 0.0
        voiced_ratio = 0.0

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
            snd, "To PointProcess (periodic, cc)", pitch_floor, pitch_ceiling
        )
        jitter_local = safe_float(
            parselmouth.praat.call(
                point_process,
                "Get jitter (local)",
                0, 0, pitch_floor, pitch_ceiling, 1.3
            ),
            0.0,
        )
        shimmer_local = safe_float(
            parselmouth.praat.call(
                [snd, point_process],
                "Get shimmer (local)",
                0, 0, pitch_floor, pitch_ceiling, 1.3, 1.6
            ),
            0.0,
        )
    except Exception:
        jitter_local = 0.0
        shimmer_local = 0.0

    try:
        harmonicity = snd.to_harmonicity_cc()
        hnr_mean = safe_float(parselmouth.praat.call(harmonicity, "Get mean", 0, 0), 0.0)
    except Exception:
        hnr_mean = 0.0

    features = {
        "duration_sec": round(duration, 3),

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

    if pitch_mean > 0:
        summary_parts.append(
            f"average pitch {pitch_mean:.1f} Hz, pitch variation {pitch_std:.1f} Hz, range {pitch_range:.1f} Hz"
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
            f"average intensity {intensity_mean:.1f} dB, intensity variation {intensity_std:.1f} dB"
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



def load_annotations(annotation_path: Path):
    """
    Robust annotation loader.

    Supports:
    1. MAFW-style TXT rows:
       03747.mp4 anger

    2. CSV with headers:
       video,emotion
       video,label
       file,category

    3. CSV without headers:
       03747.mp4,anger

    4. Whitespace-separated non-TXT files when needed.
    """
    suffix = annotation_path.suffix.lower()

    if suffix == ".txt":
        df = pd.read_csv(
            annotation_path,
            sep=r"\s+",
            header=None,
            names=["video", "emotion"],
            engine="python",
        )
        df.columns = [str(c).strip() for c in df.columns]
        return df

    # First try a normal headered CSV.
    df = pd.read_csv(annotation_path)
    df.columns = [str(c).strip() for c in df.columns]

    lower_cols = {str(c).strip().lower() for c in df.columns}
    known_cols = {
        "video", "video_name", "file", "file_name", "path", "clip", "clip_name",
        "id", "video_id", "clip_id", "name",
        "emotion", "label", "expression", "category", "single_label", "compound_label",
        "text", "caption", "description", "utterance", "transcript",
    }

    has_known_col = len(lower_cols.intersection(known_cols)) > 0

    # If no recognizable headers, retry as headerless CSV.
    if not has_known_col:
        try:
            df_no_header = pd.read_csv(annotation_path, header=None)
            if df_no_header.shape[1] >= 2:
                df_no_header = df_no_header.iloc[:, :2]
                df_no_header.columns = ["video", "emotion"]
                return df_no_header
        except Exception:
            pass

        # Last fallback: whitespace separated headerless.
        try:
            df_ws = pd.read_csv(
                annotation_path,
                sep=r"\s+",
                header=None,
                names=["video", "emotion"],
                engine="python",
            )
            if df_ws.shape[1] >= 2:
                df_ws = df_ws.iloc[:, :2]
                df_ws.columns = ["video", "emotion"]
                return df_ws
        except Exception:
            pass

    return df


def cleanup_torch_models(*objs):
    """
    Delete large model objects and clear CUDA cache before loading the next model.

    Delete model objects and clear CUDA cache.
    """
    import gc

    for obj in objs:
        try:
            del obj
        except Exception:
            pass

    gc.collect()

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()


def build_dfew_mafw_intermediate_pass(
    dataset_name: str,
    annotation_csv: Path,
    video_root: Path,
    output_root: Path,
    split: str = "train",
    sr: int = 16000,

    video_column_candidates=(
        "video",
        "video_name",
        "file",
        "file_name",
        "path",
        "clip",
        "clip_name",
        "Video",
        "Video_Name",
        "File",
        "File_Name",
        "Path",
        "Clip",
        "Clip_Name",
    ),
    id_column_candidates=(
        "id",
        "video_id",
        "clip_id",
        "name",
        "video_name",
        "ID",
        "Video_ID",
        "Clip_ID",
        "Name",
        "Video_Name",
    ),
    text_column_candidates=(
        "text",
        "caption",
        "description",
        "utterance",
        "transcript",
        "english_description",
        "description_en",
    ),
    emotion_column_candidates=(
        "emotion",
        "label",
        "expression",
        "category",
        "single_label",
        "compound_label",
        "Emotion",
        "Label",
        "Expression",
        "Category",
        "emotion_label",
        "Emotion_Label",
    ),

    max_samples: int | None = None,

    # VAD
    vad_threshold: float = 0.30,
    min_speech_duration_ms: int = 150,
    min_silence_duration_ms: int = 300,
    speech_pad_ms: int = 80,
    silero_use_onnx: bool = False,

    # Main audio selection
    # "full_audio" is safest for DFEW/MAFW because VAD may remove soft/emotional speech.
    # The VAD continuous crop is still saved as an audit file.
    # Other option: "vad_continuous_crop".
    main_audio_mode: str = "wide_whisper_segment_crop",

    # Cropping
    continuous_left_pad_sec: float = 0.05,
    continuous_right_pad_sec: float = 0.08,

    # Wide crop modes:
    # - wide_whisper_segment_crop: crop around the longest reasonable Whisper segment.
    # - wide_vad_crop: crop around first-to-last VAD speech with larger padding.
    # - full_audio: keep full extracted audio.
    # - vad_continuous_crop: use tight VAD crop.
    wide_crop_left_pad_sec: float = 0.50,
    wide_crop_right_pad_sec: float = 0.50,
    whisper_segment_crop_left_pad_sec: float = 0.30,
    whisper_segment_crop_right_pad_sec: float = 0.50,
    fallback_to_wide_vad_crop: bool = False,

    build_speech_only_audit_audio: bool = True,
    speech_only_merge_gap_sec: float = 0.10,
    speech_only_silence_between_segments_sec: float = 0.08,

    # Gap merging between VAD chunks for speech-only rebuild/audit audio.
    # This keeps silence/breath-like gaps inside a continuous source interval
    # instead of cutting them out and inserting artificial silence.
    enable_silence_breath_gap_merge: bool = True,
    gap_merge_max_silence_breath_gap_sec: float = 0.60,
    gap_merge_silence_rms_db: float = -45.0,
    gap_merge_silence_peak_db: float = -35.0,
    gap_merge_breath_rms_db: float = -32.0,
    gap_merge_breath_peak_db: float = -22.0,
    gap_merge_max_breath_frame_std_db: float = 8.0,
    gap_merge_max_breath_frame_range_db: float = 20.0,

    # Filtering
    enable_speech_filtering: bool = True,
    min_clip_duration_sec: float = 0.7,
    min_total_speech_sec: float = 0.6,
    min_longest_segment_sec: float = 0.35,
    min_speech_ratio: float = 0.05,
    max_speech_ratio: float | None = None,
    min_speech_rms_db: float = -48.0,
    min_speech_peak_db: float = -38.0,

    # Whisper
    use_whisper: bool = True,
    whisper_model_name: str = "large-v3",

    # If True, pass 1 skips any sample whose selected-audio Whisper language
    # is not English. This happens before later processing.
    skip_non_english: bool = True,

    # Main Whisper segment reference.
    # Useful when a tiny extra utterance appears at the beginning.
    use_main_whisper_segment_reference: bool = True,
    min_main_whisper_segment_duration_sec: float = 0.35,
    min_main_whisper_segment_tokens: int = 2,

    overwrite_audio: bool = False,
):
    """
    First pass:
    - extracts audio
    - runs VAD
    - builds continuous crop as the main audio
    - optionally builds speech-only audit audio
    - runs Whisper
    - extracts Parselmouth features
    - writes intermediate JSONL

    No Qwen model is loaded in this pass.
    """
    output_root.mkdir(parents=True, exist_ok=True)

    output_audio_dir = output_root / "audio"
    output_continuous_dir = output_root / "continuous_speech_crop"
    output_speech_only_dir = output_root / "speech_only_audit"

    intermediate_jsonl = output_root / f"{dataset_name.lower()}_{split}_intermediate_no_qwen.jsonl"
    pass1_skipped_jsonl = output_root / f"{dataset_name.lower()}_{split}_pass1_skipped.jsonl"

    output_audio_dir.mkdir(parents=True, exist_ok=True)
    output_continuous_dir.mkdir(parents=True, exist_ok=True)
    output_speech_only_dir.mkdir(parents=True, exist_ok=True)

    df = load_annotations(annotation_csv)

    print("Columns:", list(df.columns))
    print("Number of rows:", len(df))

    print("Loading Silero VAD...")
    vad_model, get_speech_timestamps, read_audio = load_silero_vad(
        use_onnx=silero_use_onnx,
    )

    if use_whisper:
        print("Loading Whisper...")
        whisper_model = load_whisper_asr(model_name=whisper_model_name)
    else:
        whisper_model = None


    n = len(df) if max_samples is None else min(max_samples, len(df))

    written_count = 0
    skipped_count = 0

    with (
        intermediate_jsonl.open("w", encoding="utf-8") as f_out,
        pass1_skipped_jsonl.open("w", encoding="utf-8") as f_skip,
    ):
        for idx in range(n):
            row = df.iloc[idx].to_dict()

            video_name = safe_get(row, video_column_candidates, default=None)
            if video_name is None:
                video_name = safe_get(
                    row,
                    id_column_candidates,
                    default=f"sample_{idx}",
                )

            video_path = find_video_path(video_root, str(video_name))
            if video_path is None:
                skipped_count += 1
                skip_record = {
                    "index": idx,
                    "id": str(video_name),
                    "reason": "missing_video",
                    "metadata": row,
                }
                f_skip.write(json_dumps(skip_record) + "\n")
                print(f"[SKIP] Missing video for row {idx}: {video_name}")
                continue

            sample_id_raw = safe_get(
                row,
                id_column_candidates,
                default=Path(video_path).stem,
            )
            sample_id = make_safe_id(sample_id_raw)

            utterance = safe_get(row, text_column_candidates, default="")
            utterance = "" if utterance is None else str(utterance).strip()

            emotion = safe_get(row, emotion_column_candidates, default=None)
            emotion = normalize_emotion_label(emotion, dataset_name)

            wav_path = output_audio_dir / f"{sample_id}.wav"
            continuous_wav_path = output_continuous_dir / f"{sample_id}_continuous.wav"
            speech_only_wav_path = output_speech_only_dir / f"{sample_id}_speech_only.wav"

            ok = extract_audio(
                video_path=video_path,
                wav_path=wav_path,
                sr=sr,
                overwrite=overwrite_audio,
            )

            if not ok:
                skipped_count += 1
                skip_record = {
                    "index": idx,
                    "id": sample_id,
                    "source_video": str(video_path),
                    "reason": "audio_extraction_failed",
                    "metadata": row,
                }
                f_skip.write(json_dumps(skip_record) + "\n")
                print(f"[SKIP] Audio extraction failed: {video_path}")
                continue

            try:
                y_original, read_sr = load_wav_mono(wav_path)
                if read_sr != sr:
                    raise ValueError(f"Expected {sr} Hz but found {read_sr}")
            except Exception as ex:
                skipped_count += 1
                skip_record = {
                    "index": idx,
                    "id": sample_id,
                    "source_video": str(video_path),
                    "audio_path": str(wav_path),
                    "reason": "could_not_read_wav",
                    "error": str(ex),
                    "metadata": row,
                }
                f_skip.write(json_dumps(skip_record) + "\n")
                print(f"[SKIP] Could not read wav {wav_path}: {ex}")
                continue

            duration = len(y_original) / sr

            if duration <= 0:
                skipped_count += 1
                skip_record = {
                    "index": idx,
                    "id": sample_id,
                    "source_video": str(video_path),
                    "audio_path": str(wav_path),
                    "reason": "empty_audio",
                    "metadata": row,
                }
                f_skip.write(json_dumps(skip_record) + "\n")
                print(f"[SKIP] Empty audio: {wav_path}")
                continue

            speech_timestamps_original = get_speech_timestamps_silero(
                wav_path=wav_path,
                model=vad_model,
                get_speech_timestamps=get_speech_timestamps,
                read_audio=read_audio,
                sr=sr,
                threshold=vad_threshold,
                min_speech_duration_ms=min_speech_duration_ms,
                min_silence_duration_ms=min_silence_duration_ms,
                speech_pad_ms=speech_pad_ms,
            )

            if len(speech_timestamps_original) == 0:
                skipped_count += 1
                skip_record = {
                    "index": idx,
                    "id": sample_id,
                    "source_video": str(video_path),
                    "audio_path": str(wav_path),
                    "duration": round(duration, 3),
                    "reason": "no_speech_detected",
                    "metadata": row,
                }
                f_skip.write(json_dumps(skip_record) + "\n")
                print(f"[SKIP] No speech detected: {sample_id}")
                continue

            if enable_silence_breath_gap_merge:
                speech_timestamps_gap_merged, gap_merge_debug = merge_vad_intervals_across_silence_breath_gaps(
                    y_full=y_original,
                    sr=sr,
                    speech_timestamps_sec=speech_timestamps_original,
                    close_gap_merge_sec=speech_only_merge_gap_sec,
                    max_silence_breath_gap_sec=gap_merge_max_silence_breath_gap_sec,
                    silence_rms_db=gap_merge_silence_rms_db,
                    silence_peak_db=gap_merge_silence_peak_db,
                    breath_rms_db=gap_merge_breath_rms_db,
                    breath_peak_db=gap_merge_breath_peak_db,
                    max_breath_frame_std_db=gap_merge_max_breath_frame_std_db,
                    max_breath_frame_range_db=gap_merge_max_breath_frame_range_db,
                )
            else:
                speech_timestamps_gap_merged = speech_timestamps_original
                gap_merge_debug = {
                    "enabled": False,
                    "num_input_intervals": len(speech_timestamps_original),
                    "num_output_intervals": len(speech_timestamps_original),
                    "gap_decisions": [],
                    "reason": "disabled",
                }

            y_speech_concat = build_speech_concat_array(
                y_full=y_original,
                sr=sr,
                speech_timestamps_sec=speech_timestamps_original,
            )

            keep, filter_reason, speech_stats = should_keep_audio(
                duration=duration,
                y_original=y_original,
                y_speech_concat=y_speech_concat,
                speech_timestamps_sec=speech_timestamps_original,
                min_clip_duration_sec=min_clip_duration_sec,
                min_total_speech_sec=min_total_speech_sec,
                min_longest_segment_sec=min_longest_segment_sec,
                min_speech_ratio=min_speech_ratio,
                max_speech_ratio=max_speech_ratio,
                min_speech_rms_db=min_speech_rms_db,
                min_speech_peak_db=min_speech_peak_db,
            )

            if enable_speech_filtering and not keep:
                skipped_count += 1
                skip_record = {
                    "index": idx,
                    "id": sample_id,
                    "source_video": str(video_path),
                    "audio_path": str(wav_path),
                    "duration": round(duration, 3),
                    "reason": filter_reason,
                    "speech_stats": speech_stats,
                    "speech_timestamps_original": speech_timestamps_original,
                    "speech_timestamps_gap_merged": speech_timestamps_gap_merged,
                    "gap_merge_debug": gap_merge_debug,
                    "metadata": row,
                }
                f_skip.write(json_dumps(skip_record) + "\n")
                print(f"[SKIP] {sample_id}: {filter_reason} | {speech_stats}")
                continue

            continuous_build = build_continuous_speech_crop(
                y_full=y_original,
                sr=sr,
                speech_timestamps_sec=speech_timestamps_original,
                out_wav_path=continuous_wav_path,
                left_pad_sec=continuous_left_pad_sec,
                right_pad_sec=continuous_right_pad_sec,
            )

            if continuous_build is None:
                skipped_count += 1
                skip_record = {
                    "index": idx,
                    "id": sample_id,
                    "source_video": str(video_path),
                    "audio_path": str(wav_path),
                    "reason": "continuous_crop_failed",
                    "speech_stats": speech_stats,
                    "metadata": row,
                }
                f_skip.write(json_dumps(skip_record) + "\n")
                print(f"[SKIP] Continuous crop failed: {sample_id}")
                continue

            if build_speech_only_audit_audio:
                speech_only_build = build_speech_only_rebuild(
                    y_full=y_original,
                    sr=sr,
                    speech_timestamps_sec=speech_timestamps_gap_merged,
                    out_wav_path=speech_only_wav_path,
                    merge_gap_sec=speech_only_merge_gap_sec,
                    silence_between_segments_sec=speech_only_silence_between_segments_sec,
                )
            else:
                speech_only_build = None

            # ------------------------------------------------------------
            # Main audio policy
            # ------------------------------------------------------------
            # First run Whisper on the full extracted audio. This lets us select
            # the main utterance using Whisper segments before deciding the final
            # crop. This avoids the failure mode where a tiny early utterance is
            # kept while the main utterance is removed by VAD.
            whisper_asr_text_full = ""
            whisper_raw_full = {}
            whisper_main_segment = {
                "main_text": "",
                "main_start": None,
                "main_end": None,
                "main_duration": 0.0,
                "selection_reason": "whisper_disabled",
            }

            if use_whisper:
                whisper_asr_text_full, whisper_raw_full = transcribe_audio_whisper(
                    wav_path=wav_path,
                    whisper_model=whisper_model,
                    language=None,
                )

                if use_main_whisper_segment_reference:
                    whisper_main_segment = select_main_whisper_segment_text(
                        whisper_result=whisper_raw_full,
                        min_segment_duration_sec=min_main_whisper_segment_duration_sec,
                        min_segment_tokens=min_main_whisper_segment_tokens,
                    )

            wide_vad_wav_path = output_continuous_dir / f"{sample_id}_wide_vad.wav"
            wide_whisper_wav_path = output_continuous_dir / f"{sample_id}_wide_whisper.wav"

            wide_vad_build = build_wide_interval_crop(
                y_full=y_original,
                sr=sr,
                crop_start_sec=speech_timestamps_original[0]["start"] - wide_crop_left_pad_sec,
                crop_end_sec=speech_timestamps_original[-1]["end"] + wide_crop_right_pad_sec,
                speech_timestamps_sec=speech_timestamps_original,
                out_wav_path=wide_vad_wav_path,
            )

            wide_whisper_build = None
            if (
                whisper_main_segment.get("main_start") is not None
                and whisper_main_segment.get("main_end") is not None
                and safe_float(whisper_main_segment.get("main_end")) > safe_float(whisper_main_segment.get("main_start"))
            ):
                wide_whisper_build = build_wide_interval_crop(
                    y_full=y_original,
                    sr=sr,
                    crop_start_sec=safe_float(whisper_main_segment["main_start"]) - whisper_segment_crop_left_pad_sec,
                    crop_end_sec=safe_float(whisper_main_segment["main_end"]) + whisper_segment_crop_right_pad_sec,
                    speech_timestamps_sec=speech_timestamps_original,
                    out_wav_path=wide_whisper_wav_path,
                )

            if main_audio_mode == "wide_whisper_segment_crop":
                if wide_whisper_build is not None:
                    chosen_build = wide_whisper_build
                    main_audio_selection_reason = "wide_crop_around_longest_reasonable_whisper_segment"
                elif fallback_to_wide_vad_crop and wide_vad_build is not None:
                    chosen_build = wide_vad_build
                    main_audio_selection_reason = "fallback_wide_vad_crop_because_whisper_segment_missing"
                else:
                    chosen_build = None
                    main_audio_selection_reason = "failed_wide_whisper_segment_crop"

                if chosen_build is None:
                    skipped_count += 1
                    skip_record = {
                        "index": idx,
                        "id": sample_id,
                        "source_video": str(video_path),
                        "audio_path": str(wav_path),
                        "reason": "main_audio_crop_failed",
                        "main_audio_mode": main_audio_mode,
                        "main_audio_selection_reason": main_audio_selection_reason,
                        "whisper_main_segment": whisper_main_segment,
                        "speech_stats": speech_stats,
                        "metadata": row,
                    }
                    f_skip.write(json_dumps(skip_record) + "\n")
                    print(f"[SKIP] Main audio crop failed: {sample_id}")
                    continue

                final_audio_path = Path(chosen_build["audio_path"])
                final_audio_duration = chosen_build["duration"]
                final_speech_timestamps = chosen_build["speech_timestamps_crop"]
                final_crop_start_original_audio = chosen_build["crop_start_original_audio"]
                final_crop_end_original_audio = chosen_build["crop_end_original_audio"]

            elif main_audio_mode == "wide_vad_crop":
                if wide_vad_build is None:
                    skipped_count += 1
                    skip_record = {
                        "index": idx,
                        "id": sample_id,
                        "source_video": str(video_path),
                        "audio_path": str(wav_path),
                        "reason": "wide_vad_crop_failed",
                        "speech_stats": speech_stats,
                        "metadata": row,
                    }
                    f_skip.write(json_dumps(skip_record) + "\n")
                    print(f"[SKIP] Wide VAD crop failed: {sample_id}")
                    continue

                final_audio_path = Path(wide_vad_build["audio_path"])
                final_audio_duration = wide_vad_build["duration"]
                final_speech_timestamps = wide_vad_build["speech_timestamps_crop"]
                final_crop_start_original_audio = wide_vad_build["crop_start_original_audio"]
                final_crop_end_original_audio = wide_vad_build["crop_end_original_audio"]
                main_audio_selection_reason = "wide_crop_around_first_to_last_vad_speech"

            elif main_audio_mode == "full_audio":
                final_audio_path = wav_path
                final_audio_duration = round(duration, 3)
                final_speech_timestamps = [
                    {
                        "start": seg["start"],
                        "end": seg["end"],
                        "source_start": seg["start"],
                        "source_end": seg["end"],
                    }
                    for seg in speech_timestamps_original
                ]
                final_crop_start_original_audio = 0.0
                final_crop_end_original_audio = round(duration, 3)
                main_audio_selection_reason = "full_audio_preserves_all_speech_vad_used_for_filtering_only"

            elif main_audio_mode == "vad_continuous_crop":
                final_audio_path = Path(continuous_build["audio_path"])
                final_audio_duration = continuous_build["duration"]
                final_speech_timestamps = continuous_build["speech_timestamps_crop"]
                final_crop_start_original_audio = continuous_build["crop_start_original_audio"]
                final_crop_end_original_audio = continuous_build["crop_end_original_audio"]
                main_audio_selection_reason = "tight_vad_continuous_crop"

            else:
                raise ValueError(
                    f"Unknown main_audio_mode={main_audio_mode}. "
                    "Use 'wide_whisper_segment_crop', 'wide_vad_crop', "
                    "'full_audio', or 'vad_continuous_crop'."
                )

            # Re-run Whisper on the chosen final audio crop so the transcript
            # matches the actual training audio. If final audio is full audio,
            # reuse the full-audio result.
            if use_whisper and str(final_audio_path) == str(wav_path):
                whisper_asr_text = whisper_asr_text_full
                whisper_raw = whisper_raw_full
            elif use_whisper:
                whisper_asr_text, whisper_raw = transcribe_audio_whisper(
                    wav_path=final_audio_path,
                    whisper_model=whisper_model,
                    language=None,
                )
            else:
                whisper_asr_text = ""
                whisper_raw = {}

            whisper_language = whisper_raw.get("language") if isinstance(whisper_raw, dict) else None

            if use_whisper and skip_non_english and not is_english_language_code(whisper_language):
                skipped_count += 1
                skip_record = {
                    "index": idx,
                    "id": sample_id,
                    "source_video": str(video_path),
                    "audio_path": str(wav_path),
                    "selected_audio_path": str(final_audio_path),
                    "reason": "non_english_whisper_language",
                    "whisper_asr_text": whisper_asr_text,
                    "whisper_language": whisper_language,
                    "main_audio_mode": main_audio_mode,
                    "main_audio_selection_reason": main_audio_selection_reason,
                    "whisper_main_segment": whisper_main_segment,
                    "speech_stats": speech_stats,
                    "metadata": row,
                }
                f_skip.write(json_dumps(skip_record) + "\n")
                print(f"[SKIP] Non-English Whisper language: {sample_id} | lang={whisper_language}")
                continue

            if use_whisper and looks_like_bad_transcript(whisper_asr_text):
                skipped_count += 1
                skip_record = {
                    "index": idx,
                    "id": sample_id,
                    "source_video": str(video_path),
                    "audio_path": str(wav_path),
                    "selected_audio_path": str(final_audio_path),
                    "reason": "empty_or_invalid_whisper_asr",
                    "whisper_asr_text": whisper_asr_text,
                    "whisper_language": whisper_language,
                    "main_audio_mode": main_audio_mode,
                    "main_audio_selection_reason": main_audio_selection_reason,
                    "whisper_main_segment": whisper_main_segment,
                    "speech_stats": speech_stats,
                    "metadata": row,
                }
                f_skip.write(json_dumps(skip_record) + "\n")
                print(f"[SKIP] Empty/invalid Whisper ASR: {sample_id}")
                continue

            try:
                acoustic_features, acoustic_summary = extract_parselmouth_features(final_audio_path)
            except Exception as ex:
                print(f"[WARN] Parselmouth failed for {sample_id}: {ex}")
                acoustic_features = {}
                acoustic_summary = "acoustic features unavailable"


            intermediate_record = {
                "id": sample_id,
                "dataset": dataset_name,
                "split": split,
                "index": idx,

                "source_video": str(video_path),
                "audio_path": str(final_audio_path),
                "original_audio_path": str(wav_path),

                # Audit files. These are not the main training audio when main_audio_mode="full_audio".
                "vad_continuous_audio_path": continuous_build["audio_path"],
                "speech_only_audio_path": None if speech_only_build is None else speech_only_build["audio_path"],

                "main_audio_mode": main_audio_mode,
                "main_audio_selection_reason": main_audio_selection_reason,
                "wide_vad_audio_path": None if wide_vad_build is None else wide_vad_build["audio_path"],
                "wide_whisper_audio_path": None if wide_whisper_build is None else wide_whisper_build["audio_path"],

                "utterance": utterance,
                "emotion": emotion,

                "whisper_asr_text": whisper_asr_text,
                "whisper_main_segment_text": whisper_main_segment.get("main_text", ""),
                "whisper_main_segment": whisper_main_segment,

                # Avoid storing full Whisper segment-level output by default because it can be large.
                "whisper_raw_language": whisper_language,


                "parselmouth_features": acoustic_features,
                "parselmouth_acoustic_summary": acoustic_summary,

                "start": 0.0,
                "end": round(final_audio_duration, 3),
                "speech_timestamps_final": final_speech_timestamps,

                "original_audio_start": 0.0,
                "original_audio_end": round(duration, 3),
                "crop_start_original_audio": final_crop_start_original_audio,
                "crop_end_original_audio": final_crop_end_original_audio,

                # VAD crop audit boundaries.
                "vad_crop_start_original_audio": continuous_build["crop_start_original_audio"],
                "vad_crop_end_original_audio": continuous_build["crop_end_original_audio"],
                "vad_speech_timestamps_crop": continuous_build["speech_timestamps_crop"],
                "speech_timestamps_original": speech_timestamps_original,
                "speech_timestamps_gap_merged": speech_timestamps_gap_merged,
                "gap_merge_debug": gap_merge_debug,

                "speech_stats": speech_stats,
                "filter_reason": filter_reason,

                "metadata": row,
            }

            f_out.write(json_dumps(intermediate_record) + "\n")
            written_count += 1

            if written_count % 25 == 0:
                print(
                    f"[PASS 1] Written {written_count} intermediate records | "
                    f"skipped={skipped_count} | id={sample_id}"
                )

    print("=" * 80)
    print("Pass 1 complete.")
    print(f"Intermediate JSONL: {intermediate_jsonl}")
    print(f"Pass-1 skipped JSONL: {pass1_skipped_jsonl}")
    print(f"Intermediate records written: {written_count}")
    print(f"Pass-1 skipped: {skipped_count}")
    print("=" * 80)

    # Important memory cleanup before Qwen.
    cleanup_torch_models(
        whisper_model,
        vad_model,
    )

    return intermediate_jsonl, pass1_skipped_jsonl


# ============================================================
# Run configuration
# ============================================================

if __name__ == "__main__":
    build_dfew_mafw_intermediate_pass(
        # dataset_name="MAFW", #DFEW
        # annotation_csv=Path("./MAFW/train.txt"),
        # video_root=Path("./MAFW"),
        # output_root=Path("./MAFW_GOLD"),
        dataset_name="DFEW",
        annotation_csv=Path("/home/es.aau.dk/yi43jj/emo/AffectGPT/AffectGPT/my_affectgpt/emo_datasets/DFEW/train_set_1.csv"),
        video_root=Path("/home/es.aau.dk/yi43jj/emo/AffectGPT/AffectGPT/my_affectgpt/emo_datasets/DFEW"),
        output_root=Path("./DFEW_GOLDtesting"),

        split="train",
        video_column_candidates=("video", "video_name", "file", "file_name", "path", "clip", "Video", "File"),
        emotion_column_candidates=("emotion", "label", "expression", "category", "Emotion", "Label"),

        sr=16000,
        max_samples=15,

        # Main audio selection.
        main_audio_mode="wide_whisper_segment_crop",
        wide_crop_left_pad_sec=0.50,
        wide_crop_right_pad_sec=0.50,
        whisper_segment_crop_left_pad_sec=0.30,
        whisper_segment_crop_right_pad_sec=0.50,
        fallback_to_wide_vad_crop=False,

        # VAD.
        vad_threshold=0.30,
        min_speech_duration_ms=150,
        min_silence_duration_ms=300,
        speech_pad_ms=80,
        silero_use_onnx=False,

        # Continuous crop audit.
        continuous_left_pad_sec=0.05,
        continuous_right_pad_sec=0.08,

        # Optional audit audio only.
        build_speech_only_audit_audio=True,
        speech_only_merge_gap_sec=0.10,
        speech_only_silence_between_segments_sec=0.08,

        # Gap merging for speech-only audit/rebuild chunks.
        # Main wide-Whisper crop logic is unchanged.
        enable_silence_breath_gap_merge=True,
        gap_merge_max_silence_breath_gap_sec=0.60,
        gap_merge_silence_rms_db=-45.0,
        gap_merge_silence_peak_db=-35.0,
        gap_merge_breath_rms_db=-32.0,
        gap_merge_breath_peak_db=-22.0,
        gap_merge_max_breath_frame_std_db=8.0,
        gap_merge_max_breath_frame_range_db=20.0,

        # Filtering.
        enable_speech_filtering=True,
        min_clip_duration_sec=0.7,
        min_total_speech_sec=0.6,
        min_longest_segment_sec=0.35,
        min_speech_ratio=0.05,
        max_speech_ratio=None,
        min_speech_rms_db=-48.0,
        min_speech_peak_db=-38.0,

        # Pass 1 models.
        use_whisper=True,
        whisper_model_name="large-v3",
        skip_non_english=True,
        use_main_whisper_segment_reference=True,
        min_main_whisper_segment_duration_sec=0.35,
        min_main_whisper_segment_tokens=2,


        overwrite_audio=False,
    )
