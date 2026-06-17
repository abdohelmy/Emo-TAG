# # from pathlib import Path
# # import json
# # import re
# # import subprocess
# # import math
# # import difflib
# # import tempfile

# # import numpy as np
# # import soundfile as sf
# # import torch
# # import parselmouth

# # from transformers import AutoTokenizer, AutoModelForCausalLM


# # # =========================
# # # Generic helpers
# # # =========================

# # def make_safe_id(x: str) -> str:
# #     x = str(x)
# #     x = Path(x).stem
# #     x = re.sub(r"[^a-zA-Z0-9_\-]+", "_", x)
# #     return x


# # def strip_tone_prefix(tone: str) -> str:
# #     tone = re.sub(r"^\[tone\]\s*:?", "", str(tone), flags=re.IGNORECASE).strip()
# #     tone = re.sub(r"^tone\s*:?", "", tone, flags=re.IGNORECASE).strip()
# #     return tone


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


# # def is_bad_emotion_label(label: str) -> bool:
# #     if label is None:
# #         return True
# #     x = str(label).strip().lower()
# #     bad = {
# #         "",
# #         "xxx",
# #         "unknown",
# #         "unk",
# #         "oth",
# #         "other",
# #         "undefined",
# #         "und",
# #         "nan",
# #         "none",
# #     }
# #     return x in bad


# # def normalize_text(text: str) -> str:
# #     text = str(text).lower()
# #     text = re.sub(r"[^a-z0-9\s']", " ", text)
# #     text = re.sub(r"\s+", " ", text).strip()
# #     return text


# # def tokenize_text(text: str):
# #     text = normalize_text(text)
# #     return [] if not text else text.split()


# # def merge_intervals(intervals, gap_sec=0.10):
# #     if len(intervals) == 0:
# #         return []

# #     intervals = sorted(intervals, key=lambda x: x["start"])
# #     merged = [dict(intervals[0])]

# #     for seg in intervals[1:]:
# #         prev = merged[-1]
# #         if seg["start"] - prev["end"] <= gap_sec:
# #             prev["end"] = max(prev["end"], seg["end"])
# #             prev.setdefault("merged_from", []).append({"start": seg["start"], "end": seg["end"]})
# #         else:
# #             merged.append(dict(seg))

# #     return merged


# # def pad_word_intervals(word_intervals, audio_duration, left_pad_sec=0.02, right_pad_sec=0.06):
# #     padded = []

# #     for w in word_intervals:
# #         start = max(0.0, safe_float(w["start"]) - left_pad_sec)
# #         end = min(audio_duration, safe_float(w["end"]) + right_pad_sec)

# #         if end <= start:
# #             continue

# #         padded.append({
# #             "word": w.get("word", ""),
# #             "start": round(start, 3),
# #             "end": round(end, 3),
# #         })

# #     return padded


# # # =========================
# # # Text matching helpers
# # # =========================

# # def token_overlap_stats(chunk_text: str, target_text: str):
# #     chunk_tokens = tokenize_text(chunk_text)
# #     target_tokens = tokenize_text(target_text)

# #     if len(chunk_tokens) == 0 or len(target_tokens) == 0:
# #         return {
# #             "chunk_tokens": chunk_tokens,
# #             "target_tokens": target_tokens,
# #             "matched_tokens": [],
# #             "precision": 0.0,
# #             "recall": 0.0,
# #             "f1": 0.0,
# #         }

# #     chunk_set = set(chunk_tokens)
# #     target_set = set(target_tokens)
# #     matched = sorted(chunk_set.intersection(target_set))

# #     precision = len(matched) / max(1, len(chunk_set))
# #     recall = len(matched) / max(1, len(target_set))
# #     f1 = 0.0 if (precision + recall) == 0 else 2 * precision * recall / (precision + recall)

# #     return {
# #         "chunk_tokens": chunk_tokens,
# #         "target_tokens": target_tokens,
# #         "matched_tokens": matched,
# #         "precision": round(precision, 4),
# #         "recall": round(recall, 4),
# #         "f1": round(f1, 4),
# #     }


# # def sequence_similarity(a: str, b: str):
# #     a = normalize_text(a)
# #     b = normalize_text(b)
# #     if not a or not b:
# #         return 0.0
# #     return round(difflib.SequenceMatcher(None, a, b).ratio(), 4)


# # def best_substring_similarity(chunk_text: str, target_text: str, max_window_extra_tokens: int = 3):
# #     chunk_tokens = tokenize_text(chunk_text)
# #     target_tokens = tokenize_text(target_text)

# #     if len(chunk_tokens) == 0 or len(target_tokens) == 0:
# #         return {
# #             "best_similarity": 0.0,
# #             "best_substring": "",
# #         }

# #     chunk_len = len(chunk_tokens)
# #     min_len = max(1, chunk_len - max_window_extra_tokens)
# #     max_len = min(len(target_tokens), chunk_len + max_window_extra_tokens)

# #     best_sim = 0.0
# #     best_sub = ""

# #     for L in range(min_len, max_len + 1):
# #         for i in range(0, len(target_tokens) - L + 1):
# #             sub = " ".join(target_tokens[i:i + L])
# #             sim = sequence_similarity(" ".join(chunk_tokens), sub)
# #             if sim > best_sim:
# #                 best_sim = sim
# #                 best_sub = sub

# #     return {
# #         "best_similarity": round(best_sim, 4),
# #         "best_substring": best_sub,
# #     }


# # # =========================
# # # IEMOCAP parsing
# # # =========================

# # def parse_iemocap_emoeval_file(path: Path):
# #     items = []

# #     pattern = re.compile(
# #         r"^\[(?P<start>[\d.]+)\s*-\s*(?P<end>[\d.]+)\]\s*"
# #         r"(?P<utt_id>\S+)\s+"
# #         r"(?P<emotion>\S+)\s+"
# #         r"\[(?P<valence>[-\d.]+),\s*(?P<activation>[-\d.]+),\s*(?P<dominance>[-\d.]+)\]"
# #     )

# #     with path.open("r", encoding="utf-8", errors="ignore") as f:
# #         for line in f:
# #             line = line.strip()
# #             m = pattern.match(line)
# #             if not m:
# #                 continue

# #             d = m.groupdict()
# #             utt_id = d["utt_id"]
# #             emotion = d["emotion"]

# #             dialogue_id = "_".join(utt_id.split("_")[:-1])
# #             speaker_code = utt_id.split("_")[-1][0] if "_" in utt_id else None

# #             items.append({
# #                 "utt_id": utt_id,
# #                 "dialogue_id": dialogue_id,
# #                 "speaker_code": speaker_code,
# #                 "start": float(d["start"]),
# #                 "end": float(d["end"]),
# #                 "emotion": emotion,
# #                 "valence": float(d["valence"]),
# #                 "activation": float(d["activation"]),
# #                 "dominance": float(d["dominance"]),
# #                 "source_emoeval": str(path),
# #             })

# #     return items


# # def parse_iemocap_transcription_file(path: Path):
# #     trans = {}

# #     if not path.exists():
# #         return trans

# #     pattern = re.compile(r"^(?P<utt_id>\S+)\s+\[[^\]]+\]\s*:\s*(?P<text>.*)$")

# #     with path.open("r", encoding="utf-8", errors="ignore") as f:
# #         for line in f:
# #             line = line.strip()
# #             m = pattern.match(line)
# #             if m:
# #                 trans[m.group("utt_id")] = m.group("text").strip()

# #     return trans


# # def collect_iemocap_items(iemocap_root: Path):
# #     all_items = []

# #     for session_dir in sorted(iemocap_root.glob("Session*")):
# #         session = session_dir.name

# #         emoeval_dir = session_dir / "dialog" / "EmoEvaluation"
# #         trans_dir = session_dir / "dialog" / "transcriptions"
# #         wav_dir = session_dir / "dialog" / "wav"

# #         if not emoeval_dir.exists():
# #             print(f"[WARN] Missing EmoEvaluation dir: {emoeval_dir}")
# #             continue

# #         for emoeval_file in sorted(emoeval_dir.glob("*.txt")):
# #             dialogue_id = emoeval_file.stem
# #             wav_path = wav_dir / f"{dialogue_id}.wav"
# #             trans_path = trans_dir / f"{dialogue_id}.txt"

# #             trans = parse_iemocap_transcription_file(trans_path)
# #             items = parse_iemocap_emoeval_file(emoeval_file)

# #             for item in items:
# #                 item["session"] = session
# #                 item["dialogue_wav"] = str(wav_path)
# #                 item["transcription_file"] = str(trans_path)
# #                 item["utterance"] = trans.get(item["utt_id"], "")

# #             all_items.extend(items)

# #     return all_items


# # # =========================
# # # Audio cutting / loading
# # # =========================

# # def cut_wav_segment(
# #     source_wav: Path,
# #     out_wav: Path,
# #     start_sec: float,
# #     end_sec: float,
# #     sr: int = 16000,
# #     overwrite: bool = False,
# # ):
# #     out_wav.parent.mkdir(parents=True, exist_ok=True)

# #     if out_wav.exists() and not overwrite:
# #         return True

# #     cmd = [
# #         "ffmpeg", "-y",
# #         "-i", str(source_wav),
# #         "-ss", f"{start_sec:.3f}",
# #         "-to", f"{end_sec:.3f}",
# #         "-ac", "1",
# #         "-ar", str(sr),
# #         str(out_wav),
# #     ]

# #     try:
# #         subprocess.run(
# #             cmd,
# #             check=True,
# #             stdout=subprocess.DEVNULL,
# #             stderr=subprocess.DEVNULL,
# #         )
# #         return out_wav.exists()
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


# # def write_temp_wav(y: np.ndarray, sr: int):
# #     tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
# #     tmp_path = Path(tmp.name)
# #     tmp.close()
# #     write_wav(tmp_path, y, sr)
# #     return tmp_path


# # # =========================
# # # Silero VAD
# # # =========================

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
# #     threshold: float = 0.25,
# #     min_speech_duration_ms: int = 100,
# #     speech_pad_ms: int = 150,
# # ):
# #     wav = read_audio(str(wav_path), sampling_rate=sr)

# #     speech_timestamps = get_speech_timestamps(
# #         wav,
# #         model,
# #         sampling_rate=sr,
# #         threshold=threshold,
# #         min_speech_duration_ms=min_speech_duration_ms,
# #         speech_pad_ms=speech_pad_ms,
# #     )

# #     return [
# #         {
# #             "start": round(seg["start"] / sr, 3),
# #             "end": round(seg["end"] / sr, 3),
# #         }
# #         for seg in speech_timestamps
# #     ]


# # # =========================
# # # Whisper / WhisperX
# # # =========================

# # def load_whisper_asr(
# #     model_name: str = "base",
# #     device: str | None = None,
# # ):
# #     import whisper

# #     if device is None:
# #         device = "cuda" if torch.cuda.is_available() else "cpu"

# #     model = whisper.load_model(model_name, device=device)
# #     return model


# # def transcribe_audio_whisper(
# #     wav_path: Path,
# #     whisper_model,
# #     language: str = "en",
# # ):
# #     try:
# #         result = whisper_model.transcribe(
# #             str(wav_path),
# #             language=language,
# #             fp16=torch.cuda.is_available(),
# #             verbose=False,
# #         )
# #         text = result.get("text", "")
# #         return text.strip(), result
# #     except Exception:
# #         return "", {}


# # def transcribe_chunk_array_with_whisper(
# #     y: np.ndarray,
# #     sr: int,
# #     whisper_model,
# #     language: str = "en",
# # ):
# #     if y is None or len(y) == 0:
# #         return "", {}

# #     tmp_path = write_temp_wav(y, sr)
# #     try:
# #         text, result = transcribe_audio_whisper(
# #             tmp_path,
# #             whisper_model=whisper_model,
# #             language=language,
# #         )
# #         return text, result
# #     finally:
# #         if tmp_path.exists():
# #             tmp_path.unlink()


# # def load_whisperx_models(
# #     asr_model_name: str = "large-v3",
# #     device: str | None = None,
# #     compute_type: str | None = None,
# # ):
# #     import whisperx

# #     if device is None:
# #         device = "cuda" if torch.cuda.is_available() else "cpu"

# #     if compute_type is None:
# #         compute_type = "float16" if device == "cuda" else "int8"

# #     asr_model = whisperx.load_model(
# #         asr_model_name,
# #         device=device,
# #         compute_type=compute_type,
# #     )

# #     return whisperx, asr_model, device


# # def align_known_utterance_text_with_whisperx(
# #     wav_path: Path,
# #     utterance_text: str,
# #     whisperx_module,
# #     asr_model,
# #     device: str,
# #     speech_start: float,
# #     speech_end: float,
# # ):
# #     utterance_text = str(utterance_text).strip()
# #     if not utterance_text:
# #         return None

# #     audio = whisperx_module.load_audio(str(wav_path))

# #     asr_result = asr_model.transcribe(audio, batch_size=1)
# #     language = asr_result.get("language", "en")

# #     align_model, metadata = whisperx_module.load_align_model(
# #         language_code=language,
# #         device=device,
# #     )

# #     seed_segments = [{
# #         "text": utterance_text,
# #         "start": float(speech_start),
# #         "end": float(speech_end),
# #     }]

# #     aligned = whisperx_module.align(
# #         seed_segments,
# #         align_model,
# #         metadata,
# #         audio,
# #         device,
# #         return_char_alignments=False,
# #     )

# #     return aligned


# # def extract_word_intervals_from_alignment(aligned_result):
# #     if aligned_result is None:
# #         return []

# #     segments = aligned_result.get("segments", [])
# #     word_intervals = []

# #     for seg in segments:
# #         for w in seg.get("words", []):
# #             start = w.get("start")
# #             end = w.get("end")
# #             word = str(w.get("word", "")).strip()

# #             if start is None or end is None:
# #                 continue
# #             if end <= start:
# #                 continue

# #             word_intervals.append({
# #                 "word": word,
# #                 "start": round(float(start), 3),
# #                 "end": round(float(end), 3),
# #             })

# #     return word_intervals


# # # =========================
# # # Chunk selection + rebuild + verify
# # # =========================

# # def select_target_chunks(
# #     y_full: np.ndarray,
# #     sr: int,
# #     speech_timestamps_window_local,
# #     utterance_text: str,
# #     whisper_model,
# #     min_chunk_sec: float = 0.20,
# #     min_chunk_precision: float = 0.60,
# #     min_chunk_substring_similarity: float = 0.55,
# # ):
# #     selected = []
# #     rejected = []
# #     chunk_debug = []

# #     for seg in speech_timestamps_window_local:
# #         start = safe_float(seg["start"], 0.0)
# #         end = safe_float(seg["end"], 0.0)
# #         dur = end - start

# #         s = max(0, int(round(start * sr)))
# #         e = min(len(y_full), int(round(end * sr)))

# #         if e <= s or dur < min_chunk_sec:
# #             rec = {
# #                 "start": round(start, 3),
# #                 "end": round(end, 3),
# #                 "duration": round(max(0.0, dur), 3),
# #                 "asr_text": "",
# #                 "label": "reject",
# #                 "reason": "too_short",
# #                 "precision": 0.0,
# #                 "recall": 0.0,
# #                 "f1": 0.0,
# #                 "substring_similarity": 0.0,
# #                 "matched_tokens": [],
# #             }
# #             rejected.append({"start": round(start, 3), "end": round(end, 3)})
# #             chunk_debug.append(rec)
# #             continue

# #         chunk_y = y_full[s:e]
# #         chunk_text, _ = transcribe_chunk_array_with_whisper(
# #             chunk_y,
# #             sr=sr,
# #             whisper_model=whisper_model,
# #             language="en",
# #         )

# #         overlap = token_overlap_stats(chunk_text, utterance_text)
# #         substring = best_substring_similarity(chunk_text, utterance_text)

# #         keep = (
# #             overlap["precision"] >= min_chunk_precision
# #             or substring["best_similarity"] >= min_chunk_substring_similarity
# #         )

# #         rec = {
# #             "start": round(start, 3),
# #             "end": round(end, 3),
# #             "duration": round(dur, 3),
# #             "asr_text": chunk_text,
# #             "label": "keep" if keep else "reject",
# #             "reason": "text_match" if keep else "low_text_match",
# #             "precision": overlap["precision"],
# #             "recall": overlap["recall"],
# #             "f1": overlap["f1"],
# #             "substring_similarity": substring["best_similarity"],
# #             "best_substring": substring["best_substring"],
# #             "matched_tokens": overlap["matched_tokens"],
# #         }
# #         chunk_debug.append(rec)

# #         if keep:
# #             selected.append({
# #                 "start": round(start, 3),
# #                 "end": round(end, 3),
# #             })
# #         else:
# #             rejected.append({
# #                 "start": round(start, 3),
# #                 "end": round(end, 3),
# #             })

# #     return selected, rejected, chunk_debug


# # def rebuild_audio_from_selected_chunks(
# #     y_full: np.ndarray,
# #     sr: int,
# #     selected_intervals,
# #     out_wav_path: Path,
# #     merge_gap_sec: float = 0.10,
# #     silence_between_segments_sec: float = 0.10,
# # ):
# #     if len(selected_intervals) == 0:
# #         return None

# #     merged_intervals = merge_intervals(selected_intervals, gap_sec=merge_gap_sec)

# #     silence = np.zeros(int(round(silence_between_segments_sec * sr)), dtype=np.float32)

# #     chunks = []
# #     final_timestamps = []
# #     cursor = 0.0

# #     for seg in merged_intervals:
# #         s = max(0, int(round(seg["start"] * sr)))
# #         e = min(len(y_full), int(round(seg["end"] * sr)))
# #         if e <= s:
# #             continue

# #         chunk = y_full[s:e].astype(np.float32)
# #         chunk_dur = len(chunk) / sr

# #         if len(chunks) > 0 and len(silence) > 0:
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

# #     if len(chunks) == 0:
# #         return None

# #     y_final = np.concatenate(chunks, axis=0)
# #     write_wav(out_wav_path, y_final, sr)

# #     return {
# #         "audio_path": str(out_wav_path),
# #         "duration": round(len(y_final) / sr, 3),
# #         "speech_timestamps_final": final_timestamps,
# #         "selected_merged_source_intervals": merged_intervals,
# #     }


# # def verify_rebuilt_audio_matches_utterance(
# #     rebuilt_wav_path: Path,
# #     utterance_text: str,
# #     whisper_model,
# #     min_final_similarity: float = 0.65,
# #     min_final_f1: float = 0.45,
# # ):
# #     rebuilt_text, _ = transcribe_audio_whisper(
# #         rebuilt_wav_path,
# #         whisper_model=whisper_model,
# #         language="en",
# #     )

# #     overlap = token_overlap_stats(rebuilt_text, utterance_text)
# #     sim = sequence_similarity(rebuilt_text, utterance_text)

# #     ok = (sim >= min_final_similarity) or (overlap["f1"] >= min_final_f1)

# #     return {
# #         "ok": ok,
# #         "rebuilt_asr_text": rebuilt_text,
# #         "rebuilt_similarity": sim,
# #         "rebuilt_f1": overlap["f1"],
# #         "rebuilt_precision": overlap["precision"],
# #         "rebuilt_recall": overlap["recall"],
# #         "rebuilt_matched_tokens": overlap["matched_tokens"],
# #     }


# # def refine_rebuilt_audio_with_alignment(
# #     rebuilt_wav_path: Path,
# #     utterance_text: str,
# #     whisperx_module,
# #     whisperx_asr_model,
# #     whisperx_device,
# #     original_source_intervals,
# #     output_refined_wav_path: Path,
# #     sr: int = 16000,
# #     align_left_pad_sec: float = 0.02,
# #     align_right_pad_sec: float = 0.06,
# #     align_merge_gap_sec: float = 0.08,
# #     silence_between_segments_sec: float = 0.10,
# # ):
# #     y_rebuilt, rebuilt_sr = load_wav_mono(rebuilt_wav_path)
# #     if rebuilt_sr != sr:
# #         raise ValueError(f"Expected {sr} Hz but got {rebuilt_sr}")

# #     rebuilt_duration = len(y_rebuilt) / sr

# #     aligned = align_known_utterance_text_with_whisperx(
# #         wav_path=rebuilt_wav_path,
# #         utterance_text=utterance_text,
# #         whisperx_module=whisperx_module,
# #         asr_model=whisperx_asr_model,
# #         device=whisperx_device,
# #         speech_start=0.0,
# #         speech_end=rebuilt_duration,
# #     )

# #     rebuilt_word_intervals = extract_word_intervals_from_alignment(aligned)
# #     if len(rebuilt_word_intervals) == 0:
# #         return None

# #     rebuilt_word_intervals = pad_word_intervals(
# #         rebuilt_word_intervals,
# #         audio_duration=rebuilt_duration,
# #         left_pad_sec=align_left_pad_sec,
# #         right_pad_sec=align_right_pad_sec,
# #     )

# #     rebuilt_result = rebuild_audio_from_selected_chunks(
# #         y_full=y_rebuilt,
# #         sr=sr,
# #         selected_intervals=[{"start": w["start"], "end": w["end"]} for w in rebuilt_word_intervals],
# #         out_wav_path=output_refined_wav_path,
# #         merge_gap_sec=align_merge_gap_sec,
# #         silence_between_segments_sec=silence_between_segments_sec,
# #     )
# #     if rebuilt_result is None:
# #         return None

# #     source_segments = original_source_intervals

# #     refined_source_intervals = []
# #     for seg in rebuilt_result["speech_timestamps_final"]:
# #         rebuilt_source_start = seg["source_start"]
# #         rebuilt_source_end = seg["source_end"]

# #         cursor = 0.0
# #         for src in source_segments:
# #             src_dur = src["end"] - src["start"]

# #             inter_start = max(rebuilt_source_start, cursor)
# #             inter_end = min(rebuilt_source_end, cursor + src_dur)

# #             if inter_end > inter_start:
# #                 offset_start = inter_start - cursor
# #                 offset_end = inter_end - cursor

# #                 refined_source_intervals.append({
# #                     "start": round(src["start"] + offset_start, 3),
# #                     "end": round(src["start"] + offset_end, 3),
# #                 })

# #             cursor += src_dur + silence_between_segments_sec

# #     refined_source_intervals = merge_intervals(refined_source_intervals, gap_sec=0.01)

# #     return {
# #         "audio_path": rebuilt_result["audio_path"],
# #         "duration": rebuilt_result["duration"],
# #         "speech_timestamps_final": rebuilt_result["speech_timestamps_final"],
# #         "aligned_word_spans_rebuilt_audio": rebuilt_word_intervals,
# #         "refined_source_intervals": refined_source_intervals,
# #     }


# # def get_span_from_intervals(intervals):
# #     if len(intervals) == 0:
# #         return None, None
# #     return round(intervals[0]["start"], 3), round(intervals[-1]["end"], 3)


# # # =========================
# # # Parselmouth features
# # # =========================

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
# #     else:
# #         pitch_mean = pitch_std = pitch_min = pitch_max = pitch_range = 0.0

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
# #             f"average pitch {pitch_mean:.1f} Hz with variation {pitch_std:.1f} Hz and range {pitch_range:.1f} Hz"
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
# #             f"average intensity {intensity_mean:.1f} dB with variation {intensity_std:.1f} dB"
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


# # # =========================
# # # Flamingo Next Think
# # # =========================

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


# # def extract_final_answer(text: str) -> str:
# #     text = text.strip()

# #     text = re.sub(
# #         r"<think>.*?</think>",
# #         "",
# #         text,
# #         flags=re.DOTALL,
# #     ).strip()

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


# # def clean_tone_description(text: str) -> str:
# #     text = extract_final_answer(text)

# #     text = re.sub(r"^\[tone\]\s*:?", "", text, flags=re.IGNORECASE).strip()
# #     text = re.sub(r"^tone\s*:?", "", text, flags=re.IGNORECASE).strip()

# #     text = re.sub(
# #         r"from\s*<\|?[\d.]+\|?>s?\s*to\s*<\|?[\d.]+\|?>s?",
# #         "",
# #         text,
# #     )
# #     text = re.sub(r"<\|[\d.]+\|>s?", "", text)

# #     text = text.strip(" .,\n\t")

# #     if not text:
# #         text = "unclear vocal tone"

# #     return text


# # @torch.inference_mode()
# # def generate_flamingo_tone(
# #     audio_path: Path,
# #     model,
# #     processor,
# #     max_new_tokens: int = 4096,
# # ):
# #     prompt = (
# #         "Reason step by step with timestamps before answering. "
# #         "Describe only the first speaker's vocal tone and delivery. "
# #         "Do not infer the emotion label. "
# #         "Mention audio cues such as pitch, loudness, speaking rate, pauses, tension, laughter, "
# #         "sighing, crying, shouting, whispering, breathiness, or uncertainty if audible. "
# #         "Final answer after thinking must be one phrase in the format "
# #         "[tone]: description."
# #     )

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

# #     tone = clean_tone_description(output)
# #     return tone, output


# # # =========================
# # # Qwen tone extractor
# # # =========================

# # def load_tone_extractor_llm(
# #     model_id: str = "Qwen/Qwen2.5-14B-Instruct",
# #     dtype=torch.bfloat16,
# # ):
# #     tokenizer = AutoTokenizer.from_pretrained(model_id)

# #     model_llm = AutoModelForCausalLM.from_pretrained(
# #         model_id,
# #         torch_dtype=dtype,
# #         device_map="cuda" if torch.cuda.is_available() else "auto",
# #     ).eval()

# #     return model_llm, tokenizer


# # @torch.inference_mode()
# # def extract_tone_with_llm(
# #     text: str,
# #     model_llm,
# #     tokenizer,
# #     max_new_tokens: int = 80,
# # ):
# #     prompt = f"""
# # You are a tone extractor.
# # Extract the vocal tone description from the text.
# # If there are two speakers, focus on speaker_1.
# # Stay true to the text and do not infer any information that is not explicitly mentioned.
# # Be concise but descriptive.
# # Put the final output in the format [tone]: description.

# # Input:
# # {text}

# # Output:
# # """

# #     messages = [{"role": "user", "content": prompt}]

# #     formatted_prompt = tokenizer.apply_chat_template(
# #         messages,
# #         tokenize=False,
# #         add_generation_prompt=True,
# #     )

# #     inputs = tokenizer(
# #         formatted_prompt,
# #         return_tensors="pt",
# #     ).to(model_llm.device)

# #     output = model_llm.generate(
# #         **inputs,
# #         max_new_tokens=max_new_tokens,
# #         do_sample=False,
# #     )

# #     completion = output[:, inputs["input_ids"].shape[1]:]
# #     decoded = tokenizer.decode(completion[0], skip_special_tokens=True)

# #     tone = clean_tone_description(decoded)
# #     if not tone.lower().startswith("[tone]"):
# #         tone = f"[tone]: {tone}"
# #     return tone


# # @torch.inference_mode()
# # def extract_tone_with_llm_and_acoustics(
# #     flamingo_raw_text: str,
# #     acoustic_summary: str,
# #     acoustic_features: dict,
# #     model_llm,
# #     tokenizer,
# #     max_new_tokens: int = 100,
# # ):
# #     prompt = f"""
# # You are a tone extractor.

# # Your task is to extract the speaker's vocal tone from:
# # 1. a free-text audio description produced by another model
# # 2. low-level acoustic features from Praat/parselmouth

# # Rules:
# # - Focus only on vocal delivery and prosody.
# # - Do not infer or mention emotion labels.
# # - Stay faithful to the evidence.
# # - If the free-text model and acoustic features differ, prefer the overlap between them.
# # - Mention cues like pitch, loudness, speaking rate, tension, breathiness, shakiness, noisiness, pauses, or instability only if supported.
# # - Output only one concise phrase in the format: [tone]: description.

# # Flamingo raw description:
# # {flamingo_raw_text}

# # Acoustic summary:
# # {acoustic_summary}

# # Acoustic features:
# # {json.dumps(acoustic_features, ensure_ascii=False)}

# # Output:
# # """

# #     messages = [{"role": "user", "content": prompt}]

# #     formatted_prompt = tokenizer.apply_chat_template(
# #         messages,
# #         tokenize=False,
# #         add_generation_prompt=True,
# #     )

# #     inputs = tokenizer(
# #         formatted_prompt,
# #         return_tensors="pt",
# #     ).to(model_llm.device)

# #     output = model_llm.generate(
# #         **inputs,
# #         max_new_tokens=max_new_tokens,
# #         do_sample=False,
# #     )

# #     completion = output[:, inputs["input_ids"].shape[1]:]
# #     decoded = tokenizer.decode(completion[0], skip_special_tokens=True)

# #     tone = clean_tone_description(decoded)
# #     if not tone.lower().startswith("[tone]"):
# #         tone = f"[tone]: {tone}"

# #     return tone, decoded


# # # =========================
# # # Target formatting
# # # =========================

# # def build_target_text(event):
# #     tone = strip_tone_prefix(event["tone"])
# #     start = event["speech_start_in_window_audio"]
# #     end = event["speech_end_in_window_audio"]

# #     text = (
# #         f'[speech] <{event["speaker"]}>: "{event["utterance"]}" '
# #         f'from <|{start:.2f}|>s to <|{end:.2f}|>s, '
# #         f'[tone] {tone}, '
# #         f'[emotion] {event["emotion"]}.'
# #     )
# #     return text


# # # =========================
# # # Main IEMOCAP pipeline
# # # =========================

# # def build_iemocap_utterance_audio(
# #     iemocap_root: Path,
# #     output_root: Path,
# #     split: str = "all",
# #     sr: int = 16000,

# #     allowed_emotions=None,
# #     max_samples: int | None = None,
# #     skip_bad_emotions: bool = True,

# #     # expanded search window around annotation
# #     window_pad_sec: float = 0.5,

# #     # VAD
# #     vad_threshold: float = 0.25,
# #     min_speech_duration_ms: int = 100,
# #     speech_pad_ms: int = 150,

# #     # chunk select
# #     whisper_model_name: str = "base",
# #     min_chunk_sec: float = 0.20,
# #     min_chunk_precision: float = 0.60,
# #     min_chunk_substring_similarity: float = 0.55,
# #     chunk_merge_gap_sec: float = 0.10,
# #     chunk_silence_between_segments_sec: float = 0.10,

# #     # verify rebuilt audio
# #     min_final_similarity: float = 0.65,
# #     min_final_f1: float = 0.45,

# #     # optional final alignment on rebuilt audio
# #     use_final_alignment_refinement: bool = True,
# #     whisperx_model_name: str = "large-v3",
# #     align_left_pad_sec: float = 0.02,
# #     align_right_pad_sec: float = 0.06,
# #     align_merge_gap_sec: float = 0.08,
# #     align_silence_between_segments_sec: float = 0.10,

# #     # filtering
# #     min_total_speech_sec: float = 0.5,
# #     min_speech_ratio: float = 0.10,

# #     # tone models
# #     use_flamingo: bool = True,
# #     flamingo_model_id: str = "nvidia/audio-flamingo-next-think-hf",
# #     use_tone_extractor_llm: bool = True,
# #     tone_extractor_model_id: str = "Qwen/Qwen2.5-14B-Instruct",

# #     overwrite_audio: bool = False,
# # ):
# #     output_window_audio_dir = output_root / "window_audio"
# #     output_clean_dir = output_root / "selected_speech"
# #     output_refined_dir = output_root / "aligned_refined_speech"
# #     output_jsonl = output_root / f"iemocap_{split}_chunk_select_verified_audio_timeline.jsonl"

# #     output_window_audio_dir.mkdir(parents=True, exist_ok=True)
# #     output_clean_dir.mkdir(parents=True, exist_ok=True)
# #     output_refined_dir.mkdir(parents=True, exist_ok=True)

# #     print("Collecting IEMOCAP items...")
# #     items = collect_iemocap_items(iemocap_root)

# #     if skip_bad_emotions:
# #         items = [x for x in items if not is_bad_emotion_label(x.get("emotion"))]

# #     if allowed_emotions is not None:
# #         allowed_emotions = {str(x).strip().lower() for x in allowed_emotions}
# #         items = [x for x in items if str(x["emotion"]).strip().lower() in allowed_emotions]

# #     items = sorted(items, key=lambda x: (x["session"], x["dialogue_id"], x["start"]))

# #     if max_samples is not None:
# #         items = items[:max_samples]

# #     print(f"Collected IEMOCAP utterances: {len(items)}")
# #     if len(items) == 0:
# #         print("[WARN] No items found.")
# #         return

# #     print("Loading Silero VAD...")
# #     vad_model, get_speech_timestamps, read_audio = load_silero_vad()

# #     print("Loading Whisper...")
# #     whisper_model = load_whisper_asr(model_name=whisper_model_name)

# #     if use_final_alignment_refinement:
# #         print("Loading WhisperX...")
# #         whisperx_module, whisperx_asr_model, whisperx_device = load_whisperx_models(
# #             asr_model_name=whisperx_model_name,
# #         )
# #     else:
# #         whisperx_module, whisperx_asr_model, whisperx_device = None, None, None

# #     if use_flamingo:
# #         print("Loading Flamingo...")
# #         flamingo_model, flamingo_processor = load_flamingo_next(
# #             model_id=flamingo_model_id,
# #         )
# #     else:
# #         flamingo_model, flamingo_processor = None, None

# #     if use_tone_extractor_llm:
# #         print("Loading tone extractor LLM...")
# #         model_llm, tokenizer_llm = load_tone_extractor_llm(
# #             model_id=tone_extractor_model_id,
# #         )
# #     else:
# #         model_llm, tokenizer_llm = None, None

# #     stats = {
# #         "num_missing_wav": 0,
# #         "num_cut_failed": 0,
# #         "num_skipped_bad_emotion": 0,
# #         "num_skipped_no_speech": 0,
# #         "num_skipped_no_selected_chunks": 0,
# #         "num_skipped_verification_failed": 0,
# #         "num_skipped_low_speech_ratio": 0,
# #         "num_skipped_low_final_speech": 0,
# #         "num_written": 0,
# #     }

# #     with output_jsonl.open("w", encoding="utf-8") as f:
# #         for idx, item in enumerate(items):
# #             sample_id = make_safe_id(item["utt_id"])
# #             dialogue_wav = Path(item["dialogue_wav"])

# #             if not dialogue_wav.exists():
# #                 print(f"[SKIP] Missing dialogue wav: {dialogue_wav}")
# #                 stats["num_missing_wav"] += 1
# #                 continue

# #             try:
# #                 y_dialogue, dialogue_sr = load_wav_mono(dialogue_wav)
# #                 if dialogue_sr != sr:
# #                     raise ValueError(f"Expected {sr} Hz but found {dialogue_sr}")
# #                 dialogue_duration = len(y_dialogue) / sr
# #             except Exception as ex:
# #                 print(f"[SKIP] Could not read dialogue wav {dialogue_wav}: {ex}")
# #                 stats["num_cut_failed"] += 1
# #                 continue

# #             window_start_in_dialogue = max(0.0, item["start"] - window_pad_sec)
# #             window_end_in_dialogue = min(dialogue_duration, item["end"] + window_pad_sec)

# #             if window_end_in_dialogue <= window_start_in_dialogue:
# #                 print(f"[SKIP] Invalid expanded window: {sample_id}")
# #                 stats["num_cut_failed"] += 1
# #                 continue

# #             source_wav_path = output_window_audio_dir / f"{sample_id}.wav"
# #             selected_wav_path = output_clean_dir / f"{sample_id}_selected.wav"
# #             refined_wav_path = output_refined_dir / f"{sample_id}_refined.wav"

# #             ok = cut_wav_segment(
# #                 source_wav=dialogue_wav,
# #                 out_wav=source_wav_path,
# #                 start_sec=window_start_in_dialogue,
# #                 end_sec=window_end_in_dialogue,
# #                 sr=sr,
# #                 overwrite=overwrite_audio,
# #             )
# #             if not ok:
# #                 print(f"[SKIP] Failed to cut expanded utterance window: {sample_id}")
# #                 stats["num_cut_failed"] += 1
# #                 continue

# #             try:
# #                 y_full, loaded_sr = load_wav_mono(source_wav_path)
# #                 if loaded_sr != sr:
# #                     raise ValueError(f"Expected {sr} Hz but found {loaded_sr}")
# #             except Exception as ex:
# #                 print(f"[SKIP] Could not read WAV {source_wav_path}: {ex}")
# #                 stats["num_cut_failed"] += 1
# #                 continue

# #             window_audio_duration = len(y_full) / sr
# #             if window_audio_duration <= 0:
# #                 print(f"[SKIP] Empty audio: {sample_id}")
# #                 stats["num_cut_failed"] += 1
# #                 continue

# #             speech_timestamps_window_local = get_speech_timestamps_silero(
# #                 wav_path=source_wav_path,
# #                 model=vad_model,
# #                 get_speech_timestamps=get_speech_timestamps,
# #                 read_audio=read_audio,
# #                 sr=sr,
# #                 threshold=vad_threshold,
# #                 min_speech_duration_ms=min_speech_duration_ms,
# #                 speech_pad_ms=speech_pad_ms,
# #             )

# #             if len(speech_timestamps_window_local) == 0:
# #                 print(f"[SKIP] No speech detected: {sample_id}")
# #                 stats["num_skipped_no_speech"] += 1
# #                 continue

# #             selected_intervals, rejected_intervals, chunk_debug = select_target_chunks(
# #                 y_full=y_full,
# #                 sr=sr,
# #                 speech_timestamps_window_local=speech_timestamps_window_local,
# #                 utterance_text=item["utterance"],
# #                 whisper_model=whisper_model,
# #                 min_chunk_sec=min_chunk_sec,
# #                 min_chunk_precision=min_chunk_precision,
# #                 min_chunk_substring_similarity=min_chunk_substring_similarity,
# #             )

# #             if len(selected_intervals) == 0:
# #                 print(f"[SKIP] No selected chunks after text matching: {sample_id}")
# #                 stats["num_skipped_no_selected_chunks"] += 1
# #                 continue

# #             selected_build = rebuild_audio_from_selected_chunks(
# #                 y_full=y_full,
# #                 sr=sr,
# #                 selected_intervals=selected_intervals,
# #                 out_wav_path=selected_wav_path,
# #                 merge_gap_sec=chunk_merge_gap_sec,
# #                 silence_between_segments_sec=chunk_silence_between_segments_sec,
# #             )
# #             if selected_build is None:
# #                 print(f"[SKIP] Failed rebuilding selected audio: {sample_id}")
# #                 stats["num_cut_failed"] += 1
# #                 continue

# #             verify = verify_rebuilt_audio_matches_utterance(
# #                 rebuilt_wav_path=selected_wav_path,
# #                 utterance_text=item["utterance"],
# #                 whisper_model=whisper_model,
# #                 min_final_similarity=min_final_similarity,
# #                 min_final_f1=min_final_f1,
# #             )

# #             if not verify["ok"]:
# #                 print(f"[SKIP] Rebuilt audio does not match utterance well enough: {sample_id}")
# #                 stats["num_skipped_verification_failed"] += 1
# #                 continue

# #             final_audio_path = selected_wav_path
# #             final_speech_timestamps = selected_build["speech_timestamps_final"]
# #             final_source_intervals_window_local = selected_build["selected_merged_source_intervals"]
# #             aligned_word_spans_rebuilt_audio = []

# #             refined = None
# #             if use_final_alignment_refinement:
# #                 refined = refine_rebuilt_audio_with_alignment(
# #                     rebuilt_wav_path=selected_wav_path,
# #                     utterance_text=item["utterance"],
# #                     whisperx_module=whisperx_module,
# #                     whisperx_asr_model=whisperx_asr_model,
# #                     whisperx_device=whisperx_device,
# #                     original_source_intervals=selected_build["selected_merged_source_intervals"],
# #                     output_refined_wav_path=refined_wav_path,
# #                     sr=sr,
# #                     align_left_pad_sec=align_left_pad_sec,
# #                     align_right_pad_sec=align_right_pad_sec,
# #                     align_merge_gap_sec=align_merge_gap_sec,
# #                     silence_between_segments_sec=align_silence_between_segments_sec,
# #                 )

# #                 if refined is not None and len(refined["refined_source_intervals"]) > 0:
# #                     final_audio_path = Path(refined["audio_path"])
# #                     final_speech_timestamps = refined["speech_timestamps_final"]
# #                     final_source_intervals_window_local = refined["refined_source_intervals"]
# #                     aligned_word_spans_rebuilt_audio = refined["aligned_word_spans_rebuilt_audio"]

# #             if use_final_alignment_refinement and refined is not None and len(refined["refined_source_intervals"]) > 0:
# #                 final_audio_duration = refined["duration"]
# #             else:
# #                 final_audio_duration = selected_build["duration"]

# #             speech_content_duration = round(
# #                 sum(x["source_end"] - x["source_start"] for x in final_speech_timestamps),
# #                 3,
# #             )

# #             final_speech_ratio = final_audio_duration / max(window_audio_duration, 1e-6)

# #             if final_audio_duration < min_total_speech_sec:
# #                 print(f"[SKIP] Total final speech < {min_total_speech_sec:.2f}s: {sample_id}")
# #                 stats["num_skipped_low_final_speech"] += 1
# #                 continue

# #             if final_speech_ratio < min_speech_ratio:
# #                 print(f"[SKIP] Low final speech ratio ({final_speech_ratio:.2f}): {sample_id}")
# #                 stats["num_skipped_low_speech_ratio"] += 1
# #                 continue

# #             final_source_intervals_dialogue = [
# #                 {
# #                     "start": round(window_start_in_dialogue + seg["start"], 3),
# #                     "end": round(window_start_in_dialogue + seg["end"], 3),
# #                 }
# #                 for seg in final_source_intervals_window_local
# #             ]

# #             speech_start_in_window_audio, speech_end_in_window_audio = get_span_from_intervals(
# #                 final_source_intervals_window_local
# #             )
# #             speech_start_in_dialogue, speech_end_in_dialogue = get_span_from_intervals(
# #                 final_source_intervals_dialogue
# #             )

# #             try:
# #                 acoustic_features, acoustic_summary = extract_parselmouth_features(final_audio_path)
# #             except Exception as ex:
# #                 print(f"[WARN] Parselmouth feature extraction failed for {sample_id}: {ex}")
# #                 acoustic_features = {}
# #                 acoustic_summary = "acoustic features unavailable"

# #             if use_flamingo:
# #                 try:
# #                     tone_trimmed_flamingo, flamingo_raw_trimmed = generate_flamingo_tone(
# #                         audio_path=final_audio_path,
# #                         model=flamingo_model,
# #                         processor=flamingo_processor,
# #                     )
# #                 except Exception as ex:
# #                     print(f"[WARN] Flamingo final-audio failed for {sample_id}: {ex}")
# #                     tone_trimmed_flamingo = "unclear vocal tone"
# #                     flamingo_raw_trimmed = ""

# #                 try:
# #                     tone_original_flamingo_cleaned, flamingo_raw_original = generate_flamingo_tone(
# #                         audio_path=source_wav_path,
# #                         model=flamingo_model,
# #                         processor=flamingo_processor,
# #                     )
# #                 except Exception as ex:
# #                     print(f"[WARN] Flamingo original-window-audio failed for {sample_id}: {ex}")
# #                     tone_original_flamingo_cleaned = "unclear vocal tone"
# #                     flamingo_raw_original = ""

# #                 if use_tone_extractor_llm and flamingo_raw_trimmed.strip():
# #                     try:
# #                         tone_original_llm_extracted = extract_tone_with_llm(
# #                             text=flamingo_raw_trimmed,
# #                             model_llm=model_llm,
# #                             tokenizer=tokenizer_llm,
# #                         )
# #                     except Exception as ex:
# #                         print(f"[WARN] Tone extractor LLM failed for {sample_id}: {ex}")
# #                         tone_original_llm_extracted = f"[tone]: {tone_trimmed_flamingo}"
# #                 else:
# #                     tone_original_llm_extracted = f"[tone]: {tone_trimmed_flamingo}"

# #                 if use_tone_extractor_llm and flamingo_raw_trimmed.strip():
# #                     try:
# #                         tone_llm_fused_with_acoustics, llm_fused_raw = extract_tone_with_llm_and_acoustics(
# #                             flamingo_raw_text=flamingo_raw_trimmed,
# #                             acoustic_summary=acoustic_summary,
# #                             acoustic_features=acoustic_features,
# #                             model_llm=model_llm,
# #                             tokenizer=tokenizer_llm,
# #                         )
# #                     except Exception as ex:
# #                         print(f"[WARN] Acoustic-fused LLM failed for {sample_id}: {ex}")
# #                         tone_llm_fused_with_acoustics = tone_original_llm_extracted
# #                         llm_fused_raw = ""
# #                 else:
# #                     tone_llm_fused_with_acoustics = tone_original_llm_extracted
# #                     llm_fused_raw = ""

# #                 final_tone = tone_llm_fused_with_acoustics

# #             else:
# #                 tone_trimmed_flamingo = "not generated"
# #                 flamingo_raw_trimmed = ""
# #                 tone_original_flamingo_cleaned = "not generated"
# #                 flamingo_raw_original = ""
# #                 tone_original_llm_extracted = "not generated"
# #                 tone_llm_fused_with_acoustics = "not generated"
# #                 llm_fused_raw = ""
# #                 final_tone = "not generated"

# #             speaker = "speaker1" if item["speaker_code"] in {"F", "M"} else "speaker_unknown"

# #             event = {
# #                 "type": "speech_emotion",
# #                 "dataset": "IEMOCAP",
# #                 "split": split,

# #                 "id": sample_id,
# #                 "index": idx,
# #                 "session": item["session"],
# #                 "dialogue_id": item["dialogue_id"],
# #                 "utterance_id": item["utt_id"],

# #                 "speaker": speaker,
# #                 "speaker_code": item["speaker_code"],

# #                 "utterance": item["utterance"],
# #                 "emotion": item["emotion"],
# #                 "valence": item["valence"],
# #                 "activation": item["activation"],
# #                 "dominance": item["dominance"],

# #                 "tone": final_tone,

# #                 "tone_trimmed_flamingo": tone_trimmed_flamingo,
# #                 "flamingo_raw_trimmed": flamingo_raw_trimmed,

# #                 "tone_original_flamingo_cleaned": tone_original_flamingo_cleaned,
# #                 "flamingo_raw_original": flamingo_raw_original,

# #                 "tone_original_llm_extracted": tone_original_llm_extracted,

# #                 "parselmouth_features": acoustic_features,
# #                 "parselmouth_acoustic_summary": acoustic_summary,

# #                 "tone_llm_fused_with_acoustics": tone_llm_fused_with_acoustics,
# #                 "llm_fused_raw": llm_fused_raw,

# #                 # final rebuilt audio timeline
# #                 "start": 0.0,
# #                 "end": round(final_audio_duration, 3),
# #                 "speech_timestamps_final": final_speech_timestamps,

# #                 # utterance/window audio timeline
# #                 "window_audio_start": 0.0,
# #                 "window_audio_end": round(window_audio_duration, 3),
# #                 "speech_start_in_window_audio": speech_start_in_window_audio,
# #                 "speech_end_in_window_audio": speech_end_in_window_audio,

# #                 # dialogue timeline
# #                 "speech_start_in_dialogue": speech_start_in_dialogue,
# #                 "speech_end_in_dialogue": speech_end_in_dialogue,
# #                 "window_start_in_dialogue": round(window_start_in_dialogue, 3),
# #                 "window_end_in_dialogue": round(window_end_in_dialogue, 3),

# #                 # raw annotation timestamps in dialogue time
# #                 "dialogue_start": round(item["start"], 3),
# #                 "dialogue_end": round(item["end"], 3),

# #                 # vad / selection audit in utterance-window local time
# #                 "speech_timestamps_window_local": speech_timestamps_window_local,
# #                 "selected_chunk_intervals_window_local": selected_intervals,
# #                 "rejected_chunk_intervals_window_local": rejected_intervals,
# #                 "chunk_debug": chunk_debug,

# #                 "selected_merged_source_intervals_window_local": selected_build["selected_merged_source_intervals"],
# #                 "refined_source_intervals_window_local": final_source_intervals_window_local,
# #                 "refined_source_intervals_dialogue": final_source_intervals_dialogue,

# #                 "rebuilt_asr_text": verify["rebuilt_asr_text"],
# #                 "rebuilt_similarity": verify["rebuilt_similarity"],
# #                 "rebuilt_f1": verify["rebuilt_f1"],
# #                 "rebuilt_precision": verify["rebuilt_precision"],
# #                 "rebuilt_recall": verify["rebuilt_recall"],
# #                 "rebuilt_matched_tokens": verify["rebuilt_matched_tokens"],

# #                 "aligned_word_spans_rebuilt_audio": aligned_word_spans_rebuilt_audio,

# #                 "final_audio_duration": round(final_audio_duration, 3),
# #                 "speech_duration_final": speech_content_duration,
# #                 "speech_ratio_final": round(final_speech_ratio, 3),

# #                 "dialogue_wav": str(dialogue_wav),
# #                 "window_audio_path": str(source_wav_path),
# #                 "trimmed_wav": str(final_audio_path),
# #                 "source_emoeval": item["source_emoeval"],
# #                 "transcription_file": item["transcription_file"],

# #                 "cleaning_status": "chunk_select_verified_precision",
# #             }

# #             event["text"] = build_target_text(event)

# #             record = {
# #                 "id": sample_id,
# #                 "dataset": "IEMOCAP",
# #                 "split": split,
# #                 "num_segments": len(final_speech_timestamps),

# #                 "audio_path": str(final_audio_path),
# #                 "window_audio_path": str(source_wav_path),
# #                 "dialogue_wav": str(dialogue_wav),

# #                 "events": [event],
# #                 "target_text": event["text"],
# #                 "instruction": (
# #                     "Describe the timestamped speech, vocal tone, "
# #                     "and affective event in the audio."
# #                 ),
# #             }

# #             f.write(json.dumps(record, ensure_ascii=False) + "\n")
# #             stats["num_written"] += 1

# #             if stats["num_written"] % 25 == 0:
# #                 print(f"[OK] Written {stats['num_written']} IEMOCAP records")

# #     print(f"Saved JSONL: {output_jsonl}")
# #     print(f"Saved expanded window audio to: {output_window_audio_dir}")
# #     print(f"Saved selected speech audio to: {output_clean_dir}")
# #     print(f"Saved refined speech audio to: {output_refined_dir}")
# #     print(f"Written: {stats['num_written']}")
# #     print(f"Missing dialogue wavs: {stats['num_missing_wav']}")
# #     print(f"Failed cuts/read failures: {stats['num_cut_failed']}")
# #     print(f"Skipped bad emotions: {stats['num_skipped_bad_emotion']}")
# #     print(f"Skipped no speech: {stats['num_skipped_no_speech']}")
# #     print(f"Skipped no selected chunks: {stats['num_skipped_no_selected_chunks']}")
# #     print(f"Skipped verification failed: {stats['num_skipped_verification_failed']}")
# #     print(f"Skipped low final speech ratio: {stats['num_skipped_low_speech_ratio']}")
# #     print(f"Skipped total final speech < {min_total_speech_sec:.2f}s: {stats['num_skipped_low_final_speech']}")


# # if __name__ == "__main__":
# #     build_iemocap_utterance_audio(
# #         iemocap_root=Path("./IEMOCAP/IEMOCAP_full_release"),
# #         output_root=Path("./iemocap_chunk_select_verified_audio"),
# #         split="all",
# #         sr=16000,

# #         allowed_emotions=None,
# #         max_samples=None,
# #         skip_bad_emotions=True,

# #         # expanded search window around annotation
# #         window_pad_sec=0.5,

# #         # VAD
# #         vad_threshold=0.25,
# #         min_speech_duration_ms=100,
# #         speech_pad_ms=150,

# #         # chunk select
# #         whisper_model_name="base",
# #         min_chunk_sec=0.11,
# #         min_chunk_precision=0.66,
# #         min_chunk_substring_similarity=0.55,
# #         chunk_merge_gap_sec=0.10,
# #         chunk_silence_between_segments_sec=0.10,

# #         # verify rebuilt audio
# #         min_final_similarity=0.65,
# #         min_final_f1=0.55,

# #         # optional final alignment on rebuilt audio
# #         use_final_alignment_refinement=True,
# #         whisperx_model_name="large-v3",
# #         align_left_pad_sec=0.02,
# #         align_right_pad_sec=0.06,
# #         align_merge_gap_sec=0.08,
# #         align_silence_between_segments_sec=0.10,

# #         # filtering
# #         min_total_speech_sec=0.5,
# #         min_speech_ratio=0.10,

# #         # tone models
# #         use_flamingo=True,
# #         flamingo_model_id="nvidia/audio-flamingo-next-think-hf",

# #         use_tone_extractor_llm=False,
# #         tone_extractor_model_id="Qwen/Qwen2.5-14B-Instruct",

# #         overwrite_audio=False,
# #     )


# # from pathlib import Path
# # from collections import defaultdict
# # import json
# # import re
# # import subprocess
# # import math
# # import difflib
# # import tempfile

# # import numpy as np
# # import soundfile as sf
# # import torch
# # import parselmouth

# # from transformers import AutoTokenizer, AutoModelForCausalLM


# # # =========================
# # # Generic helpers
# # # =========================

# # def make_safe_id(x: str) -> str:
# #     x = str(x)
# #     x = Path(x).stem
# #     x = re.sub(r"[^a-zA-Z0-9_\-]+", "_", x)
# #     return x


# # def strip_tone_prefix(tone: str) -> str:
# #     tone = re.sub(r"^\[tone\]\s*:?", "", str(tone), flags=re.IGNORECASE).strip()
# #     tone = re.sub(r"^tone\s*:?", "", tone, flags=re.IGNORECASE).strip()
# #     return tone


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


# # def amp_to_db(x, eps: float = 1e-10):
# #     return 20.0 * np.log10(max(float(x), eps))


# # def is_bad_emotion_label(label: str) -> bool:
# #     if label is None:
# #         return True

# #     x = str(label).strip().lower()
# #     bad = {
# #         "",
# #         "xxx",
# #         "unknown",
# #         "unk",
# #         "oth",
# #         "other",
# #         "undefined",
# #         "und",
# #         "nan",
# #         "none",
# #     }
# #     return x in bad


# # def normalize_text(text: str) -> str:
# #     text = str(text).lower()
# #     text = re.sub(r"[^a-z0-9\s']", " ", text)
# #     text = re.sub(r"\s+", " ", text).strip()
# #     return text


# # def tokenize_text(text: str):
# #     text = normalize_text(text)
# #     return [] if not text else text.split()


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


# # def interval_overlap(a_start, a_end, b_start, b_end):
# #     return max(0.0, min(a_end, b_end) - max(a_start, b_start))


# # def interval_duration(intervals):
# #     return round(sum(max(0.0, x["end"] - x["start"]) for x in intervals), 3)


# # def get_span_from_intervals(intervals):
# #     if len(intervals) == 0:
# #         return None, None
# #     intervals = sorted(intervals, key=lambda x: x["start"])
# #     return round(intervals[0]["start"], 3), round(intervals[-1]["end"], 3)


# # # =========================
# # # Text matching helpers
# # # =========================

# # def token_overlap_stats(chunk_text: str, target_text: str):
# #     chunk_tokens = tokenize_text(chunk_text)
# #     target_tokens = tokenize_text(target_text)

# #     if len(chunk_tokens) == 0 or len(target_tokens) == 0:
# #         return {
# #             "chunk_tokens": chunk_tokens,
# #             "target_tokens": target_tokens,
# #             "matched_tokens": [],
# #             "precision": 0.0,
# #             "recall": 0.0,
# #             "f1": 0.0,
# #         }

# #     chunk_set = set(chunk_tokens)
# #     target_set = set(target_tokens)
# #     matched = sorted(chunk_set.intersection(target_set))

# #     precision = len(matched) / max(1, len(chunk_set))
# #     recall = len(matched) / max(1, len(target_set))
# #     f1 = 0.0 if (precision + recall) == 0 else 2 * precision * recall / (precision + recall)

# #     return {
# #         "chunk_tokens": chunk_tokens,
# #         "target_tokens": target_tokens,
# #         "matched_tokens": matched,
# #         "precision": round(precision, 4),
# #         "recall": round(recall, 4),
# #         "f1": round(f1, 4),
# #     }


# # def sequence_similarity(a: str, b: str):
# #     a = normalize_text(a)
# #     b = normalize_text(b)
# #     if not a or not b:
# #         return 0.0
# #     return round(difflib.SequenceMatcher(None, a, b).ratio(), 4)


# # def best_substring_similarity(chunk_text: str, target_text: str, max_window_extra_tokens: int = 3):
# #     chunk_tokens = tokenize_text(chunk_text)
# #     target_tokens = tokenize_text(target_text)

# #     if len(chunk_tokens) == 0 or len(target_tokens) == 0:
# #         return {
# #             "best_similarity": 0.0,
# #             "best_substring": "",
# #         }

# #     chunk_len = len(chunk_tokens)
# #     min_len = max(1, chunk_len - max_window_extra_tokens)
# #     max_len = min(len(target_tokens), chunk_len + max_window_extra_tokens)

# #     best_sim = 0.0
# #     best_sub = ""

# #     for L in range(min_len, max_len + 1):
# #         for i in range(0, len(target_tokens) - L + 1):
# #             sub = " ".join(target_tokens[i:i + L])
# #             sim = sequence_similarity(" ".join(chunk_tokens), sub)
# #             if sim > best_sim:
# #                 best_sim = sim
# #                 best_sub = sub

# #     return {
# #         "best_similarity": round(best_sim, 4),
# #         "best_substring": best_sub,
# #     }


# # # =========================
# # # IEMOCAP parsing
# # # =========================

# # def parse_iemocap_emoeval_file(path: Path):
# #     items = []

# #     pattern = re.compile(
# #         r"^\[(?P<start>[\d.]+)\s*-\s*(?P<end>[\d.]+)\]\s*"
# #         r"(?P<utt_id>\S+)\s+"
# #         r"(?P<emotion>\S+)\s+"
# #         r"\[(?P<valence>[-\d.]+),\s*(?P<activation>[-\d.]+),\s*(?P<dominance>[-\d.]+)\]"
# #     )

# #     with path.open("r", encoding="utf-8", errors="ignore") as f:
# #         for line in f:
# #             line = line.strip()
# #             m = pattern.match(line)
# #             if not m:
# #                 continue

# #             d = m.groupdict()
# #             utt_id = d["utt_id"]

# #             dialogue_id = "_".join(utt_id.split("_")[:-1])
# #             speaker_code = utt_id.split("_")[-1][0] if "_" in utt_id else None

# #             items.append({
# #                 "utt_id": utt_id,
# #                 "dialogue_id": dialogue_id,
# #                 "speaker_code": speaker_code,
# #                 "start": float(d["start"]),
# #                 "end": float(d["end"]),
# #                 "emotion": d["emotion"],
# #                 "valence": float(d["valence"]),
# #                 "activation": float(d["activation"]),
# #                 "dominance": float(d["dominance"]),
# #                 "source_emoeval": str(path),
# #             })

# #     return items


# # def parse_iemocap_transcription_file(path: Path):
# #     trans = {}

# #     if not path.exists():
# #         return trans

# #     pattern = re.compile(r"^(?P<utt_id>\S+)\s+\[[^\]]+\]\s*:\s*(?P<text>.*)$")

# #     with path.open("r", encoding="utf-8", errors="ignore") as f:
# #         for line in f:
# #             line = line.strip()
# #             m = pattern.match(line)
# #             if m:
# #                 trans[m.group("utt_id")] = m.group("text").strip()

# #     return trans


# # def collect_iemocap_items(iemocap_root: Path):
# #     all_items = []

# #     for session_dir in sorted(iemocap_root.glob("Session*")):
# #         session = session_dir.name

# #         emoeval_dir = session_dir / "dialog" / "EmoEvaluation"
# #         trans_dir = session_dir / "dialog" / "transcriptions"
# #         wav_dir = session_dir / "dialog" / "wav"

# #         if not emoeval_dir.exists():
# #             print(f"[WARN] Missing EmoEvaluation dir: {emoeval_dir}")
# #             continue

# #         for emoeval_file in sorted(emoeval_dir.glob("*.txt")):
# #             dialogue_id = emoeval_file.stem
# #             wav_path = wav_dir / f"{dialogue_id}.wav"
# #             trans_path = trans_dir / f"{dialogue_id}.txt"

# #             trans = parse_iemocap_transcription_file(trans_path)
# #             items = parse_iemocap_emoeval_file(emoeval_file)

# #             for item in items:
# #                 item["session"] = session
# #                 item["dialogue_wav"] = str(wav_path)
# #                 item["transcription_file"] = str(trans_path)
# #                 item["utterance"] = trans.get(item["utt_id"], "")

# #             all_items.extend(items)

# #     return all_items


# # def build_dialogue_annotation_index(items):
# #     index = defaultdict(list)

# #     for item in items:
# #         key = (item["session"], item["dialogue_id"])
# #         index[key].append({
# #             "utt_id": item["utt_id"],
# #             "speaker_code": item["speaker_code"],
# #             "start": safe_float(item["start"]),
# #             "end": safe_float(item["end"]),
# #             "emotion": item["emotion"],
# #             "utterance": item.get("utterance", ""),
# #         })

# #     for key in index:
# #         index[key] = sorted(index[key], key=lambda x: x["start"])

# #     return dict(index)


# # # =========================
# # # Audio extraction / loading
# # # =========================

# # def cut_wav_segment(
# #     source_wav: Path,
# #     out_wav: Path,
# #     start_sec: float,
# #     end_sec: float,
# #     sr: int = 16000,
# #     overwrite: bool = False,
# # ):
# #     out_wav.parent.mkdir(parents=True, exist_ok=True)

# #     if out_wav.exists() and not overwrite:
# #         return True

# #     cmd = [
# #         "ffmpeg", "-y",
# #         "-i", str(source_wav),
# #         "-ss", f"{start_sec:.3f}",
# #         "-to", f"{end_sec:.3f}",
# #         "-ac", "1",
# #         "-ar", str(sr),
# #         str(out_wav),
# #     ]

# #     try:
# #         subprocess.run(
# #             cmd,
# #             check=True,
# #             stdout=subprocess.DEVNULL,
# #             stderr=subprocess.DEVNULL,
# #         )
# #         return out_wav.exists()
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


# # def write_temp_wav(y: np.ndarray, sr: int):
# #     tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
# #     tmp_path = Path(tmp.name)
# #     tmp.close()
# #     write_wav(tmp_path, y, sr)
# #     return tmp_path


# # # =========================
# # # Silero VAD
# # # =========================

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
# #     threshold: float = 0.25,
# #     min_speech_duration_ms: int = 100,
# #     speech_pad_ms: int = 100,
# # ):
# #     wav = read_audio(str(wav_path), sampling_rate=sr)

# #     speech_timestamps = get_speech_timestamps(
# #         wav,
# #         model,
# #         sampling_rate=sr,
# #         threshold=threshold,
# #         min_speech_duration_ms=min_speech_duration_ms,
# #         speech_pad_ms=speech_pad_ms,
# #     )

# #     return [
# #         {
# #             "start": round(seg["start"] / sr, 3),
# #             "end": round(seg["end"] / sr, 3),
# #         }
# #         for seg in speech_timestamps
# #     ]


# # def get_vad_quality(
# #     wav_path: Path,
# #     vad_model,
# #     get_speech_timestamps,
# #     read_audio,
# #     sr: int,
# #     vad_threshold: float,
# #     min_speech_duration_ms: int,
# #     speech_pad_ms: int,
# # ):
# #     speech_timestamps = get_speech_timestamps_silero(
# #         wav_path=wav_path,
# #         model=vad_model,
# #         get_speech_timestamps=get_speech_timestamps,
# #         read_audio=read_audio,
# #         sr=sr,
# #         threshold=vad_threshold,
# #         min_speech_duration_ms=min_speech_duration_ms,
# #         speech_pad_ms=speech_pad_ms,
# #     )

# #     y, loaded_sr = load_wav_mono(wav_path)
# #     if loaded_sr != sr:
# #         raise ValueError(f"Expected {sr} Hz but found {loaded_sr}")

# #     duration = len(y) / sr
# #     speech_duration = interval_duration(speech_timestamps)
# #     speech_ratio = speech_duration / max(duration, 1e-6)

# #     return {
# #         "duration": round(duration, 3),
# #         "speech_timestamps": speech_timestamps,
# #         "speech_duration": round(speech_duration, 3),
# #         "speech_ratio": round(speech_ratio, 3),
# #     }


# # # =========================
# # # Whisper ASR
# # # =========================

# # def load_whisper_asr(
# #     model_name: str = "medium",
# #     device: str | None = None,
# # ):
# #     import whisper

# #     if device is None:
# #         device = "cuda" if torch.cuda.is_available() else "cpu"

# #     model = whisper.load_model(model_name, device=device)
# #     return model


# # def transcribe_audio_whisper(
# #     wav_path: Path,
# #     whisper_model,
# #     language: str = "en",
# # ):
# #     try:
# #         result = whisper_model.transcribe(
# #             str(wav_path),
# #             language=language,
# #             fp16=torch.cuda.is_available(),
# #             verbose=False,
# #         )
# #         text = result.get("text", "")
# #         return text.strip(), result
# #     except Exception:
# #         return "", {}


# # def transcribe_chunk_array_with_whisper(
# #     y: np.ndarray,
# #     sr: int,
# #     whisper_model,
# #     language: str = "en",
# # ):
# #     if y is None or len(y) == 0:
# #         return "", {}

# #     tmp_path = write_temp_wav(y, sr)
# #     try:
# #         text, result = transcribe_audio_whisper(
# #             tmp_path,
# #             whisper_model=whisper_model,
# #             language=language,
# #         )
# #         return text, result
# #     finally:
# #         if tmp_path.exists():
# #             tmp_path.unlink()


# # # =========================
# # # Chunk selection
# # # =========================

# # def select_target_chunks(
# #     y_full: np.ndarray,
# #     sr: int,
# #     speech_timestamps_window_local,
# #     utterance_text: str,
# #     whisper_model,
# #     min_chunk_sec: float = 0.25,
# #     min_chunk_precision: float = 0.65,
# #     min_chunk_substring_similarity: float = 0.60,
# # ):
# #     selected = []
# #     rejected = []
# #     chunk_debug = []

# #     for seg in speech_timestamps_window_local:
# #         start = safe_float(seg["start"], 0.0)
# #         end = safe_float(seg["end"], 0.0)
# #         dur = end - start

# #         s = max(0, int(round(start * sr)))
# #         e = min(len(y_full), int(round(end * sr)))

# #         if e <= s or dur < min_chunk_sec:
# #             rec = {
# #                 "start": round(start, 3),
# #                 "end": round(end, 3),
# #                 "duration": round(max(0.0, dur), 3),
# #                 "asr_text": "",
# #                 "label": "reject",
# #                 "reason": "too_short",
# #                 "precision": 0.0,
# #                 "recall": 0.0,
# #                 "f1": 0.0,
# #                 "substring_similarity": 0.0,
# #                 "matched_tokens": [],
# #             }
# #             rejected.append({"start": round(start, 3), "end": round(end, 3)})
# #             chunk_debug.append(rec)
# #             continue

# #         chunk_y = y_full[s:e]
# #         chunk_text, _ = transcribe_chunk_array_with_whisper(
# #             chunk_y,
# #             sr=sr,
# #             whisper_model=whisper_model,
# #             language="en",
# #         )

# #         overlap = token_overlap_stats(chunk_text, utterance_text)
# #         substring = best_substring_similarity(chunk_text, utterance_text)

# #         keep = (
# #             overlap["precision"] >= min_chunk_precision
# #             or substring["best_similarity"] >= min_chunk_substring_similarity
# #         )

# #         rec = {
# #             "start": round(start, 3),
# #             "end": round(end, 3),
# #             "duration": round(dur, 3),
# #             "asr_text": chunk_text,
# #             "label": "keep" if keep else "reject",
# #             "reason": "text_match" if keep else "low_text_match",
# #             "precision": overlap["precision"],
# #             "recall": overlap["recall"],
# #             "f1": overlap["f1"],
# #             "substring_similarity": substring["best_similarity"],
# #             "best_substring": substring["best_substring"],
# #             "matched_tokens": overlap["matched_tokens"],
# #         }
# #         chunk_debug.append(rec)

# #         if keep:
# #             selected.append({
# #                 "start": round(start, 3),
# #                 "end": round(end, 3),
# #             })
# #         else:
# #             rejected.append({
# #                 "start": round(start, 3),
# #                 "end": round(end, 3),
# #             })

# #     return selected, rejected, chunk_debug


# # def get_asr_text_for_rejected_interval(rejected_interval, chunk_debug):
# #     r_start = round(safe_float(rejected_interval["start"]), 3)
# #     r_end = round(safe_float(rejected_interval["end"]), 3)

# #     for rec in chunk_debug:
# #         if rec.get("label") != "reject":
# #             continue

# #         c_start = round(safe_float(rec.get("start")), 3)
# #         c_end = round(safe_float(rec.get("end")), 3)

# #         if abs(c_start - r_start) <= 0.005 and abs(c_end - r_end) <= 0.005:
# #             return rec.get("asr_text", "")

# #     return ""


# # # =========================
# # # Acoustic helpers
# # # =========================

# # def extract_interval_acoustic_features(
# #     y_full: np.ndarray,
# #     sr: int,
# #     start_sec: float,
# #     end_sec: float,
# #     frame_sec: float = 0.05,
# #     hop_sec: float = 0.025,
# # ):
# #     start_sec = max(0.0, safe_float(start_sec, 0.0))
# #     end_sec = max(0.0, safe_float(end_sec, 0.0))

# #     s = max(0, int(round(start_sec * sr)))
# #     e = min(len(y_full), int(round(end_sec * sr)))

# #     if e <= s:
# #         return {
# #             "duration": 0.0,
# #             "rms_db": -120.0,
# #             "peak_db": -120.0,
# #             "zcr": 0.0,
# #             "frame_rms_mean_db": -120.0,
# #             "frame_rms_std_db": 0.0,
# #             "frame_rms_range_db": 0.0,
# #             "voiced_ratio": 0.0,
# #             "pitch_mean_hz": 0.0,
# #             "pitch_std_hz": 0.0,
# #             "energy_valid": False,
# #         }

# #     y = y_full[s:e].astype(np.float32)
# #     duration = len(y) / sr

# #     rms = float(np.sqrt(np.mean(np.square(y)) + 1e-12))
# #     peak = float(np.max(np.abs(y)) + 1e-12)

# #     rms_db = amp_to_db(rms)
# #     peak_db = amp_to_db(peak)

# #     if len(y) > 1:
# #         zcr = float(np.mean(np.abs(np.diff(np.signbit(y).astype(np.int32)))))
# #     else:
# #         zcr = 0.0

# #     frame_len = max(1, int(round(frame_sec * sr)))
# #     hop_len = max(1, int(round(hop_sec * sr)))

# #     frame_rms_db_values = []
# #     for start in range(0, max(1, len(y) - frame_len + 1), hop_len):
# #         frame = y[start:start + frame_len]
# #         if len(frame) == 0:
# #             continue
# #         frms = float(np.sqrt(np.mean(np.square(frame)) + 1e-12))
# #         frame_rms_db_values.append(amp_to_db(frms))

# #     if len(frame_rms_db_values) > 0:
# #         frame_rms_db_values = np.array(frame_rms_db_values, dtype=np.float32)
# #         frame_rms_mean_db = float(np.mean(frame_rms_db_values))
# #         frame_rms_std_db = float(np.std(frame_rms_db_values))
# #         frame_rms_range_db = float(np.max(frame_rms_db_values) - np.min(frame_rms_db_values))
# #     else:
# #         frame_rms_mean_db = rms_db
# #         frame_rms_std_db = 0.0
# #         frame_rms_range_db = 0.0

# #     voiced_ratio = 0.0
# #     pitch_mean_hz = 0.0
# #     pitch_std_hz = 0.0

# #     tmp_path = None
# #     try:
# #         tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
# #         tmp_path = Path(tmp.name)
# #         tmp.close()

# #         sf.write(tmp_path, y, sr)
# #         snd = parselmouth.Sound(str(tmp_path))
# #         pitch = snd.to_pitch(pitch_floor=75.0, pitch_ceiling=500.0)
# #         pitch_values = pitch.selected_array["frequency"]

# #         if len(pitch_values) > 0:
# #             voiced = pitch_values[pitch_values > 0]
# #             voiced_ratio = float(len(voiced) / max(1, len(pitch_values)))
# #             if len(voiced) > 0:
# #                 pitch_mean_hz = float(np.mean(voiced))
# #                 pitch_std_hz = float(np.std(voiced))

# #     except Exception:
# #         pass
# #     finally:
# #         if tmp_path is not None and tmp_path.exists():
# #             tmp_path.unlink(missing_ok=True)

# #     return {
# #         "duration": round(duration, 3),
# #         "rms_db": round(float(rms_db), 3),
# #         "peak_db": round(float(peak_db), 3),
# #         "zcr": round(float(zcr), 5),
# #         "frame_rms_mean_db": round(float(frame_rms_mean_db), 3),
# #         "frame_rms_std_db": round(float(frame_rms_std_db), 3),
# #         "frame_rms_range_db": round(float(frame_rms_range_db), 3),
# #         "voiced_ratio": round(float(voiced_ratio), 4),
# #         "pitch_mean_hz": round(float(pitch_mean_hz), 3),
# #         "pitch_std_hz": round(float(pitch_std_hz), 3),
# #         "energy_valid": True,
# #     }


# # def find_vad_gaps_inside_span(
# #     speech_timestamps,
# #     span_start: float,
# #     span_end: float,
# #     min_gap_sec: float = 0.08,
# # ):
# #     speech = []
# #     for seg in speech_timestamps:
# #         s = max(span_start, safe_float(seg["start"], 0.0))
# #         e = min(span_end, safe_float(seg["end"], 0.0))
# #         if e > s:
# #             speech.append({"start": s, "end": e})

# #     speech = merge_intervals(speech, gap_sec=0.01)

# #     gaps = []
# #     cursor = span_start

# #     for seg in speech:
# #         if seg["start"] - cursor >= min_gap_sec:
# #             gaps.append({
# #                 "start": round(cursor, 3),
# #                 "end": round(seg["start"], 3),
# #             })
# #         cursor = max(cursor, seg["end"])

# #     if span_end - cursor >= min_gap_sec:
# #         gaps.append({
# #             "start": round(cursor, 3),
# #             "end": round(span_end, 3),
# #         })

# #     return gaps


# # # =========================
# # # Dialogue annotation cross-talk helpers
# # # =========================

# # def find_opposite_speaker_annotation_overlaps_in_dialogue(
# #     item,
# #     dialogue_annotation_index,
# #     target_start_dialogue: float,
# #     target_end_dialogue: float,
# #     min_overlap_sec: float = 0.001,
# # ):
# #     key = (item["session"], item["dialogue_id"])
# #     anns = dialogue_annotation_index.get(key, [])

# #     target_utt_id = item["utt_id"]
# #     target_speaker = item["speaker_code"]

# #     overlaps = []

# #     for ann in anns:
# #         if ann["utt_id"] == target_utt_id:
# #             continue

# #         if ann["speaker_code"] == target_speaker:
# #             continue

# #         ov = interval_overlap(
# #             target_start_dialogue,
# #             target_end_dialogue,
# #             ann["start"],
# #             ann["end"],
# #         )

# #         if ov >= min_overlap_sec:
# #             overlaps.append({
# #                 "utt_id": ann["utt_id"],
# #                 "speaker_code": ann["speaker_code"],
# #                 "emotion": ann["emotion"],
# #                 "utterance": ann.get("utterance", ""),
# #                 "annotation_start_dialogue": round(ann["start"], 3),
# #                 "annotation_end_dialogue": round(ann["end"], 3),
# #                 "overlap_start_dialogue": round(max(target_start_dialogue, ann["start"]), 3),
# #                 "overlap_end_dialogue": round(min(target_end_dialogue, ann["end"]), 3),
# #                 "overlap_sec": round(ov, 3),
# #             })

# #     return sorted(overlaps, key=lambda x: x["overlap_start_dialogue"])


# # def has_opposite_speaker_annotation_overlap_in_dialogue(
# #     item,
# #     dialogue_annotation_index,
# #     min_overlap_sec: float = 0.001,
# # ):
# #     overlaps = find_opposite_speaker_annotation_overlaps_in_dialogue(
# #         item=item,
# #         dialogue_annotation_index=dialogue_annotation_index,
# #         target_start_dialogue=safe_float(item["start"]),
# #         target_end_dialogue=safe_float(item["end"]),
# #         min_overlap_sec=min_overlap_sec,
# #     )
# #     return len(overlaps) > 0, overlaps


# # def find_other_speaker_annotation_overlaps_in_window(
# #     item,
# #     dialogue_annotation_index,
# #     span_start_window: float,
# #     span_end_window: float,
# #     window_start_in_dialogue: float,
# #     min_overlap_sec: float = 0.10,
# # ):
# #     span_start_dialogue = window_start_in_dialogue + span_start_window
# #     span_end_dialogue = window_start_in_dialogue + span_end_window

# #     overlaps_dialogue = find_opposite_speaker_annotation_overlaps_in_dialogue(
# #         item=item,
# #         dialogue_annotation_index=dialogue_annotation_index,
# #         target_start_dialogue=span_start_dialogue,
# #         target_end_dialogue=span_end_dialogue,
# #         min_overlap_sec=min_overlap_sec,
# #     )

# #     converted = []
# #     for ov in overlaps_dialogue:
# #         converted.append({
# #             **ov,
# #             "annotation_start_window": round(ov["annotation_start_dialogue"] - window_start_in_dialogue, 3),
# #             "annotation_end_window": round(ov["annotation_end_dialogue"] - window_start_in_dialogue, 3),
# #             "overlap_start_window": round(ov["overlap_start_dialogue"] - window_start_in_dialogue, 3),
# #             "overlap_end_window": round(ov["overlap_end_dialogue"] - window_start_in_dialogue, 3),
# #         })

# #     return converted


# # # =========================
# # # IEMOCAP hybrid cross-talk decision
# # # =========================

# # def decide_iemocap_hybrid_cleaning_mode(
# #     y_full: np.ndarray,
# #     sr: int,
# #     item,
# #     dialogue_annotation_index,
# #     selected_intervals,
# #     rejected_intervals,
# #     speech_timestamps_window_local,
# #     chunk_debug,
# #     window_start_in_dialogue: float,
# #     inner_crosstalk_sec_threshold: float = 0.30,
# #     annotation_overlap_sec_threshold: float = 0.10,
# #     non_speech_min_gap_sec: float = 0.08,
# #     low_energy_rms_db: float = -35.0,
# #     low_energy_peak_db: float = -25.0,
# #     middle_crosstalk_policy: str = "skip",
# # ):
# #     if len(selected_intervals) == 0:
# #         return "skip", {
# #             "reason": "no_selected_intervals",
# #             "classified_inner_intervals": [],
# #             "annotation_crosstalk_intervals": [],
# #             "asr_rejected_crosstalk_intervals": [],
# #         }

# #     selected_sorted = sorted(selected_intervals, key=lambda x: x["start"])
# #     span_start = safe_float(selected_sorted[0]["start"])
# #     span_end = safe_float(selected_sorted[-1]["end"])

# #     if span_end <= span_start:
# #         return "skip", {
# #             "reason": "invalid_selected_span",
# #             "classified_inner_intervals": [],
# #             "annotation_crosstalk_intervals": [],
# #             "asr_rejected_crosstalk_intervals": [],
# #         }

# #     classified = []

# #     vad_gaps = find_vad_gaps_inside_span(
# #         speech_timestamps=speech_timestamps_window_local,
# #         span_start=span_start,
# #         span_end=span_end,
# #         min_gap_sec=non_speech_min_gap_sec,
# #     )

# #     for gap in vad_gaps:
# #         feats = extract_interval_acoustic_features(
# #             y_full=y_full,
# #             sr=sr,
# #             start_sec=gap["start"],
# #             end_sec=gap["end"],
# #         )

# #         classified.append({
# #             "start": gap["start"],
# #             "end": gap["end"],
# #             "duration": round(gap["end"] - gap["start"], 3),
# #             "interval_kind": "vad_gap",
# #             "class": "pause_or_silence",
# #             "keep_in_continuous_crop": True,
# #             "reason": "vad_gap_inside_target_span_preserved",
# #             "features": feats,
# #         })

# #     asr_rejected_crosstalk = []

# #     for rej in rejected_intervals:
# #         r_start = safe_float(rej["start"])
# #         r_end = safe_float(rej["end"])

# #         inter_start = max(r_start, span_start)
# #         inter_end = min(r_end, span_end)

# #         if inter_end <= inter_start:
# #             continue

# #         dur = inter_end - inter_start

# #         feats = extract_interval_acoustic_features(
# #             y_full=y_full,
# #             sr=sr,
# #             start_sec=inter_start,
# #             end_sec=inter_end,
# #         )

# #         asr_text = get_asr_text_for_rejected_interval(rej, chunk_debug)

# #         is_low_energy = (
# #             feats["rms_db"] <= low_energy_rms_db
# #             and feats["peak_db"] <= low_energy_peak_db
# #         )

# #         if is_low_energy:
# #             cls = "low_energy_rejected_vad"
# #             keep = True
# #             reason = "low_energy_rejected_chunk_preserved"
# #         elif dur >= inner_crosstalk_sec_threshold:
# #             cls = "middle_crosstalk_candidate"
# #             keep = False
# #             reason = "speech_like_rejected_chunk_inside_target_span"
# #         else:
# #             cls = "short_uncertain_rejected_vad"
# #             keep = True
# #             reason = "short_rejected_chunk_preserved"

# #         rec = {
# #             "start": round(inter_start, 3),
# #             "end": round(inter_end, 3),
# #             "duration": round(dur, 3),
# #             "interval_kind": "rejected_vad",
# #             "class": cls,
# #             "keep_in_continuous_crop": keep,
# #             "reason": reason,
# #             "asr_text": asr_text,
# #             "features": feats,
# #             "original_rejected_interval": {
# #                 "start": round(r_start, 3),
# #                 "end": round(r_end, 3),
# #             },
# #         }

# #         classified.append(rec)

# #         if not keep and dur >= inner_crosstalk_sec_threshold:
# #             asr_rejected_crosstalk.append(rec)

# #     annotation_crosstalk = find_other_speaker_annotation_overlaps_in_window(
# #         item=item,
# #         dialogue_annotation_index=dialogue_annotation_index,
# #         span_start_window=span_start,
# #         span_end_window=span_end,
# #         window_start_in_dialogue=window_start_in_dialogue,
# #         min_overlap_sec=annotation_overlap_sec_threshold,
# #     )

# #     has_crosstalk = (
# #         len(annotation_crosstalk) > 0
# #         or len(asr_rejected_crosstalk) > 0
# #     )

# #     if not has_crosstalk:
# #         mode = "continuous_crop"
# #         reason = "no_middle_crosstalk_detected"
# #     else:
# #         if middle_crosstalk_policy == "rebuild_chunks":
# #             mode = "rebuild_chunks"
# #             reason = "middle_crosstalk_detected_rebuild_chunks"
# #         else:
# #             mode = "skip"
# #             reason = "middle_crosstalk_detected_skip"

# #     return mode, {
# #         "reason": reason,
# #         "target_span_start_window_audio": round(span_start, 3),
# #         "target_span_end_window_audio": round(span_end, 3),
# #         "inner_crosstalk_sec_threshold": inner_crosstalk_sec_threshold,
# #         "annotation_overlap_sec_threshold": annotation_overlap_sec_threshold,
# #         "middle_crosstalk_policy": middle_crosstalk_policy,
# #         "classified_inner_intervals": sorted(classified, key=lambda x: x["start"]),
# #         "annotation_crosstalk_intervals": annotation_crosstalk,
# #         "asr_rejected_crosstalk_intervals": asr_rejected_crosstalk,
# #     }


# # # =========================
# # # Cleaning audio builders
# # # =========================

# # def build_annotation_fast_path_audio(
# #     dialogue_wav: Path,
# #     out_wav_path: Path,
# #     item,
# #     sr: int = 16000,
# #     overwrite: bool = False,
# # ):
# #     ok = cut_wav_segment(
# #         source_wav=dialogue_wav,
# #         out_wav=out_wav_path,
# #         start_sec=item["start"],
# #         end_sec=item["end"],
# #         sr=sr,
# #         overwrite=overwrite,
# #     )

# #     if not ok:
# #         return None

# #     try:
# #         y, loaded_sr = load_wav_mono(out_wav_path)
# #         if loaded_sr != sr:
# #             raise ValueError(f"Expected {sr} Hz but found {loaded_sr}")
# #     except Exception:
# #         return None

# #     duration = len(y) / sr
# #     if duration <= 0:
# #         return None

# #     return {
# #         "audio_path": str(out_wav_path),
# #         "duration": round(duration, 3),

# #         "span_start_window_audio": 0.0,
# #         "span_end_window_audio": round(duration, 3),

# #         "target_start_final_audio": 0.0,
# #         "target_end_final_audio": round(duration, 3),

# #         "speech_timestamps_final": [{
# #             "start": 0.0,
# #             "end": round(duration, 3),
# #             "source_start": 0.0,
# #             "source_end": round(duration, 3),
# #         }],

# #         "selected_merged_source_intervals": [{
# #             "start": 0.0,
# #             "end": round(duration, 3),
# #         }],

# #         "cleaning_mode": "annotation_fast_path",
# #     }


# # def crop_continuous_audio_from_selected_span(
# #     y_full: np.ndarray,
# #     sr: int,
# #     selected_intervals,
# #     out_wav_path: Path,
# #     left_pad_sec: float = 0.04,
# #     right_pad_sec: float = 0.06,
# # ):
# #     if len(selected_intervals) == 0:
# #         return None

# #     selected_intervals = sorted(selected_intervals, key=lambda x: x["start"])

# #     span_start = max(0.0, selected_intervals[0]["start"] - left_pad_sec)
# #     span_end = selected_intervals[-1]["end"] + right_pad_sec

# #     audio_duration = len(y_full) / sr
# #     span_end = min(audio_duration, span_end)

# #     if span_end <= span_start:
# #         return None

# #     s = max(0, int(round(span_start * sr)))
# #     e = min(len(y_full), int(round(span_end * sr)))

# #     if e <= s:
# #         return None

# #     y_crop = y_full[s:e].astype(np.float32)
# #     write_wav(out_wav_path, y_crop, sr)

# #     speech_timestamps_final = []
# #     for seg in selected_intervals:
# #         inter_start = max(seg["start"], span_start)
# #         inter_end = min(seg["end"], span_end)

# #         if inter_end <= inter_start:
# #             continue

# #         speech_timestamps_final.append({
# #             "start": round(inter_start - span_start, 3),
# #             "end": round(inter_end - span_start, 3),
# #             "source_start": round(inter_start, 3),
# #             "source_end": round(inter_end, 3),
# #         })

# #     return {
# #         "audio_path": str(out_wav_path),
# #         "duration": round(len(y_crop) / sr, 3),

# #         "span_start_window_audio": round(span_start, 3),
# #         "span_end_window_audio": round(span_end, 3),

# #         "target_start_final_audio": 0.0,
# #         "target_end_final_audio": round(len(y_crop) / sr, 3),

# #         "speech_timestamps_final": speech_timestamps_final,
# #         "selected_merged_source_intervals": merge_intervals(selected_intervals, gap_sec=0.01),
# #         "cleaning_mode": "continuous_crop",
# #     }


# # def rebuild_audio_from_selected_chunks(
# #     y_full: np.ndarray,
# #     sr: int,
# #     selected_intervals,
# #     out_wav_path: Path,
# #     merge_gap_sec: float = 0.08,
# #     silence_between_segments_sec: float = 0.08,
# # ):
# #     if len(selected_intervals) == 0:
# #         return None

# #     merged_intervals = merge_intervals(selected_intervals, gap_sec=merge_gap_sec)
# #     silence = np.zeros(int(round(silence_between_segments_sec * sr)), dtype=np.float32)

# #     chunks = []
# #     final_timestamps = []
# #     cursor = 0.0

# #     for seg in merged_intervals:
# #         s = max(0, int(round(seg["start"] * sr)))
# #         e = min(len(y_full), int(round(seg["end"] * sr)))
# #         if e <= s:
# #             continue

# #         chunk = y_full[s:e].astype(np.float32)
# #         chunk_dur = len(chunk) / sr

# #         if len(chunks) > 0 and len(silence) > 0:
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

# #     if len(chunks) == 0:
# #         return None

# #     y_final = np.concatenate(chunks, axis=0)
# #     write_wav(out_wav_path, y_final, sr)

# #     return {
# #         "audio_path": str(out_wav_path),
# #         "duration": round(len(y_final) / sr, 3),

# #         "span_start_window_audio": round(merged_intervals[0]["start"], 3),
# #         "span_end_window_audio": round(merged_intervals[-1]["end"], 3),

# #         "target_start_final_audio": 0.0,
# #         "target_end_final_audio": round(len(y_final) / sr, 3),

# #         "speech_timestamps_final": final_timestamps,
# #         "selected_merged_source_intervals": merged_intervals,
# #         "cleaning_mode": "rebuild_chunks",
# #     }


# # # =========================
# # # Verification
# # # =========================

# # def verify_cleaned_audio_matches_utterance(
# #     cleaned_wav_path: Path,
# #     utterance_text: str,
# #     whisper_model,
# #     min_final_similarity: float = 0.65,
# #     min_final_f1: float = 0.45,
# # ):
# #     cleaned_text, _ = transcribe_audio_whisper(
# #         cleaned_wav_path,
# #         whisper_model=whisper_model,
# #         language="en",
# #     )

# #     overlap = token_overlap_stats(cleaned_text, utterance_text)
# #     sim = sequence_similarity(cleaned_text, utterance_text)

# #     ok = (sim >= min_final_similarity) or (overlap["f1"] >= min_final_f1)

# #     return {
# #         "ok": ok,
# #         "cleaned_asr_text": cleaned_text,
# #         "cleaned_similarity": sim,
# #         "cleaned_f1": overlap["f1"],
# #         "cleaned_precision": overlap["precision"],
# #         "cleaned_recall": overlap["recall"],
# #         "cleaned_matched_tokens": overlap["matched_tokens"],
# #     }


# # # =========================
# # # Parselmouth features
# # # =========================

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
# #     else:
# #         pitch_mean = pitch_std = pitch_min = pitch_max = pitch_range = 0.0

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
# #             f"average pitch {pitch_mean:.1f} Hz with variation {pitch_std:.1f} Hz and range {pitch_range:.1f} Hz"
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
# #             f"average intensity {intensity_mean:.1f} dB with variation {intensity_std:.1f} dB"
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


# # # =========================
# # # Flamingo Next Think
# # # =========================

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


# # def extract_final_answer(text: str) -> str:
# #     text = text.strip()

# #     text = re.sub(
# #         r"<think>.*?</think>",
# #         "",
# #         text,
# #         flags=re.DOTALL,
# #     ).strip()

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


# # def clean_tone_description(text: str) -> str:
# #     text = extract_final_answer(text)

# #     text = re.sub(r"^\[tone\]\s*:?", "", text, flags=re.IGNORECASE).strip()
# #     text = re.sub(r"^tone\s*:?", "", text, flags=re.IGNORECASE).strip()

# #     text = re.sub(
# #         r"from\s*<\|?[\d.]+\|?>s?\s*to\s*<\|?[\d.]+\|?>s?",
# #         "",
# #         text,
# #     )
# #     text = re.sub(r"<\|[\d.]+\|>s?", "", text)

# #     text = text.strip(" .,\n\t")

# #     if not text:
# #         text = "unclear vocal tone"

# #     return text


# # @torch.inference_mode()
# # def generate_flamingo_tone(
# #     audio_path: Path,
# #     model,
# #     processor,
# #     max_new_tokens: int = 4096,
# # ):
# #     prompt = (
# #         "Reason step by step with timestamps before answering. "
# #         "Describe only the main speaker's vocal tone and delivery. "
# #         "Do not infer the emotion label. "
# #         "Mention acoustic cues such as pitch, loudness, speaking rate, pauses, tension, "
# #         "sighing, crying, shouting, whispering, breathiness, or uncertainty if audible. "
# #         "Final answer after thinking must be one phrase in the format "
# #         "[tone]: description."
# #     )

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

# #     tone = clean_tone_description(output)
# #     return tone, output


# # # =========================
# # # Qwen tone extractor
# # # =========================

# # def load_tone_extractor_llm(
# #     model_id: str = "Qwen/Qwen2.5-14B-Instruct",
# #     dtype=torch.bfloat16,
# # ):
# #     tokenizer = AutoTokenizer.from_pretrained(model_id)

# #     model_llm = AutoModelForCausalLM.from_pretrained(
# #         model_id,
# #         torch_dtype=dtype,
# #         device_map="cuda" if torch.cuda.is_available() else "auto",
# #     ).eval()

# #     return model_llm, tokenizer


# # @torch.inference_mode()
# # def extract_tone_with_llm(
# #     text: str,
# #     model_llm,
# #     tokenizer,
# #     max_new_tokens: int = 80,
# # ):
# #     prompt = f"""
# # You are a tone extractor.
# # Extract the vocal tone description from the text.
# # Stay true to the text and do not infer any information that is not explicitly mentioned.
# # Be concise but descriptive.
# # Put the final output in the format [tone]: description.

# # Input:
# # {text}

# # Output:
# # """

# #     messages = [{"role": "user", "content": prompt}]

# #     formatted_prompt = tokenizer.apply_chat_template(
# #         messages,
# #         tokenize=False,
# #         add_generation_prompt=True,
# #     )

# #     inputs = tokenizer(
# #         formatted_prompt,
# #         return_tensors="pt",
# #     ).to(model_llm.device)

# #     output = model_llm.generate(
# #         **inputs,
# #         max_new_tokens=max_new_tokens,
# #         do_sample=False,
# #     )

# #     completion = output[:, inputs["input_ids"].shape[1]:]
# #     decoded = tokenizer.decode(completion[0], skip_special_tokens=True)

# #     tone = clean_tone_description(decoded)
# #     if not tone.lower().startswith("[tone]"):
# #         tone = f"[tone]: {tone}"
# #     return tone


# # @torch.inference_mode()
# # def extract_tone_with_llm_and_acoustics(
# #     flamingo_raw_text: str,
# #     acoustic_summary: str,
# #     acoustic_features: dict,
# #     model_llm,
# #     tokenizer,
# #     max_new_tokens: int = 100,
# # ):
# #     prompt = f"""
# # You are a tone extractor.

# # Your task is to extract the speaker's vocal tone from:
# # 1. a free-text audio description produced by another model
# # 2. low-level acoustic features from Praat/parselmouth

# # Rules:
# # - Focus only on vocal delivery and prosody.
# # - Do not infer or mention emotion labels.
# # - Stay faithful to the evidence.
# # - If the free-text model and acoustic features differ, prefer the overlap between them.
# # - Mention cues like pitch, loudness, speaking rate, tension, breathiness, shakiness, noisiness, pauses, or instability only if supported.
# # - Output only one concise phrase in the format: [tone]: description.

# # Flamingo raw description:
# # {flamingo_raw_text}

# # Acoustic summary:
# # {acoustic_summary}

# # Acoustic features:
# # {json.dumps(acoustic_features, ensure_ascii=False)}

# # Output:
# # """

# #     messages = [{"role": "user", "content": prompt}]

# #     formatted_prompt = tokenizer.apply_chat_template(
# #         messages,
# #         tokenize=False,
# #         add_generation_prompt=True,
# #     )

# #     inputs = tokenizer(
# #         formatted_prompt,
# #         return_tensors="pt",
# #     ).to(model_llm.device)

# #     output = model_llm.generate(
# #         **inputs,
# #         max_new_tokens=max_new_tokens,
# #         do_sample=False,
# #     )

# #     completion = output[:, inputs["input_ids"].shape[1]:]
# #     decoded = tokenizer.decode(completion[0], skip_special_tokens=True)

# #     tone = clean_tone_description(decoded)
# #     if not tone.lower().startswith("[tone]"):
# #         tone = f"[tone]: {tone}"

# #     return tone, decoded


# # # =========================
# # # Target formatting
# # # =========================

# # def build_target_text(event, timestamp_mode: str = "final_audio"):
# #     tone = strip_tone_prefix(event["tone"])

# #     if timestamp_mode == "original_window_audio":
# #         start = event["speech_start_window_audio"]
# #         end = event["speech_end_window_audio"]
# #     else:
# #         start = event["speech_start_final_audio"]
# #         end = event["speech_end_final_audio"]

# #     text = (
# #         f'[speech] <{event["speaker"]}>: "{event["utterance"]}" '
# #         f'from <|{start:.2f}|>s to <|{end:.2f}|>s, '
# #         f'[tone] {tone}, '
# #         f'[emotion] {event["emotion"]}.'
# #     )

# #     return text


# # # =========================
# # # Main IEMOCAP pipeline
# # # =========================

# # def build_iemocap_utterance_audio(
# #     iemocap_root: Path,
# #     output_root: Path,
# #     split: str = "all",
# #     sr: int = 16000,

# #     allowed_emotions=None,
# #     max_samples: int | None = None,
# #     skip_bad_emotions: bool = True,

# #     # safest annotation fast path
# #     use_annotation_fast_path: bool = True,
# #     annotation_fast_path_overlap_sec: float = 0.001,
# #     fast_path_min_speech_sec: float = 0.50,
# #     fast_path_min_speech_ratio: float = 0.08,

# #     # expanded search window around annotation for non-fast-path samples
# #     window_pad_sec: float = 0.30,

# #     # VAD
# #     vad_threshold: float = 0.25,
# #     min_speech_duration_ms: int = 100,
# #     speech_pad_ms: int = 100,

# #     # chunk select
# #     whisper_model_name: str = "medium",
# #     min_chunk_sec: float = 0.25,
# #     min_chunk_precision: float = 0.65,
# #     min_chunk_substring_similarity: float = 0.60,

# #     # hybrid cross-talk cleaning
# #     inner_crosstalk_sec_threshold: float = 0.30,
# #     annotation_overlap_sec_threshold: float = 0.10,
# #     non_speech_min_gap_sec: float = 0.08,
# #     middle_crosstalk_policy: str = "skip",  # "skip" or "rebuild_chunks"

# #     continuous_left_pad_sec: float = 0.04,
# #     continuous_right_pad_sec: float = 0.06,
# #     chunk_merge_gap_sec: float = 0.08,
# #     chunk_silence_between_segments_sec: float = 0.08,

# #     # verify cleaned audio
# #     min_final_similarity: float = 0.65,
# #     min_final_f1: float = 0.45,

# #     # filtering
# #     min_total_audio_sec: float = 0.50,
# #     min_speech_ratio: float = 0.08,

# #     # tone models
# #     use_flamingo: bool = True,
# #     flamingo_model_id: str = "nvidia/audio-flamingo-next-think-hf",
# #     use_tone_extractor_llm: bool = True,
# #     tone_extractor_model_id: str = "Qwen/Qwen2.5-14B-Instruct",

# #     overwrite_audio: bool = False,
# # ):
# #     output_window_audio_dir = output_root / "window_audio"
# #     output_clean_dir = output_root / "hybrid_cleaned_speech"
# #     output_jsonl = output_root / f"iemocap_{split}_safe_fastpath_hybrid_crosstalk_aware.jsonl"

# #     output_window_audio_dir.mkdir(parents=True, exist_ok=True)
# #     output_clean_dir.mkdir(parents=True, exist_ok=True)

# #     print("Collecting IEMOCAP items...")
# #     all_items = collect_iemocap_items(iemocap_root)

# #     dialogue_annotation_index = build_dialogue_annotation_index(all_items)

# #     items = all_items

# #     if skip_bad_emotions:
# #         items = [x for x in items if not is_bad_emotion_label(x.get("emotion"))]

# #     if allowed_emotions is not None:
# #         allowed_emotions = {str(x).strip().lower() for x in allowed_emotions}
# #         items = [x for x in items if str(x["emotion"]).strip().lower() in allowed_emotions]

# #     items = sorted(items, key=lambda x: (x["session"], x["dialogue_id"], x["start"]))

# #     if max_samples is not None:
# #         items = items[:max_samples]

# #     print(f"Collected IEMOCAP utterances: {len(items)}")
# #     if len(items) == 0:
# #         print("[WARN] No IEMOCAP items found.")
# #         return

# #     print("Loading Silero VAD...")
# #     vad_model, get_speech_timestamps, read_audio = load_silero_vad()

# #     need_whisper = True
# #     if need_whisper:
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

# #     if use_tone_extractor_llm:
# #         print("Loading tone extractor LLM...")
# #         model_llm, tokenizer_llm = load_tone_extractor_llm(
# #             model_id=tone_extractor_model_id,
# #         )
# #     else:
# #         model_llm, tokenizer_llm = None, None

# #     stats = {
# #         "num_missing_wav": 0,
# #         "num_cut_failed": 0,
# #         "num_annotation_fast_path": 0,
# #         "num_skipped_fast_path_no_speech": 0,
# #         "num_skipped_fast_path_short": 0,
# #         "num_skipped_no_speech": 0,
# #         "num_skipped_no_selected_chunks": 0,
# #         "num_skipped_crosstalk": 0,
# #         "num_skipped_verification_failed": 0,
# #         "num_skipped_low_speech_ratio": 0,
# #         "num_skipped_low_final_audio": 0,
# #         "num_continuous_crop": 0,
# #         "num_rebuild_chunks": 0,
# #         "num_written": 0,
# #     }

# #     with output_jsonl.open("w", encoding="utf-8") as f:
# #         for idx, item in enumerate(items):
# #             sample_id = make_safe_id(item["utt_id"])
# #             dialogue_wav = Path(item["dialogue_wav"])

# #             if not dialogue_wav.exists():
# #                 print(f"[SKIP] Missing dialogue wav: {dialogue_wav}")
# #                 stats["num_missing_wav"] += 1
# #                 continue

# #             try:
# #                 y_dialogue, dialogue_sr = load_wav_mono(dialogue_wav)
# #                 if dialogue_sr != sr:
# #                     raise ValueError(f"Expected {sr} Hz but found {dialogue_sr}")
# #                 dialogue_duration = len(y_dialogue) / sr
# #             except Exception as ex:
# #                 print(f"[SKIP] Could not read dialogue wav {dialogue_wav}: {ex}")
# #                 stats["num_cut_failed"] += 1
# #                 continue

# #             annotation_has_overlap, annotation_overlap_records = has_opposite_speaker_annotation_overlap_in_dialogue(
# #                 item=item,
# #                 dialogue_annotation_index=dialogue_annotation_index,
# #                 min_overlap_sec=annotation_fast_path_overlap_sec,
# #             )

# #             used_fast_path = False

# #             if use_annotation_fast_path and not annotation_has_overlap:
# #                 fast_audio_path = output_clean_dir / f"{sample_id}_annotation_fast.wav"

# #                 cleaned_build = build_annotation_fast_path_audio(
# #                     dialogue_wav=dialogue_wav,
# #                     out_wav_path=fast_audio_path,
# #                     item=item,
# #                     sr=sr,
# #                     overwrite=overwrite_audio,
# #                 )

# #                 if cleaned_build is None:
# #                     print(f"[SKIP] Failed annotation fast-path crop: {sample_id}")
# #                     stats["num_cut_failed"] += 1
# #                     continue

# #                 try:
# #                     vad_quality = get_vad_quality(
# #                         wav_path=fast_audio_path,
# #                         vad_model=vad_model,
# #                         get_speech_timestamps=get_speech_timestamps,
# #                         read_audio=read_audio,
# #                         sr=sr,
# #                         vad_threshold=vad_threshold,
# #                         min_speech_duration_ms=min_speech_duration_ms,
# #                         speech_pad_ms=speech_pad_ms,
# #                     )
# #                 except Exception as ex:
# #                     print(f"[SKIP] Fast-path VAD failed for {sample_id}: {ex}")
# #                     stats["num_skipped_fast_path_no_speech"] += 1
# #                     continue

# #                 if len(vad_quality["speech_timestamps"]) == 0:
# #                     print(f"[SKIP] Fast-path no speech: {sample_id}")
# #                     stats["num_skipped_fast_path_no_speech"] += 1
# #                     continue

# #                 if vad_quality["speech_duration"] < fast_path_min_speech_sec:
# #                     print(f"[SKIP] Fast-path speech too short ({vad_quality['speech_duration']:.2f}s): {sample_id}")
# #                     stats["num_skipped_fast_path_short"] += 1
# #                     continue

# #                 if vad_quality["speech_ratio"] < fast_path_min_speech_ratio:
# #                     print(f"[SKIP] Fast-path low speech ratio ({vad_quality['speech_ratio']:.2f}): {sample_id}")
# #                     stats["num_skipped_fast_path_short"] += 1
# #                     continue

# #                 used_fast_path = True
# #                 stats["num_annotation_fast_path"] += 1

# #                 final_audio_path = Path(cleaned_build["audio_path"])
# #                 final_audio_duration = cleaned_build["duration"]
# #                 final_speech_timestamps = cleaned_build["speech_timestamps_final"]
# #                 final_source_intervals_window = cleaned_build["selected_merged_source_intervals"]

# #                 cleaning_mode = "annotation_fast_path"
# #                 cleaning_decision = {
# #                     "reason": "no_opposite_speaker_annotation_overlap_and_vad_quality_passed",
# #                     "annotation_fast_path_overlap_sec": annotation_fast_path_overlap_sec,
# #                     "annotation_overlap_records": annotation_overlap_records,
# #                     "fast_path_vad_quality": vad_quality,
# #                     "target_annotation_start_dialogue": round(item["start"], 3),
# #                     "target_annotation_end_dialogue": round(item["end"], 3),
# #                 }

# #                 source_wav_path = fast_audio_path
# #                 window_audio_duration = final_audio_duration
# #                 window_start_in_dialogue = item["start"]
# #                 window_end_in_dialogue = item["end"]

# #                 span_start_window_audio = 0.0
# #                 span_end_window_audio = final_audio_duration
# #                 span_start_dialogue = round(item["start"], 3)
# #                 span_end_dialogue = round(item["end"], 3)

# #                 speech_timestamps_window_local = vad_quality["speech_timestamps"]
# #                 selected_intervals = cleaned_build["selected_merged_source_intervals"]
# #                 rejected_intervals = []
# #                 chunk_debug = []

# #                 verify = {
# #                     "ok": True,
# #                     "cleaned_asr_text": "",
# #                     "cleaned_similarity": None,
# #                     "cleaned_f1": None,
# #                     "cleaned_precision": None,
# #                     "cleaned_recall": None,
# #                     "cleaned_matched_tokens": [],
# #                 }

# #             if not used_fast_path:
# #                 window_start_in_dialogue = max(0.0, item["start"] - window_pad_sec)
# #                 window_end_in_dialogue = min(dialogue_duration, item["end"] + window_pad_sec)

# #                 if window_end_in_dialogue <= window_start_in_dialogue:
# #                     print(f"[SKIP] Invalid expanded window: {sample_id}")
# #                     stats["num_cut_failed"] += 1
# #                     continue

# #                 source_wav_path = output_window_audio_dir / f"{sample_id}.wav"
# #                 cleaned_wav_path = output_clean_dir / f"{sample_id}_hybrid.wav"

# #                 ok = cut_wav_segment(
# #                     source_wav=dialogue_wav,
# #                     out_wav=source_wav_path,
# #                     start_sec=window_start_in_dialogue,
# #                     end_sec=window_end_in_dialogue,
# #                     sr=sr,
# #                     overwrite=overwrite_audio,
# #                 )

# #                 if not ok:
# #                     print(f"[SKIP] Failed to cut expanded utterance window: {sample_id}")
# #                     stats["num_cut_failed"] += 1
# #                     continue

# #                 try:
# #                     y_full, loaded_sr = load_wav_mono(source_wav_path)
# #                     if loaded_sr != sr:
# #                         raise ValueError(f"Expected {sr} Hz but found {loaded_sr}")
# #                 except Exception as ex:
# #                     print(f"[SKIP] Could not read window wav {source_wav_path}: {ex}")
# #                     stats["num_cut_failed"] += 1
# #                     continue

# #                 window_audio_duration = len(y_full) / sr
# #                 if window_audio_duration <= 0:
# #                     print(f"[SKIP] Empty window audio: {sample_id}")
# #                     stats["num_cut_failed"] += 1
# #                     continue

# #                 speech_timestamps_window_local = get_speech_timestamps_silero(
# #                     wav_path=source_wav_path,
# #                     model=vad_model,
# #                     get_speech_timestamps=get_speech_timestamps,
# #                     read_audio=read_audio,
# #                     sr=sr,
# #                     threshold=vad_threshold,
# #                     min_speech_duration_ms=min_speech_duration_ms,
# #                     speech_pad_ms=speech_pad_ms,
# #                 )

# #                 if len(speech_timestamps_window_local) == 0:
# #                     print(f"[SKIP] No speech detected: {sample_id}")
# #                     stats["num_skipped_no_speech"] += 1
# #                     continue

# #                 selected_intervals, rejected_intervals, chunk_debug = select_target_chunks(
# #                     y_full=y_full,
# #                     sr=sr,
# #                     speech_timestamps_window_local=speech_timestamps_window_local,
# #                     utterance_text=item["utterance"],
# #                     whisper_model=whisper_model,
# #                     min_chunk_sec=min_chunk_sec,
# #                     min_chunk_precision=min_chunk_precision,
# #                     min_chunk_substring_similarity=min_chunk_substring_similarity,
# #                 )

# #                 if len(selected_intervals) == 0:
# #                     print(f"[SKIP] No selected chunks after text matching: {sample_id}")
# #                     stats["num_skipped_no_selected_chunks"] += 1
# #                     continue

# #                 cleaning_mode, cleaning_decision = decide_iemocap_hybrid_cleaning_mode(
# #                     y_full=y_full,
# #                     sr=sr,
# #                     item=item,
# #                     dialogue_annotation_index=dialogue_annotation_index,
# #                     selected_intervals=selected_intervals,
# #                     rejected_intervals=rejected_intervals,
# #                     speech_timestamps_window_local=speech_timestamps_window_local,
# #                     chunk_debug=chunk_debug,
# #                     window_start_in_dialogue=window_start_in_dialogue,
# #                     inner_crosstalk_sec_threshold=inner_crosstalk_sec_threshold,
# #                     annotation_overlap_sec_threshold=annotation_overlap_sec_threshold,
# #                     non_speech_min_gap_sec=non_speech_min_gap_sec,
# #                     middle_crosstalk_policy=middle_crosstalk_policy,
# #                 )

# #                 if cleaning_mode == "continuous_crop":
# #                     cleaned_build = crop_continuous_audio_from_selected_span(
# #                         y_full=y_full,
# #                         sr=sr,
# #                         selected_intervals=selected_intervals,
# #                         out_wav_path=cleaned_wav_path,
# #                         left_pad_sec=continuous_left_pad_sec,
# #                         right_pad_sec=continuous_right_pad_sec,
# #                     )
# #                     stats["num_continuous_crop"] += 1

# #                 elif cleaning_mode == "rebuild_chunks":
# #                     cleaned_build = rebuild_audio_from_selected_chunks(
# #                         y_full=y_full,
# #                         sr=sr,
# #                         selected_intervals=selected_intervals,
# #                         out_wav_path=cleaned_wav_path,
# #                         merge_gap_sec=chunk_merge_gap_sec,
# #                         silence_between_segments_sec=chunk_silence_between_segments_sec,
# #                     )
# #                     stats["num_rebuild_chunks"] += 1

# #                 elif cleaning_mode == "skip":
# #                     print(f"[SKIP] Cross-talk detected: {sample_id}")
# #                     stats["num_skipped_crosstalk"] += 1
# #                     continue

# #                 else:
# #                     cleaned_build = None

# #                 if cleaned_build is None:
# #                     print(f"[SKIP] Failed hybrid cleaning audio: {sample_id}")
# #                     stats["num_cut_failed"] += 1
# #                     continue

# #                 verify = verify_cleaned_audio_matches_utterance(
# #                     cleaned_wav_path=Path(cleaned_build["audio_path"]),
# #                     utterance_text=item["utterance"],
# #                     whisper_model=whisper_model,
# #                     min_final_similarity=min_final_similarity,
# #                     min_final_f1=min_final_f1,
# #                 )

# #                 if not verify["ok"]:
# #                     print(f"[SKIP] Cleaned audio does not match utterance well enough: {sample_id}")
# #                     stats["num_skipped_verification_failed"] += 1
# #                     continue

# #                 final_audio_path = Path(cleaned_build["audio_path"])
# #                 final_audio_duration = cleaned_build["duration"]
# #                 final_speech_timestamps = cleaned_build["speech_timestamps_final"]
# #                 final_source_intervals_window = cleaned_build["selected_merged_source_intervals"]

# #                 span_start_window_audio = cleaned_build["span_start_window_audio"]
# #                 span_end_window_audio = cleaned_build["span_end_window_audio"]

# #                 span_start_dialogue = round(window_start_in_dialogue + span_start_window_audio, 3)
# #                 span_end_dialogue = round(window_start_in_dialogue + span_end_window_audio, 3)

# #             speech_content_duration = interval_duration([
# #                 {
# #                     "start": x["source_start"],
# #                     "end": x["source_end"],
# #                 }
# #                 for x in final_speech_timestamps
# #             ])

# #             final_speech_ratio = final_audio_duration / max(window_audio_duration, 1e-6)

# #             if final_audio_duration < min_total_audio_sec:
# #                 print(f"[SKIP] Final audio too short ({final_audio_duration:.2f}s): {sample_id}")
# #                 stats["num_skipped_low_final_audio"] += 1
# #                 continue

# #             if final_speech_ratio < min_speech_ratio:
# #                 print(f"[SKIP] Low final speech ratio ({final_speech_ratio:.2f}): {sample_id}")
# #                 stats["num_skipped_low_speech_ratio"] += 1
# #                 continue

# #             try:
# #                 acoustic_features, acoustic_summary = extract_parselmouth_features(final_audio_path)
# #             except Exception as ex:
# #                 print(f"[WARN] Parselmouth feature extraction failed for {sample_id}: {ex}")
# #                 acoustic_features = {}
# #                 acoustic_summary = "acoustic features unavailable"

# #             if use_flamingo:
# #                 try:
# #                     tone_trimmed_flamingo, flamingo_raw_trimmed = generate_flamingo_tone(
# #                         audio_path=final_audio_path,
# #                         model=flamingo_model,
# #                         processor=flamingo_processor,
# #                     )
# #                 except Exception as ex:
# #                     print(f"[WARN] Flamingo final-audio failed for {sample_id}: {ex}")
# #                     tone_trimmed_flamingo = "unclear vocal tone"
# #                     flamingo_raw_trimmed = ""

# #                 try:
# #                     tone_original_flamingo_cleaned, flamingo_raw_original = generate_flamingo_tone(
# #                         audio_path=source_wav_path,
# #                         model=flamingo_model,
# #                         processor=flamingo_processor,
# #                     )
# #                 except Exception as ex:
# #                     print(f"[WARN] Flamingo source/window-audio failed for {sample_id}: {ex}")
# #                     tone_original_flamingo_cleaned = "unclear vocal tone"
# #                     flamingo_raw_original = ""

# #                 if use_tone_extractor_llm and flamingo_raw_trimmed.strip():
# #                     try:
# #                         tone_original_llm_extracted = extract_tone_with_llm(
# #                             text=flamingo_raw_trimmed,
# #                             model_llm=model_llm,
# #                             tokenizer=tokenizer_llm,
# #                         )
# #                     except Exception as ex:
# #                         print(f"[WARN] Tone extractor LLM failed for {sample_id}: {ex}")
# #                         tone_original_llm_extracted = f"[tone]: {tone_trimmed_flamingo}"
# #                 else:
# #                     tone_original_llm_extracted = f"[tone]: {tone_trimmed_flamingo}"

# #                 if use_tone_extractor_llm and flamingo_raw_trimmed.strip():
# #                     try:
# #                         tone_llm_fused_with_acoustics, llm_fused_raw = extract_tone_with_llm_and_acoustics(
# #                             flamingo_raw_text=flamingo_raw_trimmed,
# #                             acoustic_summary=acoustic_summary,
# #                             acoustic_features=acoustic_features,
# #                             model_llm=model_llm,
# #                             tokenizer=tokenizer_llm,
# #                         )
# #                     except Exception as ex:
# #                         print(f"[WARN] Acoustic-fused LLM failed for {sample_id}: {ex}")
# #                         tone_llm_fused_with_acoustics = tone_original_llm_extracted
# #                         llm_fused_raw = ""
# #                 else:
# #                     tone_llm_fused_with_acoustics = tone_original_llm_extracted
# #                     llm_fused_raw = ""

# #                 final_tone = tone_llm_fused_with_acoustics

# #             else:
# #                 tone_trimmed_flamingo = "not generated"
# #                 flamingo_raw_trimmed = ""
# #                 tone_original_flamingo_cleaned = "not generated"
# #                 flamingo_raw_original = ""
# #                 tone_original_llm_extracted = "not generated"
# #                 tone_llm_fused_with_acoustics = "not generated"
# #                 llm_fused_raw = ""
# #                 final_tone = "not generated"

# #             speaker = "speaker1" if item["speaker_code"] in {"F", "M"} else "speaker_unknown"

# #             event = {
# #                 "type": "speech_emotion",
# #                 "dataset": "IEMOCAP",
# #                 "split": split,

# #                 "id": sample_id,
# #                 "index": idx,
# #                 "session": item["session"],
# #                 "dialogue_id": item["dialogue_id"],
# #                 "utterance_id": item["utt_id"],

# #                 "speaker": speaker,
# #                 "speaker_code": item["speaker_code"],

# #                 "utterance": item["utterance"],
# #                 "emotion": item["emotion"],
# #                 "valence": item["valence"],
# #                 "activation": item["activation"],
# #                 "dominance": item["dominance"],

# #                 "tone": final_tone,

# #                 "tone_trimmed_flamingo": tone_trimmed_flamingo,
# #                 "flamingo_raw_trimmed": flamingo_raw_trimmed,

# #                 "tone_original_flamingo_cleaned": tone_original_flamingo_cleaned,
# #                 "flamingo_raw_original": flamingo_raw_original,

# #                 "tone_original_llm_extracted": tone_original_llm_extracted,

# #                 "parselmouth_features": acoustic_features,
# #                 "parselmouth_acoustic_summary": acoustic_summary,

# #                 "tone_llm_fused_with_acoustics": tone_llm_fused_with_acoustics,
# #                 "llm_fused_raw": llm_fused_raw,

# #                 # final cleaned/cropped audio timeline
# #                 "start": 0.0,
# #                 "end": round(final_audio_duration, 3),
# #                 "speech_start_final_audio": 0.0,
# #                 "speech_end_final_audio": round(final_audio_duration, 3),
# #                 "speech_timestamps_final": final_speech_timestamps,

# #                 # original extracted source/window audio timeline
# #                 "window_audio_start": 0.0,
# #                 "window_audio_end": round(window_audio_duration, 3),
# #                 "speech_start_window_audio": span_start_window_audio,
# #                 "speech_end_window_audio": span_end_window_audio,

# #                 # full dialogue timeline
# #                 "window_start_in_dialogue": round(window_start_in_dialogue, 3),
# #                 "window_end_in_dialogue": round(window_end_in_dialogue, 3),
# #                 "speech_start_in_dialogue": span_start_dialogue,
# #                 "speech_end_in_dialogue": span_end_dialogue,

# #                 # raw annotation timestamps in full dialogue
# #                 "dialogue_start": round(item["start"], 3),
# #                 "dialogue_end": round(item["end"], 3),

# #                 # VAD/chunk selection audit in source/window-local time
# #                 "speech_timestamps_window_local": speech_timestamps_window_local,
# #                 "selected_chunk_intervals_window_local": selected_intervals,
# #                 "rejected_chunk_intervals_window_local": rejected_intervals,
# #                 "chunk_debug": chunk_debug,

# #                 # fast path / cross-talk audit
# #                 "used_annotation_fast_path": used_fast_path,
# #                 "annotation_overlap_records": annotation_overlap_records,
# #                 "cleaning_mode": cleaning_mode,
# #                 "cleaning_decision": cleaning_decision,
# #                 "selected_merged_source_intervals_window_local": final_source_intervals_window,

# #                 # verification audit
# #                 "cleaned_asr_text": verify["cleaned_asr_text"],
# #                 "cleaned_similarity": verify["cleaned_similarity"],
# #                 "cleaned_f1": verify["cleaned_f1"],
# #                 "cleaned_precision": verify["cleaned_precision"],
# #                 "cleaned_recall": verify["cleaned_recall"],
# #                 "cleaned_matched_tokens": verify["cleaned_matched_tokens"],

# #                 "final_audio_duration": round(final_audio_duration, 3),
# #                 "speech_duration_final": speech_content_duration,
# #                 "speech_ratio_final": round(final_speech_ratio, 3),

# #                 "cleaning_status": "safe_annotation_fastpath_or_hybrid_crosstalk_aware",

# #                 "dialogue_wav": str(dialogue_wav),
# #                 "window_audio_path": str(source_wav_path),
# #                 "trimmed_wav": str(final_audio_path),
# #                 "source_emoeval": item["source_emoeval"],
# #                 "transcription_file": item["transcription_file"],
# #             }

# #             # Main target text: timestamps relative to final cleaned/cropped audio.
# #             event["text"] = build_target_text(event, timestamp_mode="final_audio")

# #             # Alternative target text: timestamps relative to the source/window audio.
# #             # Useful for continuous crop and annotation fast path.
# #             if cleaning_mode in {"continuous_crop", "annotation_fast_path"}:
# #                 event["alternative_text_original_clip_timestamps"] = build_target_text(
# #                     event,
# #                     timestamp_mode="original_window_audio",
# #                 )
# #             else:
# #                 event["alternative_text_original_clip_timestamps"] = None

# #             record = {
# #                 "id": sample_id,
# #                 "dataset": "IEMOCAP",
# #                 "split": split,
# #                 "num_segments": len(final_speech_timestamps),

# #                 # main training audio
# #                 "audio_path": str(final_audio_path),

# #                 # source audio before final cleaning
# #                 "window_audio_path": str(source_wav_path),

# #                 # full source dialogue
# #                 "dialogue_wav": str(dialogue_wav),

# #                 "events": [event],

# #                 # Main target: final cleaned/cropped audio timestamps.
# #                 "target_text": event["text"],

# #                 # Alternative: source/window audio timestamps.
# #                 "alternative_target_text_original_clip": event["alternative_text_original_clip_timestamps"],

# #                 "instruction": (
# #                     "Describe the timestamped speech, vocal tone, "
# #                     "and affective event in the audio."
# #                 ),
# #             }

# #             f.write(json.dumps(record, ensure_ascii=False) + "\n")
# #             stats["num_written"] += 1

# #             if stats["num_written"] % 25 == 0:
# #                 print(f"[OK] Written {stats['num_written']} IEMOCAP records")

# #     print(f"Saved JSONL: {output_jsonl}")
# #     print(f"Saved window/source audio to: {output_window_audio_dir}")
# #     print(f"Saved cleaned speech audio to: {output_clean_dir}")
# #     print(f"Written: {stats['num_written']}")
# #     print(f"Annotation fast path: {stats['num_annotation_fast_path']}")
# #     print(f"Continuous crop: {stats['num_continuous_crop']}")
# #     print(f"Rebuilt chunks: {stats['num_rebuild_chunks']}")
# #     print(f"Missing dialogue wavs: {stats['num_missing_wav']}")
# #     print(f"Failed cuts/read failures: {stats['num_cut_failed']}")
# #     print(f"Skipped fast-path no speech: {stats['num_skipped_fast_path_no_speech']}")
# #     print(f"Skipped fast-path short/low-ratio: {stats['num_skipped_fast_path_short']}")
# #     print(f"Skipped no speech: {stats['num_skipped_no_speech']}")
# #     print(f"Skipped no selected chunks: {stats['num_skipped_no_selected_chunks']}")
# #     print(f"Skipped cross-talk: {stats['num_skipped_crosstalk']}")
# #     print(f"Skipped verification failed: {stats['num_skipped_verification_failed']}")
# #     print(f"Skipped low final speech ratio: {stats['num_skipped_low_speech_ratio']}")
# #     print(f"Skipped final audio < {min_total_audio_sec:.2f}s: {stats['num_skipped_low_final_audio']}")


# # if __name__ == "__main__":
# #     build_iemocap_utterance_audio(
# #         iemocap_root=Path("./IEMOCAP/IEMOCAP_full_release"),
# #         output_root=Path("./iemocap_final"),
# #         split="all",
# #         sr=16000,

# #         allowed_emotions=None,
# #         max_samples=None,
# #         skip_bad_emotions=True,

# #         # Safest fast path:
# #         # If the annotation has zero opposite-speaker overlap,
# #         # cut annotation segment and run VAD quality check only.
# #         use_annotation_fast_path=True,
# #         annotation_fast_path_overlap_sec=0.001,
# #         fast_path_min_speech_sec=0.50,
# #         fast_path_min_speech_ratio=0.08,

# #         # Expanded search window for overlap cases
# #         window_pad_sec=0.30,

# #         # VAD
# #         vad_threshold=0.25,
# #         min_speech_duration_ms=100,
# #         speech_pad_ms=100,

# #         # Whisper only used for non-fast-path samples
# #         whisper_model_name="large-v3",
# #         min_chunk_sec=0.25,
# #         min_chunk_precision=0.75,
# #         min_chunk_substring_similarity=0.60,

# #         # Cross-talk detection for non-fast-path samples
# #         inner_crosstalk_sec_threshold=0.30,
# #         annotation_overlap_sec_threshold=0.10,
# #         non_speech_min_gap_sec=0.08,

# #         # Recommended for high-quality affective data
# #         # middle_crosstalk_policy="skip",
# #         # Alternative:
# #         middle_crosstalk_policy="rebuild_chunks",

# #         # Continuous crop parameters
# #         continuous_left_pad_sec=0.04,
# #         continuous_right_pad_sec=0.06,

# #         # Used only if middle_crosstalk_policy="rebuild_chunks"
# #         chunk_merge_gap_sec=0.08,
# #         chunk_silence_between_segments_sec=0.01,

# #         # Verify cleaned audio for non-fast-path samples
# #         min_final_similarity=0.65,
# #         min_final_f1=0.45,

# #         # Filtering
# #         min_total_audio_sec=0.50,
# #         min_speech_ratio=0.08,

# #         # Tone models
# #         use_flamingo=True,
# #         flamingo_model_id="nvidia/audio-flamingo-next-think-hf",

# #         use_tone_extractor_llm=False,
# #         tone_extractor_model_id="Qwen/Qwen2.5-14B-Instruct",

# #         overwrite_audio=False,
# #     )


# from pathlib import Path
# from collections import defaultdict
# import json
# import re
# import subprocess
# import math
# import difflib
# import tempfile

# import numpy as np
# import soundfile as sf
# import torch
# import parselmouth

# from transformers import AutoTokenizer, AutoModelForCausalLM


# # =========================
# # Generic helpers
# # =========================

# def make_safe_id(x: str) -> str:
#     x = str(x)
#     x = Path(x).stem
#     x = re.sub(r"[^a-zA-Z0-9_\-]+", "_", x)
#     return x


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


# # =========================
# # Text matching helpers
# # =========================

# def token_overlap_stats(chunk_text: str, target_text: str):
#     chunk_tokens = tokenize_text(chunk_text)
#     target_tokens = tokenize_text(target_text)

#     if len(chunk_tokens) == 0 or len(target_tokens) == 0:
#         return {
#             "chunk_tokens": chunk_tokens,
#             "target_tokens": target_tokens,
#             "matched_tokens": [],
#             "precision": 0.0,
#             "recall": 0.0,
#             "f1": 0.0,
#         }

#     chunk_set = set(chunk_tokens)
#     target_set = set(target_tokens)
#     matched = sorted(chunk_set.intersection(target_set))

#     precision = len(matched) / max(1, len(chunk_set))
#     recall = len(matched) / max(1, len(target_set))
#     f1 = 0.0 if (precision + recall) == 0 else 2 * precision * recall / (precision + recall)

#     return {
#         "chunk_tokens": chunk_tokens,
#         "target_tokens": target_tokens,
#         "matched_tokens": matched,
#         "precision": round(precision, 4),
#         "recall": round(recall, 4),
#         "f1": round(f1, 4),
#     }


# def sequence_similarity(a: str, b: str):
#     a = normalize_text(a)
#     b = normalize_text(b)
#     if not a or not b:
#         return 0.0
#     return round(difflib.SequenceMatcher(None, a, b).ratio(), 4)


# def best_substring_similarity(chunk_text: str, target_text: str, max_window_extra_tokens: int = 3):
#     chunk_tokens = tokenize_text(chunk_text)
#     target_tokens = tokenize_text(target_text)

#     if len(chunk_tokens) == 0 or len(target_tokens) == 0:
#         return {
#             "best_similarity": 0.0,
#             "best_substring": "",
#         }

#     chunk_len = len(chunk_tokens)
#     min_len = max(1, chunk_len - max_window_extra_tokens)
#     max_len = min(len(target_tokens), chunk_len + max_window_extra_tokens)

#     best_sim = 0.0
#     best_sub = ""

#     for L in range(min_len, max_len + 1):
#         for i in range(0, len(target_tokens) - L + 1):
#             sub = " ".join(target_tokens[i:i + L])
#             sim = sequence_similarity(" ".join(chunk_tokens), sub)
#             if sim > best_sim:
#                 best_sim = sim
#                 best_sub = sub

#     return {
#         "best_similarity": round(best_sim, 4),
#         "best_substring": best_sub,
#     }


# # =========================
# # IEMOCAP parsing
# # =========================

# def parse_iemocap_emoeval_file(path: Path):
#     items = []

#     pattern = re.compile(
#         r"^\[(?P<start>[\d.]+)\s*-\s*(?P<end>[\d.]+)\]\s*"
#         r"(?P<utt_id>\S+)\s+"
#         r"(?P<emotion>\S+)\s+"
#         r"\[(?P<valence>[-\d.]+),\s*(?P<activation>[-\d.]+),\s*(?P<dominance>[-\d.]+)\]"
#     )

#     with path.open("r", encoding="utf-8", errors="ignore") as f:
#         for line in f:
#             line = line.strip()
#             m = pattern.match(line)
#             if not m:
#                 continue

#             d = m.groupdict()
#             utt_id = d["utt_id"]

#             dialogue_id = "_".join(utt_id.split("_")[:-1])
#             speaker_code = utt_id.split("_")[-1][0] if "_" in utt_id else None

#             items.append({
#                 "utt_id": utt_id,
#                 "dialogue_id": dialogue_id,
#                 "speaker_code": speaker_code,
#                 "start": float(d["start"]),
#                 "end": float(d["end"]),
#                 "emotion": d["emotion"],
#                 "valence": float(d["valence"]),
#                 "activation": float(d["activation"]),
#                 "dominance": float(d["dominance"]),
#                 "source_emoeval": str(path),
#             })

#     return items


# def parse_iemocap_transcription_file(path: Path):
#     trans = {}

#     if not path.exists():
#         return trans

#     pattern = re.compile(r"^(?P<utt_id>\S+)\s+\[[^\]]+\]\s*:\s*(?P<text>.*)$")

#     with path.open("r", encoding="utf-8", errors="ignore") as f:
#         for line in f:
#             line = line.strip()
#             m = pattern.match(line)
#             if m:
#                 trans[m.group("utt_id")] = m.group("text").strip()

#     return trans


# def collect_iemocap_items(iemocap_root: Path):
#     all_items = []

#     for session_dir in sorted(iemocap_root.glob("Session*")):
#         session = session_dir.name

#         emoeval_dir = session_dir / "dialog" / "EmoEvaluation"
#         trans_dir = session_dir / "dialog" / "transcriptions"
#         wav_dir = session_dir / "dialog" / "wav"

#         if not emoeval_dir.exists():
#             print(f"[WARN] Missing EmoEvaluation dir: {emoeval_dir}")
#             continue

#         for emoeval_file in sorted(emoeval_dir.glob("*.txt")):
#             dialogue_id = emoeval_file.stem
#             wav_path = wav_dir / f"{dialogue_id}.wav"
#             trans_path = trans_dir / f"{dialogue_id}.txt"

#             trans = parse_iemocap_transcription_file(trans_path)
#             items = parse_iemocap_emoeval_file(emoeval_file)

#             for item in items:
#                 item["session"] = session
#                 item["dialogue_wav"] = str(wav_path)
#                 item["transcription_file"] = str(trans_path)
#                 item["utterance"] = trans.get(item["utt_id"], "")

#             all_items.extend(items)

#     return all_items


# def build_dialogue_annotation_index(items):
#     index = defaultdict(list)

#     for item in items:
#         key = (item["session"], item["dialogue_id"])
#         index[key].append({
#             "utt_id": item["utt_id"],
#             "speaker_code": item["speaker_code"],
#             "start": safe_float(item["start"]),
#             "end": safe_float(item["end"]),
#             "emotion": item["emotion"],
#             "utterance": item.get("utterance", ""),
#         })

#     for key in index:
#         index[key] = sorted(index[key], key=lambda x: x["start"])

#     return dict(index)


# # =========================
# # Audio extraction / loading
# # =========================

# def cut_wav_segment(
#     source_wav: Path,
#     out_wav: Path,
#     start_sec: float,
#     end_sec: float,
#     sr: int = 16000,
#     overwrite: bool = False,
# ):
#     out_wav.parent.mkdir(parents=True, exist_ok=True)

#     if out_wav.exists() and not overwrite:
#         return True

#     cmd = [
#         "ffmpeg", "-y",
#         "-i", str(source_wav),
#         "-ss", f"{start_sec:.3f}",
#         "-to", f"{end_sec:.3f}",
#         "-ac", "1",
#         "-ar", str(sr),
#         str(out_wav),
#     ]

#     try:
#         subprocess.run(
#             cmd,
#             check=True,
#             stdout=subprocess.DEVNULL,
#             stderr=subprocess.DEVNULL,
#         )
#         return out_wav.exists()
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


# def write_temp_wav(y: np.ndarray, sr: int):
#     tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
#     tmp_path = Path(tmp.name)
#     tmp.close()
#     write_wav(tmp_path, y, sr)
#     return tmp_path


# # =========================
# # Silero VAD
# # =========================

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


# def get_speech_timestamps_silero(
#     wav_path: Path,
#     model,
#     get_speech_timestamps,
#     read_audio,
#     sr: int = 16000,
#     threshold: float = 0.25,
#     min_speech_duration_ms: int = 100,
#     speech_pad_ms: int = 100,
# ):
#     wav = read_audio(str(wav_path), sampling_rate=sr)

#     speech_timestamps = get_speech_timestamps(
#         wav,
#         model,
#         sampling_rate=sr,
#         threshold=threshold,
#         min_speech_duration_ms=min_speech_duration_ms,
#         speech_pad_ms=speech_pad_ms,
#     )

#     return [
#         {
#             "start": round(seg["start"] / sr, 3),
#             "end": round(seg["end"] / sr, 3),
#         }
#         for seg in speech_timestamps
#     ]


# def get_vad_quality(
#     wav_path: Path,
#     vad_model,
#     get_speech_timestamps,
#     read_audio,
#     sr: int,
#     vad_threshold: float,
#     min_speech_duration_ms: int,
#     speech_pad_ms: int,
# ):
#     speech_timestamps = get_speech_timestamps_silero(
#         wav_path=wav_path,
#         model=vad_model,
#         get_speech_timestamps=get_speech_timestamps,
#         read_audio=read_audio,
#         sr=sr,
#         threshold=vad_threshold,
#         min_speech_duration_ms=min_speech_duration_ms,
#         speech_pad_ms=speech_pad_ms,
#     )

#     y, loaded_sr = load_wav_mono(wav_path)
#     if loaded_sr != sr:
#         raise ValueError(f"Expected {sr} Hz but found {loaded_sr}")

#     duration = len(y) / sr
#     speech_duration = interval_duration(speech_timestamps)
#     speech_ratio = speech_duration / max(duration, 1e-6)

#     return {
#         "duration": round(duration, 3),
#         "speech_timestamps": speech_timestamps,
#         "speech_duration": round(speech_duration, 3),
#         "speech_ratio": round(speech_ratio, 3),
#     }


# # =========================
# # Whisper ASR
# # =========================

# def load_whisper_asr(model_name: str = "medium", device: str | None = None):
#     import whisper

#     if device is None:
#         device = "cuda" if torch.cuda.is_available() else "cpu"

#     return whisper.load_model(model_name, device=device)


# def transcribe_audio_whisper(wav_path: Path, whisper_model, language: str = "en"):
#     try:
#         result = whisper_model.transcribe(
#             str(wav_path),
#             language=language,
#             fp16=torch.cuda.is_available(),
#             verbose=False,
#         )
#         text = result.get("text", "")
#         return text.strip(), result
#     except Exception:
#         return "", {}


# def transcribe_chunk_array_with_whisper(y: np.ndarray, sr: int, whisper_model, language: str = "en"):
#     if y is None or len(y) == 0:
#         return "", {}

#     tmp_path = write_temp_wav(y, sr)
#     try:
#         return transcribe_audio_whisper(tmp_path, whisper_model=whisper_model, language=language)
#     finally:
#         if tmp_path.exists():
#             tmp_path.unlink()


# # =========================
# # Chunk selection
# # =========================

# def select_target_chunks(
#     y_full: np.ndarray,
#     sr: int,
#     speech_timestamps_window_local,
#     utterance_text: str,
#     whisper_model,
#     min_chunk_sec: float = 0.25,
#     min_chunk_precision: float = 0.60,
#     min_chunk_substring_similarity: float = 0.55,
# ):
#     selected = []
#     rejected = []
#     chunk_debug = []

#     for seg in speech_timestamps_window_local:
#         start = safe_float(seg["start"], 0.0)
#         end = safe_float(seg["end"], 0.0)
#         dur = end - start

#         s = max(0, int(round(start * sr)))
#         e = min(len(y_full), int(round(end * sr)))

#         if e <= s or dur < min_chunk_sec:
#             rec = {
#                 "start": round(start, 3),
#                 "end": round(end, 3),
#                 "duration": round(max(0.0, dur), 3),
#                 "asr_text": "",
#                 "label": "reject",
#                 "reason": "too_short",
#                 "precision": 0.0,
#                 "recall": 0.0,
#                 "f1": 0.0,
#                 "substring_similarity": 0.0,
#                 "matched_tokens": [],
#             }
#             rejected.append({"start": round(start, 3), "end": round(end, 3)})
#             chunk_debug.append(rec)
#             continue

#         chunk_y = y_full[s:e]
#         chunk_text, _ = transcribe_chunk_array_with_whisper(
#             chunk_y,
#             sr=sr,
#             whisper_model=whisper_model,
#             language="en",
#         )

#         overlap = token_overlap_stats(chunk_text, utterance_text)
#         substring = best_substring_similarity(chunk_text, utterance_text)

#         keep = (
#             overlap["precision"] >= min_chunk_precision
#             or substring["best_similarity"] >= min_chunk_substring_similarity
#         )

#         rec = {
#             "start": round(start, 3),
#             "end": round(end, 3),
#             "duration": round(dur, 3),
#             "asr_text": chunk_text,
#             "label": "keep" if keep else "reject",
#             "reason": "text_match" if keep else "low_text_match",
#             "precision": overlap["precision"],
#             "recall": overlap["recall"],
#             "f1": overlap["f1"],
#             "substring_similarity": substring["best_similarity"],
#             "best_substring": substring["best_substring"],
#             "matched_tokens": overlap["matched_tokens"],
#         }
#         chunk_debug.append(rec)

#         if keep:
#             selected.append({
#                 "start": round(start, 3),
#                 "end": round(end, 3),
#             })
#         else:
#             rejected.append({
#                 "start": round(start, 3),
#                 "end": round(end, 3),
#             })

#     return selected, rejected, chunk_debug


# def get_asr_text_for_rejected_interval(rejected_interval, chunk_debug):
#     r_start = round(safe_float(rejected_interval["start"]), 3)
#     r_end = round(safe_float(rejected_interval["end"]), 3)

#     for rec in chunk_debug:
#         if rec.get("label") != "reject":
#             continue

#         c_start = round(safe_float(rec.get("start")), 3)
#         c_end = round(safe_float(rec.get("end")), 3)

#         if abs(c_start - r_start) <= 0.005 and abs(c_end - r_end) <= 0.005:
#             return rec.get("asr_text", "")

#     return ""


# # =========================
# # Acoustic helpers
# # =========================

# def extract_interval_acoustic_features(
#     y_full: np.ndarray,
#     sr: int,
#     start_sec: float,
#     end_sec: float,
#     frame_sec: float = 0.05,
#     hop_sec: float = 0.025,
# ):
#     start_sec = max(0.0, safe_float(start_sec, 0.0))
#     end_sec = max(0.0, safe_float(end_sec, 0.0))

#     s = max(0, int(round(start_sec * sr)))
#     e = min(len(y_full), int(round(end_sec * sr)))

#     if e <= s:
#         return {
#             "duration": 0.0,
#             "rms_db": -120.0,
#             "peak_db": -120.0,
#             "zcr": 0.0,
#             "frame_rms_mean_db": -120.0,
#             "frame_rms_std_db": 0.0,
#             "frame_rms_range_db": 0.0,
#             "voiced_ratio": 0.0,
#             "pitch_mean_hz": 0.0,
#             "pitch_std_hz": 0.0,
#             "energy_valid": False,
#         }

#     y = y_full[s:e].astype(np.float32)
#     duration = len(y) / sr

#     rms = float(np.sqrt(np.mean(np.square(y)) + 1e-12))
#     peak = float(np.max(np.abs(y)) + 1e-12)

#     rms_db = amp_to_db(rms)
#     peak_db = amp_to_db(peak)

#     if len(y) > 1:
#         zcr = float(np.mean(np.abs(np.diff(np.signbit(y).astype(np.int32)))))
#     else:
#         zcr = 0.0

#     frame_len = max(1, int(round(frame_sec * sr)))
#     hop_len = max(1, int(round(hop_sec * sr)))

#     frame_rms_db_values = []
#     for start in range(0, max(1, len(y) - frame_len + 1), hop_len):
#         frame = y[start:start + frame_len]
#         if len(frame) == 0:
#             continue
#         frms = float(np.sqrt(np.mean(np.square(frame)) + 1e-12))
#         frame_rms_db_values.append(amp_to_db(frms))

#     if len(frame_rms_db_values) > 0:
#         frame_rms_db_values = np.array(frame_rms_db_values, dtype=np.float32)
#         frame_rms_mean_db = float(np.mean(frame_rms_db_values))
#         frame_rms_std_db = float(np.std(frame_rms_db_values))
#         frame_rms_range_db = float(np.max(frame_rms_db_values) - np.min(frame_rms_db_values))
#     else:
#         frame_rms_mean_db = rms_db
#         frame_rms_std_db = 0.0
#         frame_rms_range_db = 0.0

#     voiced_ratio = 0.0
#     pitch_mean_hz = 0.0
#     pitch_std_hz = 0.0

#     tmp_path = None
#     try:
#         tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
#         tmp_path = Path(tmp.name)
#         tmp.close()

#         sf.write(tmp_path, y, sr)
#         snd = parselmouth.Sound(str(tmp_path))
#         pitch = snd.to_pitch(pitch_floor=75.0, pitch_ceiling=500.0)
#         pitch_values = pitch.selected_array["frequency"]

#         if len(pitch_values) > 0:
#             voiced = pitch_values[pitch_values > 0]
#             voiced_ratio = float(len(voiced) / max(1, len(pitch_values)))
#             if len(voiced) > 0:
#                 pitch_mean_hz = float(np.mean(voiced))
#                 pitch_std_hz = float(np.std(voiced))

#     except Exception:
#         pass
#     finally:
#         if tmp_path is not None and tmp_path.exists():
#             tmp_path.unlink(missing_ok=True)

#     return {
#         "duration": round(duration, 3),
#         "rms_db": round(float(rms_db), 3),
#         "peak_db": round(float(peak_db), 3),
#         "zcr": round(float(zcr), 5),
#         "frame_rms_mean_db": round(float(frame_rms_mean_db), 3),
#         "frame_rms_std_db": round(float(frame_rms_std_db), 3),
#         "frame_rms_range_db": round(float(frame_rms_range_db), 3),
#         "voiced_ratio": round(float(voiced_ratio), 4),
#         "pitch_mean_hz": round(float(pitch_mean_hz), 3),
#         "pitch_std_hz": round(float(pitch_std_hz), 3),
#         "energy_valid": True,
#     }


# def find_vad_gaps_inside_span(speech_timestamps, span_start: float, span_end: float, min_gap_sec: float = 0.08):
#     speech = []
#     for seg in speech_timestamps:
#         s = max(span_start, safe_float(seg["start"], 0.0))
#         e = min(span_end, safe_float(seg["end"], 0.0))
#         if e > s:
#             speech.append({"start": s, "end": e})

#     speech = merge_intervals(speech, gap_sec=0.01)

#     gaps = []
#     cursor = span_start

#     for seg in speech:
#         if seg["start"] - cursor >= min_gap_sec:
#             gaps.append({
#                 "start": round(cursor, 3),
#                 "end": round(seg["start"], 3),
#             })
#         cursor = max(cursor, seg["end"])

#     if span_end - cursor >= min_gap_sec:
#         gaps.append({
#             "start": round(cursor, 3),
#             "end": round(span_end, 3),
#         })

#     return gaps


# # =========================
# # Dialogue annotation cross-talk helpers
# # =========================

# def find_opposite_speaker_annotation_overlaps_in_dialogue(
#     item,
#     dialogue_annotation_index,
#     target_start_dialogue: float,
#     target_end_dialogue: float,
#     min_overlap_sec: float = 0.001,
# ):
#     key = (item["session"], item["dialogue_id"])
#     anns = dialogue_annotation_index.get(key, [])

#     target_utt_id = item["utt_id"]
#     target_speaker = item["speaker_code"]

#     overlaps = []

#     for ann in anns:
#         if ann["utt_id"] == target_utt_id:
#             continue

#         if ann["speaker_code"] == target_speaker:
#             continue

#         ov = interval_overlap(
#             target_start_dialogue,
#             target_end_dialogue,
#             ann["start"],
#             ann["end"],
#         )

#         if ov >= min_overlap_sec:
#             overlaps.append({
#                 "utt_id": ann["utt_id"],
#                 "speaker_code": ann["speaker_code"],
#                 "emotion": ann["emotion"],
#                 "utterance": ann.get("utterance", ""),
#                 "annotation_start_dialogue": round(ann["start"], 3),
#                 "annotation_end_dialogue": round(ann["end"], 3),
#                 "overlap_start_dialogue": round(max(target_start_dialogue, ann["start"]), 3),
#                 "overlap_end_dialogue": round(min(target_end_dialogue, ann["end"]), 3),
#                 "overlap_sec": round(ov, 3),
#             })

#     return sorted(overlaps, key=lambda x: x["overlap_start_dialogue"])


# def has_opposite_speaker_annotation_overlap_in_dialogue(
#     item,
#     dialogue_annotation_index,
#     min_overlap_sec: float = 0.05,
# ):
#     overlaps = find_opposite_speaker_annotation_overlaps_in_dialogue(
#         item=item,
#         dialogue_annotation_index=dialogue_annotation_index,
#         target_start_dialogue=safe_float(item["start"]),
#         target_end_dialogue=safe_float(item["end"]),
#         min_overlap_sec=min_overlap_sec,
#     )
#     return len(overlaps) > 0, overlaps


# def find_other_speaker_annotation_overlaps_in_window(
#     item,
#     dialogue_annotation_index,
#     span_start_window: float,
#     span_end_window: float,
#     window_start_in_dialogue: float,
#     min_overlap_sec: float = 0.20,
# ):
#     span_start_dialogue = window_start_in_dialogue + span_start_window
#     span_end_dialogue = window_start_in_dialogue + span_end_window

#     overlaps_dialogue = find_opposite_speaker_annotation_overlaps_in_dialogue(
#         item=item,
#         dialogue_annotation_index=dialogue_annotation_index,
#         target_start_dialogue=span_start_dialogue,
#         target_end_dialogue=span_end_dialogue,
#         min_overlap_sec=min_overlap_sec,
#     )

#     converted = []
#     for ov in overlaps_dialogue:
#         converted.append({
#             **ov,
#             "annotation_start_window": round(ov["annotation_start_dialogue"] - window_start_in_dialogue, 3),
#             "annotation_end_window": round(ov["annotation_end_dialogue"] - window_start_in_dialogue, 3),
#             "overlap_start_window": round(ov["overlap_start_dialogue"] - window_start_in_dialogue, 3),
#             "overlap_end_window": round(ov["overlap_end_dialogue"] - window_start_in_dialogue, 3),
#         })

#     return converted


# def trim_crop_boundaries_against_other_speaker_annotations(
#     item,
#     dialogue_annotation_index,
#     crop_start_dialogue: float,
#     crop_end_dialogue: float,
#     min_boundary_overlap_sec: float = 0.02,
#     boundary_guard_sec: float = 0.02,
# ):
#     """
#     Removes opposite-speaker overlap only at the crop boundaries.

#     This allows small padding, but trims the padding away if it includes a previous/next speaker.
#     It does not try to repair middle cross-talk.
#     """
#     key = (item["session"], item["dialogue_id"])
#     anns = dialogue_annotation_index.get(key, [])

#     target_utt_id = item["utt_id"]
#     target_speaker = item["speaker_code"]

#     new_start = crop_start_dialogue
#     new_end = crop_end_dialogue
#     actions = []

#     for ann in anns:
#         if ann["utt_id"] == target_utt_id:
#             continue

#         if ann["speaker_code"] == target_speaker:
#             continue

#         other_start = safe_float(ann["start"])
#         other_end = safe_float(ann["end"])

#         overlap = interval_overlap(new_start, new_end, other_start, other_end)
#         if overlap < min_boundary_overlap_sec:
#             continue

#         left_boundary_case = other_start <= new_start < other_end
#         right_boundary_case = other_start < new_end <= other_end

#         if left_boundary_case:
#             old_start = new_start
#             new_start = max(new_start, other_end + boundary_guard_sec)
#             actions.append({
#                 "type": "trim_left_boundary_overlap",
#                 "other_utt_id": ann["utt_id"],
#                 "other_speaker_code": ann["speaker_code"],
#                 "old_start": round(old_start, 3),
#                 "new_start": round(new_start, 3),
#                 "other_start": round(other_start, 3),
#                 "other_end": round(other_end, 3),
#                 "overlap_sec": round(overlap, 3),
#             })

#         elif right_boundary_case:
#             old_end = new_end
#             new_end = min(new_end, other_start - boundary_guard_sec)
#             actions.append({
#                 "type": "trim_right_boundary_overlap",
#                 "other_utt_id": ann["utt_id"],
#                 "other_speaker_code": ann["speaker_code"],
#                 "old_end": round(old_end, 3),
#                 "new_end": round(new_end, 3),
#                 "other_start": round(other_start, 3),
#                 "other_end": round(other_end, 3),
#                 "overlap_sec": round(overlap, 3),
#             })

#     if new_end <= new_start:
#         return None, None, actions, False

#     return round(new_start, 3), round(new_end, 3), actions, True


# # =========================
# # Hybrid cross-talk decision
# # =========================

# def decide_iemocap_hybrid_cleaning_mode(
#     y_full: np.ndarray,
#     sr: int,
#     item,
#     dialogue_annotation_index,
#     selected_intervals,
#     rejected_intervals,
#     speech_timestamps_window_local,
#     chunk_debug,
#     window_start_in_dialogue: float,
#     inner_crosstalk_sec_threshold: float = 0.50,
#     annotation_overlap_sec_threshold: float = 0.20,
#     non_speech_min_gap_sec: float = 0.08,
#     low_energy_rms_db: float = -35.0,
#     low_energy_peak_db: float = -25.0,
#     middle_crosstalk_policy: str = "skip",
# ):
#     if len(selected_intervals) == 0:
#         return "skip", {
#             "reason": "no_selected_intervals",
#             "classified_inner_intervals": [],
#             "annotation_crosstalk_intervals": [],
#             "asr_rejected_crosstalk_intervals": [],
#         }

#     selected_sorted = sorted(selected_intervals, key=lambda x: x["start"])
#     span_start = safe_float(selected_sorted[0]["start"])
#     span_end = safe_float(selected_sorted[-1]["end"])

#     if span_end <= span_start:
#         return "skip", {
#             "reason": "invalid_selected_span",
#             "classified_inner_intervals": [],
#             "annotation_crosstalk_intervals": [],
#             "asr_rejected_crosstalk_intervals": [],
#         }

#     classified = []

#     vad_gaps = find_vad_gaps_inside_span(
#         speech_timestamps=speech_timestamps_window_local,
#         span_start=span_start,
#         span_end=span_end,
#         min_gap_sec=non_speech_min_gap_sec,
#     )

#     for gap in vad_gaps:
#         feats = extract_interval_acoustic_features(
#             y_full=y_full,
#             sr=sr,
#             start_sec=gap["start"],
#             end_sec=gap["end"],
#         )

#         classified.append({
#             "start": gap["start"],
#             "end": gap["end"],
#             "duration": round(gap["end"] - gap["start"], 3),
#             "interval_kind": "vad_gap",
#             "class": "pause_or_silence",
#             "keep_in_continuous_crop": True,
#             "reason": "vad_gap_inside_target_span_preserved",
#             "features": feats,
#         })

#     asr_rejected_crosstalk = []

#     for rej in rejected_intervals:
#         r_start = safe_float(rej["start"])
#         r_end = safe_float(rej["end"])

#         inter_start = max(r_start, span_start)
#         inter_end = min(r_end, span_end)

#         if inter_end <= inter_start:
#             continue

#         dur = inter_end - inter_start

#         feats = extract_interval_acoustic_features(
#             y_full=y_full,
#             sr=sr,
#             start_sec=inter_start,
#             end_sec=inter_end,
#         )

#         asr_text = get_asr_text_for_rejected_interval(rej, chunk_debug)

#         is_low_energy = (
#             feats["rms_db"] <= low_energy_rms_db
#             and feats["peak_db"] <= low_energy_peak_db
#         )

#         if is_low_energy:
#             cls = "low_energy_rejected_vad"
#             keep = True
#             reason = "low_energy_rejected_chunk_preserved"
#         elif dur >= inner_crosstalk_sec_threshold:
#             cls = "middle_crosstalk_candidate"
#             keep = False
#             reason = "speech_like_rejected_chunk_inside_target_span"
#         else:
#             cls = "short_uncertain_rejected_vad"
#             keep = True
#             reason = "short_rejected_chunk_preserved"

#         rec = {
#             "start": round(inter_start, 3),
#             "end": round(inter_end, 3),
#             "duration": round(dur, 3),
#             "interval_kind": "rejected_vad",
#             "class": cls,
#             "keep_in_continuous_crop": keep,
#             "reason": reason,
#             "asr_text": asr_text,
#             "features": feats,
#             "original_rejected_interval": {
#                 "start": round(r_start, 3),
#                 "end": round(r_end, 3),
#             },
#         }

#         classified.append(rec)

#         if not keep and dur >= inner_crosstalk_sec_threshold:
#             asr_rejected_crosstalk.append(rec)

#     annotation_crosstalk = find_other_speaker_annotation_overlaps_in_window(
#         item=item,
#         dialogue_annotation_index=dialogue_annotation_index,
#         span_start_window=span_start,
#         span_end_window=span_end,
#         window_start_in_dialogue=window_start_in_dialogue,
#         min_overlap_sec=annotation_overlap_sec_threshold,
#     )

#     has_crosstalk = (
#         len(annotation_crosstalk) > 0
#         or len(asr_rejected_crosstalk) > 0
#     )

#     if not has_crosstalk:
#         mode = "continuous_crop"
#         reason = "no_middle_crosstalk_detected"
#     else:
#         if middle_crosstalk_policy == "rebuild_chunks":
#             mode = "rebuild_chunks"
#             reason = "middle_crosstalk_detected_rebuild_chunks"
#         else:
#             mode = "skip"
#             reason = "middle_crosstalk_detected_skip"

#     return mode, {
#         "reason": reason,
#         "target_span_start_window_audio": round(span_start, 3),
#         "target_span_end_window_audio": round(span_end, 3),
#         "inner_crosstalk_sec_threshold": inner_crosstalk_sec_threshold,
#         "annotation_overlap_sec_threshold": annotation_overlap_sec_threshold,
#         "middle_crosstalk_policy": middle_crosstalk_policy,
#         "classified_inner_intervals": sorted(classified, key=lambda x: x["start"]),
#         "annotation_crosstalk_intervals": annotation_crosstalk,
#         "asr_rejected_crosstalk_intervals": asr_rejected_crosstalk,
#     }


# # =========================
# # Cleaning audio builders
# # =========================

# def build_annotation_fast_path_audio(
#     dialogue_wav: Path,
#     out_wav_path: Path,
#     item,
#     dialogue_annotation_index,
#     sr: int = 16000,
#     overwrite: bool = False,
#     left_pad_sec: float = 0.05,
#     right_pad_sec: float = 0.08,
#     boundary_min_overlap_sec: float = 0.02,
#     boundary_guard_sec: float = 0.02,
# ):
#     try:
#         y_dialogue, dialogue_sr = load_wav_mono(dialogue_wav)
#         if dialogue_sr != sr:
#             raise ValueError(f"Expected {sr} Hz but found {dialogue_sr}")
#         dialogue_duration = len(y_dialogue) / sr
#     except Exception:
#         return None

#     crop_start_dialogue = max(0.0, safe_float(item["start"]) - left_pad_sec)
#     crop_end_dialogue = min(dialogue_duration, safe_float(item["end"]) + right_pad_sec)

#     if crop_end_dialogue <= crop_start_dialogue:
#         return None

#     crop_start_dialogue, crop_end_dialogue, boundary_trim_actions, ok_boundary = (
#         trim_crop_boundaries_against_other_speaker_annotations(
#             item=item,
#             dialogue_annotation_index=dialogue_annotation_index,
#             crop_start_dialogue=crop_start_dialogue,
#             crop_end_dialogue=crop_end_dialogue,
#             min_boundary_overlap_sec=boundary_min_overlap_sec,
#             boundary_guard_sec=boundary_guard_sec,
#         )
#     )

#     if not ok_boundary:
#         return None

#     ok = cut_wav_segment(
#         source_wav=dialogue_wav,
#         out_wav=out_wav_path,
#         start_sec=crop_start_dialogue,
#         end_sec=crop_end_dialogue,
#         sr=sr,
#         overwrite=overwrite,
#     )

#     if not ok:
#         return None

#     try:
#         y, loaded_sr = load_wav_mono(out_wav_path)
#         if loaded_sr != sr:
#             raise ValueError(f"Expected {sr} Hz but found {loaded_sr}")
#     except Exception:
#         return None

#     duration = len(y) / sr
#     if duration <= 0:
#         return None

#     target_start_final = max(0.0, safe_float(item["start"]) - crop_start_dialogue)
#     target_end_final = min(duration, safe_float(item["end"]) - crop_start_dialogue)

#     if target_end_final <= target_start_final:
#         return None

#     return {
#         "audio_path": str(out_wav_path),
#         "duration": round(duration, 3),

#         "crop_start_dialogue": round(crop_start_dialogue, 3),
#         "crop_end_dialogue": round(crop_end_dialogue, 3),

#         "target_start_final_audio": round(target_start_final, 3),
#         "target_end_final_audio": round(target_end_final, 3),

#         "span_start_window_audio": round(target_start_final, 3),
#         "span_end_window_audio": round(target_end_final, 3),

#         "speech_timestamps_final": [{
#             "start": round(target_start_final, 3),
#             "end": round(target_end_final, 3),
#             "source_start": round(target_start_final, 3),
#             "source_end": round(target_end_final, 3),
#         }],

#         "selected_merged_source_intervals": [{
#             "start": round(target_start_final, 3),
#             "end": round(target_end_final, 3),
#         }],

#         "boundary_trim_actions": boundary_trim_actions,
#         "cleaning_mode": "annotation_fast_path_boundary_trimmed",
#     }


# def crop_continuous_audio_from_selected_span(
#     y_full: np.ndarray,
#     sr: int,
#     selected_intervals,
#     out_wav_path: Path,
#     left_pad_sec: float = 0.05,
#     right_pad_sec: float = 0.08,
# ):
#     if len(selected_intervals) == 0:
#         return None

#     selected_intervals = sorted(selected_intervals, key=lambda x: x["start"])

#     span_start = max(0.0, selected_intervals[0]["start"] - left_pad_sec)
#     span_end = selected_intervals[-1]["end"] + right_pad_sec

#     audio_duration = len(y_full) / sr
#     span_end = min(audio_duration, span_end)

#     if span_end <= span_start:
#         return None

#     s = max(0, int(round(span_start * sr)))
#     e = min(len(y_full), int(round(span_end * sr)))

#     if e <= s:
#         return None

#     y_crop = y_full[s:e].astype(np.float32)
#     write_wav(out_wav_path, y_crop, sr)

#     speech_timestamps_final = []
#     for seg in selected_intervals:
#         inter_start = max(seg["start"], span_start)
#         inter_end = min(seg["end"], span_end)

#         if inter_end <= inter_start:
#             continue

#         speech_timestamps_final.append({
#             "start": round(inter_start - span_start, 3),
#             "end": round(inter_end - span_start, 3),
#             "source_start": round(inter_start, 3),
#             "source_end": round(inter_end, 3),
#         })

#     return {
#         "audio_path": str(out_wav_path),
#         "duration": round(len(y_crop) / sr, 3),

#         "span_start_window_audio": round(span_start, 3),
#         "span_end_window_audio": round(span_end, 3),

#         "target_start_final_audio": 0.0,
#         "target_end_final_audio": round(len(y_crop) / sr, 3),

#         "speech_timestamps_final": speech_timestamps_final,
#         "selected_merged_source_intervals": merge_intervals(selected_intervals, gap_sec=0.01),
#         "boundary_trim_actions": [],
#         "cleaning_mode": "continuous_crop",
#     }


# def rebuild_audio_from_selected_chunks(
#     y_full: np.ndarray,
#     sr: int,
#     selected_intervals,
#     out_wav_path: Path,
#     merge_gap_sec: float = 0.08,
#     silence_between_segments_sec: float = 0.08,
# ):
#     if len(selected_intervals) == 0:
#         return None

#     merged_intervals = merge_intervals(selected_intervals, gap_sec=merge_gap_sec)
#     silence = np.zeros(int(round(silence_between_segments_sec * sr)), dtype=np.float32)

#     chunks = []
#     final_timestamps = []
#     cursor = 0.0

#     for seg in merged_intervals:
#         s = max(0, int(round(seg["start"] * sr)))
#         e = min(len(y_full), int(round(seg["end"] * sr)))
#         if e <= s:
#             continue

#         chunk = y_full[s:e].astype(np.float32)
#         chunk_dur = len(chunk) / sr

#         if len(chunks) > 0 and len(silence) > 0:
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

#     if len(chunks) == 0:
#         return None

#     y_final = np.concatenate(chunks, axis=0)
#     write_wav(out_wav_path, y_final, sr)

#     return {
#         "audio_path": str(out_wav_path),
#         "duration": round(len(y_final) / sr, 3),

#         "span_start_window_audio": round(merged_intervals[0]["start"], 3),
#         "span_end_window_audio": round(merged_intervals[-1]["end"], 3),

#         "target_start_final_audio": 0.0,
#         "target_end_final_audio": round(len(y_final) / sr, 3),

#         "speech_timestamps_final": final_timestamps,
#         "selected_merged_source_intervals": merged_intervals,
#         "boundary_trim_actions": [],
#         "cleaning_mode": "rebuild_chunks",
#     }


# # =========================
# # Verification
# # =========================

# def verify_cleaned_audio_matches_utterance(
#     cleaned_wav_path: Path,
#     utterance_text: str,
#     whisper_model,
#     min_final_similarity: float = 0.55,
#     min_final_f1: float = 0.35,
# ):
#     cleaned_text, _ = transcribe_audio_whisper(
#         cleaned_wav_path,
#         whisper_model=whisper_model,
#         language="en",
#     )

#     overlap = token_overlap_stats(cleaned_text, utterance_text)
#     sim = sequence_similarity(cleaned_text, utterance_text)

#     ok = (sim >= min_final_similarity) or (overlap["f1"] >= min_final_f1)

#     return {
#         "ok": ok,
#         "cleaned_asr_text": cleaned_text,
#         "cleaned_similarity": sim,
#         "cleaned_f1": overlap["f1"],
#         "cleaned_precision": overlap["precision"],
#         "cleaned_recall": overlap["recall"],
#         "cleaned_matched_tokens": overlap["matched_tokens"],
#     }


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

#     pitch = snd.to_pitch(pitch_floor=pitch_floor, pitch_ceiling=pitch_ceiling)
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
#     else:
#         summary_parts.append("pitch could not be reliably estimated")

#     if intensity_mean > 0:
#         summary_parts.append(
#             f"average intensity {intensity_mean:.1f} dB with variation {intensity_std:.1f} dB"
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
#         "Describe only the main speaker's vocal tone and delivery. "
#         "Do not infer the emotion label. "
#         "Mention acoustic cues such as pitch, loudness, speaking rate, pauses, tension, "
#         "sighing, crying, shouting, whispering, breathiness, or uncertainty if audible. "
#         "Final answer after thinking must be one phrase in the format "
#         "[tone]: description."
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
#     model_id: str = "Qwen/Qwen2.5-14B-Instruct",
#     dtype=torch.bfloat16,
# ):
#     tokenizer = AutoTokenizer.from_pretrained(model_id)

#     model_llm = AutoModelForCausalLM.from_pretrained(
#         model_id,
#         torch_dtype=dtype,
#         device_map="cuda" if torch.cuda.is_available() else "auto",
#     ).eval()

#     return model_llm, tokenizer


# @torch.inference_mode()
# def extract_tone_with_llm(
#     text: str,
#     model_llm,
#     tokenizer,
#     max_new_tokens: int = 80,
# ):
#     prompt = f"""
# You are a tone extractor.
# Extract the vocal tone description from the text.
# Stay true to the text and do not infer any information that is not explicitly mentioned.
# Be concise but descriptive.
# Put the final output in the format [tone]: description.

# Input:
# {text}

# Output:
# """

#     messages = [{"role": "user", "content": prompt}]

#     formatted_prompt = tokenizer.apply_chat_template(
#         messages,
#         tokenize=False,
#         add_generation_prompt=True,
#     )

#     inputs = tokenizer(
#         formatted_prompt,
#         return_tensors="pt",
#     ).to(model_llm.device)

#     output = model_llm.generate(
#         **inputs,
#         max_new_tokens=max_new_tokens,
#         do_sample=False,
#     )

#     completion = output[:, inputs["input_ids"].shape[1]:]
#     decoded = tokenizer.decode(completion[0], skip_special_tokens=True)

#     tone = clean_tone_description(decoded)
#     if not tone.lower().startswith("[tone]"):
#         tone = f"[tone]: {tone}"
#     return tone


# @torch.inference_mode()
# def extract_tone_with_llm_and_acoustics(
#     flamingo_raw_text: str,
#     acoustic_summary: str,
#     acoustic_features: dict,
#     model_llm,
#     tokenizer,
#     max_new_tokens: int = 100,
# ):
#     prompt = f"""
# You are a tone extractor.

# Your task is to extract the speaker's vocal tone from:
# 1. a free-text audio description produced by another model
# 2. low-level acoustic features from Praat/parselmouth

# Rules:
# - Focus only on vocal delivery and prosody.
# - Do not infer or mention emotion labels.
# - Stay faithful to the evidence.
# - If the free-text model and acoustic features differ, prefer the overlap between them.
# - Mention cues like pitch, loudness, speaking rate, tension, breathiness, shakiness, noisiness, pauses, or instability only if supported.
# - Output only one concise phrase in the format: [tone]: description.

# Flamingo raw description:
# {flamingo_raw_text}

# Acoustic summary:
# {acoustic_summary}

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

#     inputs = tokenizer(
#         formatted_prompt,
#         return_tensors="pt",
#     ).to(model_llm.device)

#     output = model_llm.generate(
#         **inputs,
#         max_new_tokens=max_new_tokens,
#         do_sample=False,
#     )

#     completion = output[:, inputs["input_ids"].shape[1]:]
#     decoded = tokenizer.decode(completion[0], skip_special_tokens=True)

#     tone = clean_tone_description(decoded)
#     if not tone.lower().startswith("[tone]"):
#         tone = f"[tone]: {tone}"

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
# # Main IEMOCAP pipeline
# # =========================

# def build_iemocap_utterance_audio(
#     iemocap_root: Path,
#     output_root: Path,
#     split: str = "all",
#     sr: int = 16000,

#     allowed_emotions=None,
#     max_samples: int | None = None,
#     skip_bad_emotions: bool = True,

#     # Safe annotation fast path
#     use_annotation_fast_path: bool = True,
#     annotation_fast_path_overlap_sec: float = 0.05,
#     fast_path_min_speech_sec: float = 0.40,
#     fast_path_min_speech_ratio: float = 0.05,

#     # Small safety padding, then boundary-trim if it touches other speaker
#     fast_path_left_pad_sec: float = 0.05,
#     fast_path_right_pad_sec: float = 0.08,
#     boundary_min_overlap_sec: float = 0.02,
#     boundary_guard_sec: float = 0.02,

#     # Expanded search window around annotation for overlap cases
#     window_pad_sec: float = 0.45,

#     # VAD
#     vad_threshold: float = 0.22,
#     min_speech_duration_ms: int = 80,
#     speech_pad_ms: int = 180,

#     # chunk select
#     whisper_model_name: str = "medium",
#     min_chunk_sec: float = 0.20,
#     min_chunk_precision: float = 0.55,
#     min_chunk_substring_similarity: float = 0.50,

#     # hybrid cross-talk cleaning
#     inner_crosstalk_sec_threshold: float = 0.50,
#     annotation_overlap_sec_threshold: float = 0.20,
#     non_speech_min_gap_sec: float = 0.08,
#     middle_crosstalk_policy: str = "skip",  # "skip" or "rebuild_chunks"

#     continuous_left_pad_sec: float = 0.05,
#     continuous_right_pad_sec: float = 0.08,
#     chunk_merge_gap_sec: float = 0.08,
#     chunk_silence_between_segments_sec: float = 0.08,

#     # verify cleaned audio
#     min_final_similarity: float = 0.55,
#     min_final_f1: float = 0.35,

#     # filtering
#     min_total_audio_sec: float = 0.50,
#     min_speech_ratio: float = 0.05,

#     # tone models
#     use_flamingo: bool = True,
#     flamingo_model_id: str = "nvidia/audio-flamingo-next-think-hf",
#     use_tone_extractor_llm: bool = True,
#     tone_extractor_model_id: str = "Qwen/Qwen2.5-14B-Instruct",

#     overwrite_audio: bool = False,
# ):
#     output_window_audio_dir = output_root / "window_audio"
#     output_clean_dir = output_root / "hybrid_cleaned_speech"
#     output_jsonl = output_root / f"iemocap_{split}_boundary_trimmed_safe_fastpath.jsonl"

#     output_window_audio_dir.mkdir(parents=True, exist_ok=True)
#     output_clean_dir.mkdir(parents=True, exist_ok=True)

#     print("Collecting IEMOCAP items...")
#     all_items = collect_iemocap_items(iemocap_root)
#     dialogue_annotation_index = build_dialogue_annotation_index(all_items)

#     items = all_items

#     if skip_bad_emotions:
#         items = [x for x in items if not is_bad_emotion_label(x.get("emotion"))]

#     if allowed_emotions is not None:
#         allowed_emotions = {str(x).strip().lower() for x in allowed_emotions}
#         items = [x for x in items if str(x["emotion"]).strip().lower() in allowed_emotions]

#     items = sorted(items, key=lambda x: (x["session"], x["dialogue_id"], x["start"]))

#     if max_samples is not None:
#         items = items[:max_samples]

#     print(f"Collected IEMOCAP utterances: {len(items)}")
#     if len(items) == 0:
#         print("[WARN] No IEMOCAP items found.")
#         return

#     print("Loading Silero VAD...")
#     vad_model, get_speech_timestamps, read_audio = load_silero_vad()

#     print("Loading Whisper...")
#     whisper_model = load_whisper_asr(model_name=whisper_model_name)

#     if use_flamingo:
#         print("Loading Flamingo...")
#         flamingo_model, flamingo_processor = load_flamingo_next(
#             model_id=flamingo_model_id,
#         )
#     else:
#         flamingo_model, flamingo_processor = None, None

#     if use_tone_extractor_llm:
#         print("Loading tone extractor LLM...")
#         model_llm, tokenizer_llm = load_tone_extractor_llm(
#             model_id=tone_extractor_model_id,
#         )
#     else:
#         model_llm, tokenizer_llm = None, None

#     stats = {
#         "num_missing_wav": 0,
#         "num_cut_failed": 0,
#         "num_annotation_fast_path": 0,
#         "num_fast_path_boundary_trimmed": 0,
#         "num_skipped_fast_path_no_speech": 0,
#         "num_skipped_fast_path_short": 0,
#         "num_skipped_no_speech": 0,
#         "num_skipped_no_selected_chunks": 0,
#         "num_skipped_crosstalk": 0,
#         "num_skipped_verification_failed": 0,
#         "num_skipped_low_speech_ratio": 0,
#         "num_skipped_low_final_audio": 0,
#         "num_continuous_crop": 0,
#         "num_rebuild_chunks": 0,
#         "num_written": 0,
#     }

#     with output_jsonl.open("w", encoding="utf-8") as f:
#         for idx, item in enumerate(items):
#             sample_id = make_safe_id(item["utt_id"])
#             dialogue_wav = Path(item["dialogue_wav"])

#             if not dialogue_wav.exists():
#                 print(f"[SKIP] Missing dialogue wav: {dialogue_wav}")
#                 stats["num_missing_wav"] += 1
#                 continue

#             try:
#                 y_dialogue, dialogue_sr = load_wav_mono(dialogue_wav)
#                 if dialogue_sr != sr:
#                     raise ValueError(f"Expected {sr} Hz but found {dialogue_sr}")
#                 dialogue_duration = len(y_dialogue) / sr
#             except Exception as ex:
#                 print(f"[SKIP] Could not read dialogue wav {dialogue_wav}: {ex}")
#                 stats["num_cut_failed"] += 1
#                 continue

#             annotation_has_overlap, annotation_overlap_records = has_opposite_speaker_annotation_overlap_in_dialogue(
#                 item=item,
#                 dialogue_annotation_index=dialogue_annotation_index,
#                 min_overlap_sec=annotation_fast_path_overlap_sec,
#             )

#             used_fast_path = False

#             if use_annotation_fast_path and not annotation_has_overlap:
#                 fast_audio_path = output_clean_dir / f"{sample_id}_annotation_fast.wav"

#                 cleaned_build = build_annotation_fast_path_audio(
#                     dialogue_wav=dialogue_wav,
#                     out_wav_path=fast_audio_path,
#                     item=item,
#                     dialogue_annotation_index=dialogue_annotation_index,
#                     sr=sr,
#                     overwrite=overwrite_audio,
#                     left_pad_sec=fast_path_left_pad_sec,
#                     right_pad_sec=fast_path_right_pad_sec,
#                     boundary_min_overlap_sec=boundary_min_overlap_sec,
#                     boundary_guard_sec=boundary_guard_sec,
#                 )

#                 if cleaned_build is None:
#                     print(f"[SKIP] Failed annotation fast-path crop: {sample_id}")
#                     stats["num_cut_failed"] += 1
#                     continue

#                 try:
#                     vad_quality = get_vad_quality(
#                         wav_path=fast_audio_path,
#                         vad_model=vad_model,
#                         get_speech_timestamps=get_speech_timestamps,
#                         read_audio=read_audio,
#                         sr=sr,
#                         vad_threshold=vad_threshold,
#                         min_speech_duration_ms=min_speech_duration_ms,
#                         speech_pad_ms=speech_pad_ms,
#                     )
#                 except Exception as ex:
#                     print(f"[SKIP] Fast-path VAD failed for {sample_id}: {ex}")
#                     stats["num_skipped_fast_path_no_speech"] += 1
#                     continue

#                 if len(vad_quality["speech_timestamps"]) == 0:
#                     print(f"[SKIP] Fast-path no speech: {sample_id}")
#                     stats["num_skipped_fast_path_no_speech"] += 1
#                     continue

#                 if vad_quality["speech_duration"] < fast_path_min_speech_sec:
#                     print(f"[SKIP] Fast-path speech too short ({vad_quality['speech_duration']:.2f}s): {sample_id}")
#                     stats["num_skipped_fast_path_short"] += 1
#                     continue

#                 if vad_quality["speech_ratio"] < fast_path_min_speech_ratio:
#                     print(f"[SKIP] Fast-path low speech ratio ({vad_quality['speech_ratio']:.2f}): {sample_id}")
#                     stats["num_skipped_fast_path_short"] += 1
#                     continue

#                 if len(cleaned_build.get("boundary_trim_actions", [])) > 0:
#                     stats["num_fast_path_boundary_trimmed"] += 1

#                 used_fast_path = True
#                 stats["num_annotation_fast_path"] += 1

#                 final_audio_path = Path(cleaned_build["audio_path"])
#                 final_audio_duration = cleaned_build["duration"]
#                 final_speech_timestamps = cleaned_build["speech_timestamps_final"]
#                 final_source_intervals_window = cleaned_build["selected_merged_source_intervals"]

#                 cleaning_mode = cleaned_build["cleaning_mode"]
#                 cleaning_decision = {
#                     "reason": "no_opposite_speaker_annotation_overlap_and_vad_quality_passed",
#                     "annotation_fast_path_overlap_sec": annotation_fast_path_overlap_sec,
#                     "annotation_overlap_records": annotation_overlap_records,
#                     "fast_path_vad_quality": vad_quality,
#                     "boundary_trim_actions": cleaned_build.get("boundary_trim_actions", []),
#                     "target_annotation_start_dialogue": round(item["start"], 3),
#                     "target_annotation_end_dialogue": round(item["end"], 3),
#                 }

#                 source_wav_path = fast_audio_path
#                 window_audio_duration = final_audio_duration

#                 window_start_in_dialogue = cleaned_build["crop_start_dialogue"]
#                 window_end_in_dialogue = cleaned_build["crop_end_dialogue"]

#                 span_start_window_audio = cleaned_build["span_start_window_audio"]
#                 span_end_window_audio = cleaned_build["span_end_window_audio"]

#                 span_start_dialogue = round(item["start"], 3)
#                 span_end_dialogue = round(item["end"], 3)

#                 speech_timestamps_window_local = vad_quality["speech_timestamps"]
#                 selected_intervals = cleaned_build["selected_merged_source_intervals"]
#                 rejected_intervals = []
#                 chunk_debug = []

#                 verify = {
#                     "ok": True,
#                     "cleaned_asr_text": "",
#                     "cleaned_similarity": None,
#                     "cleaned_f1": None,
#                     "cleaned_precision": None,
#                     "cleaned_recall": None,
#                     "cleaned_matched_tokens": [],
#                 }

#             if not used_fast_path:
#                 window_start_in_dialogue = max(0.0, item["start"] - window_pad_sec)
#                 window_end_in_dialogue = min(dialogue_duration, item["end"] + window_pad_sec)

#                 if window_end_in_dialogue <= window_start_in_dialogue:
#                     print(f"[SKIP] Invalid expanded window: {sample_id}")
#                     stats["num_cut_failed"] += 1
#                     continue

#                 source_wav_path = output_window_audio_dir / f"{sample_id}.wav"
#                 cleaned_wav_path = output_clean_dir / f"{sample_id}_hybrid.wav"

#                 ok = cut_wav_segment(
#                     source_wav=dialogue_wav,
#                     out_wav=source_wav_path,
#                     start_sec=window_start_in_dialogue,
#                     end_sec=window_end_in_dialogue,
#                     sr=sr,
#                     overwrite=overwrite_audio,
#                 )

#                 if not ok:
#                     print(f"[SKIP] Failed to cut expanded utterance window: {sample_id}")
#                     stats["num_cut_failed"] += 1
#                     continue

#                 try:
#                     y_full, loaded_sr = load_wav_mono(source_wav_path)
#                     if loaded_sr != sr:
#                         raise ValueError(f"Expected {sr} Hz but found {loaded_sr}")
#                 except Exception as ex:
#                     print(f"[SKIP] Could not read window wav {source_wav_path}: {ex}")
#                     stats["num_cut_failed"] += 1
#                     continue

#                 window_audio_duration = len(y_full) / sr
#                 if window_audio_duration <= 0:
#                     print(f"[SKIP] Empty window audio: {sample_id}")
#                     stats["num_cut_failed"] += 1
#                     continue

#                 speech_timestamps_window_local = get_speech_timestamps_silero(
#                     wav_path=source_wav_path,
#                     model=vad_model,
#                     get_speech_timestamps=get_speech_timestamps,
#                     read_audio=read_audio,
#                     sr=sr,
#                     threshold=vad_threshold,
#                     min_speech_duration_ms=min_speech_duration_ms,
#                     speech_pad_ms=speech_pad_ms,
#                 )

#                 if len(speech_timestamps_window_local) == 0:
#                     print(f"[SKIP] No speech detected: {sample_id}")
#                     stats["num_skipped_no_speech"] += 1
#                     continue

#                 selected_intervals, rejected_intervals, chunk_debug = select_target_chunks(
#                     y_full=y_full,
#                     sr=sr,
#                     speech_timestamps_window_local=speech_timestamps_window_local,
#                     utterance_text=item["utterance"],
#                     whisper_model=whisper_model,
#                     min_chunk_sec=min_chunk_sec,
#                     min_chunk_precision=min_chunk_precision,
#                     min_chunk_substring_similarity=min_chunk_substring_similarity,
#                 )

#                 if len(selected_intervals) == 0:
#                     print(f"[SKIP] No selected chunks after text matching: {sample_id}")
#                     stats["num_skipped_no_selected_chunks"] += 1
#                     continue

#                 cleaning_mode, cleaning_decision = decide_iemocap_hybrid_cleaning_mode(
#                     y_full=y_full,
#                     sr=sr,
#                     item=item,
#                     dialogue_annotation_index=dialogue_annotation_index,
#                     selected_intervals=selected_intervals,
#                     rejected_intervals=rejected_intervals,
#                     speech_timestamps_window_local=speech_timestamps_window_local,
#                     chunk_debug=chunk_debug,
#                     window_start_in_dialogue=window_start_in_dialogue,
#                     inner_crosstalk_sec_threshold=inner_crosstalk_sec_threshold,
#                     annotation_overlap_sec_threshold=annotation_overlap_sec_threshold,
#                     non_speech_min_gap_sec=non_speech_min_gap_sec,
#                     middle_crosstalk_policy=middle_crosstalk_policy,
#                 )

#                 if cleaning_mode == "continuous_crop":
#                     cleaned_build = crop_continuous_audio_from_selected_span(
#                         y_full=y_full,
#                         sr=sr,
#                         selected_intervals=selected_intervals,
#                         out_wav_path=cleaned_wav_path,
#                         left_pad_sec=continuous_left_pad_sec,
#                         right_pad_sec=continuous_right_pad_sec,
#                     )
#                     stats["num_continuous_crop"] += 1

#                 elif cleaning_mode == "rebuild_chunks":
#                     cleaned_build = rebuild_audio_from_selected_chunks(
#                         y_full=y_full,
#                         sr=sr,
#                         selected_intervals=selected_intervals,
#                         out_wav_path=cleaned_wav_path,
#                         merge_gap_sec=chunk_merge_gap_sec,
#                         silence_between_segments_sec=chunk_silence_between_segments_sec,
#                     )
#                     stats["num_rebuild_chunks"] += 1

#                 elif cleaning_mode == "skip":
#                     print(f"[SKIP] Cross-talk detected: {sample_id}")
#                     stats["num_skipped_crosstalk"] += 1
#                     continue

#                 else:
#                     cleaned_build = None

#                 if cleaned_build is None:
#                     print(f"[SKIP] Failed hybrid cleaning audio: {sample_id}")
#                     stats["num_cut_failed"] += 1
#                     continue

#                 verify = verify_cleaned_audio_matches_utterance(
#                     cleaned_wav_path=Path(cleaned_build["audio_path"]),
#                     utterance_text=item["utterance"],
#                     whisper_model=whisper_model,
#                     min_final_similarity=min_final_similarity,
#                     min_final_f1=min_final_f1,
#                 )

#                 if not verify["ok"]:
#                     print(f"[SKIP] Cleaned audio does not match utterance well enough: {sample_id}")
#                     stats["num_skipped_verification_failed"] += 1
#                     continue

#                 final_audio_path = Path(cleaned_build["audio_path"])
#                 final_audio_duration = cleaned_build["duration"]
#                 final_speech_timestamps = cleaned_build["speech_timestamps_final"]
#                 final_source_intervals_window = cleaned_build["selected_merged_source_intervals"]

#                 span_start_window_audio = cleaned_build["span_start_window_audio"]
#                 span_end_window_audio = cleaned_build["span_end_window_audio"]

#                 span_start_dialogue = round(window_start_in_dialogue + span_start_window_audio, 3)
#                 span_end_dialogue = round(window_start_in_dialogue + span_end_window_audio, 3)

#             speech_content_duration = interval_duration([
#                 {
#                     "start": x["source_start"],
#                     "end": x["source_end"],
#                 }
#                 for x in final_speech_timestamps
#             ])

#             final_speech_ratio = final_audio_duration / max(window_audio_duration, 1e-6)

#             if final_audio_duration < min_total_audio_sec:
#                 print(f"[SKIP] Final audio too short ({final_audio_duration:.2f}s): {sample_id}")
#                 stats["num_skipped_low_final_audio"] += 1
#                 continue

#             if final_speech_ratio < min_speech_ratio:
#                 print(f"[SKIP] Low final speech ratio ({final_speech_ratio:.2f}): {sample_id}")
#                 stats["num_skipped_low_speech_ratio"] += 1
#                 continue

#             try:
#                 acoustic_features, acoustic_summary = extract_parselmouth_features(final_audio_path)
#             except Exception as ex:
#                 print(f"[WARN] Parselmouth feature extraction failed for {sample_id}: {ex}")
#                 acoustic_features = {}
#                 acoustic_summary = "acoustic features unavailable"

#             if use_flamingo:
#                 try:
#                     tone_trimmed_flamingo, flamingo_raw_trimmed = generate_flamingo_tone(
#                         audio_path=final_audio_path,
#                         model=flamingo_model,
#                         processor=flamingo_processor,
#                     )
#                 except Exception as ex:
#                     print(f"[WARN] Flamingo final-audio failed for {sample_id}: {ex}")
#                     tone_trimmed_flamingo = "unclear vocal tone"
#                     flamingo_raw_trimmed = ""

#                 try:
#                     tone_original_flamingo_cleaned, flamingo_raw_original = generate_flamingo_tone(
#                         audio_path=source_wav_path,
#                         model=flamingo_model,
#                         processor=flamingo_processor,
#                     )
#                 except Exception as ex:
#                     print(f"[WARN] Flamingo source/window-audio failed for {sample_id}: {ex}")
#                     tone_original_flamingo_cleaned = "unclear vocal tone"
#                     flamingo_raw_original = ""

#                 if use_tone_extractor_llm and flamingo_raw_trimmed.strip():
#                     try:
#                         tone_original_llm_extracted = extract_tone_with_llm(
#                             text=flamingo_raw_trimmed,
#                             model_llm=model_llm,
#                             tokenizer=tokenizer_llm,
#                         )
#                     except Exception as ex:
#                         print(f"[WARN] Tone extractor LLM failed for {sample_id}: {ex}")
#                         tone_original_llm_extracted = f"[tone]: {tone_trimmed_flamingo}"
#                 else:
#                     tone_original_llm_extracted = f"[tone]: {tone_trimmed_flamingo}"

#                 if use_tone_extractor_llm and flamingo_raw_trimmed.strip():
#                     try:
#                         tone_llm_fused_with_acoustics, llm_fused_raw = extract_tone_with_llm_and_acoustics(
#                             flamingo_raw_text=flamingo_raw_trimmed,
#                             acoustic_summary=acoustic_summary,
#                             acoustic_features=acoustic_features,
#                             model_llm=model_llm,
#                             tokenizer=tokenizer_llm,
#                         )
#                     except Exception as ex:
#                         print(f"[WARN] Acoustic-fused LLM failed for {sample_id}: {ex}")
#                         tone_llm_fused_with_acoustics = tone_original_llm_extracted
#                         llm_fused_raw = ""
#                 else:
#                     tone_llm_fused_with_acoustics = tone_original_llm_extracted
#                     llm_fused_raw = ""

#                 final_tone = tone_llm_fused_with_acoustics

#             else:
#                 tone_trimmed_flamingo = "not generated"
#                 flamingo_raw_trimmed = ""
#                 tone_original_flamingo_cleaned = "not generated"
#                 flamingo_raw_original = ""
#                 tone_original_llm_extracted = "not generated"
#                 tone_llm_fused_with_acoustics = "not generated"
#                 llm_fused_raw = ""
#                 final_tone = "not generated"

#             speaker = "speaker1" if item["speaker_code"] in {"F", "M"} else "speaker_unknown"

#             event = {
#                 "type": "speech_emotion",
#                 "dataset": "IEMOCAP",
#                 "split": split,

#                 "id": sample_id,
#                 "index": idx,
#                 "session": item["session"],
#                 "dialogue_id": item["dialogue_id"],
#                 "utterance_id": item["utt_id"],

#                 "speaker": speaker,
#                 "speaker_code": item["speaker_code"],

#                 "utterance": item["utterance"],
#                 "emotion": item["emotion"],
#                 "valence": item["valence"],
#                 "activation": item["activation"],
#                 "dominance": item["dominance"],

#                 "tone": final_tone,

#                 "tone_trimmed_flamingo": tone_trimmed_flamingo,
#                 "flamingo_raw_trimmed": flamingo_raw_trimmed,

#                 "tone_original_flamingo_cleaned": tone_original_flamingo_cleaned,
#                 "flamingo_raw_original": flamingo_raw_original,

#                 "tone_original_llm_extracted": tone_original_llm_extracted,

#                 "parselmouth_features": acoustic_features,
#                 "parselmouth_acoustic_summary": acoustic_summary,

#                 "tone_llm_fused_with_acoustics": tone_llm_fused_with_acoustics,
#                 "llm_fused_raw": llm_fused_raw,

#                 # final cleaned/cropped audio timeline
#                 "start": 0.0,
#                 "end": round(final_audio_duration, 3),
#                 "speech_start_final_audio": cleaned_build["target_start_final_audio"],
#                 "speech_end_final_audio": cleaned_build["target_end_final_audio"],
#                 "speech_timestamps_final": final_speech_timestamps,

#                 # source/window audio timeline
#                 "window_audio_start": 0.0,
#                 "window_audio_end": round(window_audio_duration, 3),
#                 "speech_start_window_audio": span_start_window_audio,
#                 "speech_end_window_audio": span_end_window_audio,

#                 # full dialogue timeline
#                 "window_start_in_dialogue": round(window_start_in_dialogue, 3),
#                 "window_end_in_dialogue": round(window_end_in_dialogue, 3),
#                 "speech_start_in_dialogue": span_start_dialogue,
#                 "speech_end_in_dialogue": span_end_dialogue,

#                 # raw annotation timestamps in full dialogue
#                 "dialogue_start": round(item["start"], 3),
#                 "dialogue_end": round(item["end"], 3),

#                 # VAD/chunk audit
#                 "speech_timestamps_window_local": speech_timestamps_window_local,
#                 "selected_chunk_intervals_window_local": selected_intervals,
#                 "rejected_chunk_intervals_window_local": rejected_intervals,
#                 "chunk_debug": chunk_debug,

#                 # fast path / cross-talk audit
#                 "used_annotation_fast_path": used_fast_path,
#                 "annotation_overlap_records": annotation_overlap_records,
#                 "boundary_trim_actions": cleaned_build.get("boundary_trim_actions", []),
#                 "cleaning_mode": cleaning_mode,
#                 "cleaning_decision": cleaning_decision,
#                 "selected_merged_source_intervals_window_local": final_source_intervals_window,

#                 # verification audit
#                 "cleaned_asr_text": verify["cleaned_asr_text"],
#                 "cleaned_similarity": verify["cleaned_similarity"],
#                 "cleaned_f1": verify["cleaned_f1"],
#                 "cleaned_precision": verify["cleaned_precision"],
#                 "cleaned_recall": verify["cleaned_recall"],
#                 "cleaned_matched_tokens": verify["cleaned_matched_tokens"],

#                 "final_audio_duration": round(final_audio_duration, 3),
#                 "speech_duration_final": speech_content_duration,
#                 "speech_ratio_final": round(final_speech_ratio, 3),

#                 "cleaning_status": "safe_fastpath_with_boundary_trim_or_hybrid_crosstalk_aware",

#                 "dialogue_wav": str(dialogue_wav),
#                 "window_audio_path": str(source_wav_path),
#                 "trimmed_wav": str(final_audio_path),
#                 "source_emoeval": item["source_emoeval"],
#                 "transcription_file": item["transcription_file"],
#             }

#             event["text"] = build_target_text(event, timestamp_mode="final_audio")

#             if cleaning_mode in {
#                 "continuous_crop",
#                 "annotation_fast_path_boundary_trimmed",
#             }:
#                 event["alternative_text_original_clip_timestamps"] = build_target_text(
#                     event,
#                     timestamp_mode="original_window_audio",
#                 )
#             else:
#                 event["alternative_text_original_clip_timestamps"] = None

#             record = {
#                 "id": sample_id,
#                 "dataset": "IEMOCAP",
#                 "split": split,
#                 "num_segments": len(final_speech_timestamps),

#                 "audio_path": str(final_audio_path),
#                 "window_audio_path": str(source_wav_path),
#                 "dialogue_wav": str(dialogue_wav),

#                 "events": [event],

#                 "target_text": event["text"],
#                 "alternative_target_text_original_clip": event["alternative_text_original_clip_timestamps"],

#                 "instruction": (
#                     "Describe the timestamped speech, vocal tone, "
#                     "and affective event in the audio."
#                 ),
#             }

#             f.write(json.dumps(record, ensure_ascii=False) + "\n")
#             stats["num_written"] += 1

#             if stats["num_written"] % 25 == 0:
#                 print(f"[OK] Written {stats['num_written']} IEMOCAP records")

#     print(f"Saved JSONL: {output_jsonl}")
#     print(f"Saved source/window audio to: {output_window_audio_dir}")
#     print(f"Saved cleaned speech audio to: {output_clean_dir}")
#     print(f"Written: {stats['num_written']}")
#     print(f"Annotation fast path: {stats['num_annotation_fast_path']}")
#     print(f"Fast-path boundary trimmed: {stats['num_fast_path_boundary_trimmed']}")
#     print(f"Continuous crop: {stats['num_continuous_crop']}")
#     print(f"Rebuilt chunks: {stats['num_rebuild_chunks']}")
#     print(f"Missing dialogue wavs: {stats['num_missing_wav']}")
#     print(f"Failed cuts/read failures: {stats['num_cut_failed']}")
#     print(f"Skipped fast-path no speech: {stats['num_skipped_fast_path_no_speech']}")
#     print(f"Skipped fast-path short/low-ratio: {stats['num_skipped_fast_path_short']}")
#     print(f"Skipped no speech: {stats['num_skipped_no_speech']}")
#     print(f"Skipped no selected chunks: {stats['num_skipped_no_selected_chunks']}")
#     print(f"Skipped cross-talk: {stats['num_skipped_crosstalk']}")
#     print(f"Skipped verification failed: {stats['num_skipped_verification_failed']}")
#     print(f"Skipped low final speech ratio: {stats['num_skipped_low_speech_ratio']}")
#     print(f"Skipped final audio < {min_total_audio_sec:.2f}s: {stats['num_skipped_low_final_audio']}")


# if __name__ == "__main__":
#     build_iemocap_utterance_audio(
#         iemocap_root=Path("./IEMOCAP/IEMOCAP_full_release"),
#         output_root=Path("./iemocap_boundary_trimmed_final"),
#         split="all",
#         sr=16000,

#         allowed_emotions=None,
#         max_samples=None,
#         skip_bad_emotions=True,

#         # Safe fast path:
#         # use fast path only if opposite-speaker annotation overlap is below 0.05 s.
#         use_annotation_fast_path=True,
#         annotation_fast_path_overlap_sec=0.05,
#         fast_path_min_speech_sec=0.40,
#         fast_path_min_speech_ratio=0.05,

#         # Small padding + boundary trim
#         fast_path_left_pad_sec=0.05,
#         fast_path_right_pad_sec=0.08,
#         boundary_min_overlap_sec=0.02,
#         boundary_guard_sec=0.02,

#         # Full pipeline for overlap cases
#         window_pad_sec=0.45,

#         # VAD
#         vad_threshold=0.22,
#         min_speech_duration_ms=80,
#         speech_pad_ms=90,

#         # Whisper chunk selection
#         whisper_model_name="large-v3",
#         min_chunk_sec=0.30,
#         min_chunk_precision=0.65,
#         min_chunk_substring_similarity=0.50,

#         # Cross-talk detection
#         inner_crosstalk_sec_threshold=0.50,
#         annotation_overlap_sec_threshold=0.20,
#         non_speech_min_gap_sec=0.08,
#         middle_crosstalk_policy="rebuild_chunks",

#         # Continuous crop
#         continuous_left_pad_sec=0.05,
#         continuous_right_pad_sec=0.08,

#         # Used only if middle_crosstalk_policy="rebuild_chunks"
#         chunk_merge_gap_sec=0.08,
#         chunk_silence_between_segments_sec=0.08,

#         # Verify non-fast-path cleaned audio
#         min_final_similarity=0.55,
#         min_final_f1=0.55,

#         # Filtering
#         min_total_audio_sec=0.50,
#         min_speech_ratio=0.05,

#         # Tone models
#         use_flamingo=True,
#         flamingo_model_id="nvidia/audio-flamingo-next-think-hf",

#         use_tone_extractor_llm=False,
#         tone_extractor_model_id="Qwen/Qwen2.5-14B-Instruct",

#         overwrite_audio=False,
#     )



from pathlib import Path
from collections import defaultdict
import json
import re
import subprocess
import math
import difflib
import tempfile

import numpy as np
import soundfile as sf
import torch
import parselmouth

from transformers import AutoTokenizer, AutoModelForCausalLM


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
# Text matching helpers
# =========================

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
    f1 = 0.0 if (precision + recall) == 0 else 2 * precision * recall / (precision + recall)

    return {
        "chunk_tokens": chunk_tokens,
        "target_tokens": target_tokens,
        "matched_tokens": matched,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
    }


def sequence_similarity(a: str, b: str):
    a = normalize_text(a)
    b = normalize_text(b)
    if not a or not b:
        return 0.0
    return round(difflib.SequenceMatcher(None, a, b).ratio(), 4)


def best_substring_similarity(chunk_text: str, target_text: str, max_window_extra_tokens: int = 3):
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
            sub = " ".join(target_tokens[i:i + L])
            sim = sequence_similarity(" ".join(chunk_tokens), sub)
            if sim > best_sim:
                best_sim = sim
                best_sub = sub

    return {
        "best_similarity": round(best_sim, 4),
        "best_substring": best_sub,
    }


def token_alignment_stats(asr_text: str, target_text: str):
    """
    Token-level alignment that explicitly counts insertions.

    This catches cases where the rebuilt audio contains:
        target utterance + extra other-speaker words
    which can still pass a loose F1/similarity check.
    """
    asr_tokens = tokenize_text(asr_text)
    target_tokens = tokenize_text(target_text)

    sm = difflib.SequenceMatcher(None, target_tokens, asr_tokens)

    inserted = []
    deleted = []
    replaced = []
    matched = []

    max_consecutive_insertions = 0
    current_consecutive_insertions = 0

    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            matched.extend(asr_tokens[j1:j2])
            current_consecutive_insertions = 0

        elif tag == "insert":
            ins = asr_tokens[j1:j2]
            inserted.extend(ins)
            current_consecutive_insertions += len(ins)
            max_consecutive_insertions = max(
                max_consecutive_insertions,
                current_consecutive_insertions,
            )

        elif tag == "delete":
            deleted.extend(target_tokens[i1:i2])
            current_consecutive_insertions = 0

        elif tag == "replace":
            tgt = target_tokens[i1:i2]
            hyp = asr_tokens[j1:j2]
            replaced.append({
                "target": tgt,
                "asr": hyp,
            })

            # If ASR replacement span is longer than target span, count the excess as insertion-like.
            extra = max(0, len(hyp) - len(tgt))
            if extra > 0:
                inserted.extend(hyp[-extra:])
                current_consecutive_insertions += extra
                max_consecutive_insertions = max(
                    max_consecutive_insertions,
                    current_consecutive_insertions,
                )
            else:
                current_consecutive_insertions = 0

    precision = len(matched) / max(1, len(asr_tokens))
    recall = len(matched) / max(1, len(target_tokens))
    f1 = 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)

    insertion_ratio_asr = len(inserted) / max(1, len(asr_tokens))
    insertion_ratio_target = len(inserted) / max(1, len(target_tokens))
    deletion_ratio_target = len(deleted) / max(1, len(target_tokens))

    return {
        "asr_tokens": asr_tokens,
        "target_tokens": target_tokens,
        "matched_tokens": matched,
        "inserted_tokens": inserted,
        "deleted_tokens": deleted,
        "replaced_spans": replaced,

        "num_asr_tokens": len(asr_tokens),
        "num_target_tokens": len(target_tokens),
        "num_matched_tokens": len(matched),
        "num_inserted_tokens": len(inserted),
        "num_deleted_tokens": len(deleted),
        "num_replaced_spans": len(replaced),

        "max_consecutive_insertions": max_consecutive_insertions,

        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),

        "insertion_ratio_asr": round(insertion_ratio_asr, 4),
        "insertion_ratio_target": round(insertion_ratio_target, 4),
        "deletion_ratio_target": round(deletion_ratio_target, 4),
    }


def passes_insertion_rejection(
    asr_text: str,
    target_text: str,
    max_inserted_tokens: int = 2,
    max_insertion_ratio_target: float = 0.25,
    max_consecutive_insertions: int = 2,
    min_recall: float = 0.55,
):
    stats = token_alignment_stats(asr_text, target_text)

    # For very short utterances, any extra phrase is dangerous.
    # Example: gold="yeah"; asr="yeah I know" should fail.
    if stats["num_target_tokens"] <= 3:
        max_inserted_tokens = min(max_inserted_tokens, 1)
        max_consecutive_insertions = min(max_consecutive_insertions, 1)

    ok = (
        stats["num_inserted_tokens"] <= max_inserted_tokens
        and stats["insertion_ratio_target"] <= max_insertion_ratio_target
        and stats["max_consecutive_insertions"] <= max_consecutive_insertions
        and stats["recall"] >= min_recall
    )

    return ok, stats


# =========================
# IEMOCAP parsing
# =========================

def parse_iemocap_emoeval_file(path: Path):
    items = []

    pattern = re.compile(
        r"^\[(?P<start>[\d.]+)\s*-\s*(?P<end>[\d.]+)\]\s*"
        r"(?P<utt_id>\S+)\s+"
        r"(?P<emotion>\S+)\s+"
        r"\[(?P<valence>[-\d.]+),\s*(?P<activation>[-\d.]+),\s*(?P<dominance>[-\d.]+)\]"
    )

    with path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            m = pattern.match(line)
            if not m:
                continue

            d = m.groupdict()
            utt_id = d["utt_id"]

            dialogue_id = "_".join(utt_id.split("_")[:-1])
            speaker_code = utt_id.split("_")[-1][0] if "_" in utt_id else None

            items.append({
                "utt_id": utt_id,
                "dialogue_id": dialogue_id,
                "speaker_code": speaker_code,
                "start": float(d["start"]),
                "end": float(d["end"]),
                "emotion": d["emotion"],
                "valence": float(d["valence"]),
                "activation": float(d["activation"]),
                "dominance": float(d["dominance"]),
                "source_emoeval": str(path),
            })

    return items


def parse_iemocap_transcription_file(path: Path):
    trans = {}

    if not path.exists():
        return trans

    pattern = re.compile(r"^(?P<utt_id>\S+)\s+\[[^\]]+\]\s*:\s*(?P<text>.*)$")

    with path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            m = pattern.match(line)
            if m:
                trans[m.group("utt_id")] = m.group("text").strip()

    return trans


def collect_iemocap_items(iemocap_root: Path):
    all_items = []

    for session_dir in sorted(iemocap_root.glob("Session*")):
        session = session_dir.name

        emoeval_dir = session_dir / "dialog" / "EmoEvaluation"
        trans_dir = session_dir / "dialog" / "transcriptions"
        wav_dir = session_dir / "dialog" / "wav"

        if not emoeval_dir.exists():
            print(f"[WARN] Missing EmoEvaluation dir: {emoeval_dir}")
            continue

        for emoeval_file in sorted(emoeval_dir.glob("*.txt")):
            dialogue_id = emoeval_file.stem
            wav_path = wav_dir / f"{dialogue_id}.wav"
            trans_path = trans_dir / f"{dialogue_id}.txt"

            trans = parse_iemocap_transcription_file(trans_path)
            items = parse_iemocap_emoeval_file(emoeval_file)

            for item in items:
                item["session"] = session
                item["dialogue_wav"] = str(wav_path)
                item["transcription_file"] = str(trans_path)
                item["utterance"] = trans.get(item["utt_id"], "")

            all_items.extend(items)

    return all_items


def build_dialogue_annotation_index(items):
    index = defaultdict(list)

    for item in items:
        key = (item["session"], item["dialogue_id"])
        index[key].append({
            "utt_id": item["utt_id"],
            "speaker_code": item["speaker_code"],
            "start": safe_float(item["start"]),
            "end": safe_float(item["end"]),
            "emotion": item["emotion"],
            "utterance": item.get("utterance", ""),
        })

    for key in index:
        index[key] = sorted(index[key], key=lambda x: x["start"])

    return dict(index)


# =========================
# Audio extraction / loading
# =========================

def cut_wav_segment(
    source_wav: Path,
    out_wav: Path,
    start_sec: float,
    end_sec: float,
    sr: int = 16000,
    overwrite: bool = False,
):
    out_wav.parent.mkdir(parents=True, exist_ok=True)

    if out_wav.exists() and not overwrite:
        return True

    cmd = [
        "ffmpeg", "-y",
        "-i", str(source_wav),
        "-ss", f"{start_sec:.3f}",
        "-to", f"{end_sec:.3f}",
        "-ac", "1",
        "-ar", str(sr),
        str(out_wav),
    ]

    try:
        subprocess.run(
            cmd,
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        return out_wav.exists()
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


def write_temp_wav(y: np.ndarray, sr: int):
    tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
    tmp_path = Path(tmp.name)
    tmp.close()
    write_wav(tmp_path, y, sr)
    return tmp_path


# =========================
# Silero VAD
# =========================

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
    threshold: float = 0.25,
    min_speech_duration_ms: int = 100,
    speech_pad_ms: int = 100,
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


def get_vad_quality(
    wav_path: Path,
    vad_model,
    get_speech_timestamps,
    read_audio,
    sr: int,
    vad_threshold: float,
    min_speech_duration_ms: int,
    speech_pad_ms: int,
):
    speech_timestamps = get_speech_timestamps_silero(
        wav_path=wav_path,
        model=vad_model,
        get_speech_timestamps=get_speech_timestamps,
        read_audio=read_audio,
        sr=sr,
        threshold=vad_threshold,
        min_speech_duration_ms=min_speech_duration_ms,
        speech_pad_ms=speech_pad_ms,
    )

    y, loaded_sr = load_wav_mono(wav_path)
    if loaded_sr != sr:
        raise ValueError(f"Expected {sr} Hz but found {loaded_sr}")

    duration = len(y) / sr
    speech_duration = interval_duration(speech_timestamps)
    speech_ratio = speech_duration / max(duration, 1e-6)

    return {
        "duration": round(duration, 3),
        "speech_timestamps": speech_timestamps,
        "speech_duration": round(speech_duration, 3),
        "speech_ratio": round(speech_ratio, 3),
    }


# =========================
# Whisper ASR
# =========================

def load_whisper_asr(model_name: str = "medium", device: str | None = None):
    import whisper

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    return whisper.load_model(model_name, device=device)


def transcribe_audio_whisper(wav_path: Path, whisper_model, language: str = "en"):
    try:
        result = whisper_model.transcribe(
            str(wav_path),
            language=language,
            fp16=torch.cuda.is_available(),
            verbose=False,
        )
        text = result.get("text", "")
        return text.strip(), result
    except Exception:
        return "", {}


def transcribe_chunk_array_with_whisper(y: np.ndarray, sr: int, whisper_model, language: str = "en"):
    if y is None or len(y) == 0:
        return "", {}

    tmp_path = write_temp_wav(y, sr)
    try:
        return transcribe_audio_whisper(tmp_path, whisper_model=whisper_model, language=language)
    finally:
        if tmp_path.exists():
            tmp_path.unlink()


def load_whisperx_models(
    asr_model_name: str = "large-v3",
    device: str | None = None,
    compute_type: str | None = None,
):
    """
    Loads WhisperX only for optional reiteration/alignment refinement.
    """
    import whisperx

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    if compute_type is None:
        compute_type = "float16" if device == "cuda" else "int8"

    asr_model = whisperx.load_model(
        asr_model_name,
        device=device,
        compute_type=compute_type,
    )

    return whisperx, asr_model, device


def align_known_utterance_text_with_whisperx(
    wav_path: Path,
    utterance_text: str,
    whisperx_module,
    asr_model,
    device: str,
    speech_start: float,
    speech_end: float,
):
    """
    Force-aligns the known gold utterance text to an audio segment.
    We use this for the reiteration pass after insertion rejection fails.
    """
    utterance_text = str(utterance_text).strip()
    if not utterance_text:
        return None

    audio = whisperx_module.load_audio(str(wav_path))

    try:
        asr_result = asr_model.transcribe(audio, batch_size=1)
    except Exception as ex:
        print(f"[WARN] WhisperX ASR failed before alignment: {ex}")
        return None

    language = asr_result.get("language", "en")

    try:
        align_model, metadata = whisperx_module.load_align_model(
            language_code=language,
            device=device,
        )
    except Exception as ex:
        print(f"[WARN] WhisperX align model load failed: {ex}")
        return None

    seed_segments = [{
        "text": utterance_text,
        "start": float(speech_start),
        "end": float(speech_end),
    }]

    try:
        aligned = whisperx_module.align(
            seed_segments,
            align_model,
            metadata,
            audio,
            device,
            return_char_alignments=False,
        )
    except Exception as ex:
        print(f"[WARN] WhisperX alignment failed: {ex}")
        return None

    return aligned


def extract_word_intervals_from_alignment(aligned_result):
    if aligned_result is None:
        return []

    segments = aligned_result.get("segments", [])
    word_intervals = []

    for seg in segments:
        for w in seg.get("words", []):
            start = w.get("start")
            end = w.get("end")
            word = str(w.get("word", "")).strip()

            if start is None or end is None:
                continue
            if end <= start:
                continue

            word_intervals.append({
                "word": word,
                "start": round(float(start), 3),
                "end": round(float(end), 3),
            })

    return word_intervals


# =========================
# Chunk selection
# =========================

def select_target_chunks(
    y_full: np.ndarray,
    sr: int,
    speech_timestamps_window_local,
    utterance_text: str,
    whisper_model,
    min_chunk_sec: float = 0.25,
    min_chunk_precision: float = 0.60,
    min_chunk_substring_similarity: float = 0.55,
):
    selected = []
    rejected = []
    chunk_debug = []

    for seg in speech_timestamps_window_local:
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
            language="en",
        )

        overlap = token_overlap_stats(chunk_text, utterance_text)
        substring = best_substring_similarity(chunk_text, utterance_text)

        keep = (
            overlap["precision"] >= min_chunk_precision
            or substring["best_similarity"] >= min_chunk_substring_similarity
        )

        rec = {
            "start": round(start, 3),
            "end": round(end, 3),
            "duration": round(dur, 3),
            "asr_text": chunk_text,
            "label": "keep" if keep else "reject",
            "reason": "text_match" if keep else "low_text_match",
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


def get_asr_text_for_rejected_interval(rejected_interval, chunk_debug):
    r_start = round(safe_float(rejected_interval["start"]), 3)
    r_end = round(safe_float(rejected_interval["end"]), 3)

    for rec in chunk_debug:
        if rec.get("label") != "reject":
            continue

        c_start = round(safe_float(rec.get("start")), 3)
        c_end = round(safe_float(rec.get("end")), 3)

        if abs(c_start - r_start) <= 0.005 and abs(c_end - r_end) <= 0.005:
            return rec.get("asr_text", "")

    return ""


# =========================
# Acoustic helpers
# =========================

def extract_interval_acoustic_features(
    y_full: np.ndarray,
    sr: int,
    start_sec: float,
    end_sec: float,
    frame_sec: float = 0.05,
    hop_sec: float = 0.025,
):
    start_sec = max(0.0, safe_float(start_sec, 0.0))
    end_sec = max(0.0, safe_float(end_sec, 0.0))

    s = max(0, int(round(start_sec * sr)))
    e = min(len(y_full), int(round(end_sec * sr)))

    if e <= s:
        return {
            "duration": 0.0,
            "rms_db": -120.0,
            "peak_db": -120.0,
            "zcr": 0.0,
            "frame_rms_mean_db": -120.0,
            "frame_rms_std_db": 0.0,
            "frame_rms_range_db": 0.0,
            "voiced_ratio": 0.0,
            "pitch_mean_hz": 0.0,
            "pitch_std_hz": 0.0,
            "energy_valid": False,
        }

    y = y_full[s:e].astype(np.float32)
    duration = len(y) / sr

    rms = float(np.sqrt(np.mean(np.square(y)) + 1e-12))
    peak = float(np.max(np.abs(y)) + 1e-12)

    rms_db = amp_to_db(rms)
    peak_db = amp_to_db(peak)

    if len(y) > 1:
        zcr = float(np.mean(np.abs(np.diff(np.signbit(y).astype(np.int32)))))
    else:
        zcr = 0.0

    frame_len = max(1, int(round(frame_sec * sr)))
    hop_len = max(1, int(round(hop_sec * sr)))

    frame_rms_db_values = []
    for start in range(0, max(1, len(y) - frame_len + 1), hop_len):
        frame = y[start:start + frame_len]
        if len(frame) == 0:
            continue
        frms = float(np.sqrt(np.mean(np.square(frame)) + 1e-12))
        frame_rms_db_values.append(amp_to_db(frms))

    if len(frame_rms_db_values) > 0:
        frame_rms_db_values = np.array(frame_rms_db_values, dtype=np.float32)
        frame_rms_mean_db = float(np.mean(frame_rms_db_values))
        frame_rms_std_db = float(np.std(frame_rms_db_values))
        frame_rms_range_db = float(np.max(frame_rms_db_values) - np.min(frame_rms_db_values))
    else:
        frame_rms_mean_db = rms_db
        frame_rms_std_db = 0.0
        frame_rms_range_db = 0.0

    voiced_ratio = 0.0
    pitch_mean_hz = 0.0
    pitch_std_hz = 0.0

    tmp_path = None
    try:
        tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
        tmp_path = Path(tmp.name)
        tmp.close()

        sf.write(tmp_path, y, sr)
        snd = parselmouth.Sound(str(tmp_path))
        pitch = snd.to_pitch(pitch_floor=75.0, pitch_ceiling=500.0)
        pitch_values = pitch.selected_array["frequency"]

        if len(pitch_values) > 0:
            voiced = pitch_values[pitch_values > 0]
            voiced_ratio = float(len(voiced) / max(1, len(pitch_values)))
            if len(voiced) > 0:
                pitch_mean_hz = float(np.mean(voiced))
                pitch_std_hz = float(np.std(voiced))

    except Exception:
        pass
    finally:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)

    return {
        "duration": round(duration, 3),
        "rms_db": round(float(rms_db), 3),
        "peak_db": round(float(peak_db), 3),
        "zcr": round(float(zcr), 5),
        "frame_rms_mean_db": round(float(frame_rms_mean_db), 3),
        "frame_rms_std_db": round(float(frame_rms_std_db), 3),
        "frame_rms_range_db": round(float(frame_rms_range_db), 3),
        "voiced_ratio": round(float(voiced_ratio), 4),
        "pitch_mean_hz": round(float(pitch_mean_hz), 3),
        "pitch_std_hz": round(float(pitch_std_hz), 3),
        "energy_valid": True,
    }


def find_vad_gaps_inside_span(speech_timestamps, span_start: float, span_end: float, min_gap_sec: float = 0.08):
    speech = []
    for seg in speech_timestamps:
        s = max(span_start, safe_float(seg["start"], 0.0))
        e = min(span_end, safe_float(seg["end"], 0.0))
        if e > s:
            speech.append({"start": s, "end": e})

    speech = merge_intervals(speech, gap_sec=0.01)

    gaps = []
    cursor = span_start

    for seg in speech:
        if seg["start"] - cursor >= min_gap_sec:
            gaps.append({
                "start": round(cursor, 3),
                "end": round(seg["start"], 3),
            })
        cursor = max(cursor, seg["end"])

    if span_end - cursor >= min_gap_sec:
        gaps.append({
            "start": round(cursor, 3),
            "end": round(span_end, 3),
        })

    return gaps


# =========================
# Dialogue annotation cross-talk helpers
# =========================

def find_opposite_speaker_annotation_overlaps_in_dialogue(
    item,
    dialogue_annotation_index,
    target_start_dialogue: float,
    target_end_dialogue: float,
    min_overlap_sec: float = 0.001,
):
    key = (item["session"], item["dialogue_id"])
    anns = dialogue_annotation_index.get(key, [])

    target_utt_id = item["utt_id"]
    target_speaker = item["speaker_code"]

    overlaps = []

    for ann in anns:
        if ann["utt_id"] == target_utt_id:
            continue

        if ann["speaker_code"] == target_speaker:
            continue

        ov = interval_overlap(
            target_start_dialogue,
            target_end_dialogue,
            ann["start"],
            ann["end"],
        )

        if ov >= min_overlap_sec:
            overlaps.append({
                "utt_id": ann["utt_id"],
                "speaker_code": ann["speaker_code"],
                "emotion": ann["emotion"],
                "utterance": ann.get("utterance", ""),
                "annotation_start_dialogue": round(ann["start"], 3),
                "annotation_end_dialogue": round(ann["end"], 3),
                "overlap_start_dialogue": round(max(target_start_dialogue, ann["start"]), 3),
                "overlap_end_dialogue": round(min(target_end_dialogue, ann["end"]), 3),
                "overlap_sec": round(ov, 3),
            })

    return sorted(overlaps, key=lambda x: x["overlap_start_dialogue"])


def has_opposite_speaker_annotation_overlap_in_dialogue(
    item,
    dialogue_annotation_index,
    min_overlap_sec: float = 0.05,
):
    overlaps = find_opposite_speaker_annotation_overlaps_in_dialogue(
        item=item,
        dialogue_annotation_index=dialogue_annotation_index,
        target_start_dialogue=safe_float(item["start"]),
        target_end_dialogue=safe_float(item["end"]),
        min_overlap_sec=min_overlap_sec,
    )
    return len(overlaps) > 0, overlaps


def find_other_speaker_annotation_overlaps_in_window(
    item,
    dialogue_annotation_index,
    span_start_window: float,
    span_end_window: float,
    window_start_in_dialogue: float,
    min_overlap_sec: float = 0.20,
):
    span_start_dialogue = window_start_in_dialogue + span_start_window
    span_end_dialogue = window_start_in_dialogue + span_end_window

    overlaps_dialogue = find_opposite_speaker_annotation_overlaps_in_dialogue(
        item=item,
        dialogue_annotation_index=dialogue_annotation_index,
        target_start_dialogue=span_start_dialogue,
        target_end_dialogue=span_end_dialogue,
        min_overlap_sec=min_overlap_sec,
    )

    converted = []
    for ov in overlaps_dialogue:
        converted.append({
            **ov,
            "annotation_start_window": round(ov["annotation_start_dialogue"] - window_start_in_dialogue, 3),
            "annotation_end_window": round(ov["annotation_end_dialogue"] - window_start_in_dialogue, 3),
            "overlap_start_window": round(ov["overlap_start_dialogue"] - window_start_in_dialogue, 3),
            "overlap_end_window": round(ov["overlap_end_dialogue"] - window_start_in_dialogue, 3),
        })

    return converted


def trim_crop_boundaries_against_other_speaker_annotations(
    item,
    dialogue_annotation_index,
    crop_start_dialogue: float,
    crop_end_dialogue: float,
    min_boundary_overlap_sec: float = 0.02,
    boundary_guard_sec: float = 0.02,
):
    """
    Removes opposite-speaker overlap only at the crop boundaries.

    This allows small padding, but trims the padding away if it includes a previous/next speaker.
    It does not try to repair middle cross-talk.
    """
    key = (item["session"], item["dialogue_id"])
    anns = dialogue_annotation_index.get(key, [])

    target_utt_id = item["utt_id"]
    target_speaker = item["speaker_code"]

    new_start = crop_start_dialogue
    new_end = crop_end_dialogue
    actions = []

    for ann in anns:
        if ann["utt_id"] == target_utt_id:
            continue

        if ann["speaker_code"] == target_speaker:
            continue

        other_start = safe_float(ann["start"])
        other_end = safe_float(ann["end"])

        overlap = interval_overlap(new_start, new_end, other_start, other_end)
        if overlap < min_boundary_overlap_sec:
            continue

        left_boundary_case = other_start <= new_start < other_end
        right_boundary_case = other_start < new_end <= other_end

        if left_boundary_case:
            old_start = new_start
            new_start = max(new_start, other_end + boundary_guard_sec)
            actions.append({
                "type": "trim_left_boundary_overlap",
                "other_utt_id": ann["utt_id"],
                "other_speaker_code": ann["speaker_code"],
                "old_start": round(old_start, 3),
                "new_start": round(new_start, 3),
                "other_start": round(other_start, 3),
                "other_end": round(other_end, 3),
                "overlap_sec": round(overlap, 3),
            })

        elif right_boundary_case:
            old_end = new_end
            new_end = min(new_end, other_start - boundary_guard_sec)
            actions.append({
                "type": "trim_right_boundary_overlap",
                "other_utt_id": ann["utt_id"],
                "other_speaker_code": ann["speaker_code"],
                "old_end": round(old_end, 3),
                "new_end": round(new_end, 3),
                "other_start": round(other_start, 3),
                "other_end": round(other_end, 3),
                "overlap_sec": round(overlap, 3),
            })

    if new_end <= new_start:
        return None, None, actions, False

    return round(new_start, 3), round(new_end, 3), actions, True


# =========================
# Hybrid cross-talk decision
# =========================

def decide_iemocap_hybrid_cleaning_mode(
    y_full: np.ndarray,
    sr: int,
    item,
    dialogue_annotation_index,
    selected_intervals,
    rejected_intervals,
    speech_timestamps_window_local,
    chunk_debug,
    window_start_in_dialogue: float,
    inner_crosstalk_sec_threshold: float = 0.50,
    annotation_overlap_sec_threshold: float = 0.20,
    non_speech_min_gap_sec: float = 0.08,
    low_energy_rms_db: float = -35.0,
    low_energy_peak_db: float = -25.0,
    middle_crosstalk_policy: str = "skip",
):
    if len(selected_intervals) == 0:
        return "skip", {
            "reason": "no_selected_intervals",
            "classified_inner_intervals": [],
            "annotation_crosstalk_intervals": [],
            "asr_rejected_crosstalk_intervals": [],
        }

    selected_sorted = sorted(selected_intervals, key=lambda x: x["start"])
    span_start = safe_float(selected_sorted[0]["start"])
    span_end = safe_float(selected_sorted[-1]["end"])

    if span_end <= span_start:
        return "skip", {
            "reason": "invalid_selected_span",
            "classified_inner_intervals": [],
            "annotation_crosstalk_intervals": [],
            "asr_rejected_crosstalk_intervals": [],
        }

    classified = []

    vad_gaps = find_vad_gaps_inside_span(
        speech_timestamps=speech_timestamps_window_local,
        span_start=span_start,
        span_end=span_end,
        min_gap_sec=non_speech_min_gap_sec,
    )

    for gap in vad_gaps:
        feats = extract_interval_acoustic_features(
            y_full=y_full,
            sr=sr,
            start_sec=gap["start"],
            end_sec=gap["end"],
        )

        classified.append({
            "start": gap["start"],
            "end": gap["end"],
            "duration": round(gap["end"] - gap["start"], 3),
            "interval_kind": "vad_gap",
            "class": "pause_or_silence",
            "keep_in_continuous_crop": True,
            "reason": "vad_gap_inside_target_span_preserved",
            "features": feats,
        })

    asr_rejected_crosstalk = []

    for rej in rejected_intervals:
        r_start = safe_float(rej["start"])
        r_end = safe_float(rej["end"])

        inter_start = max(r_start, span_start)
        inter_end = min(r_end, span_end)

        if inter_end <= inter_start:
            continue

        dur = inter_end - inter_start

        feats = extract_interval_acoustic_features(
            y_full=y_full,
            sr=sr,
            start_sec=inter_start,
            end_sec=inter_end,
        )

        asr_text = get_asr_text_for_rejected_interval(rej, chunk_debug)

        is_low_energy = (
            feats["rms_db"] <= low_energy_rms_db
            and feats["peak_db"] <= low_energy_peak_db
        )

        if is_low_energy:
            cls = "low_energy_rejected_vad"
            keep = True
            reason = "low_energy_rejected_chunk_preserved"
        elif dur >= inner_crosstalk_sec_threshold:
            cls = "middle_crosstalk_candidate"
            keep = False
            reason = "speech_like_rejected_chunk_inside_target_span"
        else:
            cls = "short_uncertain_rejected_vad"
            keep = True
            reason = "short_rejected_chunk_preserved"

        rec = {
            "start": round(inter_start, 3),
            "end": round(inter_end, 3),
            "duration": round(dur, 3),
            "interval_kind": "rejected_vad",
            "class": cls,
            "keep_in_continuous_crop": keep,
            "reason": reason,
            "asr_text": asr_text,
            "features": feats,
            "original_rejected_interval": {
                "start": round(r_start, 3),
                "end": round(r_end, 3),
            },
        }

        classified.append(rec)

        if not keep and dur >= inner_crosstalk_sec_threshold:
            asr_rejected_crosstalk.append(rec)

    annotation_crosstalk = find_other_speaker_annotation_overlaps_in_window(
        item=item,
        dialogue_annotation_index=dialogue_annotation_index,
        span_start_window=span_start,
        span_end_window=span_end,
        window_start_in_dialogue=window_start_in_dialogue,
        min_overlap_sec=annotation_overlap_sec_threshold,
    )

    has_crosstalk = (
        len(annotation_crosstalk) > 0
        or len(asr_rejected_crosstalk) > 0
    )

    if not has_crosstalk:
        mode = "continuous_crop"
        reason = "no_middle_crosstalk_detected"
    else:
        if middle_crosstalk_policy == "rebuild_chunks":
            mode = "rebuild_chunks"
            reason = "middle_crosstalk_detected_rebuild_chunks"
        else:
            mode = "skip"
            reason = "middle_crosstalk_detected_skip"

    return mode, {
        "reason": reason,
        "target_span_start_window_audio": round(span_start, 3),
        "target_span_end_window_audio": round(span_end, 3),
        "inner_crosstalk_sec_threshold": inner_crosstalk_sec_threshold,
        "annotation_overlap_sec_threshold": annotation_overlap_sec_threshold,
        "middle_crosstalk_policy": middle_crosstalk_policy,
        "classified_inner_intervals": sorted(classified, key=lambda x: x["start"]),
        "annotation_crosstalk_intervals": annotation_crosstalk,
        "asr_rejected_crosstalk_intervals": asr_rejected_crosstalk,
    }


# =========================
# Cleaning audio builders
# =========================

def build_annotation_fast_path_audio(
    dialogue_wav: Path,
    out_wav_path: Path,
    item,
    dialogue_annotation_index,
    sr: int = 16000,
    overwrite: bool = False,
    left_pad_sec: float = 0.05,
    right_pad_sec: float = 0.08,
    boundary_min_overlap_sec: float = 0.02,
    boundary_guard_sec: float = 0.02,
):
    try:
        y_dialogue, dialogue_sr = load_wav_mono(dialogue_wav)
        if dialogue_sr != sr:
            raise ValueError(f"Expected {sr} Hz but found {dialogue_sr}")
        dialogue_duration = len(y_dialogue) / sr
    except Exception:
        return None

    crop_start_dialogue = max(0.0, safe_float(item["start"]) - left_pad_sec)
    crop_end_dialogue = min(dialogue_duration, safe_float(item["end"]) + right_pad_sec)

    if crop_end_dialogue <= crop_start_dialogue:
        return None

    crop_start_dialogue, crop_end_dialogue, boundary_trim_actions, ok_boundary = (
        trim_crop_boundaries_against_other_speaker_annotations(
            item=item,
            dialogue_annotation_index=dialogue_annotation_index,
            crop_start_dialogue=crop_start_dialogue,
            crop_end_dialogue=crop_end_dialogue,
            min_boundary_overlap_sec=boundary_min_overlap_sec,
            boundary_guard_sec=boundary_guard_sec,
        )
    )

    if not ok_boundary:
        return None

    ok = cut_wav_segment(
        source_wav=dialogue_wav,
        out_wav=out_wav_path,
        start_sec=crop_start_dialogue,
        end_sec=crop_end_dialogue,
        sr=sr,
        overwrite=overwrite,
    )

    if not ok:
        return None

    try:
        y, loaded_sr = load_wav_mono(out_wav_path)
        if loaded_sr != sr:
            raise ValueError(f"Expected {sr} Hz but found {loaded_sr}")
    except Exception:
        return None

    duration = len(y) / sr
    if duration <= 0:
        return None

    target_start_final = max(0.0, safe_float(item["start"]) - crop_start_dialogue)
    target_end_final = min(duration, safe_float(item["end"]) - crop_start_dialogue)

    if target_end_final <= target_start_final:
        return None

    return {
        "audio_path": str(out_wav_path),
        "duration": round(duration, 3),

        "crop_start_dialogue": round(crop_start_dialogue, 3),
        "crop_end_dialogue": round(crop_end_dialogue, 3),

        "target_start_final_audio": round(target_start_final, 3),
        "target_end_final_audio": round(target_end_final, 3),

        "span_start_window_audio": round(target_start_final, 3),
        "span_end_window_audio": round(target_end_final, 3),

        "speech_timestamps_final": [{
            "start": round(target_start_final, 3),
            "end": round(target_end_final, 3),
            "source_start": round(target_start_final, 3),
            "source_end": round(target_end_final, 3),
        }],

        "selected_merged_source_intervals": [{
            "start": round(target_start_final, 3),
            "end": round(target_end_final, 3),
        }],

        "boundary_trim_actions": boundary_trim_actions,
        "cleaning_mode": "annotation_fast_path_boundary_trimmed",
    }


def crop_continuous_audio_from_selected_span(
    y_full: np.ndarray,
    sr: int,
    selected_intervals,
    out_wav_path: Path,
    left_pad_sec: float = 0.05,
    right_pad_sec: float = 0.08,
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

        "span_start_window_audio": round(span_start, 3),
        "span_end_window_audio": round(span_end, 3),

        "target_start_final_audio": 0.0,
        "target_end_final_audio": round(len(y_crop) / sr, 3),

        "speech_timestamps_final": speech_timestamps_final,
        "selected_merged_source_intervals": merge_intervals(selected_intervals, gap_sec=0.01),
        "boundary_trim_actions": [],
        "cleaning_mode": "continuous_crop",
    }


def rebuild_audio_from_selected_chunks(
    y_full: np.ndarray,
    sr: int,
    selected_intervals,
    out_wav_path: Path,
    merge_gap_sec: float = 0.08,
    silence_between_segments_sec: float = 0.08,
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

        "span_start_window_audio": round(merged_intervals[0]["start"], 3),
        "span_end_window_audio": round(merged_intervals[-1]["end"], 3),

        "target_start_final_audio": 0.0,
        "target_end_final_audio": round(len(y_final) / sr, 3),

        "speech_timestamps_final": final_timestamps,
        "selected_merged_source_intervals": merged_intervals,
        "boundary_trim_actions": [],
        "cleaning_mode": "rebuild_chunks",
    }


# =========================
# Verification
# =========================

def verify_cleaned_audio_matches_utterance(
    cleaned_wav_path: Path,
    utterance_text: str,
    whisper_model,
    min_final_similarity: float = 0.55,
    min_final_f1: float = 0.35,

    # insertion rejection
    use_insertion_rejection: bool = True,
    max_inserted_tokens: int = 2,
    max_insertion_ratio_target: float = 0.20,
    max_consecutive_insertions: int = 1,
    min_insertion_rejection_recall: float = 0.6,
):
    cleaned_text, _ = transcribe_audio_whisper(
        cleaned_wav_path,
        whisper_model=whisper_model,
        language="en",
    )

    overlap = token_overlap_stats(cleaned_text, utterance_text)
    sim = sequence_similarity(cleaned_text, utterance_text)

    base_ok = (sim >= min_final_similarity) or (overlap["f1"] >= min_final_f1)

    insertion_ok = True
    insertion_stats = None

    if use_insertion_rejection:
        insertion_ok, insertion_stats = passes_insertion_rejection(
            asr_text=cleaned_text,
            target_text=utterance_text,
            max_inserted_tokens=max_inserted_tokens,
            max_insertion_ratio_target=max_insertion_ratio_target,
            max_consecutive_insertions=max_consecutive_insertions,
            min_recall=min_insertion_rejection_recall,
        )

    ok = base_ok and insertion_ok

    return {
        "ok": ok,
        "base_ok": base_ok,
        "insertion_ok": insertion_ok,

        "cleaned_asr_text": cleaned_text,
        "cleaned_similarity": sim,
        "cleaned_f1": overlap["f1"],
        "cleaned_precision": overlap["precision"],
        "cleaned_recall": overlap["recall"],
        "cleaned_matched_tokens": overlap["matched_tokens"],

        "insertion_rejection_stats": insertion_stats,
    }


def reiterate_with_whisperx_alignment(
    rebuilt_wav_path: Path,
    utterance_text: str,
    output_wav_path: Path,
    whisper_model,
    whisperx_module,
    whisperx_asr_model,
    whisperx_device,
    sr: int = 16000,

    align_left_pad_sec: float = 0.01,
    align_right_pad_sec: float = 0.03,
    align_merge_gap_sec: float = 0.04,
    silence_between_segments_sec: float = 0.06,

    min_final_similarity: float = 0.55,
    min_final_f1: float = 0.35,

    max_inserted_tokens: int = 2,
    max_insertion_ratio_target: float = 0.25,
    max_consecutive_insertions: int = 2,
    min_insertion_rejection_recall: float = 0.55,
):
    """
    Reiteration/refinement pass.

    It assumes rebuilt_wav_path contains mostly the target utterance but may include
    inserted other-speaker speech. We force-align the known target utterance to the
    rebuilt audio, then rebuild only the aligned target-word spans.
    """
    if whisperx_module is None or whisperx_asr_model is None:
        return None, None

    try:
        y_rebuilt, loaded_sr = load_wav_mono(rebuilt_wav_path)
        if loaded_sr != sr:
            raise ValueError(f"Expected {sr} Hz but found {loaded_sr}")
    except Exception as ex:
        print(f"[WARN] Could not read rebuilt audio for reiteration: {ex}")
        return None, None

    rebuilt_duration = len(y_rebuilt) / sr
    if rebuilt_duration <= 0:
        return None, None

    aligned = align_known_utterance_text_with_whisperx(
        wav_path=rebuilt_wav_path,
        utterance_text=utterance_text,
        whisperx_module=whisperx_module,
        asr_model=whisperx_asr_model,
        device=whisperx_device,
        speech_start=0.0,
        speech_end=rebuilt_duration,
    )

    word_intervals = extract_word_intervals_from_alignment(aligned)
    if len(word_intervals) == 0:
        return None, None

    word_intervals = pad_word_intervals(
        word_intervals,
        audio_duration=rebuilt_duration,
        left_pad_sec=align_left_pad_sec,
        right_pad_sec=align_right_pad_sec,
    )

    if len(word_intervals) == 0:
        return None, None

    refined_build = rebuild_audio_from_selected_chunks(
        y_full=y_rebuilt,
        sr=sr,
        selected_intervals=[
            {"start": w["start"], "end": w["end"]}
            for w in word_intervals
        ],
        out_wav_path=output_wav_path,
        merge_gap_sec=align_merge_gap_sec,
        silence_between_segments_sec=silence_between_segments_sec,
    )

    if refined_build is None:
        return None, None

    refined_verify = verify_cleaned_audio_matches_utterance(
        cleaned_wav_path=Path(refined_build["audio_path"]),
        utterance_text=utterance_text,
        whisper_model=whisper_model,
        min_final_similarity=min_final_similarity,
        min_final_f1=min_final_f1,

        use_insertion_rejection=True,
        max_inserted_tokens=max_inserted_tokens,
        max_insertion_ratio_target=max_insertion_ratio_target,
        max_consecutive_insertions=max_consecutive_insertions,
        min_insertion_rejection_recall=min_insertion_rejection_recall,
    )

    refined_build["cleaning_mode"] = "rebuild_chunks_reiterated_alignment"
    refined_build["aligned_word_intervals_reiteration"] = word_intervals
    refined_build["reiteration_source_audio"] = str(rebuilt_wav_path)

    return refined_build, refined_verify

# =========================
# Parselmouth features
# =========================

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

    pitch = snd.to_pitch(pitch_floor=pitch_floor, pitch_ceiling=pitch_ceiling)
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
    else:
        summary_parts.append("pitch could not be reliably estimated")

    if intensity_mean > 0:
        summary_parts.append(
            f"average intensity {intensity_mean:.1f} dB with variation {intensity_std:.1f} dB"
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
        "Describe only the main speaker's vocal tone and delivery. "
        "Do not infer the emotion label. "
        "Mention acoustic cues such as pitch, loudness, speaking rate, pauses, tension, "
        "sighing, crying, shouting, whispering, breathiness, or uncertainty if audible. "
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
    model_id: str = "Qwen/Qwen2.5-14B-Instruct",
    dtype=torch.bfloat16,
):
    tokenizer = AutoTokenizer.from_pretrained(model_id)

    model_llm = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=dtype,
        device_map="cuda" if torch.cuda.is_available() else "auto",
    ).eval()

    return model_llm, tokenizer


@torch.inference_mode()
def extract_tone_with_llm(
    text: str,
    model_llm,
    tokenizer,
    max_new_tokens: int = 80,
):
    prompt = f"""
You are a tone extractor.
Extract the vocal tone description from the text.
Stay true to the text and do not infer any information that is not explicitly mentioned.
Be concise but descriptive.
Put the final output in the format [tone]: description.

Input:
{text}

Output:
"""

    messages = [{"role": "user", "content": prompt}]

    formatted_prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )

    inputs = tokenizer(
        formatted_prompt,
        return_tensors="pt",
    ).to(model_llm.device)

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
    return tone


@torch.inference_mode()
def extract_tone_with_llm_and_acoustics(
    flamingo_raw_text: str,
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
2. low-level acoustic features from Praat/parselmouth

Rules:
- Focus only on vocal delivery and prosody.
- Do not infer or mention emotion labels.
- Stay faithful to the evidence.
- If the free-text model and acoustic features differ, prefer the overlap between them.
- Mention cues like pitch, loudness, speaking rate, tension, breathiness, shakiness, noisiness, pauses, or instability only if supported.
- Output only one concise phrase in the format: [tone]: description.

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

    inputs = tokenizer(
        formatted_prompt,
        return_tensors="pt",
    ).to(model_llm.device)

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
# Main IEMOCAP pipeline
# =========================

def build_iemocap_utterance_audio(
    iemocap_root: Path,
    output_root: Path,
    split: str = "all",
    sr: int = 16000,

    allowed_emotions=None,
    max_samples: int | None = None,
    skip_bad_emotions: bool = True,

    # Safe annotation fast path
    use_annotation_fast_path: bool = True,
    annotation_fast_path_overlap_sec: float = 0.05,
    fast_path_min_speech_sec: float = 0.40,
    fast_path_min_speech_ratio: float = 0.05,

    # Small safety padding, then boundary-trim if it touches other speaker
    fast_path_left_pad_sec: float = 0.05,
    fast_path_right_pad_sec: float = 0.08,
    boundary_min_overlap_sec: float = 0.02,
    boundary_guard_sec: float = 0.02,

    # Expanded search window around annotation for overlap cases
    window_pad_sec: float = 0.45,

    # VAD
    vad_threshold: float = 0.22,
    min_speech_duration_ms: int = 80,
    speech_pad_ms: int = 180,

    # chunk select
    whisper_model_name: str = "medium",
    min_chunk_sec: float = 0.20,
    min_chunk_precision: float = 0.55,
    min_chunk_substring_similarity: float = 0.50,

    # hybrid cross-talk cleaning
    inner_crosstalk_sec_threshold: float = 0.50,
    annotation_overlap_sec_threshold: float = 0.20,
    non_speech_min_gap_sec: float = 0.08,
    middle_crosstalk_policy: str = "skip",  # "skip" or "rebuild_chunks"

    continuous_left_pad_sec: float = 0.05,
    continuous_right_pad_sec: float = 0.08,
    chunk_merge_gap_sec: float = 0.08,
    chunk_silence_between_segments_sec: float = 0.08,

    # verify cleaned audio
    min_final_similarity: float = 0.55,
    min_final_f1: float = 0.35,

    # insertion rejection / reiteration
    use_insertion_rejection: bool = True,
    use_reiteration_on_insertion_failure: bool = True,
    whisperx_model_name: str = "large-v3",
    whisperx_compute_type: str | None = None,
    max_inserted_tokens: int = 2,
    max_insertion_ratio_target: float = 0.25,
    max_consecutive_insertions: int = 2,
    min_insertion_rejection_recall: float = 0.55,
    reiteration_left_pad_sec: float = 0.01,
    reiteration_right_pad_sec: float = 0.03,
    reiteration_merge_gap_sec: float = 0.04,

    # filtering
    min_total_audio_sec: float = 0.50,
    min_speech_ratio: float = 0.05,

    # tone models
    use_flamingo: bool = True,
    flamingo_model_id: str = "nvidia/audio-flamingo-next-think-hf",
    use_tone_extractor_llm: bool = True,
    tone_extractor_model_id: str = "Qwen/Qwen2.5-14B-Instruct",

    overwrite_audio: bool = False,
):
    output_window_audio_dir = output_root / "window_audio"
    output_clean_dir = output_root / "hybrid_cleaned_speech"
    output_jsonl = output_root / f"iemocap_{split}_boundary_trimmed_safe_fastpath.jsonl"

    output_window_audio_dir.mkdir(parents=True, exist_ok=True)
    output_clean_dir.mkdir(parents=True, exist_ok=True)

    print("Collecting IEMOCAP items...")
    all_items = collect_iemocap_items(iemocap_root)
    dialogue_annotation_index = build_dialogue_annotation_index(all_items)

    items = all_items

    if skip_bad_emotions:
        items = [x for x in items if not is_bad_emotion_label(x.get("emotion"))]

    if allowed_emotions is not None:
        allowed_emotions = {str(x).strip().lower() for x in allowed_emotions}
        items = [x for x in items if str(x["emotion"]).strip().lower() in allowed_emotions]

    items = sorted(items, key=lambda x: (x["session"], x["dialogue_id"], x["start"]))

    if max_samples is not None:
        items = items[:max_samples]

    print(f"Collected IEMOCAP utterances: {len(items)}")
    if len(items) == 0:
        print("[WARN] No IEMOCAP items found.")
        return

    print("Loading Silero VAD...")
    vad_model, get_speech_timestamps, read_audio = load_silero_vad()

    print("Loading Whisper...")
    whisper_model = load_whisper_asr(model_name=whisper_model_name)

    if use_reiteration_on_insertion_failure:
        print("Loading WhisperX for insertion-reiteration refinement...")
        try:
            whisperx_module, whisperx_asr_model, whisperx_device = load_whisperx_models(
                asr_model_name=whisperx_model_name,
                compute_type=whisperx_compute_type,
            )
        except Exception as ex:
            print(f"[WARN] WhisperX loading failed; reiteration will be disabled: {ex}")
            whisperx_module, whisperx_asr_model, whisperx_device = None, None, None
    else:
        whisperx_module, whisperx_asr_model, whisperx_device = None, None, None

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

    stats = {
        "num_missing_wav": 0,
        "num_cut_failed": 0,
        "num_annotation_fast_path": 0,
        "num_fast_path_boundary_trimmed": 0,
        "num_skipped_fast_path_no_speech": 0,
        "num_skipped_fast_path_short": 0,
        "num_skipped_no_speech": 0,
        "num_skipped_no_selected_chunks": 0,
        "num_skipped_crosstalk": 0,
        "num_skipped_verification_failed": 0,
        "num_skipped_low_speech_ratio": 0,
        "num_skipped_low_final_audio": 0,
        "num_continuous_crop": 0,
        "num_rebuild_chunks": 0,
        "num_reiteration_attempted": 0,
        "num_reiteration_success": 0,
        "num_reiteration_failed": 0,
        "num_skipped_insertion_rejection": 0,
        "num_written": 0,
    }

    with output_jsonl.open("w", encoding="utf-8") as f:
        for idx, item in enumerate(items):
            sample_id = make_safe_id(item["utt_id"])
            dialogue_wav = Path(item["dialogue_wav"])

            if not dialogue_wav.exists():
                print(f"[SKIP] Missing dialogue wav: {dialogue_wav}")
                stats["num_missing_wav"] += 1
                continue

            try:
                y_dialogue, dialogue_sr = load_wav_mono(dialogue_wav)
                if dialogue_sr != sr:
                    raise ValueError(f"Expected {sr} Hz but found {dialogue_sr}")
                dialogue_duration = len(y_dialogue) / sr
            except Exception as ex:
                print(f"[SKIP] Could not read dialogue wav {dialogue_wav}: {ex}")
                stats["num_cut_failed"] += 1
                continue

            annotation_has_overlap, annotation_overlap_records = has_opposite_speaker_annotation_overlap_in_dialogue(
                item=item,
                dialogue_annotation_index=dialogue_annotation_index,
                min_overlap_sec=annotation_fast_path_overlap_sec,
            )

            used_fast_path = False

            if use_annotation_fast_path and not annotation_has_overlap:
                fast_audio_path = output_clean_dir / f"{sample_id}_annotation_fast.wav"

                cleaned_build = build_annotation_fast_path_audio(
                    dialogue_wav=dialogue_wav,
                    out_wav_path=fast_audio_path,
                    item=item,
                    dialogue_annotation_index=dialogue_annotation_index,
                    sr=sr,
                    overwrite=overwrite_audio,
                    left_pad_sec=fast_path_left_pad_sec,
                    right_pad_sec=fast_path_right_pad_sec,
                    boundary_min_overlap_sec=boundary_min_overlap_sec,
                    boundary_guard_sec=boundary_guard_sec,
                )

                if cleaned_build is None:
                    print(f"[SKIP] Failed annotation fast-path crop: {sample_id}")
                    stats["num_cut_failed"] += 1
                    continue

                try:
                    vad_quality = get_vad_quality(
                        wav_path=fast_audio_path,
                        vad_model=vad_model,
                        get_speech_timestamps=get_speech_timestamps,
                        read_audio=read_audio,
                        sr=sr,
                        vad_threshold=vad_threshold,
                        min_speech_duration_ms=min_speech_duration_ms,
                        speech_pad_ms=speech_pad_ms,
                    )
                except Exception as ex:
                    print(f"[SKIP] Fast-path VAD failed for {sample_id}: {ex}")
                    stats["num_skipped_fast_path_no_speech"] += 1
                    continue

                if len(vad_quality["speech_timestamps"]) == 0:
                    print(f"[SKIP] Fast-path no speech: {sample_id}")
                    stats["num_skipped_fast_path_no_speech"] += 1
                    continue

                if vad_quality["speech_duration"] < fast_path_min_speech_sec:
                    print(f"[SKIP] Fast-path speech too short ({vad_quality['speech_duration']:.2f}s): {sample_id}")
                    stats["num_skipped_fast_path_short"] += 1
                    continue

                if vad_quality["speech_ratio"] < fast_path_min_speech_ratio:
                    print(f"[SKIP] Fast-path low speech ratio ({vad_quality['speech_ratio']:.2f}): {sample_id}")
                    stats["num_skipped_fast_path_short"] += 1
                    continue

                if len(cleaned_build.get("boundary_trim_actions", [])) > 0:
                    stats["num_fast_path_boundary_trimmed"] += 1

                used_fast_path = True
                stats["num_annotation_fast_path"] += 1

                final_audio_path = Path(cleaned_build["audio_path"])
                final_audio_duration = cleaned_build["duration"]
                final_speech_timestamps = cleaned_build["speech_timestamps_final"]
                final_source_intervals_window = cleaned_build["selected_merged_source_intervals"]

                cleaning_mode = cleaned_build["cleaning_mode"]
                cleaning_decision = {
                    "reason": "no_opposite_speaker_annotation_overlap_and_vad_quality_passed",
                    "annotation_fast_path_overlap_sec": annotation_fast_path_overlap_sec,
                    "annotation_overlap_records": annotation_overlap_records,
                    "fast_path_vad_quality": vad_quality,
                    "boundary_trim_actions": cleaned_build.get("boundary_trim_actions", []),
                    "target_annotation_start_dialogue": round(item["start"], 3),
                    "target_annotation_end_dialogue": round(item["end"], 3),
                }

                source_wav_path = fast_audio_path
                window_audio_duration = final_audio_duration

                window_start_in_dialogue = cleaned_build["crop_start_dialogue"]
                window_end_in_dialogue = cleaned_build["crop_end_dialogue"]

                span_start_window_audio = cleaned_build["span_start_window_audio"]
                span_end_window_audio = cleaned_build["span_end_window_audio"]

                span_start_dialogue = round(item["start"], 3)
                span_end_dialogue = round(item["end"], 3)

                speech_timestamps_window_local = vad_quality["speech_timestamps"]
                selected_intervals = cleaned_build["selected_merged_source_intervals"]
                rejected_intervals = []
                chunk_debug = []

                verify = {
                    "ok": True,
                    "cleaned_asr_text": "",
                    "cleaned_similarity": None,
                    "cleaned_f1": None,
                    "cleaned_precision": None,
                    "cleaned_recall": None,
                    "cleaned_matched_tokens": [],
                }

            if not used_fast_path:
                window_start_in_dialogue = max(0.0, item["start"] - window_pad_sec)
                window_end_in_dialogue = min(dialogue_duration, item["end"] + window_pad_sec)

                if window_end_in_dialogue <= window_start_in_dialogue:
                    print(f"[SKIP] Invalid expanded window: {sample_id}")
                    stats["num_cut_failed"] += 1
                    continue

                source_wav_path = output_window_audio_dir / f"{sample_id}.wav"
                cleaned_wav_path = output_clean_dir / f"{sample_id}_hybrid.wav"

                ok = cut_wav_segment(
                    source_wav=dialogue_wav,
                    out_wav=source_wav_path,
                    start_sec=window_start_in_dialogue,
                    end_sec=window_end_in_dialogue,
                    sr=sr,
                    overwrite=overwrite_audio,
                )

                if not ok:
                    print(f"[SKIP] Failed to cut expanded utterance window: {sample_id}")
                    stats["num_cut_failed"] += 1
                    continue

                try:
                    y_full, loaded_sr = load_wav_mono(source_wav_path)
                    if loaded_sr != sr:
                        raise ValueError(f"Expected {sr} Hz but found {loaded_sr}")
                except Exception as ex:
                    print(f"[SKIP] Could not read window wav {source_wav_path}: {ex}")
                    stats["num_cut_failed"] += 1
                    continue

                window_audio_duration = len(y_full) / sr
                if window_audio_duration <= 0:
                    print(f"[SKIP] Empty window audio: {sample_id}")
                    stats["num_cut_failed"] += 1
                    continue

                speech_timestamps_window_local = get_speech_timestamps_silero(
                    wav_path=source_wav_path,
                    model=vad_model,
                    get_speech_timestamps=get_speech_timestamps,
                    read_audio=read_audio,
                    sr=sr,
                    threshold=vad_threshold,
                    min_speech_duration_ms=min_speech_duration_ms,
                    speech_pad_ms=speech_pad_ms,
                )

                if len(speech_timestamps_window_local) == 0:
                    print(f"[SKIP] No speech detected: {sample_id}")
                    stats["num_skipped_no_speech"] += 1
                    continue

                selected_intervals, rejected_intervals, chunk_debug = select_target_chunks(
                    y_full=y_full,
                    sr=sr,
                    speech_timestamps_window_local=speech_timestamps_window_local,
                    utterance_text=item["utterance"],
                    whisper_model=whisper_model,
                    min_chunk_sec=min_chunk_sec,
                    min_chunk_precision=min_chunk_precision,
                    min_chunk_substring_similarity=min_chunk_substring_similarity,
                )

                if len(selected_intervals) == 0:
                    print(f"[SKIP] No selected chunks after text matching: {sample_id}")
                    stats["num_skipped_no_selected_chunks"] += 1
                    continue

                cleaning_mode, cleaning_decision = decide_iemocap_hybrid_cleaning_mode(
                    y_full=y_full,
                    sr=sr,
                    item=item,
                    dialogue_annotation_index=dialogue_annotation_index,
                    selected_intervals=selected_intervals,
                    rejected_intervals=rejected_intervals,
                    speech_timestamps_window_local=speech_timestamps_window_local,
                    chunk_debug=chunk_debug,
                    window_start_in_dialogue=window_start_in_dialogue,
                    inner_crosstalk_sec_threshold=inner_crosstalk_sec_threshold,
                    annotation_overlap_sec_threshold=annotation_overlap_sec_threshold,
                    non_speech_min_gap_sec=non_speech_min_gap_sec,
                    middle_crosstalk_policy=middle_crosstalk_policy,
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

                elif cleaning_mode == "skip":
                    print(f"[SKIP] Cross-talk detected: {sample_id}")
                    stats["num_skipped_crosstalk"] += 1
                    continue

                else:
                    cleaned_build = None

                if cleaned_build is None:
                    print(f"[SKIP] Failed hybrid cleaning audio: {sample_id}")
                    stats["num_cut_failed"] += 1
                    continue

                verify = verify_cleaned_audio_matches_utterance(
                    cleaned_wav_path=Path(cleaned_build["audio_path"]),
                    utterance_text=item["utterance"],
                    whisper_model=whisper_model,
                    min_final_similarity=min_final_similarity,
                    min_final_f1=min_final_f1,

                    use_insertion_rejection=use_insertion_rejection,
                    max_inserted_tokens=max_inserted_tokens,
                    max_insertion_ratio_target=max_insertion_ratio_target,
                    max_consecutive_insertions=max_consecutive_insertions,
                    min_insertion_rejection_recall=min_insertion_rejection_recall,
                )

                reiteration_used = False
                reiteration_failed = False
                reiteration_verify_before = verify

                # Only reiterate rebuilt chunks. For continuous crops, failing insertion rejection usually
                # means the sample is ambiguous and safer to skip.
                if (
                    not verify["ok"]
                    and use_reiteration_on_insertion_failure
                    and cleaning_mode == "rebuild_chunks"
                    and not verify.get("insertion_ok", True)
                ):
                    stats["num_reiteration_attempted"] += 1
                    reiteration_used = True

                    reiterated_wav_path = cleaned_wav_path.with_name(
                        cleaned_wav_path.stem + "_reiterated.wav"
                    )

                    refined_build, refined_verify = reiterate_with_whisperx_alignment(
                        rebuilt_wav_path=Path(cleaned_build["audio_path"]),
                        utterance_text=item["utterance"],
                        output_wav_path=reiterated_wav_path,
                        whisper_model=whisper_model,
                        whisperx_module=whisperx_module,
                        whisperx_asr_model=whisperx_asr_model,
                        whisperx_device=whisperx_device,
                        sr=sr,

                        align_left_pad_sec=reiteration_left_pad_sec,
                        align_right_pad_sec=reiteration_right_pad_sec,
                        align_merge_gap_sec=reiteration_merge_gap_sec,
                        silence_between_segments_sec=chunk_silence_between_segments_sec,

                        min_final_similarity=min_final_similarity,
                        min_final_f1=min_final_f1,

                        max_inserted_tokens=max_inserted_tokens,
                        max_insertion_ratio_target=max_insertion_ratio_target,
                        max_consecutive_insertions=max_consecutive_insertions,
                        min_insertion_rejection_recall=min_insertion_rejection_recall,
                    )

                    if refined_build is not None and refined_verify is not None and refined_verify["ok"]:
                        cleaned_build = refined_build
                        verify = refined_verify
                        cleaning_mode = cleaned_build.get("cleaning_mode", cleaning_mode)
                        stats["num_reiteration_success"] += 1
                    else:
                        reiteration_failed = True
                        stats["num_reiteration_failed"] += 1

                if not verify["ok"]:
                    if not verify.get("insertion_ok", True):
                        print(f"[SKIP] Cleaned audio failed insertion rejection: {sample_id}")
                        stats["num_skipped_insertion_rejection"] += 1
                    else:
                        print(f"[SKIP] Cleaned audio does not match utterance well enough: {sample_id}")
                        stats["num_skipped_verification_failed"] += 1
                    continue

                cleaning_decision["reiteration_used"] = reiteration_used
                cleaning_decision["reiteration_failed"] = reiteration_failed
                cleaning_decision["verification_before_reiteration"] = reiteration_verify_before

                final_audio_path = Path(cleaned_build["audio_path"])
                final_audio_duration = cleaned_build["duration"]
                final_speech_timestamps = cleaned_build["speech_timestamps_final"]
                final_source_intervals_window = cleaned_build["selected_merged_source_intervals"]

                span_start_window_audio = cleaned_build["span_start_window_audio"]
                span_end_window_audio = cleaned_build["span_end_window_audio"]

                span_start_dialogue = round(window_start_in_dialogue + span_start_window_audio, 3)
                span_end_dialogue = round(window_start_in_dialogue + span_end_window_audio, 3)

            speech_content_duration = interval_duration([
                {
                    "start": x["source_start"],
                    "end": x["source_end"],
                }
                for x in final_speech_timestamps
            ])

            final_speech_ratio = final_audio_duration / max(window_audio_duration, 1e-6)

            if final_audio_duration < min_total_audio_sec:
                print(f"[SKIP] Final audio too short ({final_audio_duration:.2f}s): {sample_id}")
                stats["num_skipped_low_final_audio"] += 1
                continue

            if final_speech_ratio < min_speech_ratio:
                print(f"[SKIP] Low final speech ratio ({final_speech_ratio:.2f}): {sample_id}")
                stats["num_skipped_low_speech_ratio"] += 1
                continue

            try:
                acoustic_features, acoustic_summary = extract_parselmouth_features(final_audio_path)
            except Exception as ex:
                print(f"[WARN] Parselmouth feature extraction failed for {sample_id}: {ex}")
                acoustic_features = {}
                acoustic_summary = "acoustic features unavailable"

            if use_flamingo:
                try:
                    tone_trimmed_flamingo, flamingo_raw_trimmed = generate_flamingo_tone(
                        audio_path=final_audio_path,
                        model=flamingo_model,
                        processor=flamingo_processor,
                    )
                except Exception as ex:
                    print(f"[WARN] Flamingo final-audio failed for {sample_id}: {ex}")
                    tone_trimmed_flamingo = "unclear vocal tone"
                    flamingo_raw_trimmed = ""

                try:
                    tone_original_flamingo_cleaned, flamingo_raw_original = generate_flamingo_tone(
                        audio_path=source_wav_path,
                        model=flamingo_model,
                        processor=flamingo_processor,
                    )
                except Exception as ex:
                    print(f"[WARN] Flamingo source/window-audio failed for {sample_id}: {ex}")
                    tone_original_flamingo_cleaned = "unclear vocal tone"
                    flamingo_raw_original = ""

                if use_tone_extractor_llm and flamingo_raw_trimmed.strip():
                    try:
                        tone_original_llm_extracted = extract_tone_with_llm(
                            text=flamingo_raw_trimmed,
                            model_llm=model_llm,
                            tokenizer=tokenizer_llm,
                        )
                    except Exception as ex:
                        print(f"[WARN] Tone extractor LLM failed for {sample_id}: {ex}")
                        tone_original_llm_extracted = f"[tone]: {tone_trimmed_flamingo}"
                else:
                    tone_original_llm_extracted = f"[tone]: {tone_trimmed_flamingo}"

                if use_tone_extractor_llm and flamingo_raw_trimmed.strip():
                    try:
                        tone_llm_fused_with_acoustics, llm_fused_raw = extract_tone_with_llm_and_acoustics(
                            flamingo_raw_text=flamingo_raw_trimmed,
                            acoustic_summary=acoustic_summary,
                            acoustic_features=acoustic_features,
                            model_llm=model_llm,
                            tokenizer=tokenizer_llm,
                        )
                    except Exception as ex:
                        print(f"[WARN] Acoustic-fused LLM failed for {sample_id}: {ex}")
                        tone_llm_fused_with_acoustics = tone_original_llm_extracted
                        llm_fused_raw = ""
                else:
                    tone_llm_fused_with_acoustics = tone_original_llm_extracted
                    llm_fused_raw = ""

                final_tone = tone_llm_fused_with_acoustics

            else:
                tone_trimmed_flamingo = "not generated"
                flamingo_raw_trimmed = ""
                tone_original_flamingo_cleaned = "not generated"
                flamingo_raw_original = ""
                tone_original_llm_extracted = "not generated"
                tone_llm_fused_with_acoustics = "not generated"
                llm_fused_raw = ""
                final_tone = "not generated"

            speaker = "speaker1" if item["speaker_code"] in {"F", "M"} else "speaker_unknown"

            event = {
                "type": "speech_emotion",
                "dataset": "IEMOCAP",
                "split": split,

                "id": sample_id,
                "index": idx,
                "session": item["session"],
                "dialogue_id": item["dialogue_id"],
                "utterance_id": item["utt_id"],

                "speaker": speaker,
                "speaker_code": item["speaker_code"],

                "utterance": item["utterance"],
                "emotion": item["emotion"],
                "valence": item["valence"],
                "activation": item["activation"],
                "dominance": item["dominance"],

                "tone": final_tone,

                "tone_trimmed_flamingo": tone_trimmed_flamingo,
                "flamingo_raw_trimmed": flamingo_raw_trimmed,

                "tone_original_flamingo_cleaned": tone_original_flamingo_cleaned,
                "flamingo_raw_original": flamingo_raw_original,

                "tone_original_llm_extracted": tone_original_llm_extracted,

                "parselmouth_features": acoustic_features,
                "parselmouth_acoustic_summary": acoustic_summary,

                "tone_llm_fused_with_acoustics": tone_llm_fused_with_acoustics,
                "llm_fused_raw": llm_fused_raw,

                # final cleaned/cropped audio timeline
                "start": 0.0,
                "end": round(final_audio_duration, 3),
                "speech_start_final_audio": cleaned_build["target_start_final_audio"],
                "speech_end_final_audio": cleaned_build["target_end_final_audio"],
                "speech_timestamps_final": final_speech_timestamps,

                # source/window audio timeline
                "window_audio_start": 0.0,
                "window_audio_end": round(window_audio_duration, 3),
                "speech_start_window_audio": span_start_window_audio,
                "speech_end_window_audio": span_end_window_audio,

                # full dialogue timeline
                "window_start_in_dialogue": round(window_start_in_dialogue, 3),
                "window_end_in_dialogue": round(window_end_in_dialogue, 3),
                "speech_start_in_dialogue": span_start_dialogue,
                "speech_end_in_dialogue": span_end_dialogue,

                # raw annotation timestamps in full dialogue
                "dialogue_start": round(item["start"], 3),
                "dialogue_end": round(item["end"], 3),

                # VAD/chunk audit
                "speech_timestamps_window_local": speech_timestamps_window_local,
                "selected_chunk_intervals_window_local": selected_intervals,
                "rejected_chunk_intervals_window_local": rejected_intervals,
                "chunk_debug": chunk_debug,

                # fast path / cross-talk audit
                "used_annotation_fast_path": used_fast_path,
                "annotation_overlap_records": annotation_overlap_records,
                "boundary_trim_actions": cleaned_build.get("boundary_trim_actions", []),
                "cleaning_mode": cleaning_mode,
                "cleaning_decision": cleaning_decision,
                "selected_merged_source_intervals_window_local": final_source_intervals_window,

                # verification audit
                "cleaned_asr_text": verify["cleaned_asr_text"],
                "cleaned_similarity": verify["cleaned_similarity"],
                "cleaned_f1": verify["cleaned_f1"],
                "cleaned_precision": verify["cleaned_precision"],
                "cleaned_recall": verify["cleaned_recall"],
                "cleaned_matched_tokens": verify["cleaned_matched_tokens"],

                "verification_base_ok": verify.get("base_ok"),
                "verification_insertion_ok": verify.get("insertion_ok"),
                "insertion_rejection_stats": verify.get("insertion_rejection_stats"),

                "final_audio_duration": round(final_audio_duration, 3),
                "speech_duration_final": speech_content_duration,
                "speech_ratio_final": round(final_speech_ratio, 3),

                "cleaning_status": "safe_fastpath_with_boundary_trim_or_hybrid_crosstalk_aware",

                "dialogue_wav": str(dialogue_wav),
                "window_audio_path": str(source_wav_path),
                "trimmed_wav": str(final_audio_path),
                "source_emoeval": item["source_emoeval"],
                "transcription_file": item["transcription_file"],
            }

            event["text"] = build_target_text(event, timestamp_mode="final_audio")

            if cleaning_mode in {
                "continuous_crop",
                "annotation_fast_path_boundary_trimmed",
            }:
                event["alternative_text_original_clip_timestamps"] = build_target_text(
                    event,
                    timestamp_mode="original_window_audio",
                )
            else:
                event["alternative_text_original_clip_timestamps"] = None

            record = {
                "id": sample_id,
                "dataset": "IEMOCAP",
                "split": split,
                "num_segments": len(final_speech_timestamps),

                "audio_path": str(final_audio_path),
                "window_audio_path": str(source_wav_path),
                "dialogue_wav": str(dialogue_wav),

                "events": [event],

                "target_text": event["text"],
                "alternative_target_text_original_clip": event["alternative_text_original_clip_timestamps"],

                "instruction": (
                    "Describe the timestamped speech, vocal tone, "
                    "and affective event in the audio."
                ),
            }

            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            stats["num_written"] += 1

            if stats["num_written"] % 25 == 0:
                print(f"[OK] Written {stats['num_written']} IEMOCAP records")

    print(f"Saved JSONL: {output_jsonl}")
    print(f"Saved source/window audio to: {output_window_audio_dir}")
    print(f"Saved cleaned speech audio to: {output_clean_dir}")
    print(f"Written: {stats['num_written']}")
    print(f"Annotation fast path: {stats['num_annotation_fast_path']}")
    print(f"Fast-path boundary trimmed: {stats['num_fast_path_boundary_trimmed']}")
    print(f"Continuous crop: {stats['num_continuous_crop']}")
    print(f"Rebuilt chunks: {stats['num_rebuild_chunks']}")
    print(f"Reiteration attempted: {stats['num_reiteration_attempted']}")
    print(f"Reiteration success: {stats['num_reiteration_success']}")
    print(f"Reiteration failed: {stats['num_reiteration_failed']}")
    print(f"Skipped insertion rejection: {stats['num_skipped_insertion_rejection']}")
    print(f"Missing dialogue wavs: {stats['num_missing_wav']}")
    print(f"Failed cuts/read failures: {stats['num_cut_failed']}")
    print(f"Skipped fast-path no speech: {stats['num_skipped_fast_path_no_speech']}")
    print(f"Skipped fast-path short/low-ratio: {stats['num_skipped_fast_path_short']}")
    print(f"Skipped no speech: {stats['num_skipped_no_speech']}")
    print(f"Skipped no selected chunks: {stats['num_skipped_no_selected_chunks']}")
    print(f"Skipped cross-talk: {stats['num_skipped_crosstalk']}")
    print(f"Skipped verification failed: {stats['num_skipped_verification_failed']}")
    print(f"Skipped low final speech ratio: {stats['num_skipped_low_speech_ratio']}")
    print(f"Skipped final audio < {min_total_audio_sec:.2f}s: {stats['num_skipped_low_final_audio']}")


if __name__ == "__main__":
    build_iemocap_utterance_audio(
        iemocap_root=Path("./IEMOCAP/IEMOCAP_full_release"),
        output_root=Path("./iemocap_insertion_rejection_final"),
        split="all",
        sr=16000,

        allowed_emotions=None,
        max_samples=None,
        skip_bad_emotions=True,

        # Safe fast path:
        # use fast path only if opposite-speaker annotation overlap is below 0.05 s.
        use_annotation_fast_path=True,
        annotation_fast_path_overlap_sec=0.05,
        fast_path_min_speech_sec=0.40,
        fast_path_min_speech_ratio=0.05,

        # Small padding + boundary trim
        fast_path_left_pad_sec=0.05,
        fast_path_right_pad_sec=0.08,
        boundary_min_overlap_sec=0.02,
        boundary_guard_sec=0.02,

        # Full pipeline for overlap cases
        window_pad_sec=0.45,

        # VAD
        vad_threshold=0.22,
        min_speech_duration_ms=80,
        speech_pad_ms=90,

        # Whisper chunk selection
        whisper_model_name="large-v3",
        min_chunk_sec=0.30,
        min_chunk_precision=0.65,
        min_chunk_substring_similarity=0.50,

        # Cross-talk detection
        inner_crosstalk_sec_threshold=0.35,
        annotation_overlap_sec_threshold=0.12,
        non_speech_min_gap_sec=0.08,
        middle_crosstalk_policy="rebuild_chunks",

        # Continuous crop
        continuous_left_pad_sec=0.05,
        continuous_right_pad_sec=0.08,

        # Used only if middle_crosstalk_policy="rebuild_chunks"
        chunk_merge_gap_sec=0.08,
        chunk_silence_between_segments_sec=0.08,

        # Verify non-fast-path cleaned audio
        min_final_similarity=0.55,
        min_final_f1=0.55,

        # Filtering
        min_total_audio_sec=0.50,
        min_speech_ratio=0.05,

        # Tone models
        use_flamingo=True,
        flamingo_model_id="nvidia/audio-flamingo-next-think-hf",

        use_tone_extractor_llm=False,
        tone_extractor_model_id="Qwen/Qwen2.5-14B-Instruct",

        overwrite_audio=False,
    )