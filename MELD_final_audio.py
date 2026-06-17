
# from pathlib import Path
# from collections import defaultdict
# import json
# import re
# import subprocess
# import math
# import difflib
# import tempfile

# import numpy as np
# import pandas as pd
# import soundfile as sf
# import torch
# import parselmouth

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


# def normalize_name(x: str) -> str:
#     return re.sub(r"\s+", " ", str(x).strip())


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


# def interval_duration(intervals):
#     return round(sum(max(0.0, x["end"] - x["start"]) for x in intervals), 3)


# def get_span_from_intervals(intervals):
#     if len(intervals) == 0:
#         return None, None
#     intervals = sorted(intervals, key=lambda x: x["start"])
#     return round(intervals[0]["start"], 3), round(intervals[-1]["end"], 3)


# def pad_word_intervals(word_intervals, audio_duration, left_pad_sec=0.02, right_pad_sec=0.06):
#     padded = []

#     for w in word_intervals:
#         start = max(0.0, safe_float(w["start"]) - left_pad_sec)
#         end = min(audio_duration, safe_float(w["end"]) + right_pad_sec)

#         if end <= start:
#             continue

#         padded.append({
#             "word": w.get("word", ""),
#             "start": round(start, 3),
#             "end": round(end, 3),
#         })

#     return padded


# # =========================
# # Text matching helpers
# # =========================

# def token_overlap_stats(chunk_text: str, target_text: str):
#     """
#     Sequence-aware token overlap statistics.

#     The older version used set intersection, which ignored repeated words.
#     That can be misleading for utterances like "no no no" or for clips that
#     repeat a word from the gold text plus inserted speech. This version uses
#     difflib alignment and counts matched token occurrences instead of only
#     unique token types.
#     """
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

#     sm = difflib.SequenceMatcher(None, target_tokens, chunk_tokens)
#     matched = []

#     for tag, i1, i2, j1, j2 in sm.get_opcodes():
#         if tag == "equal":
#             matched.extend(chunk_tokens[j1:j2])

#     precision = len(matched) / max(1, len(chunk_tokens))
#     recall = len(matched) / max(1, len(target_tokens))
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



# def token_edit_distance(a_tokens, b_tokens):
#     """
#     Levenshtein edit distance over token lists.

#     This returns only the total edit distance. For full-utterance acceptance,
#     use token_edit_operation_counts(...) below so insertions can be rejected
#     while still allowing one or two substitutions/deletions.
#     """
#     n = len(a_tokens)
#     m = len(b_tokens)

#     dp = [[0] * (m + 1) for _ in range(n + 1)]

#     for i in range(n + 1):
#         dp[i][0] = i
#     for j in range(m + 1):
#         dp[0][j] = j

#     for i in range(1, n + 1):
#         for j in range(1, m + 1):
#             cost = 0 if a_tokens[i - 1] == b_tokens[j - 1] else 1
#             dp[i][j] = min(
#                 dp[i - 1][j] + 1,
#                 dp[i][j - 1] + 1,
#                 dp[i - 1][j - 1] + cost,
#             )

#     return dp[n][m]


# def token_edit_operation_counts(target_tokens, asr_tokens):
#     """
#     Compute token-level edit operation counts from target -> ASR.

#     Operation meanings:
#     - insertion: ASR has an extra token that is not needed to transform
#       the gold target into the ASR transcript. For the full-utterance shortcut,
#       insertion must be zero because inserted words can indicate extra speech.
#     - deletion: ASR missed a token from the gold target.
#     - substitution: ASR misheard one target token as another token.

#     This catches cases that simple set-based extra_tokens misses, such as:
#         target:  "I want coffee"
#         ASR:     "I I want coffee"
#     The second "I" is an insertion even though "I" exists in the target set.
#     """
#     n = len(target_tokens)
#     m = len(asr_tokens)

#     # Each cell stores a tuple:
#     # (total_cost, substitutions, deletions, insertions)
#     dp = [[None] * (m + 1) for _ in range(n + 1)]
#     dp[0][0] = (0, 0, 0, 0)

#     for i in range(1, n + 1):
#         cost, sub, dele, ins = dp[i - 1][0]
#         dp[i][0] = (cost + 1, sub, dele + 1, ins)

#     for j in range(1, m + 1):
#         cost, sub, dele, ins = dp[0][j - 1]
#         dp[0][j] = (cost + 1, sub, dele, ins + 1)

#     def better(candidate, current):
#         if current is None:
#             return candidate

#         # Primary: lower total edit distance.
#         if candidate[0] != current[0]:
#             return candidate if candidate[0] < current[0] else current

#         # Tie-breaker for this task:
#         # prefer alignments with fewer insertions, because insertions are
#         # the dangerous operation for full-utterance acceptance.
#         if candidate[3] != current[3]:
#             return candidate if candidate[3] < current[3] else current

#         # Then prefer fewer substitutions, then fewer deletions.
#         if candidate[1] != current[1]:
#             return candidate if candidate[1] < current[1] else current
#         if candidate[2] != current[2]:
#             return candidate if candidate[2] < current[2] else current

#         return current

#     for i in range(1, n + 1):
#         for j in range(1, m + 1):
#             best = None

#             # Match or substitution.
#             prev_cost, prev_sub, prev_del, prev_ins = dp[i - 1][j - 1]
#             if target_tokens[i - 1] == asr_tokens[j - 1]:
#                 cand = (prev_cost, prev_sub, prev_del, prev_ins)
#             else:
#                 cand = (prev_cost + 1, prev_sub + 1, prev_del, prev_ins)
#             best = better(cand, best)

#             # Deletion: ASR missed a target token.
#             prev_cost, prev_sub, prev_del, prev_ins = dp[i - 1][j]
#             cand = (prev_cost + 1, prev_sub, prev_del + 1, prev_ins)
#             best = better(cand, best)

#             # Insertion: ASR added an extra token.
#             prev_cost, prev_sub, prev_del, prev_ins = dp[i][j - 1]
#             cand = (prev_cost + 1, prev_sub, prev_del, prev_ins + 1)
#             best = better(cand, best)

#             dp[i][j] = best

#     total, substitutions, deletions, insertions = dp[n][m]
#     non_insertion_edits = substitutions + deletions

#     return {
#         "edit_distance": int(total),
#         "substitutions": int(substitutions),
#         "deletions": int(deletions),
#         "insertions": int(insertions),
#         "non_insertion_edits": int(non_insertion_edits),
#     }


# LAUGHTER_TOKENS = {
#     "laugh", "laughs", "laughed", "laughing", "laughter",
#     "giggle", "giggles", "giggling", "chuckle", "chuckles", "chuckling",
#     "haha", "hahaha", "hehe", "heh",
# }


# def contains_laughter_marker(text: str):
#     tokens = tokenize_text(text)
#     return any(t in LAUGHTER_TOKENS for t in tokens)


# def full_utterance_whisper_acceptance_check(
#     wav_path: Path,
#     utterance_text: str,
#     whisper_model,
#     language: str = "en",

#     min_similarity: float = 0.82,
#     min_f1: float = 0.75,
#     min_recall: float = 0.75,

#     max_extra_token_ratio: float = 0.0,
#     max_extra_tokens_abs: int = 0,

#     max_insertions_abs: int = 0,
#     max_non_insertion_edits_abs: int = 2,
#     max_non_insertion_edits_ratio: float = 0.25,
# ):
#     """
#     Accept the full original MELD utterance clip directly if Whisper large-v3
#     matches the gold utterance strongly.

#     This is conservative:
#     - allows Whisper to mishear or miss one or two words
#       through substitutions/deletions
#     - does not allow insertions, because inserted ASR tokens may indicate
#       extra speech inside or around the utterance
#     - rejects if Whisper explicitly hears laughter/laughing tokens
#     - otherwise falls back to the normal VAD/chunk pipeline
#     """
#     full_asr_text, _ = transcribe_audio_whisper(
#         wav_path=wav_path,
#         whisper_model=whisper_model,
#         language=language,
#     )

#     target_tokens = tokenize_text(utterance_text)
#     asr_tokens = tokenize_text(full_asr_text)

#     overlap = token_overlap_stats(full_asr_text, utterance_text)
#     sim = sequence_similarity(full_asr_text, utterance_text)

#     target_set = set(target_tokens)
#     asr_set = set(asr_tokens)

#     extra_tokens = [t for t in asr_tokens if t not in target_set]
#     missing_tokens = [t for t in target_tokens if t not in asr_set]

#     extra_token_ratio = len(extra_tokens) / max(1, len(target_tokens))

#     edit_counts = token_edit_operation_counts(target_tokens, asr_tokens)
#     edit_dist = edit_counts["edit_distance"]
#     edit_dist_ratio = edit_dist / max(1, len(target_tokens))
#     insertion_count = edit_counts["insertions"]
#     non_insertion_edits = edit_counts["non_insertion_edits"]
#     non_insertion_edits_ratio = non_insertion_edits / max(1, len(target_tokens))

#     has_laughter_marker = contains_laughter_marker(full_asr_text)

#     # Very short utterances are dangerous because one extra token can be a full extra phrase.
#     if len(target_tokens) <= 3:
#         local_max_extra_tokens_abs = 0
#         local_max_extra_token_ratio = 0.0
#         local_max_insertions_abs = 0
#         local_max_non_insertion_edits_abs = 1
#         local_min_similarity = 0.86
#         local_min_f1 = 0.80
#         local_min_recall = 0.80
#     else:
#         local_max_extra_tokens_abs = max_extra_tokens_abs
#         local_max_extra_token_ratio = max_extra_token_ratio
#         local_max_insertions_abs = max_insertions_abs
#         local_max_non_insertion_edits_abs = max_non_insertion_edits_abs
#         local_min_similarity = min_similarity
#         local_min_f1 = min_f1
#         local_min_recall = min_recall

#     high_text_match = (
#         sim >= local_min_similarity
#         or overlap["f1"] >= local_min_f1
#     )

#     enough_target_coverage = overlap["recall"] >= local_min_recall

#     no_insertions = insertion_count <= local_max_insertions_abs

#     # Kept as an extra safety/debug check. With no_insertions=True, this should
#     # usually also be true, but this catches unordered/set-level extra words too.
#     not_too_many_extra_words = (
#         len(extra_tokens) <= local_max_extra_tokens_abs
#         and extra_token_ratio <= local_max_extra_token_ratio
#     )

#     non_insertion_edit_distance_ok = (
#         non_insertion_edits <= local_max_non_insertion_edits_abs
#         or non_insertion_edits_ratio <= max_non_insertion_edits_ratio
#     )

#     accept = (
#         high_text_match
#         and enough_target_coverage
#         and no_insertions
#         and not_too_many_extra_words
#         and non_insertion_edit_distance_ok
#         and not has_laughter_marker
#     )

#     if accept:
#         reason = "full_utterance_high_match_no_excess_extra_words"
#     elif has_laughter_marker:
#         reason = "full_utterance_laughter_marker_detected"
#     elif not no_insertions:
#         reason = "full_utterance_has_inserted_tokens"
#     elif not not_too_many_extra_words:
#         reason = "full_utterance_too_many_extra_words"
#     elif not enough_target_coverage:
#         reason = "full_utterance_low_recall"
#     elif not non_insertion_edit_distance_ok:
#         reason = "full_utterance_high_non_insertion_edit_distance"
#     else:
#         reason = "full_utterance_low_match"

#     return {
#         "accept": bool(accept),
#         "full_asr_text": full_asr_text,
#         "similarity": sim,
#         "precision": overlap["precision"],
#         "recall": overlap["recall"],
#         "f1": overlap["f1"],
#         "matched_tokens": overlap["matched_tokens"],
#         "target_tokens": target_tokens,
#         "asr_tokens": asr_tokens,
#         "extra_tokens": extra_tokens,
#         "missing_tokens": missing_tokens,
#         "extra_token_ratio": round(extra_token_ratio, 4),
#         "token_edit_distance": edit_dist,
#         "token_edit_distance_ratio": round(edit_dist_ratio, 4),
#         "token_substitutions": edit_counts["substitutions"],
#         "token_deletions": edit_counts["deletions"],
#         "token_insertions": edit_counts["insertions"],
#         "token_non_insertion_edits": edit_counts["non_insertion_edits"],
#         "token_non_insertion_edits_ratio": round(non_insertion_edits_ratio, 4),
#         "has_laughter_marker": bool(has_laughter_marker),
#         "reason": reason,
#     }


# # =========================
# # MELD metadata parsing
# # =========================

# def read_meld_csv(csv_path: Path, split_name: str):
#     df = pd.read_csv(csv_path)
#     df.columns = [str(c).strip() for c in df.columns]

#     def pick_col(candidates, required=True):
#         for c in candidates:
#             if c in df.columns:
#                 return c
#         if required:
#             raise ValueError(f"Missing required MELD column. Tried: {candidates}")
#         return None

#     dialogue_col = pick_col(["Dialogue_ID", "Old_Dialogue_ID"])
#     utterance_id_col = pick_col(["Utterance_ID", "Old_Utterance_ID"])
#     speaker_col = pick_col(["Speaker", "Actor", "Actor_Name", "Speaker_Name"])
#     utterance_col = pick_col(["Utterance", "Text"], required=False)
#     emotion_col = pick_col(["Emotion"], required=False)
#     sentiment_col = pick_col(["Sentiment"], required=False)
#     season_col = pick_col(["Season"], required=False)
#     episode_col = pick_col(["Episode"], required=False)

#     items = []
#     for idx, row in df.iterrows():
#         emotion = row[emotion_col] if emotion_col is not None else None
#         speaker = row[speaker_col]
#         utterance_text = row[utterance_col] if utterance_col is not None else ""

#         items.append({
#             "split": split_name,
#             "row_index": int(idx),
#             "dialogue_id": int(row[dialogue_col]),
#             "utterance_id": int(row[utterance_id_col]),
#             "speaker_name": normalize_name(speaker),
#             "utterance": "" if pd.isna(utterance_text) else str(utterance_text).strip(),
#             "emotion": None if emotion_col is None or pd.isna(emotion) else str(emotion).strip(),
#             "sentiment": None if sentiment_col is None or pd.isna(row[sentiment_col]) else str(row[sentiment_col]).strip(),
#             "season": None if season_col is None or pd.isna(row[season_col]) else int(row[season_col]),
#             "episode": None if episode_col is None or pd.isna(row[episode_col]) else int(row[episode_col]),
#             "source_csv": str(csv_path),
#         })

#     return items


# def collect_meld_items(meld_csv_root: Path):
#     split_files = [
#         ("train", meld_csv_root / "train_sent_emo.csv"),
#         ("dev", meld_csv_root / "dev_sent_emo.csv"),
#         ("test", meld_csv_root / "test_sent_emo.csv"),
#     ]

#     all_items = []
#     for split_name, csv_path in split_files:
#         if not csv_path.exists():
#             print(f"[WARN] Missing MELD CSV: {csv_path}")
#             continue
#         all_items.extend(read_meld_csv(csv_path, split_name))

#     return all_items


# # =========================
# # MELD media lookup
# # =========================

# def build_media_stem_index(media_root: Path):
#     exts = {".wav", ".mp3", ".flac", ".m4a", ".mp4", ".avi", ".mov", ".mkv"}
#     index = defaultdict(list)

#     for p in media_root.rglob("*"):
#         if p.is_file() and p.suffix.lower() in exts:
#             index[p.stem.lower()].append(p)

#     return dict(index)


# def find_meld_media_path(item, media_index):
#     d = item["dialogue_id"]
#     u = item["utterance_id"]

#     candidate_stems = [
#         f"dia{d}_utt{u}",
#         f"dia{d}_utt{u:04d}",
#         f"dialogue_{d}_utt_{u}",
#         f"dialogue{d}_utt{u}",
#         f"{d}_{u}",
#     ]

#     for stem in candidate_stems:
#         paths = media_index.get(stem.lower(), [])
#         if paths:
#             paths = sorted(
#                 paths,
#                 key=lambda p: (
#                     p.suffix.lower() not in {".wav", ".flac", ".mp3", ".m4a"},
#                     str(p),
#                 ),
#             )
#             return paths[0]

#     return None


# # =========================
# # Audio extraction / loading
# # =========================

# def extract_audio_to_wav(
#     source_media: Path,
#     out_wav: Path,
#     sr: int = 16000,
#     overwrite: bool = False,
# ):
#     out_wav.parent.mkdir(parents=True, exist_ok=True)

#     if out_wav.exists() and not overwrite:
#         return True

#     cmd = [
#         "ffmpeg", "-y",
#         "-i", str(source_media),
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

# def load_silero_vad(use_onnx: bool = False):
#     """
#     Load Silero VAD from the installed `silero-vad` package instead of
#     `torch.hub.load(...)`.

#     Install:
#         pip install silero-vad

#     This avoids Torch Hub cache/version surprises while keeping the same
#     downstream return format used by the rest of the pipeline:
#         model, get_speech_timestamps, read_audio
#     """
#     from silero_vad import (
#         load_silero_vad as _load_silero_vad,
#         read_audio,
#         get_speech_timestamps,
#     )

#     model = _load_silero_vad(onnx=use_onnx)
#     return model, get_speech_timestamps, read_audio


# def get_speech_timestamps_silero(
#     wav_path: Path,
#     model,
#     get_speech_timestamps,
#     read_audio,
#     sr: int = 16000,
#     threshold: float = 0.35,
#     min_speech_duration_ms: int = 120,
#     speech_pad_ms: int = 60,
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



# # =========================
# # rVADfast VAD
# # =========================

# def load_rvadfast_vad():
#     """
#     Load rVADfast.

#     Install:
#         pip install rVADfast

#     rVADfast returns binary VAD labels and timestamps. The helper below converts
#     them into the same interval format used by Silero:
#         [{"start": ..., "end": ...}, ...]
#     """
#     try:
#         from rVADfast import rVADfast
#     except ImportError as e:
#         raise ImportError(
#             "Could not import rVADfast. Install it with:\n"
#             "    pip install rVADfast\n"
#             "Then set vad_backend='rvad'."
#         ) from e

#     return rVADfast()


# def _normalize_rvad_time_values(values, audio_duration: float, sr: int):
#     """
#     rVADfast timestamps are normally in seconds. This guard also handles
#     timestamp arrays that are accidentally sample indices.
#     """
#     arr = np.asarray(values, dtype=np.float64)

#     if arr.size == 0:
#         return arr

#     max_val = float(np.nanmax(arr))
#     if max_val > audio_duration + 1.0:
#         # Looks like sample indices rather than seconds.
#         arr = arr / float(sr)

#     return arr


# def _merge_and_filter_vad_intervals(
#     intervals,
#     audio_duration: float,
#     min_speech_duration_ms: int = 120,
#     speech_pad_ms: int = 20,
#     merge_gap_sec: float = 0.05,
# ):
#     min_dur = max(0.0, safe_float(min_speech_duration_ms, 0.0) / 1000.0)
#     pad = max(0.0, safe_float(speech_pad_ms, 0.0) / 1000.0)

#     padded = []
#     for seg in intervals:
#         s = max(0.0, safe_float(seg.get("start", 0.0), 0.0) - pad)
#         e = min(audio_duration, safe_float(seg.get("end", 0.0), 0.0) + pad)
#         if e > s and (e - s) >= min_dur:
#             padded.append({"start": round(s, 3), "end": round(e, 3)})

#     return merge_intervals(padded, gap_sec=merge_gap_sec)


# def _rvad_labels_to_intervals(vad_labels, vad_timestamps, audio_duration: float, sr: int):
#     """
#     Convert rVADfast outputs to intervals.

#     Handles both common output shapes:
#     - vad_timestamps as explicit Nx2 start/end intervals
#     - vad_labels as a frame-level binary mask with per-frame timestamps
#     """
#     labels = np.asarray(vad_labels).reshape(-1)
#     timestamps = np.asarray(vad_timestamps)

#     intervals = []

#     # Case 1: timestamps are already start/end pairs.
#     if timestamps.ndim == 2 and timestamps.shape[1] >= 2:
#         ts = _normalize_rvad_time_values(timestamps[:, :2], audio_duration, sr)
#         for row in ts:
#             start = safe_float(row[0], 0.0)
#             end = safe_float(row[1], 0.0)
#             if end > start:
#                 intervals.append({"start": start, "end": end})
#         return intervals

#     # Case 2: labels are frame-level and timestamps are per-frame times.
#     if labels.size == 0:
#         return []

#     speech = labels.astype(float) > 0.5

#     if timestamps.size == labels.size:
#         times = _normalize_rvad_time_values(timestamps.reshape(-1), audio_duration, sr)
#         diffs = np.diff(times)
#         valid_diffs = diffs[diffs > 0]
#         frame_step = float(np.median(valid_diffs)) if valid_diffs.size > 0 else 0.01
#     else:
#         # Conservative fallback. rVADfast commonly works at frame level.
#         frame_step = 0.01
#         times = np.arange(labels.size, dtype=np.float64) * frame_step

#     i = 0
#     while i < len(speech):
#         if not speech[i]:
#             i += 1
#             continue

#         j = i
#         while j + 1 < len(speech) and speech[j + 1]:
#             j += 1

#         start = float(times[i])
#         end = float(times[j] + frame_step)
#         if end > start:
#             intervals.append({"start": start, "end": end})

#         i = j + 1

#     return intervals


# def get_speech_timestamps_rvadfast(
#     wav_path: Path,
#     vad_model,
#     sr: int = 16000,
#     min_speech_duration_ms: int = 120,
#     speech_pad_ms: int = 20,
#     merge_gap_sec: float = 0.05,
# ):
#     """
#     Run rVADfast and return Silero-compatible speech timestamps.

#     Note:
#     - rVADfast does not use Silero's probability threshold.
#     - `speech_pad_ms` and `min_speech_duration_ms` are applied here after
#       converting rVAD labels into intervals.
#     """
#     y, loaded_sr = load_wav_mono(wav_path)
#     if loaded_sr != sr:
#         raise ValueError(f"Expected {sr} Hz but found {loaded_sr}")

#     y = y.astype(np.float32)
#     audio_duration = len(y) / sr

#     vad_labels, vad_timestamps = vad_model(y, sr)
#     raw_intervals = _rvad_labels_to_intervals(
#         vad_labels=vad_labels,
#         vad_timestamps=vad_timestamps,
#         audio_duration=audio_duration,
#         sr=sr,
#     )

#     return _merge_and_filter_vad_intervals(
#         raw_intervals,
#         audio_duration=audio_duration,
#         min_speech_duration_ms=min_speech_duration_ms,
#         speech_pad_ms=speech_pad_ms,
#         merge_gap_sec=merge_gap_sec,
#     )


# def load_vad_backend(
#     vad_backend: str = "silero",
#     silero_use_onnx: bool = False,
# ):
#     vad_backend = str(vad_backend or "silero").strip().lower()

#     if vad_backend == "silero":
#         model, get_speech_timestamps, read_audio = load_silero_vad(use_onnx=silero_use_onnx)
#         return {
#             "backend": "silero",
#             "model": model,
#             "get_speech_timestamps": get_speech_timestamps,
#             "read_audio": read_audio,
#         }

#     if vad_backend in {"rvad", "rvadfast"}:
#         model = load_rvadfast_vad()
#         return {
#             "backend": "rvad",
#             "model": model,
#             "get_speech_timestamps": None,
#             "read_audio": None,
#         }

#     raise ValueError(
#         f"Unsupported vad_backend={vad_backend!r}. "
#         "Use 'silero' or 'rvad'."
#     )


# def get_speech_timestamps_vad_backend(
#     wav_path: Path,
#     vad_state: dict,
#     sr: int = 16000,
#     threshold: float = 0.35,
#     min_speech_duration_ms: int = 120,
#     speech_pad_ms: int = 20,
#     rvad_merge_gap_ms: int = 80,
# ):
#     backend = str(vad_state.get("backend", "silero")).lower()

#     if backend == "silero":
#         return get_speech_timestamps_silero(
#             wav_path=wav_path,
#             model=vad_state["model"],
#             get_speech_timestamps=vad_state["get_speech_timestamps"],
#             read_audio=vad_state["read_audio"],
#             sr=sr,
#             threshold=threshold,
#             min_speech_duration_ms=min_speech_duration_ms,
#             speech_pad_ms=speech_pad_ms,
#         )

#     if backend == "rvad":
#         return get_speech_timestamps_rvadfast(
#             wav_path=wav_path,
#             vad_model=vad_state["model"],
#             sr=sr,
#             min_speech_duration_ms=min_speech_duration_ms,
#             speech_pad_ms=speech_pad_ms,
#             merge_gap_sec=max(0.0, safe_float(rvad_merge_gap_ms, 0.0) / 1000.0),
#         )

#     raise ValueError(f"Unsupported VAD backend in vad_state: {backend!r}")



# # =========================
# # Whisper / WhisperX
# # =========================

# def load_whisper_asr(
#     model_name: str = "large-v3",
#     device: str | None = None,
# ):
#     import whisper

#     if device is None:
#         device = "cuda" if torch.cuda.is_available() else "cpu"

#     model = whisper.load_model(model_name, device=device)
#     return model


# def transcribe_audio_whisper(
#     wav_path: Path,
#     whisper_model,
#     language: str = "en",
# ):
#     try:
#         result = whisper_model.transcribe(
#             str(wav_path),
#             language=language,
#             fp16=torch.cuda.is_available(),
#             verbose=False,
#             temperature=0.0,
#             condition_on_previous_text=False,
#             word_timestamps=False,
#             no_speech_threshold=0.60,
#             logprob_threshold=-1.0,
#             compression_ratio_threshold=2.4,
#         )
#         text = result.get("text", "")
#         return text.strip(), result
#     except Exception:
#         return "", {}


# def transcribe_chunk_array_with_whisper(
#     y: np.ndarray,
#     sr: int,
#     whisper_model,
#     language: str = "en",
# ):
#     if y is None or len(y) == 0:
#         return "", {}

#     tmp_path = write_temp_wav(y, sr)
#     try:
#         text, result = transcribe_audio_whisper(
#             tmp_path,
#             whisper_model=whisper_model,
#             language=language,
#         )
#         return text, result
#     finally:
#         if tmp_path.exists():
#             tmp_path.unlink()


# def load_whisperx_models(
#     asr_model_name: str = "large-v3",
#     device: str | None = None,
#     compute_type: str | None = None,
# ):
#     import whisperx

#     if device is None:
#         device = "cuda" if torch.cuda.is_available() else "cpu"

#     if compute_type is None:
#         compute_type = "float16" if device == "cuda" else "int8"

#     asr_model = whisperx.load_model(
#         asr_model_name,
#         device=device,
#         compute_type=compute_type,
#     )

#     return whisperx, asr_model, device


# def align_known_utterance_text_with_whisperx(
#     wav_path: Path,
#     utterance_text: str,
#     whisperx_module,
#     asr_model,
#     device: str,
#     speech_start: float,
#     speech_end: float,
# ):
#     utterance_text = str(utterance_text).strip()
#     if not utterance_text:
#         return None

#     audio = whisperx_module.load_audio(str(wav_path))

#     try:
#         asr_result = asr_model.transcribe(audio, batch_size=1, language="en")
#     except Exception as e:
#         print(f"[WARN] WhisperX ASR failed: {e}")
#         return None

#     language = "en"
#     align_model, metadata = whisperx_module.load_align_model(
#         language_code=language,
#         device=device,
#     )

#     seed_segments = [{
#         "text": utterance_text,
#         "start": float(speech_start),
#         "end": float(speech_end),
#     }]

#     aligned = whisperx_module.align(
#         seed_segments,
#         align_model,
#         metadata,
#         audio,
#         device,
#         return_char_alignments=False,
#     )

#     return aligned


# def extract_word_intervals_from_alignment(aligned_result):
#     if aligned_result is None:
#         return []

#     segments = aligned_result.get("segments", [])
#     word_intervals = []

#     for seg in segments:
#         for w in seg.get("words", []):
#             start = w.get("start")
#             end = w.get("end")
#             word = str(w.get("word", "")).strip()

#             if start is None or end is None:
#                 continue
#             if end <= start:
#                 continue

#             word_intervals.append({
#                 "word": word,
#                 "start": round(float(start), 3),
#                 "end": round(float(end), 3),
#             })

#     return word_intervals


# # =========================
# # Chunk selection
# # =========================

# def apply_asymmetric_padding_to_interval(
#     start_sec: float,
#     end_sec: float,
#     audio_duration: float,
#     left_pad_sec: float = 0.06,
#     right_pad_sec: float = 0.02,
# ):
#     """
#     Add more padding before the selected speech chunk than after it.

#     Motivation:
#     - keep word onsets and emotional lead-in breaths
#     - avoid keeping long laughter/noise tails caused by VAD right padding
#     """
#     start_sec = safe_float(start_sec, 0.0)
#     end_sec = safe_float(end_sec, 0.0)
#     audio_duration = max(0.0, safe_float(audio_duration, 0.0))

#     start = max(0.0, start_sec - left_pad_sec)
#     end = min(audio_duration, end_sec + right_pad_sec)

#     if end <= start:
#         return None

#     return {
#         "start": round(start, 3),
#         "end": round(end, 3),
#         "left_pad_sec": round(left_pad_sec, 3),
#         "right_pad_sec": round(right_pad_sec, 3),
#     }


# def score_audio_interval_against_target(
#     y_full: np.ndarray,
#     sr: int,
#     start_sec: float,
#     end_sec: float,
#     utterance_text: str,
#     whisper_model,
#     language: str = "en",
# ):
#     """
#     Transcribe an interval with Whisper and score it against the gold utterance.

#     This is used after a chunk is already selected to decide whether boundary
#     trimming helped or hurt. It explicitly tracks inserted/extra tokens because
#     those usually indicate non-target speech around the head/tail.
#     """
#     start_sec = safe_float(start_sec, 0.0)
#     end_sec = safe_float(end_sec, 0.0)

#     s = max(0, int(round(start_sec * sr)))
#     e = min(len(y_full), int(round(end_sec * sr)))

#     if e <= s:
#         return {
#             "asr_text": "",
#             "similarity": 0.0,
#             "precision": 0.0,
#             "recall": 0.0,
#             "f1": 0.0,
#             "matched_tokens": [],
#             "target_tokens": tokenize_text(utterance_text),
#             "asr_tokens": [],
#             "extra_tokens": [],
#             "missing_tokens": tokenize_text(utterance_text),
#             "token_edit_distance": 999,
#             "token_substitutions": 999,
#             "token_deletions": 999,
#             "token_insertions": 999,
#             "token_non_insertion_edits": 999,
#             "has_laughter_marker": False,
#             "contamination_score": 999,
#             "interval_start": round(start_sec, 3),
#             "interval_end": round(end_sec, 3),
#             "duration": 0.0,
#             "valid_audio": False,
#         }

#     interval_y = y_full[s:e]
#     asr_text, _ = transcribe_chunk_array_with_whisper(
#         interval_y,
#         sr=sr,
#         whisper_model=whisper_model,
#         language=language,
#     )

#     target_tokens = tokenize_text(utterance_text)
#     asr_tokens = tokenize_text(asr_text)

#     overlap = token_overlap_stats(asr_text, utterance_text)
#     sim = sequence_similarity(asr_text, utterance_text)

#     target_set = set(target_tokens)
#     asr_set = set(asr_tokens)

#     extra_tokens = [t for t in asr_tokens if t not in target_set]
#     missing_tokens = [t for t in target_tokens if t not in asr_set]

#     edit_counts = token_edit_operation_counts(target_tokens, asr_tokens)
#     has_laughter_marker = contains_laughter_marker(asr_text)

#     # Insertions are counted twice because repeated/inserted words are more
#     # dangerous than set-level extra tokens for this cleaning task.
#     contamination_score = (
#         len(extra_tokens)
#         + 2 * edit_counts["insertions"]
#         + (3 if has_laughter_marker else 0)
#     )

#     return {
#         "asr_text": asr_text,
#         "similarity": sim,
#         "precision": overlap["precision"],
#         "recall": overlap["recall"],
#         "f1": overlap["f1"],
#         "matched_tokens": overlap["matched_tokens"],
#         "target_tokens": target_tokens,
#         "asr_tokens": asr_tokens,
#         "extra_tokens": extra_tokens,
#         "missing_tokens": missing_tokens,
#         "token_edit_distance": edit_counts["edit_distance"],
#         "token_substitutions": edit_counts["substitutions"],
#         "token_deletions": edit_counts["deletions"],
#         "token_insertions": edit_counts["insertions"],
#         "token_non_insertion_edits": edit_counts["non_insertion_edits"],
#         "has_laughter_marker": bool(has_laughter_marker),
#         "contamination_score": int(contamination_score),
#         "interval_start": round(start_sec, 3),
#         "interval_end": round(end_sec, 3),
#         "duration": round((e - s) / sr, 3),
#         "valid_audio": True,
#     }


# def score_needs_boundary_trim(score: dict):
#     """
#     Decide whether an interval is worth trying to trim at the head/tail.
#     """
#     return (
#         len(score.get("extra_tokens", [])) > 0
#         or safe_float(score.get("token_insertions", 0), 0) > 0
#         or bool(score.get("has_laughter_marker", False))
#     )


# def boundary_trim_is_safe_and_better(
#     original_score: dict,
#     candidate_score: dict,
#     trim_min_recall: float | None = None,
#     trim_min_similarity: float | None = None,
#     trim_recall_drop_tolerance: float = 0.0,
#     trim_similarity_drop_tolerance: float = 0.0,
#     trim_f1_drop_tolerance: float = 0.0,

#     # Default keeps the older behavior. The final post-WhisperX grid pass can
#     # relax this so a tiny metric-preserving tail cut is still allowed when the
#     # second speaker is audible but Whisper does not transcribe it as an
#     # inserted token.
#     require_contamination_improvement: bool = True,
#     allow_equal_contamination_if_shorter: bool = False,
#     min_trim_sec_for_equal_contamination: float = 0.01,
# ):
#     """
#     Accept a head/tail trim by comparing it to the pre-trim interval.

#     Default behavior:
#     - candidate must reduce contamination
#     - recall/similarity/F1 must not drop beyond tolerance

#     Final post-WhisperX behavior can optionally allow a shorter candidate with
#     equal contamination, because very short other-speaker tails are sometimes
#     audible but not transcribed by Whisper. This relaxed path is intended only
#     for the final post-WhisperX cleanup, not for early chunk selection.
#     """
#     if not candidate_score.get("valid_audio", False):
#         return False

#     original_contamination = safe_float(original_score.get("contamination_score", 0), 0)
#     candidate_contamination = safe_float(candidate_score.get("contamination_score", 0), 0)

#     original_duration = safe_float(original_score.get("duration", 0.0), 0.0)
#     candidate_duration = safe_float(candidate_score.get("duration", 0.0), 0.0)
#     duration_reduction = max(0.0, original_duration - candidate_duration)

#     contamination_improved = candidate_contamination < original_contamination

#     equal_or_better_contamination_and_shorter = (
#         allow_equal_contamination_if_shorter
#         and candidate_contamination <= original_contamination
#         and duration_reduction >= safe_float(min_trim_sec_for_equal_contamination, 0.0)
#     )

#     contamination_condition = (
#         contamination_improved
#         if require_contamination_improvement
#         else (contamination_improved or equal_or_better_contamination_and_shorter)
#     )

#     original_recall = safe_float(original_score.get("recall", 0.0), 0.0)
#     candidate_recall = safe_float(candidate_score.get("recall", 0.0), 0.0)

#     original_similarity = safe_float(original_score.get("similarity", 0.0), 0.0)
#     candidate_similarity = safe_float(candidate_score.get("similarity", 0.0), 0.0)

#     original_f1 = safe_float(original_score.get("f1", 0.0), 0.0)
#     candidate_f1 = safe_float(candidate_score.get("f1", 0.0), 0.0)

#     recall_drop = original_recall - candidate_recall
#     similarity_drop = original_similarity - candidate_similarity
#     f1_drop = original_f1 - candidate_f1

#     target_match_not_hurt_too_much = (
#         recall_drop <= trim_recall_drop_tolerance
#         and similarity_drop <= trim_similarity_drop_tolerance
#         and f1_drop <= trim_f1_drop_tolerance
#     )

#     candidate_score["boundary_trim_relative_comparison"] = {
#         "uses_absolute_recall_or_similarity_thresholds": False,
#         "require_contamination_improvement": bool(require_contamination_improvement),
#         "allow_equal_contamination_if_shorter": bool(allow_equal_contamination_if_shorter),
#         "min_trim_sec_for_equal_contamination": round(
#             safe_float(min_trim_sec_for_equal_contamination, 0.0), 4
#         ),
#         "original_contamination_score": round(original_contamination, 4),
#         "candidate_contamination_score": round(candidate_contamination, 4),
#         "contamination_improved": bool(contamination_improved),
#         "duration_reduction": round(duration_reduction, 4),
#         "equal_or_better_contamination_and_shorter": bool(equal_or_better_contamination_and_shorter),
#         "contamination_condition": bool(contamination_condition),
#         "original_recall": round(original_recall, 4),
#         "candidate_recall": round(candidate_recall, 4),
#         "recall_drop": round(recall_drop, 4),
#         "max_recall_drop": round(trim_recall_drop_tolerance, 4),
#         "original_similarity": round(original_similarity, 4),
#         "candidate_similarity": round(candidate_similarity, 4),
#         "similarity_drop": round(similarity_drop, 4),
#         "max_similarity_drop": round(trim_similarity_drop_tolerance, 4),
#         "original_f1": round(original_f1, 4),
#         "candidate_f1": round(candidate_f1, 4),
#         "f1_drop": round(f1_drop, 4),
#         "max_f1_drop": round(trim_f1_drop_tolerance, 4),
#         "target_match_not_hurt_too_much": bool(target_match_not_hurt_too_much),
#     }

#     return bool(contamination_condition and target_match_not_hurt_too_much)




# def asr_metric_drop_guard_is_safe(
#     original_score: dict,
#     candidate_score: dict,
#     guard_name: str = "main",
#     max_metric_drop: float = 0.0,
#     metrics=("precision", "recall", "f1", "similarity"),
# ):
#     """
#     Relative ASR metric guard.

#     The candidate is accepted only if every selected metric is preserved
#     relative to the original interval for the same ASR model.

#     With max_metric_drop=0.0:
#         candidate_metric >= original_metric

#     This intentionally does NOT require zero insertions and does NOT require
#     insertion/contamination improvement. Those are handled separately by the
#     normal boundary-trim improvement logic. This guard only answers:
#         "Did this crop make the ASR-vs-gold match worse for this model?"
#     """
#     guard_name = str(guard_name or "asr")

#     if original_score is None or candidate_score is None:
#         return False, {
#             "enabled": True,
#             "guard_name": guard_name,
#             "passed": False,
#             "reason": "missing_original_or_candidate_score",
#         }

#     if not original_score.get("valid_audio", True):
#         return False, {
#             "enabled": True,
#             "guard_name": guard_name,
#             "passed": False,
#             "reason": "original_score_invalid_audio",
#         }

#     if not candidate_score.get("valid_audio", False):
#         return False, {
#             "enabled": True,
#             "guard_name": guard_name,
#             "passed": False,
#             "reason": "candidate_score_invalid_audio",
#         }

#     max_metric_drop = max(0.0, safe_float(max_metric_drop, 0.0))
#     metric_results = {}
#     failed_metrics = []

#     for metric in metrics:
#         original_value = safe_float(original_score.get(metric), 0.0)
#         candidate_value = safe_float(candidate_score.get(metric), 0.0)
#         drop = original_value - candidate_value
#         passed = drop <= max_metric_drop + 1e-9

#         metric_results[metric] = {
#             "original": round(original_value, 4),
#             "candidate": round(candidate_value, 4),
#             "drop": round(drop, 4),
#             "max_allowed_drop": round(max_metric_drop, 4),
#             "passed": bool(passed),
#         }

#         if not passed:
#             failed_metrics.append(metric)

#     passed = len(failed_metrics) == 0

#     return bool(passed), {
#         "enabled": True,
#         "guard_name": guard_name,
#         "passed": bool(passed),
#         "reason": "passed" if passed else "metric_drop",
#         "metrics_checked": list(metrics),
#         "failed_metrics": failed_metrics,
#         "metric_results": metric_results,
#         "max_metric_drop": round(max_metric_drop, 4),
#         "original_asr_text": original_score.get("asr_text", ""),
#         "candidate_asr_text": candidate_score.get("asr_text", ""),
#     }


# def weak_boundary_guard_is_safe(
#     original_weak_score: dict,
#     candidate_weak_score: dict,
#     max_metric_drop: float = 0.0,
#     metrics=("precision", "recall", "f1", "similarity"),
#     require_no_new_insertions: bool = False,
#     require_no_contamination_increase: bool = False,
# ):
#     """
#     Backward-compatible wrapper for the tiny/base Whisper guard.

#     Current intended behavior:
#     - compare tiny/base original vs tiny/base candidate
#     - reject if any selected metric drops
#     - do not reject only because insertions remain
#     - do not reject only because contamination remains

#     The insertion/contamination arguments are kept only for compatibility with
#     older call sites/debug configs. They are no longer part of the recommended
#     strict boundary-phoneme guard.
#     """
#     passed, debug = asr_metric_drop_guard_is_safe(
#         original_score=original_weak_score,
#         candidate_score=candidate_weak_score,
#         guard_name="weak_boundary_guard",
#         max_metric_drop=max_metric_drop,
#         metrics=metrics,
#     )

#     original_insertions = safe_float((original_weak_score or {}).get("token_insertions", 0), 0)
#     candidate_insertions = safe_float((candidate_weak_score or {}).get("token_insertions", 0), 0)
#     original_contamination = safe_float((original_weak_score or {}).get("contamination_score", 0), 0)
#     candidate_contamination = safe_float((candidate_weak_score or {}).get("contamination_score", 0), 0)

#     debug.update({
#         "require_no_new_insertions": bool(require_no_new_insertions),
#         "original_token_insertions": round(original_insertions, 4),
#         "candidate_token_insertions": round(candidate_insertions, 4),
#         "insertions_not_worse": bool(candidate_insertions <= original_insertions),
#         "require_no_contamination_increase": bool(require_no_contamination_increase),
#         "original_contamination_score": round(original_contamination, 4),
#         "candidate_contamination_score": round(candidate_contamination, 4),
#         "contamination_not_worse": bool(candidate_contamination <= original_contamination),
#         "original_weak_asr_text": (original_weak_score or {}).get("asr_text", ""),
#         "candidate_weak_asr_text": (candidate_weak_score or {}).get("asr_text", ""),
#         "note": "recommended guard decision is metric-drop only; insertion/contamination fields are debug-only unless the caller explicitly re-enables them",
#     })

#     # Keep optional compatibility gates if someone explicitly turns them on.
#     # In the defaults below, both are False.
#     if passed and require_no_new_insertions and candidate_insertions > original_insertions:
#         debug["passed"] = False
#         debug["reason"] = "weak_insertions_worse"
#         passed = False
#     if passed and require_no_contamination_increase and candidate_contamination > original_contamination:
#         debug["passed"] = False
#         debug["reason"] = "weak_contamination_worse"
#         passed = False

#     return bool(passed), debug


# def maybe_trim_chunk_boundaries_with_whisper(
#     y_full: np.ndarray,
#     sr: int,
#     start_sec: float,
#     end_sec: float,
#     utterance_text: str,
#     whisper_model,
#     language: str = "en",
#     enable_head_trim: bool = True,
#     enable_tail_trim: bool = True,
#     head_trim_sec: float = 0.30,
#     tail_trim_sec: float = 0.30,
#     min_remaining_sec: float = 0.20,
#     trim_min_recall: float | None = None,  # deprecated/ignored: relative comparison only
#     trim_min_similarity: float | None = None,  # deprecated/ignored: relative comparison only
#     trim_recall_drop_tolerance: float = 0.0,
#     trim_similarity_drop_tolerance: float = 0.0,
#     trim_f1_drop_tolerance: float = 0.0,

#     # Default keeps old behavior. The final post-WhisperX pass sets these so
#     # it actually tests tail/head grid cuts even when Whisper misses a very
#     # short extra speaker.
#     force_attempt_trim: bool = False,
#     require_contamination_improvement: bool = True,
#     allow_equal_contamination_if_shorter: bool = False,
#     min_trim_sec_for_equal_contamination: float = 0.01,

#     # Allows a safe joint crop when both head and tail trims are needed.
#     # The final accepted crop is never chosen directly from one raw grid value
#     # anymore. Instead, best-quality tied candidates are averaged, and the
#     # averaged crop is re-scored with both main and weak Whisper guards.
#     allow_both_boundary_trims: bool = True,
#     max_joint_candidates_per_side: int = 4,  # backward-compatible; not used by mean policy
#     prefer_both_boundary_trim_when_safe: bool = False,
#     min_best_quality_candidates_for_trim: int = 2,
#     use_mean_trim_for_best_quality_ties: bool = True,

#     # Main/large Whisper no-drop guard. This is separate from the normal
#     # contamination-improvement logic: even if a trim improves contamination,
#     # reject it if the main model's ASR-vs-gold metrics drop.
#     main_boundary_guard_max_metric_drop: float = 0.0,
#     main_boundary_guard_metrics=("precision", "recall", "f1", "similarity"),

#     # Strict weak-Whisper guard. In the final grid pass this is intended to be
#     # tiny Whisper. No safety padding is added; instead a trim is rejected if
#     # the weak model gets worse after the crop.
#     enable_weak_boundary_guard: bool = False,
#     weak_boundary_guard_model=None,
#     weak_boundary_guard_name: str = "tiny",
#     weak_boundary_guard_max_metric_drop: float = 0.0,
#     weak_boundary_guard_metrics=("precision", "recall", "f1", "similarity"),
#     weak_boundary_guard_require_no_new_insertions: bool = False,
#     weak_boundary_guard_require_no_contamination_increase: bool = False,
# ):
#     """
#     Whisper-validated boundary repair.

#     Current conservative selection policy:
#     - Evaluate head and tail grid candidates.
#     - Keep only candidates that pass:
#         1) the normal main-Whisper boundary safety test,
#         2) the main/large no-drop metric guard,
#         3) the optional weak/tiny no-drop metric guard.
#     - For each trim type, keep only the best-quality tied candidates.
#     - If fewer than `min_best_quality_candidates_for_trim` tied candidates exist,
#       reject that trim type. This avoids accepting a trim when only one grid value
#       survives, which can indicate an unstable boundary or clipped phoneme.
#     - If enough tied candidates exist, average their trim values, re-score the
#       averaged crop, and accept it only if it passes all guards again.
#     - If both head and tail are available, a combined mean crop is also re-scored.
#       It is selected only if it is strictly better than the best single-side crop,
#       unless `prefer_both_boundary_trim_when_safe=True` and quality is tied.
#     """
#     start_sec = safe_float(start_sec, 0.0)
#     end_sec = safe_float(end_sec, 0.0)
#     min_best_quality_candidates_for_trim = int(max(1, min_best_quality_candidates_for_trim))

#     def _make_trim_grid(max_trim_sec: float):
#         max_trim_sec = max(0.0, safe_float(max_trim_sec, 0.0))
#         base = [0.08, 0.15, 0.25, 0.40, 0.60, 0.85, 1.1, 1.25]
#         grid = [x for x in base if x <= max_trim_sec + 1e-9]
#         if max_trim_sec > 0 and all(abs(max_trim_sec - x) > 1e-6 for x in grid):
#             grid.append(max_trim_sec)
#         return sorted(set(round(x, 3) for x in grid if x > 0))

#     head_grid = _make_trim_grid(head_trim_sec)
#     tail_grid = _make_trim_grid(tail_trim_sec)

#     debug = {
#         "enabled": bool(enable_head_trim or enable_tail_trim),
#         "input_start": round(start_sec, 3),
#         "input_end": round(end_sec, 3),
#         "head_trim_sec": round(safe_float(head_trim_sec, 0.0), 3),
#         "tail_trim_sec": round(safe_float(tail_trim_sec, 0.0), 3),
#         "head_trim_grid_sec": head_grid,
#         "tail_trim_grid_sec": tail_grid,
#         "force_attempt_trim": bool(force_attempt_trim),
#         "require_contamination_improvement": bool(require_contamination_improvement),
#         "allow_equal_contamination_if_shorter": bool(allow_equal_contamination_if_shorter),
#         "min_trim_sec_for_equal_contamination": round(
#             safe_float(min_trim_sec_for_equal_contamination, 0.0), 3
#         ),
#         "allow_both_boundary_trims": bool(allow_both_boundary_trims),
#         "max_joint_candidates_per_side": int(max(1, max_joint_candidates_per_side)),
#         "prefer_both_boundary_trim_when_safe": bool(prefer_both_boundary_trim_when_safe),
#         "mean_trim_policy": "mean_of_best_quality_tied_candidates_after_dual_guard",
#         "use_mean_trim_for_best_quality_ties": bool(use_mean_trim_for_best_quality_ties),
#         "min_best_quality_candidates_for_trim": int(min_best_quality_candidates_for_trim),
#         "main_boundary_guard_max_metric_drop": round(
#             safe_float(main_boundary_guard_max_metric_drop, 0.0), 4
#         ),
#         "main_boundary_guard_metrics": list(main_boundary_guard_metrics),
#         "main_boundary_guard_rejected_candidates": [],
#         "enable_weak_boundary_guard": bool(enable_weak_boundary_guard),
#         "weak_boundary_guard_name": str(weak_boundary_guard_name),
#         "weak_boundary_guard_max_metric_drop": round(
#             safe_float(weak_boundary_guard_max_metric_drop, 0.0), 4
#         ),
#         "weak_boundary_guard_metrics": list(weak_boundary_guard_metrics),
#         "weak_boundary_guard_require_no_new_insertions": bool(
#             weak_boundary_guard_require_no_new_insertions
#         ),
#         "weak_boundary_guard_require_no_contamination_increase": bool(
#             weak_boundary_guard_require_no_contamination_increase
#         ),
#         "weak_boundary_guard_original_score": None,
#         "weak_boundary_guard_rejected_candidates": [],
#         "trim_attempted": False,
#         "trim_accepted": False,
#         "accepted_trim_type": None,
#         "original_score": None,
#         "head_candidate_scores": [],
#         "tail_candidate_scores": [],
#         "combined_candidate_scores": [],
#         "mean_candidate_scores": [],
#         "mean_trim_rejected_groups": [],
#         # Backward-compatible slots used by older debug readers.
#         "head_candidate_score": None,
#         "tail_candidate_score": None,
#         "combined_candidate_score": None,
#         "reason": "not_checked",
#     }

#     if not (enable_head_trim or enable_tail_trim):
#         debug["reason"] = "head_and_tail_trim_disabled"
#         return start_sec, end_sec, debug

#     if end_sec <= start_sec or (end_sec - start_sec) < min_remaining_sec:
#         debug["reason"] = "interval_too_short_or_invalid"
#         return start_sec, end_sec, debug

#     original_score = score_audio_interval_against_target(
#         y_full=y_full,
#         sr=sr,
#         start_sec=start_sec,
#         end_sec=end_sec,
#         utterance_text=utterance_text,
#         whisper_model=whisper_model,
#         language=language,
#     )
#     debug["original_score"] = original_score

#     use_weak_boundary_guard = bool(enable_weak_boundary_guard) and weak_boundary_guard_model is not None
#     weak_original_score = None

#     if bool(enable_weak_boundary_guard) and weak_boundary_guard_model is None:
#         debug["weak_boundary_guard_disabled_reason"] = "missing_weak_boundary_guard_model"

#     if use_weak_boundary_guard:
#         weak_original_score = score_audio_interval_against_target(
#             y_full=y_full,
#             sr=sr,
#             start_sec=start_sec,
#             end_sec=end_sec,
#             utterance_text=utterance_text,
#             whisper_model=weak_boundary_guard_model,
#             language=language,
#         )
#         debug["weak_boundary_guard_original_score"] = weak_original_score

#     def _passes_weak_boundary_guard(candidate_score: dict, candidate_start: float, candidate_end: float, trim_type: str):
#         if not use_weak_boundary_guard:
#             candidate_score["weak_boundary_guard"] = {
#                 "enabled": False,
#                 "passed": True,
#                 "reason": "disabled",
#             }
#             return True

#         candidate_weak_score = score_audio_interval_against_target(
#             y_full=y_full,
#             sr=sr,
#             start_sec=candidate_start,
#             end_sec=candidate_end,
#             utterance_text=utterance_text,
#             whisper_model=weak_boundary_guard_model,
#             language=language,
#         )

#         guard_passed, guard_debug = weak_boundary_guard_is_safe(
#             original_weak_score=weak_original_score,
#             candidate_weak_score=candidate_weak_score,
#             max_metric_drop=weak_boundary_guard_max_metric_drop,
#             metrics=weak_boundary_guard_metrics,
#             require_no_new_insertions=weak_boundary_guard_require_no_new_insertions,
#             require_no_contamination_increase=weak_boundary_guard_require_no_contamination_increase,
#         )

#         candidate_score["weak_boundary_guard_score"] = candidate_weak_score
#         candidate_score["weak_boundary_guard"] = guard_debug

#         if not guard_passed:
#             debug["weak_boundary_guard_rejected_candidates"].append({
#                 "trim_type": trim_type,
#                 "candidate_start": round(candidate_start, 3),
#                 "candidate_end": round(candidate_end, 3),
#                 "guard_debug": guard_debug,
#             })

#         return bool(guard_passed)

#     def _passes_main_boundary_metric_guard(candidate_score: dict, candidate_start: float, candidate_end: float, trim_type: str):
#         guard_passed, guard_debug = asr_metric_drop_guard_is_safe(
#             original_score=original_score,
#             candidate_score=candidate_score,
#             guard_name="main_boundary_guard",
#             max_metric_drop=main_boundary_guard_max_metric_drop,
#             metrics=main_boundary_guard_metrics,
#         )

#         candidate_score["main_boundary_guard"] = guard_debug

#         if not guard_passed:
#             debug["main_boundary_guard_rejected_candidates"].append({
#                 "trim_type": trim_type,
#                 "candidate_start": round(candidate_start, 3),
#                 "candidate_end": round(candidate_end, 3),
#                 "guard_debug": guard_debug,
#             })

#         return bool(guard_passed)

#     def _candidate_passes_all_guards(candidate_score: dict, candidate_start: float, candidate_end: float, trim_type: str):
#         strong_guard_ok = boundary_trim_is_safe_and_better(
#             original_score=original_score,
#             candidate_score=candidate_score,
#             trim_min_recall=trim_min_recall,
#             trim_min_similarity=trim_min_similarity,
#             trim_recall_drop_tolerance=trim_recall_drop_tolerance,
#             trim_similarity_drop_tolerance=trim_similarity_drop_tolerance,
#             trim_f1_drop_tolerance=trim_f1_drop_tolerance,
#             require_contamination_improvement=require_contamination_improvement,
#             allow_equal_contamination_if_shorter=allow_equal_contamination_if_shorter,
#             min_trim_sec_for_equal_contamination=min_trim_sec_for_equal_contamination,
#         )

#         main_metric_guard_ok = _passes_main_boundary_metric_guard(
#             candidate_score=candidate_score,
#             candidate_start=candidate_start,
#             candidate_end=candidate_end,
#             trim_type=trim_type,
#         ) if strong_guard_ok else False

#         weak_guard_ok = _passes_weak_boundary_guard(
#             candidate_score=candidate_score,
#             candidate_start=candidate_start,
#             candidate_end=candidate_end,
#             trim_type=trim_type,
#         ) if (strong_guard_ok and main_metric_guard_ok) else False

#         candidate_score["dual_whisper_guard_summary"] = {
#             "strong_guard_ok": bool(strong_guard_ok),
#             "main_metric_guard_ok": bool(main_metric_guard_ok),
#             "weak_guard_ok": bool(weak_guard_ok),
#             "passed": bool(strong_guard_ok and main_metric_guard_ok and weak_guard_ok),
#         }

#         return bool(strong_guard_ok and main_metric_guard_ok and weak_guard_ok)

#     original_needs_trim = score_needs_boundary_trim(original_score)
#     debug["original_needs_trim_from_asr_insertions"] = bool(original_needs_trim)

#     if not original_needs_trim and not force_attempt_trim:
#         debug["reason"] = "no_extra_or_inserted_tokens"
#         return start_sec, end_sec, debug

#     debug["trim_attempted"] = True
#     if not original_needs_trim and force_attempt_trim:
#         debug["reason"] = "force_attempt_without_asr_insertions"
#     else:
#         debug["reason"] = "asr_detected_extra_or_inserted_tokens"

#     raw_safe_candidates = []

#     if enable_head_trim:
#         for trim_sec in head_grid:
#             candidate_start = min(end_sec - min_remaining_sec, start_sec + trim_sec)
#             candidate_start = max(start_sec, candidate_start)
#             if end_sec - candidate_start < min_remaining_sec or candidate_start <= start_sec:
#                 continue

#             head_score = score_audio_interval_against_target(
#                 y_full=y_full,
#                 sr=sr,
#                 start_sec=candidate_start,
#                 end_sec=end_sec,
#                 utterance_text=utterance_text,
#                 whisper_model=whisper_model,
#                 language=language,
#             )
#             head_score["candidate_trim_sec"] = round(trim_sec, 3)
#             debug["head_candidate_scores"].append(head_score)
#             if debug["head_candidate_score"] is None:
#                 debug["head_candidate_score"] = head_score

#             if _candidate_passes_all_guards(
#                 candidate_score=head_score,
#                 candidate_start=candidate_start,
#                 candidate_end=end_sec,
#                 trim_type="head",
#             ):
#                 raw_safe_candidates.append({
#                     "trim_type": "head",
#                     "trim_sec": round(trim_sec, 3),
#                     "total_trim_sec": round(trim_sec, 3),
#                     "start": candidate_start,
#                     "end": end_sec,
#                     "score": head_score,
#                 })

#     if enable_tail_trim:
#         for trim_sec in tail_grid:
#             candidate_end = max(start_sec + min_remaining_sec, end_sec - trim_sec)
#             candidate_end = min(end_sec, candidate_end)
#             if candidate_end - start_sec < min_remaining_sec or candidate_end >= end_sec:
#                 continue

#             tail_score = score_audio_interval_against_target(
#                 y_full=y_full,
#                 sr=sr,
#                 start_sec=start_sec,
#                 end_sec=candidate_end,
#                 utterance_text=utterance_text,
#                 whisper_model=whisper_model,
#                 language=language,
#             )
#             tail_score["candidate_trim_sec"] = round(trim_sec, 3)
#             debug["tail_candidate_scores"].append(tail_score)
#             if debug["tail_candidate_score"] is None:
#                 debug["tail_candidate_score"] = tail_score

#             if _candidate_passes_all_guards(
#                 candidate_score=tail_score,
#                 candidate_start=start_sec,
#                 candidate_end=candidate_end,
#                 trim_type="tail",
#             ):
#                 raw_safe_candidates.append({
#                     "trim_type": "tail",
#                     "trim_sec": round(trim_sec, 3),
#                     "total_trim_sec": round(trim_sec, 3),
#                     "start": start_sec,
#                     "end": candidate_end,
#                     "score": tail_score,
#                 })

#     if not raw_safe_candidates:
#         debug["reason"] = "no_safe_better_boundary_trim"
#         return start_sec, end_sec, debug

#     def _candidate_quality_key(c):
#         score = c["score"]
#         return (
#             safe_float(score.get("contamination_score", 999), 999),
#             safe_float(score.get("token_insertions", 999), 999),
#             len(score.get("extra_tokens", [])),
#             -safe_float(score.get("recall", 0.0), 0.0),
#             -safe_float(score.get("similarity", 0.0), 0.0),
#             -safe_float(score.get("f1", 0.0), 0.0),
#         )

#     def _trim_amount_for_selection(c):
#         return safe_float(c.get("total_trim_sec", c.get("trim_sec", 0.0)), 0.0)

#     def _best_quality_ties(cands):
#         if not cands:
#             return [], None
#         cands = sorted(cands, key=_candidate_quality_key)
#         best_quality_key = _candidate_quality_key(cands[0])
#         tied = [c for c in cands if _candidate_quality_key(c) == best_quality_key]
#         tied = sorted(tied, key=_trim_amount_for_selection)
#         return tied, best_quality_key

#     def _mean(values):
#         values = [safe_float(v, 0.0) for v in values]
#         return float(sum(values) / max(1, len(values)))

#     def _score_and_validate_mean_single(trim_type: str, source_candidates):
#         ties, best_quality_key = _best_quality_ties(source_candidates)
#         debug_key = f"{trim_type}_best_quality_tied_candidates"
#         debug[debug_key] = [
#             {
#                 "trim_sec": c.get("trim_sec"),
#                 "total_trim_sec": c.get("total_trim_sec"),
#                 "start": round(safe_float(c.get("start"), 0.0), 3),
#                 "end": round(safe_float(c.get("end"), 0.0), 3),
#                 "quality_key": list(_candidate_quality_key(c)),
#             }
#             for c in ties
#         ]

#         if len(ties) < min_best_quality_candidates_for_trim:
#             debug["mean_trim_rejected_groups"].append({
#                 "trim_type": trim_type,
#                 "reason": "fewer_than_min_best_quality_candidates",
#                 "num_best_quality_tied_candidates": len(ties),
#                 "min_required": min_best_quality_candidates_for_trim,
#                 "best_quality_key": list(best_quality_key) if best_quality_key is not None else None,
#             })
#             return None, ties, best_quality_key

#         if trim_type == "head":
#             mean_trim_sec = _mean([c.get("trim_sec", 0.0) for c in ties])
#             candidate_start = min(end_sec - min_remaining_sec, start_sec + mean_trim_sec)
#             candidate_end = end_sec
#         elif trim_type == "tail":
#             mean_trim_sec = _mean([c.get("trim_sec", 0.0) for c in ties])
#             candidate_start = start_sec
#             candidate_end = max(start_sec + min_remaining_sec, end_sec - mean_trim_sec)
#         else:
#             raise ValueError(f"Unsupported single trim_type: {trim_type}")

#         if candidate_end - candidate_start < min_remaining_sec:
#             debug["mean_trim_rejected_groups"].append({
#                 "trim_type": trim_type,
#                 "reason": "mean_trim_created_too_short_interval",
#                 "mean_trim_sec": round(mean_trim_sec, 4),
#             })
#             return None, ties, best_quality_key

#         mean_score = score_audio_interval_against_target(
#             y_full=y_full,
#             sr=sr,
#             start_sec=candidate_start,
#             end_sec=candidate_end,
#             utterance_text=utterance_text,
#             whisper_model=whisper_model,
#             language=language,
#         )
#         mean_score["candidate_trim_sec"] = round(mean_trim_sec, 4)
#         mean_score["mean_trim_source_type"] = trim_type
#         mean_score["mean_trim_num_source_candidates"] = len(ties)
#         mean_score["mean_trim_source_values"] = [round(safe_float(c.get("trim_sec", 0.0), 0.0), 4) for c in ties]
#         mean_score["mean_trim_source_best_quality_key"] = list(best_quality_key)

#         debug["mean_candidate_scores"].append(mean_score)

#         if not _candidate_passes_all_guards(
#             candidate_score=mean_score,
#             candidate_start=candidate_start,
#             candidate_end=candidate_end,
#             trim_type=f"{trim_type}_mean",
#         ):
#             debug["mean_trim_rejected_groups"].append({
#                 "trim_type": trim_type,
#                 "reason": "mean_candidate_failed_recheck",
#                 "mean_trim_sec": round(mean_trim_sec, 4),
#                 "num_source_candidates": len(ties),
#                 "best_quality_key": list(best_quality_key),
#                 "dual_whisper_guard_summary": mean_score.get("dual_whisper_guard_summary"),
#             })
#             return None, ties, best_quality_key

#         mean_candidate = {
#             "trim_type": trim_type,
#             "trim_sec": round(mean_trim_sec, 4),
#             "total_trim_sec": round(mean_trim_sec, 4),
#             "start": candidate_start,
#             "end": candidate_end,
#             "score": mean_score,
#             "mean_trim_source_candidates": [
#                 {
#                     "trim_sec": c.get("trim_sec"),
#                     "start": round(safe_float(c.get("start"), 0.0), 3),
#                     "end": round(safe_float(c.get("end"), 0.0), 3),
#                 }
#                 for c in ties
#             ],
#         }
#         return mean_candidate, ties, best_quality_key

#     def _score_and_validate_mean_both(head_source_candidates, tail_source_candidates):
#         head_ties, head_best_quality_key = _best_quality_ties(head_source_candidates)
#         tail_ties, tail_best_quality_key = _best_quality_ties(tail_source_candidates)

#         if len(head_ties) < min_best_quality_candidates_for_trim or len(tail_ties) < min_best_quality_candidates_for_trim:
#             debug["mean_trim_rejected_groups"].append({
#                 "trim_type": "both",
#                 "reason": "fewer_than_min_best_quality_candidates_on_one_side",
#                 "num_head_best_quality_tied_candidates": len(head_ties),
#                 "num_tail_best_quality_tied_candidates": len(tail_ties),
#                 "min_required_per_side": min_best_quality_candidates_for_trim,
#                 "head_best_quality_key": list(head_best_quality_key) if head_best_quality_key is not None else None,
#                 "tail_best_quality_key": list(tail_best_quality_key) if tail_best_quality_key is not None else None,
#             })
#             return None, None

#         mean_head_trim_sec = _mean([c.get("trim_sec", 0.0) for c in head_ties])
#         mean_tail_trim_sec = _mean([c.get("trim_sec", 0.0) for c in tail_ties])

#         candidate_start = min(end_sec - min_remaining_sec, start_sec + mean_head_trim_sec)
#         candidate_end = max(start_sec + min_remaining_sec, end_sec - mean_tail_trim_sec)

#         if candidate_end - candidate_start < min_remaining_sec:
#             debug["mean_trim_rejected_groups"].append({
#                 "trim_type": "both",
#                 "reason": "mean_both_trim_created_too_short_interval",
#                 "mean_head_trim_sec": round(mean_head_trim_sec, 4),
#                 "mean_tail_trim_sec": round(mean_tail_trim_sec, 4),
#             })
#             return None, None

#         both_score = score_audio_interval_against_target(
#             y_full=y_full,
#             sr=sr,
#             start_sec=candidate_start,
#             end_sec=candidate_end,
#             utterance_text=utterance_text,
#             whisper_model=whisper_model,
#             language=language,
#         )

#         total_trim_sec = mean_head_trim_sec + mean_tail_trim_sec
#         both_score["candidate_head_trim_sec"] = round(mean_head_trim_sec, 4)
#         both_score["candidate_tail_trim_sec"] = round(mean_tail_trim_sec, 4)
#         both_score["candidate_total_trim_sec"] = round(total_trim_sec, 4)
#         both_score["mean_trim_source_type"] = "both"
#         both_score["mean_head_trim_source_values"] = [round(safe_float(c.get("trim_sec", 0.0), 0.0), 4) for c in head_ties]
#         both_score["mean_tail_trim_source_values"] = [round(safe_float(c.get("trim_sec", 0.0), 0.0), 4) for c in tail_ties]
#         both_score["mean_trim_num_head_source_candidates"] = len(head_ties)
#         both_score["mean_trim_num_tail_source_candidates"] = len(tail_ties)

#         debug["combined_candidate_scores"].append(both_score)
#         debug["mean_candidate_scores"].append(both_score)
#         if debug["combined_candidate_score"] is None:
#             debug["combined_candidate_score"] = both_score

#         if not _candidate_passes_all_guards(
#             candidate_score=both_score,
#             candidate_start=candidate_start,
#             candidate_end=candidate_end,
#             trim_type="both_mean",
#         ):
#             debug["mean_trim_rejected_groups"].append({
#                 "trim_type": "both",
#                 "reason": "mean_both_candidate_failed_recheck",
#                 "mean_head_trim_sec": round(mean_head_trim_sec, 4),
#                 "mean_tail_trim_sec": round(mean_tail_trim_sec, 4),
#                 "dual_whisper_guard_summary": both_score.get("dual_whisper_guard_summary"),
#             })
#             return None, None

#         both_candidate = {
#             "trim_type": "both",
#             "head_trim_sec": round(mean_head_trim_sec, 4),
#             "tail_trim_sec": round(mean_tail_trim_sec, 4),
#             "total_trim_sec": round(total_trim_sec, 4),
#             "start": candidate_start,
#             "end": candidate_end,
#             "score": both_score,
#             "head_mean_source_candidates": [
#                 {
#                     "trim_sec": c.get("trim_sec"),
#                     "start": round(safe_float(c.get("start"), 0.0), 3),
#                     "end": round(safe_float(c.get("end"), 0.0), 3),
#                 }
#                 for c in head_ties
#             ],
#             "tail_mean_source_candidates": [
#                 {
#                     "trim_sec": c.get("trim_sec"),
#                     "start": round(safe_float(c.get("start"), 0.0), 3),
#                     "end": round(safe_float(c.get("end"), 0.0), 3),
#                 }
#                 for c in tail_ties
#             ],
#         }
#         both_best_reference_key = min(head_best_quality_key, tail_best_quality_key)
#         return both_candidate, both_best_reference_key

#     head_raw_candidates = [c for c in raw_safe_candidates if c["trim_type"] == "head"]
#     tail_raw_candidates = [c for c in raw_safe_candidates if c["trim_type"] == "tail"]

#     mean_single_candidates = []
#     mean_head_candidate, head_ties, head_best_quality_key = _score_and_validate_mean_single("head", head_raw_candidates) if head_raw_candidates else (None, [], None)
#     mean_tail_candidate, tail_ties, tail_best_quality_key = _score_and_validate_mean_single("tail", tail_raw_candidates) if tail_raw_candidates else (None, [], None)

#     if mean_head_candidate is not None:
#         mean_single_candidates.append(mean_head_candidate)
#     if mean_tail_candidate is not None:
#         mean_single_candidates.append(mean_tail_candidate)

#     mean_combined_candidates = []
#     if allow_both_boundary_trims and head_raw_candidates and tail_raw_candidates:
#         mean_both_candidate, _ = _score_and_validate_mean_both(head_raw_candidates, tail_raw_candidates)
#         if mean_both_candidate is not None:
#             mean_combined_candidates.append(mean_both_candidate)

#     debug["num_raw_safe_boundary_candidates"] = len(raw_safe_candidates)
#     debug["num_raw_safe_head_candidates"] = len(head_raw_candidates)
#     debug["num_raw_safe_tail_candidates"] = len(tail_raw_candidates)
#     debug["num_safe_single_boundary_candidates"] = len(mean_single_candidates)
#     debug["num_safe_combined_boundary_candidates"] = len(mean_combined_candidates)

#     if not mean_single_candidates and not mean_combined_candidates:
#         debug["reason"] = "no_mean_trim_candidate_survived_min_count_and_recheck"
#         return start_sec, end_sec, debug

#     def _select_best_mean_candidate(cands):
#         cands = sorted(cands, key=lambda c: (_candidate_quality_key(c), _trim_amount_for_selection(c)))
#         best_quality_key = _candidate_quality_key(cands[0])
#         tied = [c for c in cands if _candidate_quality_key(c) == best_quality_key]
#         tied = sorted(tied, key=_trim_amount_for_selection)
#         return tied[0], tied, best_quality_key

#     single_best = None
#     single_ties = []
#     single_best_quality_key = None
#     if mean_single_candidates:
#         single_best, single_ties, single_best_quality_key = _select_best_mean_candidate(mean_single_candidates)

#     combined_best = None
#     combined_ties = []
#     combined_best_quality_key = None
#     if mean_combined_candidates:
#         combined_best, combined_ties, combined_best_quality_key = _select_best_mean_candidate(mean_combined_candidates)

#     if combined_best is not None and single_best is not None:
#         combined_strictly_better_than_single = combined_best_quality_key < single_best_quality_key
#         combined_same_quality_as_single = combined_best_quality_key == single_best_quality_key

#         use_combined = (
#             combined_strictly_better_than_single
#             or (
#                 bool(prefer_both_boundary_trim_when_safe)
#                 and combined_same_quality_as_single
#             )
#         )

#         if use_combined:
#             best = combined_best
#             tied_candidates_by_trim = combined_ties
#             best_quality_key = combined_best_quality_key
#             debug["joint_trim_selection_reason"] = (
#                 "combined_strictly_better_than_single"
#                 if combined_strictly_better_than_single
#                 else "combined_same_quality_as_single_and_preferred"
#             )
#         else:
#             best = single_best
#             tied_candidates_by_trim = single_ties
#             best_quality_key = single_best_quality_key
#             debug["joint_trim_selection_reason"] = "single_candidate_better_or_equal_to_combined"
#     elif combined_best is not None:
#         best = combined_best
#         tied_candidates_by_trim = combined_ties
#         best_quality_key = combined_best_quality_key
#         debug["joint_trim_selection_reason"] = "only_combined_mean_candidate_survived"
#     else:
#         best = single_best
#         tied_candidates_by_trim = single_ties
#         best_quality_key = single_best_quality_key
#         debug["joint_trim_selection_reason"] = "only_single_mean_candidate_survived"

#     debug["num_best_quality_tied_candidates"] = len(tied_candidates_by_trim)
#     debug["tie_break_policy"] = "mean_of_best_quality_tied_candidates_rechecked_else_reject"
#     debug["best_quality_key"] = list(best_quality_key)
#     debug["tied_trim_values_asc"] = [
#         _trim_amount_for_selection(c)
#         for c in tied_candidates_by_trim
#     ]

#     debug["trim_accepted"] = True
#     debug["accepted_trim_type"] = best["trim_type"]

#     if best["trim_type"] == "both":
#         debug["accepted_head_trim_sec"] = best.get("head_trim_sec")
#         debug["accepted_tail_trim_sec"] = best.get("tail_trim_sec")
#         debug["accepted_total_trim_sec"] = best.get("total_trim_sec")
#         # Backward-compatible value: total trim when both sides are accepted.
#         debug["accepted_trim_sec"] = best.get("total_trim_sec")
#     else:
#         debug["accepted_trim_sec"] = best.get("trim_sec")

#     debug["output_start"] = round(best["start"], 3)
#     debug["output_end"] = round(best["end"], 3)
#     debug["trimmed_head_sec"] = round(best["start"] - start_sec, 3)
#     debug["trimmed_tail_sec"] = round(end_sec - best["end"], 3)
#     debug["accepted_score"] = best["score"]

#     if best["trim_type"] == "both":
#         debug["reason"] = "accepted_mean_rechecked_both_boundary_trim"
#     else:
#         debug["reason"] = "accepted_mean_rechecked_single_boundary_trim"

#     return round(best["start"], 3), round(best["end"], 3), debug

# def select_target_chunks(
#     y_full: np.ndarray,
#     sr: int,
#     speech_timestamps_original,
#     utterance_text: str,
#     whisper_model,
#     min_chunk_sec: float = 0.20,
#     min_chunk_precision: float = 0.55,
#     min_chunk_recall: float = 0.25,
#     min_chunk_substring_similarity: float = 0.70,

#     # post-selection interval shaping
#     use_asymmetric_padding: bool = True,
#     selected_left_pad_sec: float = 0.06,
#     selected_right_pad_sec: float = 0.02,

#     # grid Whisper-validated boundary repair
#     enable_whisper_boundary_trim: bool = True,
#     enable_head_trim: bool = True,
#     enable_tail_trim: bool = True,
#     head_trim_sec: float = 0.30,
#     tail_trim_sec: float = 0.30,
#     trim_min_recall: float | None = None,  # deprecated/ignored: relative comparison only
#     trim_min_similarity: float | None = None,  # deprecated/ignored: relative comparison only
#     trim_recall_drop_tolerance: float = 0.0,
#     trim_similarity_drop_tolerance: float = 0.0,
#     trim_f1_drop_tolerance: float = 0.0,

#     # mean-grid boundary-trim policy
#     allow_both_boundary_trims: bool = True,
#     max_joint_candidates_per_side: int = 4,
#     prefer_both_boundary_trim_when_safe: bool = False,
#     min_best_quality_candidates_for_trim: int = 2,
#     use_mean_trim_for_best_quality_ties: bool = True,

#     # main/large Whisper no-drop guard
#     main_boundary_guard_max_metric_drop: float = 0.0,
#     main_boundary_guard_metrics=("precision", "recall", "f1", "similarity"),

#     # tiny/base Whisper no-drop guard
#     enable_weak_boundary_guard: bool = True,
#     weak_boundary_guard_model=None,
#     weak_boundary_guard_name: str = "tiny",
#     weak_boundary_guard_max_metric_drop: float = 0.0,
#     weak_boundary_guard_metrics=("precision", "recall", "f1", "similarity"),
#     weak_boundary_guard_require_no_new_insertions: bool = False,
#     weak_boundary_guard_require_no_contamination_increase: bool = False,
# ):
#     selected = []
#     rejected = []
#     chunk_debug = []
#     audio_duration = len(y_full) / sr

#     for seg in speech_timestamps_original:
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
#                 "post_selection_interval_debug": None,
#                 "boundary_trim_debug": None,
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

#         target_tokens = overlap["target_tokens"]
#         short_utterance_debug = None

#         if len(target_tokens) <= 3:
#             sim = sequence_similarity(chunk_text, utterance_text)
#             edit_counts = token_edit_operation_counts(target_tokens, overlap["chunk_tokens"])
#             target_set = set(target_tokens)
#             extra_tokens = [t for t in overlap["chunk_tokens"] if t not in target_set]

#             keep = (
#                 (
#                     len(overlap["matched_tokens"]) >= 1
#                     and overlap["precision"] >= 0.70
#                 )
#                 or sim >= 0.78
#             ) and (
#                 edit_counts["insertions"] <= 1
#                 and len(extra_tokens) <= 1
#             )

#             short_utterance_debug = {
#                 "similarity": sim,
#                 "edit_counts": edit_counts,
#                 "extra_tokens": extra_tokens,
#                 "reason": "short_utterance_relaxed_precision_similarity_with_insertion_guard",
#             }
#         else:
#             keep = (
#                 (
#                     overlap["precision"] >= min_chunk_precision
#                     and overlap["recall"] >= min_chunk_recall
#                 )
#                 or substring["best_similarity"] >= min_chunk_substring_similarity
#             )

#         final_start = start
#         final_end = end
#         post_selection_interval_debug = None
#         boundary_trim_debug = None
#         final_score = None

#         if keep:
#             if use_asymmetric_padding:
#                 padded = apply_asymmetric_padding_to_interval(
#                     start_sec=start,
#                     end_sec=end,
#                     audio_duration=audio_duration,
#                     left_pad_sec=selected_left_pad_sec,
#                     right_pad_sec=selected_right_pad_sec,
#                 )
#                 if padded is None:
#                     keep = False
#                     post_selection_interval_debug = {
#                         "use_asymmetric_padding": True,
#                         "reason": "asymmetric_padding_created_invalid_interval",
#                     }
#                 else:
#                     final_start = padded["start"]
#                     final_end = padded["end"]
#                     post_selection_interval_debug = {
#                         "use_asymmetric_padding": True,
#                         "original_start": round(start, 3),
#                         "original_end": round(end, 3),
#                         "padded_start": round(final_start, 3),
#                         "padded_end": round(final_end, 3),
#                         "selected_left_pad_sec": round(selected_left_pad_sec, 3),
#                         "selected_right_pad_sec": round(selected_right_pad_sec, 3),
#                     }
#             else:
#                 post_selection_interval_debug = {
#                     "use_asymmetric_padding": False,
#                     "original_start": round(start, 3),
#                     "original_end": round(end, 3),
#                 }

#         if keep and enable_whisper_boundary_trim:
#             final_start, final_end, boundary_trim_debug = maybe_trim_chunk_boundaries_with_whisper(
#                 y_full=y_full,
#                 sr=sr,
#                 start_sec=final_start,
#                 end_sec=final_end,
#                 utterance_text=utterance_text,
#                 whisper_model=whisper_model,
#                 language="en",
#                 enable_head_trim=enable_head_trim,
#                 enable_tail_trim=enable_tail_trim,
#                 head_trim_sec=head_trim_sec,
#                 tail_trim_sec=tail_trim_sec,
#                 min_remaining_sec=min_chunk_sec,
#                 trim_min_recall=trim_min_recall,
#                 trim_min_similarity=trim_min_similarity,
#                 trim_recall_drop_tolerance=trim_recall_drop_tolerance,
#                 trim_similarity_drop_tolerance=trim_similarity_drop_tolerance,
#                 trim_f1_drop_tolerance=trim_f1_drop_tolerance,
#                 allow_both_boundary_trims=allow_both_boundary_trims,
#                 max_joint_candidates_per_side=max_joint_candidates_per_side,
#                 prefer_both_boundary_trim_when_safe=prefer_both_boundary_trim_when_safe,
#                 min_best_quality_candidates_for_trim=min_best_quality_candidates_for_trim,
#                 use_mean_trim_for_best_quality_ties=use_mean_trim_for_best_quality_ties,
#                 main_boundary_guard_max_metric_drop=main_boundary_guard_max_metric_drop,
#                 main_boundary_guard_metrics=main_boundary_guard_metrics,
#                 enable_weak_boundary_guard=enable_weak_boundary_guard,
#                 weak_boundary_guard_model=weak_boundary_guard_model,
#                 weak_boundary_guard_name=weak_boundary_guard_name,
#                 weak_boundary_guard_max_metric_drop=weak_boundary_guard_max_metric_drop,
#                 weak_boundary_guard_metrics=weak_boundary_guard_metrics,
#                 weak_boundary_guard_require_no_new_insertions=weak_boundary_guard_require_no_new_insertions,
#                 weak_boundary_guard_require_no_contamination_increase=weak_boundary_guard_require_no_contamination_increase,
#             )
#             final_score = (
#                 boundary_trim_debug.get("accepted_score")
#                 if boundary_trim_debug and boundary_trim_debug.get("trim_accepted")
#                 else boundary_trim_debug.get("original_score") if boundary_trim_debug else None
#             )
#         elif keep:
#             final_score = score_audio_interval_against_target(
#                 y_full=y_full,
#                 sr=sr,
#                 start_sec=final_start,
#                 end_sec=final_end,
#                 utterance_text=utterance_text,
#                 whisper_model=whisper_model,
#                 language="en",
#             )

#         if keep and final_end <= final_start:
#             keep = False

#         rec = {
#             "start": round(start, 3),
#             "end": round(end, 3),
#             "duration": round(dur, 3),
#             "asr_text": chunk_text,
#             "label": "keep" if keep else "reject",
#             "reason": "recall_aware_text_match" if keep else "low_recall_or_low_text_match",
#             "precision": overlap["precision"],
#             "recall": overlap["recall"],
#             "f1": overlap["f1"],
#             "substring_similarity": substring["best_similarity"],
#             "best_substring": substring["best_substring"],
#             "matched_tokens": overlap["matched_tokens"],
#             "short_utterance_debug": short_utterance_debug,
#             "post_selection_interval_debug": post_selection_interval_debug,
#             "boundary_trim_debug": boundary_trim_debug,
#             "final_selected_start": round(final_start, 3) if keep else None,
#             "final_selected_end": round(final_end, 3) if keep else None,
#             "final_selected_asr_text": final_score.get("asr_text", "") if final_score else None,
#             "final_selected_precision": final_score.get("precision") if final_score else None,
#             "final_selected_recall": final_score.get("recall") if final_score else None,
#             "final_selected_f1": final_score.get("f1") if final_score else None,
#             "final_selected_similarity": final_score.get("similarity") if final_score else None,
#             "final_selected_extra_tokens": final_score.get("extra_tokens", []) if final_score else [],
#             "final_selected_insertions": final_score.get("token_insertions") if final_score else None,
#             "final_selected_has_laughter_marker": final_score.get("has_laughter_marker") if final_score else None,
#         }
#         chunk_debug.append(rec)

#         if keep:
#             selected.append({
#                 "start": round(final_start, 3),
#                 "end": round(final_end, 3),
#             })
#         else:
#             rejected.append({
#                 "start": round(start, 3),
#                 "end": round(end, 3),
#             })

#     return selected, rejected, chunk_debug


# # =========================
# # Pause/laughter acoustic classification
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


# def classify_pause_or_laughter_acoustically(
#     y_full: np.ndarray,
#     sr: int,
#     start_sec: float,
#     end_sec: float,

#     silence_rms_db: float = -45.0,
#     silence_peak_db: float = -35.0,

#     sigh_rms_db: float = -32.0,
#     sigh_peak_db: float = -22.0,

#     active_rms_db: float = -30.0,
#     active_peak_db: float = -18.0,
#     active_frame_std_db: float = 5.0,
#     active_frame_range_db: float = 14.0,
#     active_voiced_ratio: float = 0.30,
# ):
#     feats = extract_interval_acoustic_features(
#         y_full=y_full,
#         sr=sr,
#         start_sec=start_sec,
#         end_sec=end_sec,
#     )

#     rms_db = feats["rms_db"]
#     peak_db = feats["peak_db"]
#     frame_std = feats["frame_rms_std_db"]
#     frame_range = feats["frame_rms_range_db"]
#     voiced_ratio = feats["voiced_ratio"]
#     duration = feats["duration"]

#     if duration <= 0:
#         label = "empty"
#         keep = True
#         reason = "empty_interval"

#     elif rms_db <= silence_rms_db and peak_db <= silence_peak_db:
#         label = "silence"
#         keep = True
#         reason = "very_low_energy"

#     elif rms_db <= sigh_rms_db and peak_db <= sigh_peak_db:
#         label = "sigh_or_breath_like"
#         keep = True
#         reason = "low_energy_non_speech_like"

#     elif (
#         rms_db >= active_rms_db
#         or peak_db >= active_peak_db
#         or frame_std >= active_frame_std_db
#         or frame_range >= active_frame_range_db
#     ):
#         label = "laughter_or_active_non_target"
#         keep = False
#         reason = "high_energy_or_bursty_interval"

#     elif voiced_ratio >= active_voiced_ratio and rms_db > sigh_rms_db:
#         label = "speech_or_voiced_non_target"
#         keep = False
#         reason = "voiced_and_not_low_energy"

#     else:
#         label = "uncertain_low_activity"
#         keep = True
#         reason = "conservative_keep"

#     return {
#         "start": round(start_sec, 3),
#         "end": round(end_sec, 3),
#         "duration": round(max(0.0, end_sec - start_sec), 3),
#         "class": label,
#         "keep_in_continuous_crop": keep,
#         "reason": reason,
#         "features": feats,
#     }


# def find_vad_gaps_inside_span(
#     speech_timestamps,
#     span_start: float,
#     span_end: float,
#     min_gap_sec: float = 0.08,
# ):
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


# def has_suspicious_middle_laughter_or_activity(
#     y_full: np.ndarray,
#     sr: int,
#     speech_timestamps_original,
#     audio_duration: float,
#     edge_ignore_sec: float = 0.12,
#     min_middle_gap_sec: float = 0.15,
#     min_suspicious_sec: float = 0.20,
#     whisper_model=None,
#     utterance_text: str | None = None,
#     language: str = "en",
# ):
#     """
#     Guard for the full-utterance shortcut.

#     Whisper can ignore laughter/non-verbal activity and still match the gold
#     transcript. This check rejects direct full-clip acceptance when there is a
#     suspicious active middle interval.

#     It checks two things:
#     1. VAD gaps inside the full clip. If a gap is acoustically active/bursty,
#        it is suspicious.
#     2. VAD speech segments inside the full clip. If a segment is acoustically
#        active but has empty/low-match ASR relative to the gold utterance, it is
#        suspicious. This catches laughter that Silero treats as speech and
#        Whisper ignores.

#     This only affects the shortcut. If suspicious middle activity is found, the
#     sample falls back to the normal VAD/chunk-selection/rebuild pipeline.
#     """
#     if audio_duration <= 0:
#         return False, {
#             "reason": "empty_audio",
#             "suspicious_intervals": [],
#             "classified_middle_intervals": [],
#             "classified_middle_vad_segments": [],
#         }

#     span_start = min(edge_ignore_sec, audio_duration)
#     span_end = max(span_start, audio_duration - edge_ignore_sec)

#     if span_end <= span_start:
#         return False, {
#             "reason": "too_short_for_middle_check",
#             "suspicious_intervals": [],
#             "classified_middle_intervals": [],
#             "classified_middle_vad_segments": [],
#         }

#     classified_gaps = []
#     classified_vad_segments = []

#     # ------------------------------------------------------------
#     # 1) Check active VAD gaps.
#     # ------------------------------------------------------------
#     middle_gaps = find_vad_gaps_inside_span(
#         speech_timestamps=speech_timestamps_original,
#         span_start=span_start,
#         span_end=span_end,
#         min_gap_sec=min_middle_gap_sec,
#     )

#     for gap in middle_gaps:
#         c = classify_pause_or_laughter_acoustically(
#             y_full=y_full,
#             sr=sr,
#             start_sec=gap["start"],
#             end_sec=gap["end"],
#         )
#         c["interval_kind"] = "middle_vad_gap"
#         classified_gaps.append(c)

#     suspicious_gaps = [
#         c for c in classified_gaps
#         if (
#             not c["keep_in_continuous_crop"]
#             and safe_float(c["duration"]) >= min_suspicious_sec
#         )
#     ]

#     # ------------------------------------------------------------
#     # 2) Check VAD speech segments that may actually be laughter.
#     #    We only do this if a Whisper model and target text are available.
#     # ------------------------------------------------------------
#     suspicious_vad_segments = []

#     if whisper_model is not None and utterance_text is not None:
#         for seg in speech_timestamps_original:
#             seg_start = max(span_start, safe_float(seg["start"], 0.0))
#             seg_end = min(span_end, safe_float(seg["end"], 0.0))
#             seg_dur = seg_end - seg_start

#             if seg_dur < min_suspicious_sec:
#                 continue

#             s = max(0, int(round(seg_start * sr)))
#             e = min(len(y_full), int(round(seg_end * sr)))
#             if e <= s:
#                 continue

#             c = classify_pause_or_laughter_acoustically(
#                 y_full=y_full,
#                 sr=sr,
#                 start_sec=seg_start,
#                 end_sec=seg_end,
#             )
#             c["interval_kind"] = "middle_vad_speech_segment"

#             chunk_text, _ = transcribe_chunk_array_with_whisper(
#                 y_full[s:e],
#                 sr=sr,
#                 whisper_model=whisper_model,
#                 language=language,
#             )

#             overlap = token_overlap_stats(chunk_text, utterance_text)
#             substring = best_substring_similarity(chunk_text, utterance_text)
#             has_laugh = contains_laughter_marker(chunk_text)

#             # A normal target-speech chunk should have at least some match to
#             # the gold utterance. Laughter often has empty ASR, laughter words,
#             # or low match despite high/bursty acoustic activity.
#             text_match_ok = (
#                 overlap["precision"] >= 0.45
#                 or overlap["recall"] >= 0.20
#                 or substring["best_similarity"] >= 0.45
#             )

#             active_acoustically = not c["keep_in_continuous_crop"]
#             empty_or_low_match = (not normalize_text(chunk_text)) or (not text_match_ok)

#             suspicious = (
#                 has_laugh
#                 or (
#                     active_acoustically
#                     and empty_or_low_match
#                     and seg_dur >= min_suspicious_sec
#                 )
#             )

#             c.update({
#                 "asr_text": chunk_text,
#                 "precision": overlap["precision"],
#                 "recall": overlap["recall"],
#                 "f1": overlap["f1"],
#                 "substring_similarity": substring["best_similarity"],
#                 "best_substring": substring["best_substring"],
#                 "matched_tokens": overlap["matched_tokens"],
#                 "has_laughter_marker": bool(has_laugh),
#                 "text_match_ok": bool(text_match_ok),
#                 "active_acoustically": bool(active_acoustically),
#                 "suspicious": bool(suspicious),
#             })
#             classified_vad_segments.append(c)

#             if suspicious:
#                 suspicious_vad_segments.append(c)

#     suspicious_all = suspicious_gaps + suspicious_vad_segments

#     if len(suspicious_all) > 0:
#         return True, {
#             "reason": "suspicious_active_middle_gap_or_vad_segment",
#             "suspicious_intervals": suspicious_all,
#             "classified_middle_intervals": classified_gaps,
#             "classified_middle_vad_segments": classified_vad_segments,
#             "edge_ignore_sec": edge_ignore_sec,
#             "min_middle_gap_sec": min_middle_gap_sec,
#             "min_suspicious_sec": min_suspicious_sec,
#         }

#     return False, {
#         "reason": "no_suspicious_middle_activity",
#         "suspicious_intervals": [],
#         "classified_middle_intervals": classified_gaps,
#         "classified_middle_vad_segments": classified_vad_segments,
#         "edge_ignore_sec": edge_ignore_sec,
#         "min_middle_gap_sec": min_middle_gap_sec,
#         "min_suspicious_sec": min_suspicious_sec,
#     }


# def merge_selected_intervals_by_acoustic_gaps(
#     y_full: np.ndarray,
#     sr: int,
#     selected_intervals,
#     acoustic_gap_merge: bool = True,
#     acoustic_gap_merge_max_ms: int = 700,
#     acoustic_gap_merge_min_ms: int = 30,
# ):
#     """
#     Post-selection acoustic gap merge.

#     This runs AFTER Whisper/text matching has already selected target chunks.
#     It checks only the gap between two consecutive selected chunks:
#     - tiny gaps are merged directly
#     - short/medium silence, breath, sigh, or low-activity gaps are kept by
#       merging the two selected intervals into one continuous interval
#     - active, bursty, voiced, laughter-like, or too-long gaps are not kept;
#       the chunks remain separate and the rebuild step concatenates them with
#       no artificial gap when silence_between_segments_sec=0.0

#     This avoids hiding individual rVAD chunks from Whisper before selection.
#     """
#     debug = {
#         "enabled": bool(acoustic_gap_merge),
#         "stage": "post_selected_intervals",
#         "input_selected_intervals": [
#             {"start": round(safe_float(x.get("start", 0.0)), 3), "end": round(safe_float(x.get("end", 0.0)), 3)}
#             for x in selected_intervals
#         ],
#         "gap_checks": [],
#         "num_input_intervals": len(selected_intervals),
#         "num_output_intervals": len(selected_intervals),
#         "num_merged_gaps": 0,
#         "num_blocked_gaps": 0,
#         "reason": "not_checked",
#     }

#     cleaned = []
#     audio_duration = len(y_full) / sr if sr > 0 else 0.0

#     for seg in sorted(selected_intervals, key=lambda x: safe_float(x.get("start", 0.0))):
#         s = max(0.0, safe_float(seg.get("start", 0.0), 0.0))
#         e = min(audio_duration, safe_float(seg.get("end", 0.0), 0.0))
#         if e > s:
#             cleaned.append({"start": round(s, 3), "end": round(e, 3)})

#     if not cleaned:
#         debug["output_selected_intervals"] = []
#         debug["reason"] = "no_valid_selected_intervals"
#         return [], debug

#     if len(cleaned) == 1:
#         debug["output_selected_intervals"] = cleaned
#         debug["num_output_intervals"] = 1
#         debug["reason"] = "single_selected_interval_no_gap"
#         return cleaned, debug

#     if not acoustic_gap_merge:
#         debug["output_selected_intervals"] = cleaned
#         debug["num_output_intervals"] = len(cleaned)
#         debug["reason"] = "post_selected_acoustic_gap_merge_disabled"
#         return cleaned, debug

#     max_gap_sec = max(0.0, safe_float(acoustic_gap_merge_max_ms, 0.0) / 1000.0)
#     min_gap_sec = max(0.0, safe_float(acoustic_gap_merge_min_ms, 0.0) / 1000.0)

#     merged = [dict(cleaned[0])]

#     for next_seg in cleaned[1:]:
#         prev = merged[-1]
#         gap_start = safe_float(prev["end"], 0.0)
#         gap_end = safe_float(next_seg["start"], 0.0)
#         gap_sec = gap_end - gap_start

#         gap_debug = {
#             "interval_kind": "gap_between_consecutive_selected_chunks",
#             "previous_selected_interval": {"start": round(prev["start"], 3), "end": round(prev["end"], 3)},
#             "next_selected_interval": {"start": round(next_seg["start"], 3), "end": round(next_seg["end"], 3)},
#             "start": round(gap_start, 3),
#             "end": round(gap_end, 3),
#             "duration": round(max(0.0, gap_sec), 3),
#             "min_gap_sec": round(min_gap_sec, 3),
#             "max_gap_sec": round(max_gap_sec, 3),
#             "class": "not_checked",
#             "keep_in_continuous_crop": False,
#             "action": "keep_split_remove_gap_on_rebuild",
#             "reason": "not_checked",
#         }

#         should_merge = False

#         if gap_sec <= 0:
#             should_merge = True
#             gap_debug.update({
#                 "class": "overlap_or_touching",
#                 "keep_in_continuous_crop": True,
#                 "action": "merge_overlapping_or_touching_intervals",
#                 "reason": "selected_intervals_overlap_or_touch",
#             })

#         elif gap_sec < min_gap_sec:
#             should_merge = True
#             gap_debug.update({
#                 "class": "tiny_gap",
#                 "keep_in_continuous_crop": True,
#                 "action": "merge_keep_tiny_gap",
#                 "reason": "gap_shorter_than_min_gap_sec",
#             })

#         elif gap_sec <= max_gap_sec:
#             acoustic = classify_pause_or_laughter_acoustically(
#                 y_full=y_full,
#                 sr=sr,
#                 start_sec=gap_start,
#                 end_sec=gap_end,
#             )
#             gap_debug.update(acoustic)
#             gap_debug["interval_kind"] = "gap_between_consecutive_selected_chunks"
#             should_merge = bool(acoustic.get("keep_in_continuous_crop", False))
#             if should_merge:
#                 gap_debug["action"] = "merge_keep_acoustic_gap"
#             else:
#                 gap_debug["action"] = "keep_split_remove_gap_on_rebuild"

#         else:
#             gap_debug.update({
#                 "class": "too_long_to_merge",
#                 "keep_in_continuous_crop": False,
#                 "action": "keep_split_remove_gap_on_rebuild",
#                 "reason": "gap_longer_than_acoustic_merge_limit",
#             })

#         if should_merge:
#             prev["end"] = round(max(prev["end"], next_seg["end"]), 3)
#             prev.setdefault("merged_from", []).append(dict(next_seg))
#             prev.setdefault("kept_post_selected_gaps", []).append(gap_debug)
#             debug["num_merged_gaps"] += 1
#         else:
#             next_copy = dict(next_seg)
#             next_copy["blocked_post_selected_gap_before"] = gap_debug
#             merged.append(next_copy)
#             debug["num_blocked_gaps"] += 1

#         debug["gap_checks"].append(gap_debug)

#     debug["output_selected_intervals"] = merged
#     debug["num_output_intervals"] = len(merged)
#     debug["reason"] = "checked_gaps_between_consecutive_selected_chunks"

#     return merged, debug


# def decide_meld_hybrid_cleaning_mode(
#     y_full: np.ndarray,
#     sr: int,
#     selected_intervals,
#     rejected_intervals,
#     speech_timestamps_original,
#     inner_remove_sec_threshold: float = 0.35,
#     non_speech_min_gap_sec: float = 0.08,
# ):
#     if len(selected_intervals) == 0:
#         return "skip", {
#             "reason": "no_selected_intervals",
#             "classified_inner_intervals": [],
#         }

#     selected_sorted = sorted(selected_intervals, key=lambda x: x["start"])
#     span_start = safe_float(selected_sorted[0]["start"])
#     span_end = safe_float(selected_sorted[-1]["end"])

#     if span_end <= span_start:
#         return "skip", {
#             "reason": "invalid_selected_span",
#             "classified_inner_intervals": [],
#         }

#     classified = []

#     vad_gaps = find_vad_gaps_inside_span(
#         speech_timestamps=speech_timestamps_original,
#         span_start=span_start,
#         span_end=span_end,
#         min_gap_sec=non_speech_min_gap_sec,
#     )

#     for gap in vad_gaps:
#         c = classify_pause_or_laughter_acoustically(
#             y_full=y_full,
#             sr=sr,
#             start_sec=gap["start"],
#             end_sec=gap["end"],
#         )
#         c["interval_kind"] = "vad_gap"
#         classified.append(c)

#     for rej in rejected_intervals:
#         r_start = safe_float(rej["start"])
#         r_end = safe_float(rej["end"])

#         inter_start = max(r_start, span_start)
#         inter_end = min(r_end, span_end)

#         if inter_end <= inter_start:
#             continue

#         c = classify_pause_or_laughter_acoustically(
#             y_full=y_full,
#             sr=sr,
#             start_sec=inter_start,
#             end_sec=inter_end,
#         )
#         c["interval_kind"] = "rejected_vad"
#         c["original_rejected_interval"] = {
#             "start": round(r_start, 3),
#             "end": round(r_end, 3),
#         }
#         classified.append(c)

#     removable_middle = []
#     keepable_middle = []

#     for c in classified:
#         dur = safe_float(c["duration"])

#         if not c["keep_in_continuous_crop"] and dur >= inner_remove_sec_threshold:
#             removable_middle.append(c)
#         else:
#             keepable_middle.append(c)

#     if len(removable_middle) > 0:
#         mode = "rebuild_chunks"
#         reason = "long_active_non_target_region_inside_target_span"
#     else:
#         mode = "continuous_crop"
#         reason = "only_silence_sigh_breath_or_short_uncertain_regions_inside_target_span"

#     return mode, {
#         "reason": reason,
#         "target_span_start": round(span_start, 3),
#         "target_span_end": round(span_end, 3),
#         "inner_remove_sec_threshold": inner_remove_sec_threshold,
#         "non_speech_min_gap_sec": non_speech_min_gap_sec,
#         "classified_inner_intervals": sorted(classified, key=lambda x: x["start"]),
#         "removable_middle_intervals": removable_middle,
#         "keepable_middle_intervals": keepable_middle,
#     }


# # =========================
# # Cleaning audio builders
# # =========================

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
#         "span_start_original_audio": round(span_start, 3),
#         "span_end_original_audio": round(span_end, 3),
#         "speech_timestamps_final": speech_timestamps_final,
#         "selected_merged_source_intervals": merge_intervals(selected_intervals, gap_sec=0.01),
#         "cleaning_mode": "continuous_crop",
#     }


# def rebuild_audio_from_selected_chunks(
#     y_full: np.ndarray,
#     sr: int,
#     selected_intervals,
#     out_wav_path: Path,
#     merge_gap_sec: float = 0.10,
#     silence_between_segments_sec: float = 0.10,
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
#         "span_start_original_audio": round(merged_intervals[0]["start"], 3),
#         "span_end_original_audio": round(merged_intervals[-1]["end"], 3),
#         "speech_timestamps_final": final_timestamps,
#         "selected_merged_source_intervals": merged_intervals,
#         "cleaning_mode": "rebuild_chunks",
#     }



# def accept_full_utterance_audio(
#     out_wav_path: Path,
#     y_full: np.ndarray,
#     sr: int,
# ):
#     """
#     Accept the full original MELD utterance clip as the final training audio.
#     Used only when full-clip Whisper matches the gold utterance strongly.
#     """
#     out_wav_path.parent.mkdir(parents=True, exist_ok=True)
#     write_wav(out_wav_path, y_full, sr)

#     duration = len(y_full) / sr

#     return {
#         "audio_path": str(out_wav_path),
#         "duration": round(duration, 3),
#         "span_start_original_audio": 0.0,
#         "span_end_original_audio": round(duration, 3),
#         "speech_timestamps_final": [
#             {
#                 "start": 0.0,
#                 "end": round(duration, 3),
#                 "source_start": 0.0,
#                 "source_end": round(duration, 3),
#             }
#         ],
#         "selected_merged_source_intervals": [
#             {
#                 "start": 0.0,
#                 "end": round(duration, 3),
#             }
#         ],
#         "cleaning_mode": "full_utterance_accept",
#     }


# # =========================
# # Verification
# # =========================

# def verify_cleaned_audio_matches_utterance(
#     cleaned_wav_path: Path,
#     utterance_text: str,
#     whisper_model,
#     min_final_similarity: float = 0.70,
#     min_final_f1: float = 0.55,
#     min_final_recall: float = 0.60,
# ):
#     cleaned_text, _ = transcribe_audio_whisper(
#         cleaned_wav_path,
#         whisper_model=whisper_model,
#         language="en",
#     )

#     overlap = token_overlap_stats(cleaned_text, utterance_text)
#     sim = sequence_similarity(cleaned_text, utterance_text)

#     ok = (
#         (sim >= min_final_similarity and overlap["recall"] >= min_final_recall)
#         or
#         (overlap["f1"] >= min_final_f1 and overlap["recall"] >= min_final_recall)
#     )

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
# # Optional WhisperX refinement
# # =========================

# def refine_rebuilt_audio_with_alignment(
#     rebuilt_wav_path: Path,
#     utterance_text: str,
#     whisperx_module,
#     whisperx_asr_model,
#     whisperx_device,
#     original_source_intervals,
#     output_refined_wav_path: Path,
#     sr: int = 16000,
#     align_left_pad_sec: float = 0.06,
#     align_right_pad_sec: float = 0.10,
#     align_merge_gap_sec: float = 0.08,  # kept for backward compatibility; ignored in contiguous mode
#     silence_between_segments_sec: float = 0.10,
#     input_cleaning_mode: str | None = None,
#     input_span_start_original_audio: float | None = None,
# ):
#     """
#     Contiguous WhisperX boundary refinement.

#     The older version force-aligned the utterance, padded every word, then
#     rebuilt the final audio from many word-level chunks. That often created
#     choppy/broken speech because natural gaps, breaths, and coarticulation were
#     removed and artificial silence was inserted between words.

#     This version uses WhisperX only to estimate the outer utterance boundaries:
#         first aligned word start -> last aligned word end
#     Then it crops ONE continuous span from the already-cleaned audio.

#     This preserves natural pauses/prosody and only trims leading/trailing
#     contamination. It intentionally does not remove middle cross-talk.
#     """
#     y_rebuilt, rebuilt_sr = load_wav_mono(rebuilt_wav_path)
#     if rebuilt_sr != sr:
#         raise ValueError(f"Expected {sr} Hz but got {rebuilt_sr}")

#     rebuilt_duration = len(y_rebuilt) / sr
#     if rebuilt_duration <= 0:
#         return None

#     aligned = align_known_utterance_text_with_whisperx(
#         wav_path=rebuilt_wav_path,
#         utterance_text=utterance_text,
#         whisperx_module=whisperx_module,
#         asr_model=whisperx_asr_model,
#         device=whisperx_device,
#         speech_start=0.0,
#         speech_end=rebuilt_duration,
#     )
#     if aligned is None:
#         return None

#     aligned_word_intervals = extract_word_intervals_from_alignment(aligned)
#     valid_words = [
#         w for w in aligned_word_intervals
#         if w.get("start") is not None
#         and w.get("end") is not None
#         and safe_float(w.get("end"), 0.0) > safe_float(w.get("start"), 0.0)
#     ]

#     if len(valid_words) == 0:
#         return None

#     first_word_start = min(safe_float(w["start"]) for w in valid_words)
#     last_word_end = max(safe_float(w["end"]) for w in valid_words)

#     crop_start = max(0.0, first_word_start - align_left_pad_sec)
#     crop_end = min(rebuilt_duration, last_word_end + align_right_pad_sec)

#     if crop_end <= crop_start:
#         return None

#     s = max(0, int(round(crop_start * sr)))
#     e = min(len(y_rebuilt), int(round(crop_end * sr)))
#     if e <= s:
#         return None

#     y_refined = y_rebuilt[s:e].astype(np.float32)
#     output_refined_wav_path.parent.mkdir(parents=True, exist_ok=True)
#     write_wav(output_refined_wav_path, y_refined, sr)

#     refined_duration = len(y_refined) / sr

#     # ------------------------------------------------------------
#     # Map the contiguous crop boundaries back to original audio time.
#     #
#     # For continuous_crop input, final-audio time is simply:
#     #   original_time = input_span_start_original_audio + final_audio_time
#     #
#     # For rebuild_chunks input, final-audio time walks through the original
#     # source chunks with inserted silence between chunks. We intersect the
#     # crop with those chunk timelines and skip artificial-silence regions.
#     # ------------------------------------------------------------
#     source_segments = sorted(original_source_intervals or [], key=lambda x: safe_float(x.get("start"), 0.0))
#     refined_source_intervals = []
#     mode = str(input_cleaning_mode or "").strip().lower()

#     if mode == "continuous_crop" and input_span_start_original_audio is not None:
#         refined_source_intervals = [{
#             "start": round(safe_float(input_span_start_original_audio) + crop_start, 3),
#             "end": round(safe_float(input_span_start_original_audio) + crop_end, 3),
#         }]
#     else:
#         cursor = 0.0
#         for src in source_segments:
#             src_start = safe_float(src.get("start"), 0.0)
#             src_end = safe_float(src.get("end"), 0.0)
#             src_dur = max(0.0, src_end - src_start)

#             if src_dur <= 0:
#                 continue

#             src_timeline_start = cursor
#             src_timeline_end = cursor + src_dur

#             inter_start = max(crop_start, src_timeline_start)
#             inter_end = min(crop_end, src_timeline_end)

#             if inter_end > inter_start:
#                 offset_start = inter_start - src_timeline_start
#                 offset_end = inter_end - src_timeline_start
#                 refined_source_intervals.append({
#                     "start": round(src_start + offset_start, 3),
#                     "end": round(src_start + offset_end, 3),
#                 })

#             cursor += src_dur + silence_between_segments_sec

#     refined_source_intervals = merge_intervals(refined_source_intervals, gap_sec=0.01)

#     return {
#         "audio_path": str(output_refined_wav_path),
#         "duration": round(refined_duration, 3),
#         "speech_timestamps_final": [{
#             "start": 0.0,
#             "end": round(refined_duration, 3),
#             "source_start": round(crop_start, 3),
#             "source_end": round(crop_end, 3),
#         }],
#         "aligned_word_spans_rebuilt_audio": valid_words,
#         "refined_source_intervals": refined_source_intervals,
#         "reiteration_refinement_mode": "contiguous_boundary_refinement",
#         "contiguous_crop_start_rebuilt_audio": round(crop_start, 3),
#         "contiguous_crop_end_rebuilt_audio": round(crop_end, 3),
#         "contiguous_crop_left_pad_sec": round(align_left_pad_sec, 3),
#         "contiguous_crop_right_pad_sec": round(align_right_pad_sec, 3),
#         "ignored_word_chunk_rebuild_params": {
#             "align_merge_gap_sec": round(safe_float(align_merge_gap_sec, 0.0), 3),
#             "silence_between_segments_sec": round(safe_float(silence_between_segments_sec, 0.0), 3),
#         },
#     }



# # =========================
# # Main MELD audio-building pipeline
# # =========================

# def build_meld_final_audio_files(
#     meld_csv_root: Path,
#     meld_media_root: Path,
#     output_root: Path,
#     sr: int = 16000,

#     allowed_emotions=None,
#     allowed_splits=("train", "dev", "test"),
#     max_samples: int | None = None,
#     skip_bad_emotions: bool = True,

#     # VAD
#     vad_backend: str = "silero",  # "silero" or "rvad"
#     vad_threshold: float = 0.35,  # used by Silero only; ignored by rVADfast
#     min_speech_duration_ms: int = 120,
#     speech_pad_ms: int = 20,
#     rvad_merge_gap_ms: int = 80,  # fixed rVAD merge only; no acoustic merge before chunk selection
#     # Post-selection acoustic gap check. This does not change rVAD chunks before
#     # Whisper selection; it only decides whether to keep gaps between selected chunks.
#     rvad_acoustic_gap_merge: bool = True,
#     rvad_acoustic_gap_merge_max_ms: int = 700,
#     rvad_acoustic_gap_merge_min_ms: int = 30,
#     silero_use_onnx: bool = False,

#     # chunk select
#     whisper_model_name: str = "large-v3",
#     min_chunk_sec: float = 0.20,
#     min_chunk_precision: float = 0.55,
#     min_chunk_recall: float = 0.25,
#     min_chunk_substring_similarity: float = 0.70,

#     # post-selection asymmetric padding and grid boundary repair
#     use_asymmetric_padding: bool = True,
#     selected_left_pad_sec: float = 0.06,
#     selected_right_pad_sec: float = 0.02,
#     enable_whisper_boundary_trim: bool = True,
#     enable_head_trim: bool = True,
#     enable_tail_trim: bool = True,
#     head_trim_sec: float = 0.30,
#     tail_trim_sec: float = 0.30,
#     trim_min_recall: float | None = None,  # deprecated/ignored: relative comparison only
#     trim_min_similarity: float | None = None,  # deprecated/ignored: relative comparison only
#     trim_recall_drop_tolerance: float = 0.0,
#     trim_similarity_drop_tolerance: float = 0.0,
#     trim_f1_drop_tolerance: float = 0.0,

#     # mean-grid boundary-trim policy
#     allow_both_boundary_trims: bool = True,
#     max_joint_candidates_per_side: int = 4,
#     prefer_both_boundary_trim_when_safe: bool = False,
#     min_best_quality_candidates_for_trim: int = 2,
#     use_mean_trim_for_best_quality_ties: bool = True,

#     # main/large Whisper no-drop guard
#     main_boundary_guard_max_metric_drop: float = 0.0,
#     main_boundary_guard_metrics=("precision", "recall", "f1", "similarity"),

#     # tiny/base Whisper no-drop guard
#     enable_weak_boundary_guard: bool = True,
#     weak_boundary_guard_model_name: str = "tiny",
#     weak_boundary_guard_max_metric_drop: float = 0.0,
#     weak_boundary_guard_metrics=("precision", "recall", "f1", "similarity"),
#     weak_boundary_guard_require_no_new_insertions: bool = False,
#     weak_boundary_guard_require_no_contamination_increase: bool = False,

#     # selected-text coverage / fragmentation checks
#     min_selection_recall: float = 0.55,
#     min_selection_f1: float = 0.45,
#     min_selection_similarity: float = 0.55,
#     fragmented_coverage_threshold: float = 0.45,
#     fragmented_min_recall: float = 0.65,

#     # full-utterance safe accept before VAD/chunk trimming
#     use_full_utterance_acceptance: bool = True,
#     full_accept_min_similarity: float = 0.82,
#     full_accept_min_f1: float = 0.75,
#     full_accept_min_recall: float = 0.75,
#     full_accept_max_extra_token_ratio: float = 0.0,
#     full_accept_max_extra_tokens_abs: int = 0,
#     full_accept_max_insertions_abs: int = 0,
#     full_accept_max_non_insertion_edits_abs: int = 2,
#     full_accept_max_non_insertion_edits_ratio: float = 0.25,

#     # full-utterance middle activity/laughter guard
#     full_accept_middle_edge_ignore_sec: float = 0.12,
#     full_accept_middle_min_gap_sec: float = 0.15,
#     full_accept_middle_min_suspicious_sec: float = 0.20,

#     # hybrid cleaning
#     inner_remove_sec_threshold: float = 0.25,
#     non_speech_min_gap_sec: float = 0.08,
#     continuous_left_pad_sec: float = 0.04,
#     continuous_right_pad_sec: float = 0.06,
#     chunk_merge_gap_sec: float = 0.0,
#     chunk_silence_between_segments_sec: float = 0.0,

#     # verify cleaned audio
#     min_final_similarity: float = 0.70,
#     min_final_f1: float = 0.55,
#     min_final_recall: float = 0.60,

#     # final alignment on rebuilt audio
#     use_final_alignment_refinement: bool = False,
#     whisperx_model_name: str = "large-v3",
#     align_left_pad_sec: float = 0.06,
#     align_right_pad_sec: float = 0.10,
#     align_merge_gap_sec: float = 0.08,  # kept for compatibility; ignored by contiguous refinement
#     align_silence_between_segments_sec: float = 0.10,  # only used for mapping rebuilt-chunk timelines

#     # filtering
#     min_total_speech_sec: float = 0.8,
#     min_speech_ratio: float = 0.10,

#     overwrite_audio: bool = False,
# ):
#     """
#     Script 1: create the final audio files and a pending JSONL for tone annotation.

#     This keeps the audio-cleaning logic from the original script, but stops before
#     Flamingo/Qwen tone generation. The output JSONL is the handoff file consumed
#     by `meld_02_tone_annotation.py`.
#     """
#     output_utt_audio_dir = output_root / "utterance_audio"
#     output_clean_dir = output_root / "hybrid_cleaned_speech"
#     output_refined_dir = output_root / "aligned_refined_speech"

#     pending_jsonl = output_root / "meld_final_audio_for_tone_annotation.jsonl"
#     skipped_jsonl = output_root / "meld_final_audio_skipped.jsonl"
#     debug_jsonl = output_root / "meld_final_audio_debug.jsonl"

#     output_utt_audio_dir.mkdir(parents=True, exist_ok=True)
#     output_clean_dir.mkdir(parents=True, exist_ok=True)
#     output_refined_dir.mkdir(parents=True, exist_ok=True)

#     print("Collecting MELD items...")
#     items = collect_meld_items(meld_csv_root)

#     if allowed_splits is not None:
#         allowed_splits = set(allowed_splits)
#         items = [x for x in items if x["split"] in allowed_splits]

#     if skip_bad_emotions:
#         items = [x for x in items if not is_bad_emotion_label(x.get("emotion"))]

#     if allowed_emotions is not None:
#         allowed_emotions = {str(x).strip().lower() for x in allowed_emotions}
#         items = [x for x in items if str(x["emotion"]).strip().lower() in allowed_emotions]

#     items = sorted(items, key=lambda x: (x["split"], x["dialogue_id"], x["utterance_id"]))

#     if max_samples is not None:
#         items = items[:max_samples]

#     print(f"Collected MELD utterances: {len(items)}")
#     if len(items) == 0:
#         print("[WARN] No MELD items found.")
#         return

#     print("Indexing MELD media files...")
#     media_index = build_media_stem_index(meld_media_root)

#     print(f"Loading VAD backend: {vad_backend}")
#     vad_state = load_vad_backend(
#         vad_backend=vad_backend,
#         silero_use_onnx=silero_use_onnx,
#     )

#     print("Loading Whisper...")
#     whisper_model = load_whisper_asr(model_name=whisper_model_name)

#     weak_boundary_guard_model = None
#     if enable_whisper_boundary_trim and enable_weak_boundary_guard:
#         if str(weak_boundary_guard_model_name).strip() == str(whisper_model_name).strip():
#             weak_boundary_guard_model = whisper_model
#             print(f"Using main Whisper model as weak boundary guard: {weak_boundary_guard_model_name}")
#         else:
#             print(f"Loading weak boundary guard Whisper model: {weak_boundary_guard_model_name}")
#             weak_boundary_guard_model = load_whisper_asr(model_name=weak_boundary_guard_model_name)

#     if use_final_alignment_refinement:
#         print("Loading WhisperX...")
#         whisperx_module, whisperx_asr_model, whisperx_device = load_whisperx_models(
#             asr_model_name=whisperx_model_name,
#         )
#     else:
#         whisperx_module, whisperx_asr_model, whisperx_device = None, None, None

#     stats = {
#         "num_missing_media": 0,
#         "num_extract_failed": 0,
#         "num_skipped_no_speech": 0,
#         "num_skipped_no_selected_chunks": 0,
#         "num_skipped_low_selection_coverage": 0,
#         "num_skipped_fragmented_selection": 0,
#         "num_full_utterance_accept": 0,
#         "num_full_utterance_fallback_middle_activity": 0,
#         "num_skipped_verification_failed": 0,
#         "num_skipped_low_speech_ratio": 0,
#         "num_skipped_low_final_speech": 0,
#         "num_continuous_crop": 0,
#         "num_rebuild_chunks": 0,
#         "num_written_pending": 0,
#     }

#     def write_skipped(fskip, item, sample_id, reason, extra=None):
#         rec = {
#             "id": sample_id,
#             "dataset": "MELD",
#             "split": item.get("split"),
#             "dialogue_id": item.get("dialogue_id"),
#             "utterance_id": item.get("utterance_id"),
#             "speaker_name": item.get("speaker_name"),
#             "utterance": item.get("utterance"),
#             "emotion": item.get("emotion"),
#             "sentiment": item.get("sentiment"),
#             "source_csv": item.get("source_csv"),
#             "skip_reason": reason,
#         }
#         if extra is not None:
#             rec["debug"] = extra
#         fskip.write(json.dumps(rec, ensure_ascii=False) + "\n")

#     with (
#         pending_jsonl.open("w", encoding="utf-8") as f,
#         skipped_jsonl.open("w", encoding="utf-8") as fskip,
#         debug_jsonl.open("w", encoding="utf-8") as fdebug,
#     ):
#         for idx, item in enumerate(items):
#             sample_id = make_safe_id(
#                 f"meld_{item['split']}_dia{item['dialogue_id']}_utt{item['utterance_id']}"
#             )

#             media_path = find_meld_media_path(item, media_index)
#             if media_path is None:
#                 print(f"[SKIP] Missing MELD media for dia{item['dialogue_id']}_utt{item['utterance_id']}")
#                 stats["num_missing_media"] += 1
#                 write_skipped(fskip, item, sample_id, "missing_media")
#                 continue

#             source_wav_path = output_utt_audio_dir / f"{sample_id}.wav"
#             cleaned_wav_path = output_clean_dir / f"{sample_id}_hybrid.wav"
#             refined_wav_path = output_refined_dir / f"{sample_id}_refined.wav"

#             ok = extract_audio_to_wav(
#                 source_media=media_path,
#                 out_wav=source_wav_path,
#                 sr=sr,
#                 overwrite=overwrite_audio,
#             )
#             if not ok:
#                 print(f"[SKIP] Failed audio extraction: {sample_id}")
#                 stats["num_extract_failed"] += 1
#                 write_skipped(fskip, item, sample_id, "extract_or_read_failed")
#                 continue

#             try:
#                 y_full, loaded_sr = load_wav_mono(source_wav_path)
#                 if loaded_sr != sr:
#                     raise ValueError(f"Expected {sr} Hz but found {loaded_sr}")
#             except Exception as ex:
#                 print(f"[SKIP] Could not read WAV {source_wav_path}: {ex}")
#                 stats["num_extract_failed"] += 1
#                 write_skipped(fskip, item, sample_id, "extract_or_read_failed")
#                 continue

#             original_duration = len(y_full) / sr
#             if original_duration <= 0:
#                 print(f"[SKIP] Empty audio: {sample_id}")
#                 stats["num_extract_failed"] += 1
#                 write_skipped(fskip, item, sample_id, "extract_or_read_failed")
#                 continue

#             speech_timestamps_original = get_speech_timestamps_vad_backend(
#                 wav_path=source_wav_path,
#                 vad_state=vad_state,
#                 sr=sr,
#                 threshold=vad_threshold,
#                 min_speech_duration_ms=min_speech_duration_ms,
#                 speech_pad_ms=speech_pad_ms,
#                 rvad_merge_gap_ms=rvad_merge_gap_ms,
#             )

#             if len(speech_timestamps_original) == 0:
#                 print(f"[SKIP] No speech detected: {sample_id}")
#                 stats["num_skipped_no_speech"] += 1
#                 write_skipped(fskip, item, sample_id, "no_speech_detected", {
#                     "source_wav": str(source_wav_path),
#                     "media_path": str(media_path),
#                 })
#                 continue

#             full_acceptance = {"accept": False, "reason": "full_utterance_acceptance_disabled"}
#             middle_suspicious = False
#             middle_debug = {
#                 "reason": "full_utterance_acceptance_disabled",
#                 "suspicious_intervals": [],
#                 "classified_middle_intervals": [],
#             }

#             if use_full_utterance_acceptance:
#                 full_acceptance = full_utterance_whisper_acceptance_check(
#                     wav_path=source_wav_path,
#                     utterance_text=item["utterance"],
#                     whisper_model=whisper_model,
#                     language="en",
#                     min_similarity=full_accept_min_similarity,
#                     min_f1=full_accept_min_f1,
#                     min_recall=full_accept_min_recall,
#                     max_extra_token_ratio=full_accept_max_extra_token_ratio,
#                     max_extra_tokens_abs=full_accept_max_extra_tokens_abs,
#                     max_insertions_abs=full_accept_max_insertions_abs,
#                     max_non_insertion_edits_abs=full_accept_max_non_insertion_edits_abs,
#                     max_non_insertion_edits_ratio=full_accept_max_non_insertion_edits_ratio,
#                 )

#                 middle_suspicious, middle_debug = has_suspicious_middle_laughter_or_activity(
#                     y_full=y_full,
#                     sr=sr,
#                     speech_timestamps_original=speech_timestamps_original,
#                     audio_duration=original_duration,
#                     edge_ignore_sec=full_accept_middle_edge_ignore_sec,
#                     min_middle_gap_sec=full_accept_middle_min_gap_sec,
#                     min_suspicious_sec=full_accept_middle_min_suspicious_sec,
#                     whisper_model=whisper_model,
#                     utterance_text=item["utterance"],
#                     language="en",
#                 )
#                 full_acceptance["middle_activity_check"] = middle_debug

#             accepted_full_utterance = bool(full_acceptance.get("accept", False)) and not middle_suspicious

#             if accepted_full_utterance:
#                 cleaned_build = accept_full_utterance_audio(
#                     out_wav_path=cleaned_wav_path,
#                     y_full=y_full,
#                     sr=sr,
#                 )

#                 selected_intervals = [{"start": 0.0, "end": round(original_duration, 3)}]
#                 rejected_intervals = []
#                 chunk_debug = [
#                     {
#                         "start": 0.0,
#                         "end": round(original_duration, 3),
#                         "duration": round(original_duration, 3),
#                         "asr_text": full_acceptance.get("full_asr_text", ""),
#                         "label": "keep",
#                         "reason": "full_utterance_high_match_no_middle_activity",
#                         "precision": full_acceptance.get("precision", 0.0),
#                         "recall": full_acceptance.get("recall", 0.0),
#                         "f1": full_acceptance.get("f1", 0.0),
#                         "substring_similarity": full_acceptance.get("similarity", 0.0),
#                         "best_substring": normalize_text(item["utterance"]),
#                         "matched_tokens": full_acceptance.get("matched_tokens", []),
#                         "extra_tokens": full_acceptance.get("extra_tokens", []),
#                         "missing_tokens": full_acceptance.get("missing_tokens", []),
#                         "extra_token_ratio": full_acceptance.get("extra_token_ratio", 0.0),
#                         "token_edit_distance": full_acceptance.get("token_edit_distance", None),
#                         "token_edit_distance_ratio": full_acceptance.get("token_edit_distance_ratio", None),
#                         "token_substitutions": full_acceptance.get("token_substitutions", None),
#                         "token_deletions": full_acceptance.get("token_deletions", None),
#                         "token_insertions": full_acceptance.get("token_insertions", None),
#                         "token_non_insertion_edits": full_acceptance.get("token_non_insertion_edits", None),
#                         "token_non_insertion_edits_ratio": full_acceptance.get("token_non_insertion_edits_ratio", None),
#                         "has_laughter_marker": full_acceptance.get("has_laughter_marker", False),
#                         "middle_activity_check": middle_debug,
#                     }
#                 ]

#                 selected_asr_text = full_acceptance.get("full_asr_text", "")
#                 selected_overlap = token_overlap_stats(selected_asr_text, item["utterance"])
#                 selected_similarity = sequence_similarity(selected_asr_text, item["utterance"])

#                 selection_debug = {
#                     "selected_asr_text": selected_asr_text,
#                     "selected_similarity": selected_similarity,
#                     "selected_precision": selected_overlap["precision"],
#                     "selected_recall": selected_overlap["recall"],
#                     "selected_f1": selected_overlap["f1"],
#                     "selected_matched_tokens": selected_overlap["matched_tokens"],
#                     "target_tokens": selected_overlap["target_tokens"],
#                     "full_acceptance": full_acceptance,
#                     "middle_activity_check": middle_debug,
#                 }

#                 cleaning_mode = "full_utterance_accept"
#                 cleaning_decision = {
#                     "reason": "full_utterance_whisper_high_match_no_excess_extra_words_no_middle_activity",
#                     "full_acceptance": full_acceptance,
#                     "middle_activity_check": middle_debug,
#                 }
#                 stats["num_full_utterance_accept"] += 1

#             else:
#                 if full_acceptance.get("accept", False) and middle_suspicious:
#                     print(
#                         f"[FALLBACK] Full utterance matched text but has suspicious middle activity: {sample_id}"
#                     )
#                     stats["num_full_utterance_fallback_middle_activity"] += 1

#                 selected_intervals, rejected_intervals, chunk_debug = select_target_chunks(
#                     y_full=y_full,
#                     sr=sr,
#                     speech_timestamps_original=speech_timestamps_original,
#                     utterance_text=item["utterance"],
#                     whisper_model=whisper_model,
#                     min_chunk_sec=min_chunk_sec,
#                     min_chunk_precision=min_chunk_precision,
#                     min_chunk_recall=min_chunk_recall,
#                     min_chunk_substring_similarity=min_chunk_substring_similarity,
#                     use_asymmetric_padding=use_asymmetric_padding,
#                     selected_left_pad_sec=selected_left_pad_sec,
#                     selected_right_pad_sec=selected_right_pad_sec,
#                     enable_whisper_boundary_trim=enable_whisper_boundary_trim,
#                     enable_head_trim=enable_head_trim,
#                     enable_tail_trim=enable_tail_trim,
#                     head_trim_sec=head_trim_sec,
#                     tail_trim_sec=tail_trim_sec,
#                     trim_min_recall=trim_min_recall,
#                     trim_min_similarity=trim_min_similarity,
#                     trim_recall_drop_tolerance=trim_recall_drop_tolerance,
#                     trim_similarity_drop_tolerance=trim_similarity_drop_tolerance,
#                     trim_f1_drop_tolerance=trim_f1_drop_tolerance,
#                     allow_both_boundary_trims=allow_both_boundary_trims,
#                     max_joint_candidates_per_side=max_joint_candidates_per_side,
#                     prefer_both_boundary_trim_when_safe=prefer_both_boundary_trim_when_safe,
#                     min_best_quality_candidates_for_trim=min_best_quality_candidates_for_trim,
#                     use_mean_trim_for_best_quality_ties=use_mean_trim_for_best_quality_ties,
#                     main_boundary_guard_max_metric_drop=main_boundary_guard_max_metric_drop,
#                     main_boundary_guard_metrics=main_boundary_guard_metrics,
#                     enable_weak_boundary_guard=enable_weak_boundary_guard,
#                     weak_boundary_guard_model=weak_boundary_guard_model,
#                     weak_boundary_guard_name=weak_boundary_guard_model_name,
#                     weak_boundary_guard_max_metric_drop=weak_boundary_guard_max_metric_drop,
#                     weak_boundary_guard_metrics=weak_boundary_guard_metrics,
#                     weak_boundary_guard_require_no_new_insertions=weak_boundary_guard_require_no_new_insertions,
#                     weak_boundary_guard_require_no_contamination_increase=weak_boundary_guard_require_no_contamination_increase,
#                 )

#                 if len(selected_intervals) == 0:
#                     print(f"[SKIP] No selected chunks after text matching: {sample_id}")
#                     stats["num_skipped_no_selected_chunks"] += 1
#                     write_skipped(fskip, item, sample_id, "no_selected_chunks_after_text_matching", {
#                         "source_wav": str(source_wav_path),
#                         "media_path": str(media_path),
#                         "full_acceptance": full_acceptance,
#                         "speech_timestamps_original": speech_timestamps_original,
#                         "chunk_debug": chunk_debug,
#                     })
#                     continue

#                 # Post-selection acoustic gap check. This preserves the old chunk
#                 # selection behavior, then only decides whether the audio between
#                 # two consecutive selected chunks should be kept.
#                 selected_intervals_before_post_gap_merge = [dict(x) for x in selected_intervals]
#                 selected_intervals, post_selected_gap_merge_debug = merge_selected_intervals_by_acoustic_gaps(
#                     y_full=y_full,
#                     sr=sr,
#                     selected_intervals=selected_intervals,
#                     acoustic_gap_merge=rvad_acoustic_gap_merge,
#                     acoustic_gap_merge_max_ms=rvad_acoustic_gap_merge_max_ms,
#                     acoustic_gap_merge_min_ms=rvad_acoustic_gap_merge_min_ms,
#                 )

#                 selected_asr_text = " ".join(
#                     rec.get("final_selected_asr_text") or rec.get("asr_text", "")
#                     for rec in chunk_debug
#                     if rec.get("label") == "keep"
#                 ).strip()

#                 selected_overlap = token_overlap_stats(selected_asr_text, item["utterance"])
#                 selected_similarity = sequence_similarity(selected_asr_text, item["utterance"])

#                 selection_recall_ok = selected_overlap["recall"] >= min_selection_recall
#                 selection_f1_ok = selected_overlap["f1"] >= min_selection_f1
#                 selection_similarity_ok = selected_similarity >= min_selection_similarity

#                 selection_debug = {
#                     "selected_asr_text": selected_asr_text,
#                     "selected_similarity": selected_similarity,
#                     "selected_precision": selected_overlap["precision"],
#                     "selected_recall": selected_overlap["recall"],
#                     "selected_f1": selected_overlap["f1"],
#                     "selected_matched_tokens": selected_overlap["matched_tokens"],
#                     "target_tokens": selected_overlap["target_tokens"],
#                     "full_acceptance": full_acceptance,
#                     "selected_intervals_before_post_gap_merge": selected_intervals_before_post_gap_merge,
#                     "post_selected_gap_merge": post_selected_gap_merge_debug,
#                 }

#                 if not (selection_recall_ok or selection_f1_ok or selection_similarity_ok):
#                     print(
#                         f"[SKIP] Low selected-text coverage: {sample_id} "
#                         f"recall={selected_overlap['recall']:.2f}, "
#                         f"f1={selected_overlap['f1']:.2f}, "
#                         f"sim={selected_similarity:.2f}"
#                     )
#                     stats["num_skipped_low_selection_coverage"] += 1
#                     write_skipped(fskip, item, sample_id, "low_selected_text_coverage", {
#                         "source_wav": str(source_wav_path),
#                         "media_path": str(media_path),
#                         "full_acceptance": full_acceptance,
#                         "speech_timestamps_original": speech_timestamps_original,
#                         "selected_chunk_intervals_original_audio": selected_intervals,
#                         "rejected_chunk_intervals_original_audio": rejected_intervals,
#                         "selection_debug": selection_debug,
#                         "chunk_debug": chunk_debug,
#                     })
#                     continue

#                 if len(selected_intervals) >= 2:
#                     selected_sorted_for_fragment = sorted(selected_intervals, key=lambda x: x["start"])
#                     selected_span_start = selected_sorted_for_fragment[0]["start"]
#                     selected_span_end = selected_sorted_for_fragment[-1]["end"]
#                     selected_duration = sum(
#                         max(0.0, x["end"] - x["start"])
#                         for x in selected_sorted_for_fragment
#                     )
#                     selected_span_duration = max(1e-6, selected_span_end - selected_span_start)
#                     selected_coverage_ratio = selected_duration / selected_span_duration

#                     if (
#                         selected_coverage_ratio < fragmented_coverage_threshold
#                         and selected_overlap["recall"] < fragmented_min_recall
#                     ):
#                         print(
#                             f"[SKIP] Fragmented weak selection: {sample_id} "
#                             f"coverage={selected_coverage_ratio:.2f}, "
#                             f"recall={selected_overlap['recall']:.2f}"
#                         )
#                         stats["num_skipped_fragmented_selection"] += 1
#                         write_skipped(fskip, item, sample_id, "fragmented_weak_selection", {
#                             "source_wav": str(source_wav_path),
#                             "media_path": str(media_path),
#                             "full_acceptance": full_acceptance,
#                             "speech_timestamps_original": speech_timestamps_original,
#                             "selected_chunk_intervals_original_audio": selected_intervals,
#                             "rejected_chunk_intervals_original_audio": rejected_intervals,
#                             "selected_duration": round(selected_duration, 3),
#                             "selected_span_duration": round(selected_span_duration, 3),
#                             "selected_coverage_ratio": round(selected_coverage_ratio, 4),
#                             "fragmented_coverage_threshold": fragmented_coverage_threshold,
#                             "fragmented_min_recall": fragmented_min_recall,
#                             "selection_debug": selection_debug,
#                             "chunk_debug": chunk_debug,
#                         })
#                         continue

#                 cleaning_mode, cleaning_decision = decide_meld_hybrid_cleaning_mode(
#                     y_full=y_full,
#                     sr=sr,
#                     selected_intervals=selected_intervals,
#                     rejected_intervals=rejected_intervals,
#                     speech_timestamps_original=speech_timestamps_original,
#                     inner_remove_sec_threshold=inner_remove_sec_threshold,
#                     non_speech_min_gap_sec=non_speech_min_gap_sec,
#                 )
#                 cleaning_decision["post_selected_gap_merge"] = post_selected_gap_merge_debug

#                 # If any gap between consecutive selected chunks was blocked,
#                 # do not use continuous crop, because that would keep the
#                 # active/laughter-like region. Rebuild the selected intervals
#                 # instead, with silence_between_segments_sec=0.0 to concatenate
#                 # the remaining chunks directly.
#                 if post_selected_gap_merge_debug.get("num_blocked_gaps", 0) > 0:
#                     cleaning_mode = "rebuild_chunks"
#                     cleaning_decision["forced_rebuild_due_to_blocked_post_selected_gap"] = True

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
#                         # The post-selected gap checker already decided which
#                         # gaps are safe to keep. Do not do another blind merge
#                         # here, otherwise a short active/laughter gap could be
#                         # reintroduced by chunk_merge_gap_sec.
#                         merge_gap_sec=(0.0 if rvad_acoustic_gap_merge else chunk_merge_gap_sec),
#                         silence_between_segments_sec=chunk_silence_between_segments_sec,
#                     )
#                     stats["num_rebuild_chunks"] += 1

#                 else:
#                     cleaned_build = None

#                 if cleaned_build is None:
#                     print(f"[SKIP] Failed hybrid cleaning audio: {sample_id}")
#                     stats["num_extract_failed"] += 1
#                     write_skipped(fskip, item, sample_id, "failed_hybrid_cleaning_audio", {
#                         "source_wav": str(source_wav_path),
#                         "media_path": str(media_path),
#                         "full_acceptance": full_acceptance,
#                         "cleaning_mode": cleaning_mode,
#                         "cleaning_decision": cleaning_decision,
#                         "selected_chunk_intervals_original_audio": selected_intervals,
#                         "rejected_chunk_intervals_original_audio": rejected_intervals,
#                         "selection_debug": selection_debug,
#                         "chunk_debug": chunk_debug,
#                     })
#                     continue

#             verify = verify_cleaned_audio_matches_utterance(
#                 cleaned_wav_path=Path(cleaned_build["audio_path"]),
#                 utterance_text=item["utterance"],
#                 whisper_model=whisper_model,
#                 min_final_similarity=min_final_similarity,
#                 min_final_f1=min_final_f1,
#                 min_final_recall=min_final_recall,
#             )

#             if not verify["ok"]:
#                 print(f"[SKIP] Cleaned audio does not match utterance well enough: {sample_id}")
#                 stats["num_skipped_verification_failed"] += 1
#                 write_skipped(fskip, item, sample_id, "cleaned_audio_verification_failed", {
#                     "source_wav": str(source_wav_path),
#                     "media_path": str(media_path),
#                     "cleaned_wav": str(cleaned_build["audio_path"]),
#                     "cleaning_mode": cleaning_mode,
#                     "cleaning_decision": cleaning_decision,
#                     "verify": verify,
#                     "selected_chunk_intervals_original_audio": selected_intervals,
#                     "rejected_chunk_intervals_original_audio": rejected_intervals,
#                     "selection_debug": selection_debug,
#                     "chunk_debug": chunk_debug,
#                 })
#                 continue

#             pre_whisperx_audio_path = Path(cleaned_build["audio_path"])
#             pre_whisperx_speech_timestamps = cleaned_build["speech_timestamps_final"]
#             pre_whisperx_source_intervals = cleaned_build["selected_merged_source_intervals"]
#             pre_whisperx_audio_duration = cleaned_build["duration"]

#             final_audio_path = pre_whisperx_audio_path
#             final_speech_timestamps = pre_whisperx_speech_timestamps
#             final_source_intervals = pre_whisperx_source_intervals
#             final_audio_duration = pre_whisperx_audio_duration

#             aligned_word_spans_rebuilt_audio = []
#             refined = None
#             whisperx_refinement_applied = False
#             whisperx_refined_audio_path = None

#             if use_final_alignment_refinement:
#                 refined = refine_rebuilt_audio_with_alignment(
#                     rebuilt_wav_path=final_audio_path,
#                     utterance_text=item["utterance"],
#                     whisperx_module=whisperx_module,
#                     whisperx_asr_model=whisperx_asr_model,
#                     whisperx_device=whisperx_device,
#                     original_source_intervals=final_source_intervals,
#                     output_refined_wav_path=refined_wav_path,
#                     sr=sr,
#                     align_left_pad_sec=align_left_pad_sec,
#                     align_right_pad_sec=align_right_pad_sec,
#                     align_merge_gap_sec=align_merge_gap_sec,
#                     silence_between_segments_sec=align_silence_between_segments_sec,
#                     input_cleaning_mode=cleaned_build.get("cleaning_mode"),
#                     input_span_start_original_audio=cleaned_build.get("span_start_original_audio"),
#                 )

#                 if refined is not None and len(refined["refined_source_intervals"]) > 0:
#                     final_audio_path = Path(refined["audio_path"])
#                     final_speech_timestamps = refined["speech_timestamps_final"]
#                     final_source_intervals = refined["refined_source_intervals"]
#                     final_audio_duration = refined["duration"]
#                     aligned_word_spans_rebuilt_audio = refined["aligned_word_spans_rebuilt_audio"]
#                     whisperx_refinement_applied = True
#                     whisperx_refined_audio_path = refined["audio_path"]
#                     cleaning_mode = f"{cleaning_mode}_contiguous_alignment_refined"

#             speech_content_duration = round(
#                 sum(x["source_end"] - x["source_start"] for x in final_speech_timestamps),
#                 3,
#             )

#             final_audio_ratio_vs_original = final_audio_duration / max(original_duration, 1e-6)
#             speech_ratio_final = speech_content_duration / max(final_audio_duration, 1e-6)

#             if final_audio_duration < min_total_speech_sec:
#                 print(f"[SKIP] Total final audio < {min_total_speech_sec:.2f}s: {sample_id}")
#                 stats["num_skipped_low_final_speech"] += 1
#                 write_skipped(fskip, item, sample_id, "total_final_audio_too_short", {
#                     "final_audio_path": str(final_audio_path),
#                     "final_audio_duration": final_audio_duration,
#                     "min_total_speech_sec": min_total_speech_sec,
#                     "verify": verify,
#                     "selection_debug": selection_debug,
#                 })
#                 continue

#             if speech_ratio_final < min_speech_ratio:
#                 print(f"[SKIP] Low internal speech ratio ({speech_ratio_final:.2f}): {sample_id}")
#                 stats["num_skipped_low_speech_ratio"] += 1
#                 write_skipped(fskip, item, sample_id, "low_internal_speech_ratio", {
#                     "final_audio_path": str(final_audio_path),
#                     "speech_ratio_final": round(speech_ratio_final, 3),
#                     "min_speech_ratio": min_speech_ratio,
#                     "verify": verify,
#                     "selection_debug": selection_debug,
#                 })
#                 continue

#             speech_start_original_audio, speech_end_original_audio = get_span_from_intervals(final_source_intervals)
#             if speech_start_original_audio is None or speech_end_original_audio is None:
#                 print(f"[SKIP] Could not recover final source span: {sample_id}")
#                 stats["num_extract_failed"] += 1
#                 write_skipped(fskip, item, sample_id, "could_not_recover_final_source_span", {
#                     "final_audio_path": str(final_audio_path),
#                     "final_source_intervals": final_source_intervals,
#                     "selection_debug": selection_debug,
#                 })
#                 continue

#             pending_record = {
#                 "id": sample_id,
#                 "dataset": "MELD",
#                 "split": item["split"],
#                 "dialogue_id": item["dialogue_id"],
#                 "utterance_id": item["utterance_id"],
#                 "speaker_name": item["speaker_name"],
#                 "utterance": item["utterance"],
#                 "emotion": item["emotion"],
#                 "sentiment": item["sentiment"],

#                 "audio_path": str(final_audio_path),
#                 "pre_whisperx_audio_path": str(pre_whisperx_audio_path),
#                 "whisperx_refined_audio_path": whisperx_refined_audio_path,
#                 "whisperx_refinement_applied": bool(whisperx_refinement_applied),
#                 "original_audio_path": str(source_wav_path),
#                 "media_path": str(media_path),
#                 "source_csv": item["source_csv"],

#                 "start": 0.0,
#                 "end": round(final_audio_duration, 3),
#                 "speech_start_original_audio": speech_start_original_audio,
#                 "speech_end_original_audio": speech_end_original_audio,

#                 "cleaning_mode": cleaning_mode,
#                 "cleaning_status": "hybrid_precision_pause_aware",
#                 "vad_backend": vad_state["backend"],
#                 "vad_params": {
#                     "vad_threshold": vad_threshold,
#                     "min_speech_duration_ms": min_speech_duration_ms,
#                     "speech_pad_ms": speech_pad_ms,
#                     "rvad_merge_gap_ms": rvad_merge_gap_ms,
#                     "rvad_merge_gap_sec": round(max(0.0, safe_float(rvad_merge_gap_ms, 0.0) / 1000.0), 3),
#                     "silero_use_onnx": silero_use_onnx,
#                 },
#                 "pre_whisperx_audio_duration": round(pre_whisperx_audio_duration, 3),
#                 "pre_whisperx_speech_timestamps": pre_whisperx_speech_timestamps,
#                 "pre_whisperx_source_intervals": pre_whisperx_source_intervals,
#                 "speech_timestamps_final": final_speech_timestamps,
#                 "selected_merged_source_intervals": cleaned_build["selected_merged_source_intervals"],
#                 "final_audio_duration": round(final_audio_duration, 3),
#                 "speech_duration_final": speech_content_duration,
#                 "speech_ratio_final": round(speech_ratio_final, 3),
#                 "final_audio_ratio_vs_original": round(final_audio_ratio_vs_original, 3),
#             }

#             debug_record = {
#                 "id": sample_id,
#                 "dataset": "MELD",
#                 "split": item["split"],
#                 "index": idx,
#                 "dialogue_id": item["dialogue_id"],
#                 "utterance_id": item["utterance_id"],
#                 "speaker_name": item["speaker_name"],
#                 "utterance": item["utterance"],
#                 "emotion": item["emotion"],
#                 "sentiment": item["sentiment"],

#                 "audio_path": str(final_audio_path),
#                 "pre_whisperx_audio_path": str(pre_whisperx_audio_path),
#                 "whisperx_refined_audio_path": whisperx_refined_audio_path,
#                 "whisperx_refinement_applied": bool(whisperx_refinement_applied),
#                 "original_audio_path": str(source_wav_path),
#                 "media_path": str(media_path),
#                 "source_csv": item["source_csv"],

#                 "cleaning_mode": cleaning_mode,
#                 "cleaning_status": "hybrid_precision_pause_aware",
#                 "vad_backend": vad_state["backend"],
#                 "vad_params": {
#                     "vad_threshold": vad_threshold,
#                     "min_speech_duration_ms": min_speech_duration_ms,
#                     "speech_pad_ms": speech_pad_ms,
#                     "rvad_merge_gap_ms": rvad_merge_gap_ms,
#                     "rvad_merge_gap_sec": round(max(0.0, safe_float(rvad_merge_gap_ms, 0.0) / 1000.0), 3),
#                     "silero_use_onnx": silero_use_onnx,
#                 },
#                 "pre_whisperx_audio_duration": round(pre_whisperx_audio_duration, 3),
#                 "pre_whisperx_speech_timestamps": pre_whisperx_speech_timestamps,
#                 "pre_whisperx_source_intervals": pre_whisperx_source_intervals,
#                 "cleaning_decision": cleaning_decision,
#                 "selected_merged_source_intervals": cleaned_build["selected_merged_source_intervals"],

#                 "speech_timestamps_original": speech_timestamps_original,
#                 "speech_timestamps_final": final_speech_timestamps,
#                 "selected_chunk_intervals_original_audio": selected_intervals,
#                 "rejected_chunk_intervals_original_audio": rejected_intervals,
#                 "chunk_debug": chunk_debug,
#                 "selection_debug": selection_debug,

#                 "original_audio_start": 0.0,
#                 "original_audio_end": round(original_duration, 3),
#                 "speech_start_original_audio": speech_start_original_audio,
#                 "speech_end_original_audio": speech_end_original_audio,
#                 "aligned_word_spans_rebuilt_audio": aligned_word_spans_rebuilt_audio,
#                 "refined_source_intervals_original_audio": final_source_intervals,
#                 "whisperx_refinement_applied": bool(whisperx_refinement_applied),
#                 "whisperx_refinement_debug": refined,
#                 "reiteration_refinement_mode": refined.get("reiteration_refinement_mode") if refined else None,
#                 "contiguous_crop_start_rebuilt_audio": refined.get("contiguous_crop_start_rebuilt_audio") if refined else None,
#                 "contiguous_crop_end_rebuilt_audio": refined.get("contiguous_crop_end_rebuilt_audio") if refined else None,

#                 "cleaned_asr_text": verify["cleaned_asr_text"],
#                 "cleaned_similarity": verify["cleaned_similarity"],
#                 "cleaned_f1": verify["cleaned_f1"],
#                 "cleaned_precision": verify["cleaned_precision"],
#                 "cleaned_recall": verify["cleaned_recall"],
#                 "cleaned_matched_tokens": verify["cleaned_matched_tokens"],

#                 "final_audio_duration": round(final_audio_duration, 3),
#                 "speech_duration_final": speech_content_duration,
#                 "speech_ratio_final": round(speech_ratio_final, 3),
#                 "final_audio_ratio_vs_original": round(final_audio_ratio_vs_original, 3),
#             }

#             f.write(json.dumps(pending_record, ensure_ascii=False) + "\n")
#             fdebug.write(json.dumps(debug_record, ensure_ascii=False) + "\n")
#             stats["num_written_pending"] += 1

#             if stats["num_written_pending"] % 25 == 0:
#                 print(f"[OK] Written {stats['num_written_pending']} pending audio records")

#     print(f"Saved pending tone JSONL: {pending_jsonl}")
#     print(f"Saved skipped JSONL: {skipped_jsonl}")
#     print(f"Saved debug JSONL: {debug_jsonl}")
#     print(f"Saved utterance audio to: {output_utt_audio_dir}")
#     print(f"Saved hybrid cleaned speech audio to: {output_clean_dir}")
#     print(f"Saved refined speech audio to: {output_refined_dir}")
#     print(f"Pending written: {stats['num_written_pending']}")
#     print(f"Continuous crop: {stats['num_continuous_crop']}")
#     print(f"Rebuilt chunks: {stats['num_rebuild_chunks']}")
#     print(f"Full utterance accept: {stats['num_full_utterance_accept']}")
#     print(f"Full accept fallback due to middle activity: {stats['num_full_utterance_fallback_middle_activity']}")
#     print(f"Missing media: {stats['num_missing_media']}")
#     print(f"Failed extraction/read: {stats['num_extract_failed']}")
#     print(f"Skipped no speech: {stats['num_skipped_no_speech']}")
#     print(f"Skipped no selected chunks: {stats['num_skipped_no_selected_chunks']}")
#     print(f"Skipped low selected-text coverage: {stats['num_skipped_low_selection_coverage']}")
#     print(f"Skipped fragmented selection: {stats['num_skipped_fragmented_selection']}")
#     print(f"Skipped verification failed: {stats['num_skipped_verification_failed']}")
#     print(f"Skipped low internal speech ratio: {stats['num_skipped_low_speech_ratio']}")
#     print(f"Skipped total final audio < {min_total_speech_sec:.2f}s: {stats['num_skipped_low_final_speech']}")


# if __name__ == "__main__":
#     import torch
#     torch.backends.cuda.matmul.allow_tf32 = True
#     torch.backends.cudnn.allow_tf32 = True
#     build_meld_final_audio_files(
#         meld_csv_root=Path("./MELD/MELD.Raw"),
#         meld_media_root=Path("./MELD/MELD.Raw/train_splits"),
#         output_root=Path("./meld_train_final_GOLD"),
#         sr=16000,

#         allowed_emotions=None,
#         allowed_splits=("train",),
#         max_samples=None,
#         skip_bad_emotions=True,

#         # VAD
#         # Options:
#         #   "silero" -> uses Silero VAD and vad_threshold
#         #   "rvad"   -> uses rVADfast; vad_threshold is ignored
#         vad_backend="rvad",
#         vad_threshold=0.25,
#         min_speech_duration_ms=60,
#         speech_pad_ms=25,
#         rvad_merge_gap_ms=80,
#         rvad_acoustic_gap_merge=True,
#         rvad_acoustic_gap_merge_max_ms=700,
#         rvad_acoustic_gap_merge_min_ms=30,
#         silero_use_onnx=False,

#         # recall-aware chunk selection
#         whisper_model_name="large-v3",
#         min_chunk_sec=0.20,
#         min_chunk_precision=0.55,
#         min_chunk_recall=0.25,
#         min_chunk_substring_similarity=0.60,

#         # post-selection asymmetric padding and mean-grid dual-Whisper head/tail repair
#         use_asymmetric_padding=True,
#         selected_left_pad_sec=0.06,
#         selected_right_pad_sec=0.02,
#         enable_whisper_boundary_trim=True,
#         enable_head_trim=False,
#         enable_tail_trim=True,
#         head_trim_sec=0.30,
#         tail_trim_sec=1.2,
#         # Strict no-drop rule for large/main Whisper.
#         trim_recall_drop_tolerance=0.0,
#         trim_similarity_drop_tolerance=0.0,
#         trim_f1_drop_tolerance=0.0,

#         # Mean-grid policy: reject if fewer than two best-quality safe
#         # candidates survive; otherwise use the mean trim and re-score it.
#         allow_both_boundary_trims=True,
#         max_joint_candidates_per_side=4,
#         prefer_both_boundary_trim_when_safe=False,
#         min_best_quality_candidates_for_trim=2,
#         use_mean_trim_for_best_quality_ties=True,

#         # Dual Whisper guard: large/main + tiny must both have no metric drop.
#         main_boundary_guard_max_metric_drop=0.0,
#         main_boundary_guard_metrics=("precision", "recall", "f1", "similarity"),
#         enable_weak_boundary_guard=True,
#         weak_boundary_guard_model_name="tiny",
#         weak_boundary_guard_max_metric_drop=0.0,
#         weak_boundary_guard_metrics=("precision", "recall", "f1", "similarity"),
#         weak_boundary_guard_require_no_new_insertions=False,
#         weak_boundary_guard_require_no_contamination_increase=False,

#         # selected-text coverage / fragmentation checks
#         min_selection_recall=0.55,
#         min_selection_f1=0.45,
#         min_selection_similarity=0.55,
#         fragmented_coverage_threshold=0.45,
#         fragmented_min_recall=0.65,

#         # hybrid cleaning
#         inner_remove_sec_threshold=0.25,
#         non_speech_min_gap_sec=0.08,
#         continuous_left_pad_sec=0.04,
#         continuous_right_pad_sec=0.06,
#         chunk_merge_gap_sec=0.0,
#         chunk_silence_between_segments_sec=0.0,

#         # verify cleaned audio
#         min_final_similarity=0.60,
#         min_final_f1=0.45,
#         min_final_recall=0.50,

#         # WhisperX only does outer-boundary contiguous refinement.
#         # It keeps middle pauses because it crops from first aligned word to last aligned word.
#         use_final_alignment_refinement=True,
#         whisperx_model_name="large-v3",
#         align_left_pad_sec=0.06,
#         align_right_pad_sec=0.10,
#         align_merge_gap_sec=0.08,  # ignored by contiguous refinement; kept for compatibility
#         align_silence_between_segments_sec=0.10,

#         # filtering
#         # For full MELD, consider 0.35 instead of 0.8 if you want to keep short utterances.
#         min_total_speech_sec=0.35,
#         min_speech_ratio=0.10,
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
import pandas as pd
import soundfile as sf
import torch
import parselmouth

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


def normalize_name(x: str) -> str:
    return re.sub(r"\s+", " ", str(x).strip())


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


def interval_duration(intervals):
    return round(sum(max(0.0, x["end"] - x["start"]) for x in intervals), 3)


def get_span_from_intervals(intervals):
    if len(intervals) == 0:
        return None, None
    intervals = sorted(intervals, key=lambda x: x["start"])
    return round(intervals[0]["start"], 3), round(intervals[-1]["end"], 3)


def pad_word_intervals(word_intervals, audio_duration, left_pad_sec=0.02, right_pad_sec=0.06):
    padded = []

    for w in word_intervals:
        start = max(0.0, safe_float(w["start"]) - left_pad_sec)
        end = min(audio_duration, safe_float(w["end"]) + right_pad_sec)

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



def token_edit_distance(a_tokens, b_tokens):
    """
    Levenshtein edit distance over token lists.

    This returns only the total edit distance. For full-utterance acceptance,
    use token_edit_operation_counts(...) below so insertions can be rejected
    while still allowing one or two substitutions/deletions.
    """
    n = len(a_tokens)
    m = len(b_tokens)

    dp = [[0] * (m + 1) for _ in range(n + 1)]

    for i in range(n + 1):
        dp[i][0] = i
    for j in range(m + 1):
        dp[0][j] = j

    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = 0 if a_tokens[i - 1] == b_tokens[j - 1] else 1
            dp[i][j] = min(
                dp[i - 1][j] + 1,
                dp[i][j - 1] + 1,
                dp[i - 1][j - 1] + cost,
            )

    return dp[n][m]


def token_edit_operation_counts(target_tokens, asr_tokens):
    """
    Compute token-level edit operation counts from target -> ASR.

    Operation meanings:
    - insertion: ASR has an extra token that is not needed to transform
      the gold target into the ASR transcript. For the full-utterance shortcut,
      insertion must be zero because inserted words can indicate extra speech.
    - deletion: ASR missed a token from the gold target.
    - substitution: ASR misheard one target token as another token.

    This catches cases that simple set-based extra_tokens misses, such as:
        target:  "I want coffee"
        ASR:     "I I want coffee"
    The second "I" is an insertion even though "I" exists in the target set.
    """
    n = len(target_tokens)
    m = len(asr_tokens)

    # Each cell stores a tuple:
    # (total_cost, substitutions, deletions, insertions)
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

        # Primary: lower total edit distance.
        if candidate[0] != current[0]:
            return candidate if candidate[0] < current[0] else current

        # Tie-breaker for this task:
        # prefer alignments with fewer insertions, because insertions are
        # the dangerous operation for full-utterance acceptance.
        if candidate[3] != current[3]:
            return candidate if candidate[3] < current[3] else current

        # Then prefer fewer substitutions, then fewer deletions.
        if candidate[1] != current[1]:
            return candidate if candidate[1] < current[1] else current
        if candidate[2] != current[2]:
            return candidate if candidate[2] < current[2] else current

        return current

    for i in range(1, n + 1):
        for j in range(1, m + 1):
            best = None

            # Match or substitution.
            prev_cost, prev_sub, prev_del, prev_ins = dp[i - 1][j - 1]
            if target_tokens[i - 1] == asr_tokens[j - 1]:
                cand = (prev_cost, prev_sub, prev_del, prev_ins)
            else:
                cand = (prev_cost + 1, prev_sub + 1, prev_del, prev_ins)
            best = better(cand, best)

            # Deletion: ASR missed a target token.
            prev_cost, prev_sub, prev_del, prev_ins = dp[i - 1][j]
            cand = (prev_cost + 1, prev_sub, prev_del + 1, prev_ins)
            best = better(cand, best)

            # Insertion: ASR added an extra token.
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


LAUGHTER_TOKENS = {
    "laugh", "laughs", "laughed", "laughing", "laughter",
    "giggle", "giggles", "giggling", "chuckle", "chuckles", "chuckling",
    "haha", "hahaha", "hehe", "heh",
}


def contains_laughter_marker(text: str):
    tokens = tokenize_text(text)
    return any(t in LAUGHTER_TOKENS for t in tokens)


def full_utterance_whisper_acceptance_check(
    wav_path: Path,
    utterance_text: str,
    whisper_model,
    language: str = "en",

    min_similarity: float = 0.82,
    min_f1: float = 0.75,
    min_recall: float = 0.75,

    max_extra_token_ratio: float = 0.0,
    max_extra_tokens_abs: int = 0,

    max_insertions_abs: int = 0,
    max_non_insertion_edits_abs: int = 2,
    max_non_insertion_edits_ratio: float = 0.25,
):
    """
    Accept the full original MELD utterance clip directly if Whisper large-v3
    matches the gold utterance strongly.

    This is conservative:
    - allows Whisper to mishear or miss one or two words
      through substitutions/deletions
    - does not allow insertions, because inserted ASR tokens may indicate
      extra speech inside or around the utterance
    - rejects if Whisper explicitly hears laughter/laughing tokens
    - otherwise falls back to the normal VAD/chunk pipeline
    """
    full_asr_text, _ = transcribe_audio_whisper(
        wav_path=wav_path,
        whisper_model=whisper_model,
        language=language,
    )

    target_tokens = tokenize_text(utterance_text)
    asr_tokens = tokenize_text(full_asr_text)

    overlap = token_overlap_stats(full_asr_text, utterance_text)
    sim = sequence_similarity(full_asr_text, utterance_text)

    target_set = set(target_tokens)
    asr_set = set(asr_tokens)

    extra_tokens = [t for t in asr_tokens if t not in target_set]
    missing_tokens = [t for t in target_tokens if t not in asr_set]

    extra_token_ratio = len(extra_tokens) / max(1, len(target_tokens))

    edit_counts = token_edit_operation_counts(target_tokens, asr_tokens)
    edit_dist = edit_counts["edit_distance"]
    edit_dist_ratio = edit_dist / max(1, len(target_tokens))
    insertion_count = edit_counts["insertions"]
    non_insertion_edits = edit_counts["non_insertion_edits"]
    non_insertion_edits_ratio = non_insertion_edits / max(1, len(target_tokens))

    has_laughter_marker = contains_laughter_marker(full_asr_text)

    # Very short utterances are dangerous because one extra token can be a full extra phrase.
    if len(target_tokens) <= 3:
        local_max_extra_tokens_abs = 0
        local_max_extra_token_ratio = 0.0
        local_max_insertions_abs = 0
        local_max_non_insertion_edits_abs = 1
        local_min_similarity = 0.86
        local_min_f1 = 0.80
        local_min_recall = 0.80
    else:
        local_max_extra_tokens_abs = max_extra_tokens_abs
        local_max_extra_token_ratio = max_extra_token_ratio
        local_max_insertions_abs = max_insertions_abs
        local_max_non_insertion_edits_abs = max_non_insertion_edits_abs
        local_min_similarity = min_similarity
        local_min_f1 = min_f1
        local_min_recall = min_recall

    high_text_match = (
        sim >= local_min_similarity
        or overlap["f1"] >= local_min_f1
    )

    enough_target_coverage = overlap["recall"] >= local_min_recall

    no_insertions = insertion_count <= local_max_insertions_abs

    # Kept as an extra safety/debug check. With no_insertions=True, this should
    # usually also be true, but this catches unordered/set-level extra words too.
    not_too_many_extra_words = (
        len(extra_tokens) <= local_max_extra_tokens_abs
        and extra_token_ratio <= local_max_extra_token_ratio
    )

    non_insertion_edit_distance_ok = (
        non_insertion_edits <= local_max_non_insertion_edits_abs
        or non_insertion_edits_ratio <= max_non_insertion_edits_ratio
    )

    accept = (
        high_text_match
        and enough_target_coverage
        and no_insertions
        and not_too_many_extra_words
        and non_insertion_edit_distance_ok
        and not has_laughter_marker
    )

    if accept:
        reason = "full_utterance_high_match_no_excess_extra_words"
    elif has_laughter_marker:
        reason = "full_utterance_laughter_marker_detected"
    elif not no_insertions:
        reason = "full_utterance_has_inserted_tokens"
    elif not not_too_many_extra_words:
        reason = "full_utterance_too_many_extra_words"
    elif not enough_target_coverage:
        reason = "full_utterance_low_recall"
    elif not non_insertion_edit_distance_ok:
        reason = "full_utterance_high_non_insertion_edit_distance"
    else:
        reason = "full_utterance_low_match"

    return {
        "accept": bool(accept),
        "full_asr_text": full_asr_text,
        "similarity": sim,
        "precision": overlap["precision"],
        "recall": overlap["recall"],
        "f1": overlap["f1"],
        "matched_tokens": overlap["matched_tokens"],
        "target_tokens": target_tokens,
        "asr_tokens": asr_tokens,
        "extra_tokens": extra_tokens,
        "missing_tokens": missing_tokens,
        "extra_token_ratio": round(extra_token_ratio, 4),
        "token_edit_distance": edit_dist,
        "token_edit_distance_ratio": round(edit_dist_ratio, 4),
        "token_substitutions": edit_counts["substitutions"],
        "token_deletions": edit_counts["deletions"],
        "token_insertions": edit_counts["insertions"],
        "token_non_insertion_edits": edit_counts["non_insertion_edits"],
        "token_non_insertion_edits_ratio": round(non_insertion_edits_ratio, 4),
        "has_laughter_marker": bool(has_laughter_marker),
        "reason": reason,
    }


# =========================
# MELD metadata parsing
# =========================

def read_meld_csv(csv_path: Path, split_name: str):
    df = pd.read_csv(csv_path)
    df.columns = [str(c).strip() for c in df.columns]

    def pick_col(candidates, required=True):
        for c in candidates:
            if c in df.columns:
                return c
        if required:
            raise ValueError(f"Missing required MELD column. Tried: {candidates}")
        return None

    dialogue_col = pick_col(["Dialogue_ID", "Old_Dialogue_ID"])
    utterance_id_col = pick_col(["Utterance_ID", "Old_Utterance_ID"])
    speaker_col = pick_col(["Speaker", "Actor", "Actor_Name", "Speaker_Name"])
    utterance_col = pick_col(["Utterance", "Text"], required=False)
    emotion_col = pick_col(["Emotion"], required=False)
    sentiment_col = pick_col(["Sentiment"], required=False)
    season_col = pick_col(["Season"], required=False)
    episode_col = pick_col(["Episode"], required=False)

    items = []
    for idx, row in df.iterrows():
        emotion = row[emotion_col] if emotion_col is not None else None
        speaker = row[speaker_col]
        utterance_text = row[utterance_col] if utterance_col is not None else ""

        items.append({
            "split": split_name,
            "row_index": int(idx),
            "dialogue_id": int(row[dialogue_col]),
            "utterance_id": int(row[utterance_id_col]),
            "speaker_name": normalize_name(speaker),
            "utterance": "" if pd.isna(utterance_text) else str(utterance_text).strip(),
            "emotion": None if emotion_col is None or pd.isna(emotion) else str(emotion).strip(),
            "sentiment": None if sentiment_col is None or pd.isna(row[sentiment_col]) else str(row[sentiment_col]).strip(),
            "season": None if season_col is None or pd.isna(row[season_col]) else int(row[season_col]),
            "episode": None if episode_col is None or pd.isna(row[episode_col]) else int(row[episode_col]),
            "source_csv": str(csv_path),
        })

    return items


def collect_meld_items(meld_csv_root: Path):
    split_files = [
        ("train", meld_csv_root / "train_sent_emo.csv"),
        ("dev", meld_csv_root / "dev_sent_emo.csv"),
        ("test", meld_csv_root / "test_sent_emo.csv"),
    ]

    all_items = []
    for split_name, csv_path in split_files:
        if not csv_path.exists():
            print(f"[WARN] Missing MELD CSV: {csv_path}")
            continue
        all_items.extend(read_meld_csv(csv_path, split_name))

    return all_items


# =========================
# MELD media lookup
# =========================

def build_media_stem_index(media_root: Path):
    exts = {".wav", ".mp3", ".flac", ".m4a", ".mp4", ".avi", ".mov", ".mkv"}
    index = defaultdict(list)

    for p in media_root.rglob("*"):
        if p.is_file() and p.suffix.lower() in exts:
            index[p.stem.lower()].append(p)

    return dict(index)


def find_meld_media_path(item, media_index):
    d = item["dialogue_id"]
    u = item["utterance_id"]

    candidate_stems = [
        f"dia{d}_utt{u}",
        f"dia{d}_utt{u:04d}",
        f"dialogue_{d}_utt_{u}",
        f"dialogue{d}_utt{u}",
        f"{d}_{u}",
    ]

    for stem in candidate_stems:
        paths = media_index.get(stem.lower(), [])
        if paths:
            paths = sorted(
                paths,
                key=lambda p: (
                    p.suffix.lower() not in {".wav", ".flac", ".mp3", ".m4a"},
                    str(p),
                ),
            )
            return paths[0]

    return None


# =========================
# Audio extraction / loading
# =========================

def extract_audio_to_wav(
    source_media: Path,
    out_wav: Path,
    sr: int = 16000,
    overwrite: bool = False,
):
    out_wav.parent.mkdir(parents=True, exist_ok=True)

    if out_wav.exists() and not overwrite:
        return True

    cmd = [
        "ffmpeg", "-y",
        "-i", str(source_media),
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

def load_silero_vad(use_onnx: bool = False):
    """
    Load Silero VAD from the installed `silero-vad` package instead of
    `torch.hub.load(...)`.

    Install:
        pip install silero-vad

    This avoids Torch Hub cache/version surprises while keeping the same
    downstream return format used by the rest of the pipeline:
        model, get_speech_timestamps, read_audio
    """
    from silero_vad import (
        load_silero_vad as _load_silero_vad,
        read_audio,
        get_speech_timestamps,
    )

    model = _load_silero_vad(onnx=use_onnx)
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



# =========================
# rVADfast VAD
# =========================

def load_rvadfast_vad():
    """
    Load rVADfast.

    Install:
        pip install rVADfast

    rVADfast returns binary VAD labels and timestamps. The helper below converts
    them into the same interval format used by Silero:
        [{"start": ..., "end": ...}, ...]
    """
    try:
        from rVADfast import rVADfast
    except ImportError as e:
        raise ImportError(
            "Could not import rVADfast. Install it with:\n"
            "    pip install rVADfast\n"
            "Then set vad_backend='rvad'."
        ) from e

    return rVADfast()


def _normalize_rvad_time_values(values, audio_duration: float, sr: int):
    """
    rVADfast timestamps are normally in seconds. This guard also handles
    timestamp arrays that are accidentally sample indices.
    """
    arr = np.asarray(values, dtype=np.float64)

    if arr.size == 0:
        return arr

    max_val = float(np.nanmax(arr))
    if max_val > audio_duration + 1.0:
        # Looks like sample indices rather than seconds.
        arr = arr / float(sr)

    return arr


def _merge_and_filter_vad_intervals(
    intervals,
    audio_duration: float,
    min_speech_duration_ms: int = 120,
    speech_pad_ms: int = 20,
    merge_gap_sec: float = 0.05,
):
    min_dur = max(0.0, safe_float(min_speech_duration_ms, 0.0) / 1000.0)
    pad = max(0.0, safe_float(speech_pad_ms, 0.0) / 1000.0)

    padded = []
    for seg in intervals:
        s = max(0.0, safe_float(seg.get("start", 0.0), 0.0) - pad)
        e = min(audio_duration, safe_float(seg.get("end", 0.0), 0.0) + pad)
        if e > s and (e - s) >= min_dur:
            padded.append({"start": round(s, 3), "end": round(e, 3)})

    return merge_intervals(padded, gap_sec=merge_gap_sec)


def _rvad_labels_to_intervals(vad_labels, vad_timestamps, audio_duration: float, sr: int):
    """
    Convert rVADfast outputs to intervals.

    Handles both common output shapes:
    - vad_timestamps as explicit Nx2 start/end intervals
    - vad_labels as a frame-level binary mask with per-frame timestamps
    """
    labels = np.asarray(vad_labels).reshape(-1)
    timestamps = np.asarray(vad_timestamps)

    intervals = []

    # Case 1: timestamps are already start/end pairs.
    if timestamps.ndim == 2 and timestamps.shape[1] >= 2:
        ts = _normalize_rvad_time_values(timestamps[:, :2], audio_duration, sr)
        for row in ts:
            start = safe_float(row[0], 0.0)
            end = safe_float(row[1], 0.0)
            if end > start:
                intervals.append({"start": start, "end": end})
        return intervals

    # Case 2: labels are frame-level and timestamps are per-frame times.
    if labels.size == 0:
        return []

    speech = labels.astype(float) > 0.5

    if timestamps.size == labels.size:
        times = _normalize_rvad_time_values(timestamps.reshape(-1), audio_duration, sr)
        diffs = np.diff(times)
        valid_diffs = diffs[diffs > 0]
        frame_step = float(np.median(valid_diffs)) if valid_diffs.size > 0 else 0.01
    else:
        # Conservative fallback. rVADfast commonly works at frame level.
        frame_step = 0.01
        times = np.arange(labels.size, dtype=np.float64) * frame_step

    i = 0
    while i < len(speech):
        if not speech[i]:
            i += 1
            continue

        j = i
        while j + 1 < len(speech) and speech[j + 1]:
            j += 1

        start = float(times[i])
        end = float(times[j] + frame_step)
        if end > start:
            intervals.append({"start": start, "end": end})

        i = j + 1

    return intervals


def get_speech_timestamps_rvadfast(
    wav_path: Path,
    vad_model,
    sr: int = 16000,
    min_speech_duration_ms: int = 120,
    speech_pad_ms: int = 20,
    merge_gap_sec: float = 0.05,
):
    """
    Run rVADfast and return Silero-compatible speech timestamps.

    Note:
    - rVADfast does not use Silero's probability threshold.
    - `speech_pad_ms` and `min_speech_duration_ms` are applied here after
      converting rVAD labels into intervals.
    """
    y, loaded_sr = load_wav_mono(wav_path)
    if loaded_sr != sr:
        raise ValueError(f"Expected {sr} Hz but found {loaded_sr}")

    y = y.astype(np.float32)
    audio_duration = len(y) / sr

    vad_labels, vad_timestamps = vad_model(y, sr)
    raw_intervals = _rvad_labels_to_intervals(
        vad_labels=vad_labels,
        vad_timestamps=vad_timestamps,
        audio_duration=audio_duration,
        sr=sr,
    )

    return _merge_and_filter_vad_intervals(
        raw_intervals,
        audio_duration=audio_duration,
        min_speech_duration_ms=min_speech_duration_ms,
        speech_pad_ms=speech_pad_ms,
        merge_gap_sec=merge_gap_sec,
    )


def load_vad_backend(
    vad_backend: str = "silero",
    silero_use_onnx: bool = False,
):
    vad_backend = str(vad_backend or "silero").strip().lower()

    if vad_backend == "silero":
        model, get_speech_timestamps, read_audio = load_silero_vad(use_onnx=silero_use_onnx)
        return {
            "backend": "silero",
            "model": model,
            "get_speech_timestamps": get_speech_timestamps,
            "read_audio": read_audio,
        }

    if vad_backend in {"rvad", "rvadfast"}:
        model = load_rvadfast_vad()
        return {
            "backend": "rvad",
            "model": model,
            "get_speech_timestamps": None,
            "read_audio": None,
        }

    raise ValueError(
        f"Unsupported vad_backend={vad_backend!r}. "
        "Use 'silero' or 'rvad'."
    )


def get_speech_timestamps_vad_backend(
    wav_path: Path,
    vad_state: dict,
    sr: int = 16000,
    threshold: float = 0.35,
    min_speech_duration_ms: int = 120,
    speech_pad_ms: int = 20,
    rvad_merge_gap_ms: int = 80,
):
    backend = str(vad_state.get("backend", "silero")).lower()

    if backend == "silero":
        return get_speech_timestamps_silero(
            wav_path=wav_path,
            model=vad_state["model"],
            get_speech_timestamps=vad_state["get_speech_timestamps"],
            read_audio=vad_state["read_audio"],
            sr=sr,
            threshold=threshold,
            min_speech_duration_ms=min_speech_duration_ms,
            speech_pad_ms=speech_pad_ms,
        )

    if backend == "rvad":
        return get_speech_timestamps_rvadfast(
            wav_path=wav_path,
            vad_model=vad_state["model"],
            sr=sr,
            min_speech_duration_ms=min_speech_duration_ms,
            speech_pad_ms=speech_pad_ms,
            merge_gap_sec=max(0.0, safe_float(rvad_merge_gap_ms, 0.0) / 1000.0),
        )

    raise ValueError(f"Unsupported VAD backend in vad_state: {backend!r}")



# =========================
# Whisper / WhisperX
# =========================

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
    language: str = "en",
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
    language: str = "en",
):
    if y is None or len(y) == 0:
        return "", {}

    tmp_path = write_temp_wav(y, sr)
    try:
        text, result = transcribe_audio_whisper(
            tmp_path,
            whisper_model=whisper_model,
            language=language,
        )
        return text, result
    finally:
        if tmp_path.exists():
            tmp_path.unlink()


def load_whisperx_models(
    asr_model_name: str = "large-v3",
    device: str | None = None,
    compute_type: str | None = None,
):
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
    utterance_text = str(utterance_text).strip()
    if not utterance_text:
        return None

    audio = whisperx_module.load_audio(str(wav_path))

    try:
        asr_result = asr_model.transcribe(audio, batch_size=1, language="en")
    except Exception as e:
        print(f"[WARN] WhisperX ASR failed: {e}")
        return None

    language = "en"
    align_model, metadata = whisperx_module.load_align_model(
        language_code=language,
        device=device,
    )

    seed_segments = [{
        "text": utterance_text,
        "start": float(speech_start),
        "end": float(speech_end),
    }]

    aligned = whisperx_module.align(
        seed_segments,
        align_model,
        metadata,
        audio,
        device,
        return_char_alignments=False,
    )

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

def apply_asymmetric_padding_to_interval(
    start_sec: float,
    end_sec: float,
    audio_duration: float,
    left_pad_sec: float = 0.06,
    right_pad_sec: float = 0.02,
):
    """
    Add more padding before the selected speech chunk than after it.

    Motivation:
    - keep word onsets and emotional lead-in breaths
    - avoid keeping long laughter/noise tails caused by VAD right padding
    """
    start_sec = safe_float(start_sec, 0.0)
    end_sec = safe_float(end_sec, 0.0)
    audio_duration = max(0.0, safe_float(audio_duration, 0.0))

    start = max(0.0, start_sec - left_pad_sec)
    end = min(audio_duration, end_sec + right_pad_sec)

    if end <= start:
        return None

    return {
        "start": round(start, 3),
        "end": round(end, 3),
        "left_pad_sec": round(left_pad_sec, 3),
        "right_pad_sec": round(right_pad_sec, 3),
    }


def score_audio_interval_against_target(
    y_full: np.ndarray,
    sr: int,
    start_sec: float,
    end_sec: float,
    utterance_text: str,
    whisper_model,
    language: str = "en",
):
    """
    Transcribe an interval with Whisper and score it against the gold utterance.

    This is used after a chunk is already selected to decide whether boundary
    trimming helped or hurt. It explicitly tracks inserted/extra tokens because
    those usually indicate non-target speech around the head/tail.
    """
    start_sec = safe_float(start_sec, 0.0)
    end_sec = safe_float(end_sec, 0.0)

    s = max(0, int(round(start_sec * sr)))
    e = min(len(y_full), int(round(end_sec * sr)))

    if e <= s:
        return {
            "asr_text": "",
            "similarity": 0.0,
            "precision": 0.0,
            "recall": 0.0,
            "f1": 0.0,
            "matched_tokens": [],
            "target_tokens": tokenize_text(utterance_text),
            "asr_tokens": [],
            "extra_tokens": [],
            "missing_tokens": tokenize_text(utterance_text),
            "token_edit_distance": 999,
            "token_substitutions": 999,
            "token_deletions": 999,
            "token_insertions": 999,
            "token_non_insertion_edits": 999,
            "has_laughter_marker": False,
            "contamination_score": 999,
            "interval_start": round(start_sec, 3),
            "interval_end": round(end_sec, 3),
            "duration": 0.0,
            "valid_audio": False,
        }

    interval_y = y_full[s:e]
    asr_text, _ = transcribe_chunk_array_with_whisper(
        interval_y,
        sr=sr,
        whisper_model=whisper_model,
        language=language,
    )

    target_tokens = tokenize_text(utterance_text)
    asr_tokens = tokenize_text(asr_text)

    overlap = token_overlap_stats(asr_text, utterance_text)
    sim = sequence_similarity(asr_text, utterance_text)

    target_set = set(target_tokens)
    asr_set = set(asr_tokens)

    extra_tokens = [t for t in asr_tokens if t not in target_set]
    missing_tokens = [t for t in target_tokens if t not in asr_set]

    edit_counts = token_edit_operation_counts(target_tokens, asr_tokens)
    has_laughter_marker = contains_laughter_marker(asr_text)

    # Insertions are counted twice because repeated/inserted words are more
    # dangerous than set-level extra tokens for this cleaning task.
    contamination_score = (
        len(extra_tokens)
        + 2 * edit_counts["insertions"]
        + (3 if has_laughter_marker else 0)
    )

    return {
        "asr_text": asr_text,
        "similarity": sim,
        "precision": overlap["precision"],
        "recall": overlap["recall"],
        "f1": overlap["f1"],
        "matched_tokens": overlap["matched_tokens"],
        "target_tokens": target_tokens,
        "asr_tokens": asr_tokens,
        "extra_tokens": extra_tokens,
        "missing_tokens": missing_tokens,
        "token_edit_distance": edit_counts["edit_distance"],
        "token_substitutions": edit_counts["substitutions"],
        "token_deletions": edit_counts["deletions"],
        "token_insertions": edit_counts["insertions"],
        "token_non_insertion_edits": edit_counts["non_insertion_edits"],
        "has_laughter_marker": bool(has_laughter_marker),
        "contamination_score": int(contamination_score),
        "interval_start": round(start_sec, 3),
        "interval_end": round(end_sec, 3),
        "duration": round((e - s) / sr, 3),
        "valid_audio": True,
    }


def score_needs_boundary_trim(score: dict):
    """
    Decide whether an interval is worth trying to trim at the head/tail.
    """
    return (
        len(score.get("extra_tokens", [])) > 0
        or safe_float(score.get("token_insertions", 0), 0) > 0
        or bool(score.get("has_laughter_marker", False))
    )


def boundary_trim_is_safe_and_better(
    original_score: dict,
    candidate_score: dict,
    trim_min_recall: float | None = None,
    trim_min_similarity: float | None = None,
    trim_recall_drop_tolerance: float = 0.10,
    trim_similarity_drop_tolerance: float = 0.10,
    trim_f1_drop_tolerance: float = 0.15,
):
    """
    Accept a head/tail trim only by comparing it to the pre-trim interval.

    No absolute recall/similarity floors are used here. The candidate must:
    - reduce contamination compared with the original interval
    - avoid a recall/similarity/F1 drop larger than the allowed tolerances

    The trim_min_recall and trim_min_similarity arguments are kept only for
    backward compatibility with older calls; they are intentionally ignored.
    """
    if not candidate_score.get("valid_audio", False):
        return False

    original_contamination = safe_float(original_score.get("contamination_score", 0), 0)
    candidate_contamination = safe_float(candidate_score.get("contamination_score", 0), 0)

    contamination_improved = candidate_contamination < original_contamination

    original_recall = safe_float(original_score.get("recall", 0.0), 0.0)
    candidate_recall = safe_float(candidate_score.get("recall", 0.0), 0.0)

    original_similarity = safe_float(original_score.get("similarity", 0.0), 0.0)
    candidate_similarity = safe_float(candidate_score.get("similarity", 0.0), 0.0)

    original_f1 = safe_float(original_score.get("f1", 0.0), 0.0)
    candidate_f1 = safe_float(candidate_score.get("f1", 0.0), 0.0)

    recall_drop = original_recall - candidate_recall
    similarity_drop = original_similarity - candidate_similarity
    f1_drop = original_f1 - candidate_f1

    target_match_not_hurt_too_much = (
        recall_drop <= trim_recall_drop_tolerance
        and similarity_drop <= trim_similarity_drop_tolerance
        and f1_drop <= trim_f1_drop_tolerance
    )

    candidate_score["boundary_trim_relative_comparison"] = {
        "uses_absolute_recall_or_similarity_thresholds": False,
        "trim_min_recall_ignored": trim_min_recall,
        "trim_min_similarity_ignored": trim_min_similarity,
        "original_contamination_score": round(original_contamination, 4),
        "candidate_contamination_score": round(candidate_contamination, 4),
        "contamination_improved": bool(contamination_improved),
        "original_recall": round(original_recall, 4),
        "candidate_recall": round(candidate_recall, 4),
        "recall_drop": round(recall_drop, 4),
        "max_recall_drop": round(trim_recall_drop_tolerance, 4),
        "original_similarity": round(original_similarity, 4),
        "candidate_similarity": round(candidate_similarity, 4),
        "similarity_drop": round(similarity_drop, 4),
        "max_similarity_drop": round(trim_similarity_drop_tolerance, 4),
        "original_f1": round(original_f1, 4),
        "candidate_f1": round(candidate_f1, 4),
        "f1_drop": round(f1_drop, 4),
        "max_f1_drop": round(trim_f1_drop_tolerance, 4),
        "target_match_not_hurt_too_much": bool(target_match_not_hurt_too_much),
    }

    return bool(contamination_improved and target_match_not_hurt_too_much)


def maybe_trim_chunk_boundaries_with_whisper(
    y_full: np.ndarray,
    sr: int,
    start_sec: float,
    end_sec: float,
    utterance_text: str,
    whisper_model,
    language: str = "en",
    enable_head_trim: bool = True,
    enable_tail_trim: bool = True,
    head_trim_sec: float = 0.30,
    tail_trim_sec: float = 0.30,
    min_remaining_sec: float = 0.20,
    trim_min_recall: float | None = None,  # deprecated/ignored: relative comparison only
    trim_min_similarity: float | None = None,  # deprecated/ignored: relative comparison only
    trim_recall_drop_tolerance: float = 0.10,
    trim_similarity_drop_tolerance: float = 0.10,
    trim_f1_drop_tolerance: float = 0.15,
):
    """
    Whisper-validated boundary repair for selected chunks.

    This tries a small grid of candidate head/tail cuts up to the requested trim
    amount. A candidate is accepted only if it reduces contamination while
    keeping recall, similarity, and F1 close to the pre-trim interval.

    No absolute recall/similarity floors are used. Only the drop tolerances are
    used for target-match safety.
    """
    start_sec = safe_float(start_sec, 0.0)
    end_sec = safe_float(end_sec, 0.0)

    def _make_trim_grid(max_trim_sec: float):
        max_trim_sec = max(0.0, safe_float(max_trim_sec, 0.0))
        base = [0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50]
        grid = [x for x in base if x <= max_trim_sec + 1e-9]
        if max_trim_sec > 0 and all(abs(max_trim_sec - x) > 1e-6 for x in grid):
            grid.append(max_trim_sec)
        return sorted(set(round(x, 3) for x in grid if x > 0))

    head_grid = _make_trim_grid(head_trim_sec)
    tail_grid = _make_trim_grid(tail_trim_sec)

    debug = {
        "enabled": bool(enable_head_trim or enable_tail_trim),
        "input_start": round(start_sec, 3),
        "input_end": round(end_sec, 3),
        "head_trim_sec": round(safe_float(head_trim_sec, 0.0), 3),
        "tail_trim_sec": round(safe_float(tail_trim_sec, 0.0), 3),
        "head_trim_grid_sec": head_grid,
        "tail_trim_grid_sec": tail_grid,
        "uses_absolute_recall_or_similarity_thresholds": False,
        "trim_min_recall_ignored": trim_min_recall,
        "trim_min_similarity_ignored": trim_min_similarity,
        "trim_attempted": False,
        "trim_accepted": False,
        "accepted_trim_type": None,
        "original_score": None,
        "head_candidate_scores": [],
        "tail_candidate_scores": [],
        # Backward-compatible slots used by older debug readers.
        "head_candidate_score": None,
        "tail_candidate_score": None,
        "reason": "not_checked",
    }

    if end_sec <= start_sec or (end_sec - start_sec) < min_remaining_sec:
        debug["reason"] = "interval_too_short_or_invalid"
        return start_sec, end_sec, debug

    original_score = score_audio_interval_against_target(
        y_full=y_full,
        sr=sr,
        start_sec=start_sec,
        end_sec=end_sec,
        utterance_text=utterance_text,
        whisper_model=whisper_model,
        language=language,
    )
    debug["original_score"] = original_score

    if not score_needs_boundary_trim(original_score):
        debug["reason"] = "no_extra_inserted_or_laughter_tokens"
        return start_sec, end_sec, debug

    debug["trim_attempted"] = True
    candidates = []

    if enable_head_trim:
        for trim_sec in head_grid:
            candidate_start = min(end_sec - min_remaining_sec, start_sec + trim_sec)
            candidate_start = max(start_sec, candidate_start)
            if end_sec - candidate_start < min_remaining_sec or candidate_start <= start_sec:
                continue

            head_score = score_audio_interval_against_target(
                y_full=y_full,
                sr=sr,
                start_sec=candidate_start,
                end_sec=end_sec,
                utterance_text=utterance_text,
                whisper_model=whisper_model,
                language=language,
            )
            head_score["candidate_trim_sec"] = round(trim_sec, 3)
            debug["head_candidate_scores"].append(head_score)
            if debug["head_candidate_score"] is None:
                debug["head_candidate_score"] = head_score

            if boundary_trim_is_safe_and_better(
                original_score=original_score,
                candidate_score=head_score,
                trim_min_recall=trim_min_recall,
                trim_min_similarity=trim_min_similarity,
                trim_recall_drop_tolerance=trim_recall_drop_tolerance,
                trim_similarity_drop_tolerance=trim_similarity_drop_tolerance,
                trim_f1_drop_tolerance=trim_f1_drop_tolerance,
            ):
                candidates.append({
                    "trim_type": "head",
                    "trim_sec": round(trim_sec, 3),
                    "start": candidate_start,
                    "end": end_sec,
                    "score": head_score,
                })

    if enable_tail_trim:
        for trim_sec in tail_grid:
            candidate_end = max(start_sec + min_remaining_sec, end_sec - trim_sec)
            candidate_end = min(end_sec, candidate_end)
            if candidate_end - start_sec < min_remaining_sec or candidate_end >= end_sec:
                continue

            tail_score = score_audio_interval_against_target(
                y_full=y_full,
                sr=sr,
                start_sec=start_sec,
                end_sec=candidate_end,
                utterance_text=utterance_text,
                whisper_model=whisper_model,
                language=language,
            )
            tail_score["candidate_trim_sec"] = round(trim_sec, 3)
            debug["tail_candidate_scores"].append(tail_score)
            if debug["tail_candidate_score"] is None:
                debug["tail_candidate_score"] = tail_score

            if boundary_trim_is_safe_and_better(
                original_score=original_score,
                candidate_score=tail_score,
                trim_min_recall=trim_min_recall,
                trim_min_similarity=trim_min_similarity,
                trim_recall_drop_tolerance=trim_recall_drop_tolerance,
                trim_similarity_drop_tolerance=trim_similarity_drop_tolerance,
                trim_f1_drop_tolerance=trim_f1_drop_tolerance,
            ):
                candidates.append({
                    "trim_type": "tail",
                    "trim_sec": round(trim_sec, 3),
                    "start": start_sec,
                    "end": candidate_end,
                    "score": tail_score,
                })

    if not candidates:
        debug["reason"] = "no_safe_better_boundary_trim"
        return start_sec, end_sec, debug

    candidates = sorted(
        candidates,
        key=lambda c: (
            safe_float(c["score"].get("contamination_score", 999), 999),
            safe_float(c["score"].get("token_insertions", 999), 999),
            len(c["score"].get("extra_tokens", [])),
            1 if c["score"].get("has_laughter_marker", False) else 0,
            -safe_float(c["score"].get("recall", 0.0), 0.0),
            -safe_float(c["score"].get("similarity", 0.0), 0.0),
            safe_float(c.get("trim_sec", 999), 999),
        ),
    )
    best = candidates[0]

    debug["trim_accepted"] = True
    debug["accepted_trim_type"] = best["trim_type"]
    debug["accepted_trim_sec"] = best.get("trim_sec")
    debug["output_start"] = round(best["start"], 3)
    debug["output_end"] = round(best["end"], 3)
    debug["trimmed_head_sec"] = round(best["start"] - start_sec, 3)
    debug["trimmed_tail_sec"] = round(end_sec - best["end"], 3)
    debug["accepted_score"] = best["score"]
    debug["reason"] = "accepted_safe_better_boundary_trim"

    return round(best["start"], 3), round(best["end"], 3), debug

def select_target_chunks(
    y_full: np.ndarray,
    sr: int,
    speech_timestamps_original,
    utterance_text: str,
    whisper_model,
    min_chunk_sec: float = 0.20,
    min_chunk_precision: float = 0.55,
    min_chunk_recall: float = 0.25,
    min_chunk_substring_similarity: float = 0.70,

    # post-selection interval shaping
    use_asymmetric_padding: bool = True,
    selected_left_pad_sec: float = 0.06,
    selected_right_pad_sec: float = 0.02,

    # grid Whisper-validated boundary repair
    enable_whisper_boundary_trim: bool = True,
    enable_head_trim: bool = True,
    enable_tail_trim: bool = True,
    head_trim_sec: float = 0.30,
    tail_trim_sec: float = 0.30,
    trim_min_recall: float | None = None,  # deprecated/ignored: relative comparison only
    trim_min_similarity: float | None = None,  # deprecated/ignored: relative comparison only
    trim_recall_drop_tolerance: float = 0.10,
    trim_similarity_drop_tolerance: float = 0.10,
    trim_f1_drop_tolerance: float = 0.15,
):
    selected = []
    rejected = []
    chunk_debug = []
    audio_duration = len(y_full) / sr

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
                "post_selection_interval_debug": None,
                "boundary_trim_debug": None,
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

        target_tokens = overlap["target_tokens"]
        short_utterance_debug = None

        if len(target_tokens) <= 3:
            sim = sequence_similarity(chunk_text, utterance_text)
            edit_counts = token_edit_operation_counts(target_tokens, overlap["chunk_tokens"])
            target_set = set(target_tokens)
            extra_tokens = [t for t in overlap["chunk_tokens"] if t not in target_set]

            keep = (
                (
                    len(overlap["matched_tokens"]) >= 1
                    and overlap["precision"] >= 0.70
                )
                or sim >= 0.78
            ) and (
                edit_counts["insertions"] <= 1
                and len(extra_tokens) <= 1
            )

            short_utterance_debug = {
                "similarity": sim,
                "edit_counts": edit_counts,
                "extra_tokens": extra_tokens,
                "reason": "short_utterance_relaxed_precision_similarity_with_insertion_guard",
            }
        else:
            keep = (
                (
                    overlap["precision"] >= min_chunk_precision
                    and overlap["recall"] >= min_chunk_recall
                )
                or substring["best_similarity"] >= min_chunk_substring_similarity
            )

        final_start = start
        final_end = end
        post_selection_interval_debug = None
        boundary_trim_debug = None
        final_score = None

        if keep:
            if use_asymmetric_padding:
                padded = apply_asymmetric_padding_to_interval(
                    start_sec=start,
                    end_sec=end,
                    audio_duration=audio_duration,
                    left_pad_sec=selected_left_pad_sec,
                    right_pad_sec=selected_right_pad_sec,
                )
                if padded is None:
                    keep = False
                    post_selection_interval_debug = {
                        "use_asymmetric_padding": True,
                        "reason": "asymmetric_padding_created_invalid_interval",
                    }
                else:
                    final_start = padded["start"]
                    final_end = padded["end"]
                    post_selection_interval_debug = {
                        "use_asymmetric_padding": True,
                        "original_start": round(start, 3),
                        "original_end": round(end, 3),
                        "padded_start": round(final_start, 3),
                        "padded_end": round(final_end, 3),
                        "selected_left_pad_sec": round(selected_left_pad_sec, 3),
                        "selected_right_pad_sec": round(selected_right_pad_sec, 3),
                    }
            else:
                post_selection_interval_debug = {
                    "use_asymmetric_padding": False,
                    "original_start": round(start, 3),
                    "original_end": round(end, 3),
                }

        if keep and enable_whisper_boundary_trim:
            final_start, final_end, boundary_trim_debug = maybe_trim_chunk_boundaries_with_whisper(
                y_full=y_full,
                sr=sr,
                start_sec=final_start,
                end_sec=final_end,
                utterance_text=utterance_text,
                whisper_model=whisper_model,
                language="en",
                enable_head_trim=enable_head_trim,
                enable_tail_trim=enable_tail_trim,
                head_trim_sec=head_trim_sec,
                tail_trim_sec=tail_trim_sec,
                min_remaining_sec=min_chunk_sec,
                trim_min_recall=trim_min_recall,
                trim_min_similarity=trim_min_similarity,
                trim_recall_drop_tolerance=trim_recall_drop_tolerance,
                trim_similarity_drop_tolerance=trim_similarity_drop_tolerance,
                trim_f1_drop_tolerance=trim_f1_drop_tolerance,
            )
            final_score = (
                boundary_trim_debug.get("accepted_score")
                if boundary_trim_debug and boundary_trim_debug.get("trim_accepted")
                else boundary_trim_debug.get("original_score") if boundary_trim_debug else None
            )
        elif keep:
            final_score = score_audio_interval_against_target(
                y_full=y_full,
                sr=sr,
                start_sec=final_start,
                end_sec=final_end,
                utterance_text=utterance_text,
                whisper_model=whisper_model,
                language="en",
            )

        if keep and final_end <= final_start:
            keep = False

        rec = {
            "start": round(start, 3),
            "end": round(end, 3),
            "duration": round(dur, 3),
            "asr_text": chunk_text,
            "label": "keep" if keep else "reject",
            "reason": "recall_aware_text_match" if keep else "low_recall_or_low_text_match",
            "precision": overlap["precision"],
            "recall": overlap["recall"],
            "f1": overlap["f1"],
            "substring_similarity": substring["best_similarity"],
            "best_substring": substring["best_substring"],
            "matched_tokens": overlap["matched_tokens"],
            "short_utterance_debug": short_utterance_debug,
            "post_selection_interval_debug": post_selection_interval_debug,
            "boundary_trim_debug": boundary_trim_debug,
            "final_selected_start": round(final_start, 3) if keep else None,
            "final_selected_end": round(final_end, 3) if keep else None,
            "final_selected_asr_text": final_score.get("asr_text", "") if final_score else None,
            "final_selected_precision": final_score.get("precision") if final_score else None,
            "final_selected_recall": final_score.get("recall") if final_score else None,
            "final_selected_f1": final_score.get("f1") if final_score else None,
            "final_selected_similarity": final_score.get("similarity") if final_score else None,
            "final_selected_extra_tokens": final_score.get("extra_tokens", []) if final_score else [],
            "final_selected_insertions": final_score.get("token_insertions") if final_score else None,
            "final_selected_has_laughter_marker": final_score.get("has_laughter_marker") if final_score else None,
        }
        chunk_debug.append(rec)

        if keep:
            selected.append({
                "start": round(final_start, 3),
                "end": round(final_end, 3),
            })
        else:
            rejected.append({
                "start": round(start, 3),
                "end": round(end, 3),
            })

    return selected, rejected, chunk_debug


# =========================
# Pause/laughter acoustic classification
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


def classify_pause_or_laughter_acoustically(
    y_full: np.ndarray,
    sr: int,
    start_sec: float,
    end_sec: float,

    silence_rms_db: float = -45.0,
    silence_peak_db: float = -35.0,

    sigh_rms_db: float = -32.0,
    sigh_peak_db: float = -22.0,

    active_rms_db: float = -30.0,
    active_peak_db: float = -18.0,
    active_frame_std_db: float = 5.0,
    active_frame_range_db: float = 14.0,
    active_voiced_ratio: float = 0.30,
):
    feats = extract_interval_acoustic_features(
        y_full=y_full,
        sr=sr,
        start_sec=start_sec,
        end_sec=end_sec,
    )

    rms_db = feats["rms_db"]
    peak_db = feats["peak_db"]
    frame_std = feats["frame_rms_std_db"]
    frame_range = feats["frame_rms_range_db"]
    voiced_ratio = feats["voiced_ratio"]
    duration = feats["duration"]

    if duration <= 0:
        label = "empty"
        keep = True
        reason = "empty_interval"

    elif rms_db <= silence_rms_db and peak_db <= silence_peak_db:
        label = "silence"
        keep = True
        reason = "very_low_energy"

    elif rms_db <= sigh_rms_db and peak_db <= sigh_peak_db:
        label = "sigh_or_breath_like"
        keep = True
        reason = "low_energy_non_speech_like"

    elif (
        rms_db >= active_rms_db
        or peak_db >= active_peak_db
        or frame_std >= active_frame_std_db
        or frame_range >= active_frame_range_db
    ):
        label = "laughter_or_active_non_target"
        keep = False
        reason = "high_energy_or_bursty_interval"

    elif voiced_ratio >= active_voiced_ratio and rms_db > sigh_rms_db:
        label = "speech_or_voiced_non_target"
        keep = False
        reason = "voiced_and_not_low_energy"

    else:
        label = "uncertain_low_activity"
        keep = True
        reason = "conservative_keep"

    return {
        "start": round(start_sec, 3),
        "end": round(end_sec, 3),
        "duration": round(max(0.0, end_sec - start_sec), 3),
        "class": label,
        "keep_in_continuous_crop": keep,
        "reason": reason,
        "features": feats,
    }


def find_vad_gaps_inside_span(
    speech_timestamps,
    span_start: float,
    span_end: float,
    min_gap_sec: float = 0.08,
):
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


def has_suspicious_middle_laughter_or_activity(
    y_full: np.ndarray,
    sr: int,
    speech_timestamps_original,
    audio_duration: float,
    edge_ignore_sec: float = 0.12,
    min_middle_gap_sec: float = 0.15,
    min_suspicious_sec: float = 0.20,
    whisper_model=None,
    utterance_text: str | None = None,
    language: str = "en",
):
    """
    Guard for the full-utterance shortcut.

    Whisper can ignore laughter/non-verbal activity and still match the gold
    transcript. This check rejects direct full-clip acceptance when there is a
    suspicious active middle interval.

    It checks two things:
    1. VAD gaps inside the full clip. If a gap is acoustically active/bursty,
       it is suspicious.
    2. VAD speech segments inside the full clip. If a segment is acoustically
       active but has empty/low-match ASR relative to the gold utterance, it is
       suspicious. This catches laughter that Silero treats as speech and
       Whisper ignores.

    This only affects the shortcut. If suspicious middle activity is found, the
    sample falls back to the normal VAD/chunk-selection/rebuild pipeline.
    """
    if audio_duration <= 0:
        return False, {
            "reason": "empty_audio",
            "suspicious_intervals": [],
            "classified_middle_intervals": [],
            "classified_middle_vad_segments": [],
        }

    span_start = min(edge_ignore_sec, audio_duration)
    span_end = max(span_start, audio_duration - edge_ignore_sec)

    if span_end <= span_start:
        return False, {
            "reason": "too_short_for_middle_check",
            "suspicious_intervals": [],
            "classified_middle_intervals": [],
            "classified_middle_vad_segments": [],
        }

    classified_gaps = []
    classified_vad_segments = []

    # ------------------------------------------------------------
    # 1) Check active VAD gaps.
    # ------------------------------------------------------------
    middle_gaps = find_vad_gaps_inside_span(
        speech_timestamps=speech_timestamps_original,
        span_start=span_start,
        span_end=span_end,
        min_gap_sec=min_middle_gap_sec,
    )

    for gap in middle_gaps:
        c = classify_pause_or_laughter_acoustically(
            y_full=y_full,
            sr=sr,
            start_sec=gap["start"],
            end_sec=gap["end"],
        )
        c["interval_kind"] = "middle_vad_gap"
        classified_gaps.append(c)

    suspicious_gaps = [
        c for c in classified_gaps
        if (
            not c["keep_in_continuous_crop"]
            and safe_float(c["duration"]) >= min_suspicious_sec
        )
    ]

    # ------------------------------------------------------------
    # 2) Check VAD speech segments that may actually be laughter.
    #    We only do this if a Whisper model and target text are available.
    # ------------------------------------------------------------
    suspicious_vad_segments = []

    if whisper_model is not None and utterance_text is not None:
        for seg in speech_timestamps_original:
            seg_start = max(span_start, safe_float(seg["start"], 0.0))
            seg_end = min(span_end, safe_float(seg["end"], 0.0))
            seg_dur = seg_end - seg_start

            if seg_dur < min_suspicious_sec:
                continue

            s = max(0, int(round(seg_start * sr)))
            e = min(len(y_full), int(round(seg_end * sr)))
            if e <= s:
                continue

            c = classify_pause_or_laughter_acoustically(
                y_full=y_full,
                sr=sr,
                start_sec=seg_start,
                end_sec=seg_end,
            )
            c["interval_kind"] = "middle_vad_speech_segment"

            chunk_text, _ = transcribe_chunk_array_with_whisper(
                y_full[s:e],
                sr=sr,
                whisper_model=whisper_model,
                language=language,
            )

            overlap = token_overlap_stats(chunk_text, utterance_text)
            substring = best_substring_similarity(chunk_text, utterance_text)
            has_laugh = contains_laughter_marker(chunk_text)

            # A normal target-speech chunk should have at least some match to
            # the gold utterance. Laughter often has empty ASR, laughter words,
            # or low match despite high/bursty acoustic activity.
            text_match_ok = (
                overlap["precision"] >= 0.45
                or overlap["recall"] >= 0.20
                or substring["best_similarity"] >= 0.45
            )

            active_acoustically = not c["keep_in_continuous_crop"]
            empty_or_low_match = (not normalize_text(chunk_text)) or (not text_match_ok)

            suspicious = (
                has_laugh
                or (
                    active_acoustically
                    and empty_or_low_match
                    and seg_dur >= min_suspicious_sec
                )
            )

            c.update({
                "asr_text": chunk_text,
                "precision": overlap["precision"],
                "recall": overlap["recall"],
                "f1": overlap["f1"],
                "substring_similarity": substring["best_similarity"],
                "best_substring": substring["best_substring"],
                "matched_tokens": overlap["matched_tokens"],
                "has_laughter_marker": bool(has_laugh),
                "text_match_ok": bool(text_match_ok),
                "active_acoustically": bool(active_acoustically),
                "suspicious": bool(suspicious),
            })
            classified_vad_segments.append(c)

            if suspicious:
                suspicious_vad_segments.append(c)

    suspicious_all = suspicious_gaps + suspicious_vad_segments

    if len(suspicious_all) > 0:
        return True, {
            "reason": "suspicious_active_middle_gap_or_vad_segment",
            "suspicious_intervals": suspicious_all,
            "classified_middle_intervals": classified_gaps,
            "classified_middle_vad_segments": classified_vad_segments,
            "edge_ignore_sec": edge_ignore_sec,
            "min_middle_gap_sec": min_middle_gap_sec,
            "min_suspicious_sec": min_suspicious_sec,
        }

    return False, {
        "reason": "no_suspicious_middle_activity",
        "suspicious_intervals": [],
        "classified_middle_intervals": classified_gaps,
        "classified_middle_vad_segments": classified_vad_segments,
        "edge_ignore_sec": edge_ignore_sec,
        "min_middle_gap_sec": min_middle_gap_sec,
        "min_suspicious_sec": min_suspicious_sec,
    }


def merge_selected_intervals_by_acoustic_gaps(
    y_full: np.ndarray,
    sr: int,
    selected_intervals,
    acoustic_gap_merge: bool = True,
    acoustic_gap_merge_max_ms: int = 700,
    acoustic_gap_merge_min_ms: int = 30,
):
    """
    Post-selection acoustic gap merge.

    This runs AFTER Whisper/text matching has already selected target chunks.
    It checks only the gap between two consecutive selected chunks:
    - tiny gaps are merged directly
    - short/medium silence, breath, sigh, or low-activity gaps are kept by
      merging the two selected intervals into one continuous interval
    - active, bursty, voiced, laughter-like, or too-long gaps are not kept;
      the chunks remain separate and the rebuild step concatenates them with
      no artificial gap when silence_between_segments_sec=0.0

    This avoids hiding individual rVAD chunks from Whisper before selection.
    """
    debug = {
        "enabled": bool(acoustic_gap_merge),
        "stage": "post_selected_intervals",
        "input_selected_intervals": [
            {"start": round(safe_float(x.get("start", 0.0)), 3), "end": round(safe_float(x.get("end", 0.0)), 3)}
            for x in selected_intervals
        ],
        "gap_checks": [],
        "num_input_intervals": len(selected_intervals),
        "num_output_intervals": len(selected_intervals),
        "num_merged_gaps": 0,
        "num_blocked_gaps": 0,
        "reason": "not_checked",
    }

    cleaned = []
    audio_duration = len(y_full) / sr if sr > 0 else 0.0

    for seg in sorted(selected_intervals, key=lambda x: safe_float(x.get("start", 0.0))):
        s = max(0.0, safe_float(seg.get("start", 0.0), 0.0))
        e = min(audio_duration, safe_float(seg.get("end", 0.0), 0.0))
        if e > s:
            cleaned.append({"start": round(s, 3), "end": round(e, 3)})

    if not cleaned:
        debug["output_selected_intervals"] = []
        debug["reason"] = "no_valid_selected_intervals"
        return [], debug

    if len(cleaned) == 1:
        debug["output_selected_intervals"] = cleaned
        debug["num_output_intervals"] = 1
        debug["reason"] = "single_selected_interval_no_gap"
        return cleaned, debug

    if not acoustic_gap_merge:
        debug["output_selected_intervals"] = cleaned
        debug["num_output_intervals"] = len(cleaned)
        debug["reason"] = "post_selected_acoustic_gap_merge_disabled"
        return cleaned, debug

    max_gap_sec = max(0.0, safe_float(acoustic_gap_merge_max_ms, 0.0) / 1000.0)
    min_gap_sec = max(0.0, safe_float(acoustic_gap_merge_min_ms, 0.0) / 1000.0)

    merged = [dict(cleaned[0])]

    for next_seg in cleaned[1:]:
        prev = merged[-1]
        gap_start = safe_float(prev["end"], 0.0)
        gap_end = safe_float(next_seg["start"], 0.0)
        gap_sec = gap_end - gap_start

        gap_debug = {
            "interval_kind": "gap_between_consecutive_selected_chunks",
            "previous_selected_interval": {"start": round(prev["start"], 3), "end": round(prev["end"], 3)},
            "next_selected_interval": {"start": round(next_seg["start"], 3), "end": round(next_seg["end"], 3)},
            "start": round(gap_start, 3),
            "end": round(gap_end, 3),
            "duration": round(max(0.0, gap_sec), 3),
            "min_gap_sec": round(min_gap_sec, 3),
            "max_gap_sec": round(max_gap_sec, 3),
            "class": "not_checked",
            "keep_in_continuous_crop": False,
            "action": "keep_split_remove_gap_on_rebuild",
            "reason": "not_checked",
        }

        should_merge = False

        if gap_sec <= 0:
            should_merge = True
            gap_debug.update({
                "class": "overlap_or_touching",
                "keep_in_continuous_crop": True,
                "action": "merge_overlapping_or_touching_intervals",
                "reason": "selected_intervals_overlap_or_touch",
            })

        elif gap_sec < min_gap_sec:
            should_merge = True
            gap_debug.update({
                "class": "tiny_gap",
                "keep_in_continuous_crop": True,
                "action": "merge_keep_tiny_gap",
                "reason": "gap_shorter_than_min_gap_sec",
            })

        elif gap_sec <= max_gap_sec:
            acoustic = classify_pause_or_laughter_acoustically(
                y_full=y_full,
                sr=sr,
                start_sec=gap_start,
                end_sec=gap_end,
            )
            gap_debug.update(acoustic)
            gap_debug["interval_kind"] = "gap_between_consecutive_selected_chunks"
            should_merge = bool(acoustic.get("keep_in_continuous_crop", False))
            if should_merge:
                gap_debug["action"] = "merge_keep_acoustic_gap"
            else:
                gap_debug["action"] = "keep_split_remove_gap_on_rebuild"

        else:
            gap_debug.update({
                "class": "too_long_to_merge",
                "keep_in_continuous_crop": False,
                "action": "keep_split_remove_gap_on_rebuild",
                "reason": "gap_longer_than_acoustic_merge_limit",
            })

        if should_merge:
            prev["end"] = round(max(prev["end"], next_seg["end"]), 3)
            prev.setdefault("merged_from", []).append(dict(next_seg))
            prev.setdefault("kept_post_selected_gaps", []).append(gap_debug)
            debug["num_merged_gaps"] += 1
        else:
            next_copy = dict(next_seg)
            next_copy["blocked_post_selected_gap_before"] = gap_debug
            merged.append(next_copy)
            debug["num_blocked_gaps"] += 1

        debug["gap_checks"].append(gap_debug)

    debug["output_selected_intervals"] = merged
    debug["num_output_intervals"] = len(merged)
    debug["reason"] = "checked_gaps_between_consecutive_selected_chunks"

    return merged, debug


def decide_meld_hybrid_cleaning_mode(
    y_full: np.ndarray,
    sr: int,
    selected_intervals,
    rejected_intervals,
    speech_timestamps_original,
    inner_remove_sec_threshold: float = 0.35,
    non_speech_min_gap_sec: float = 0.08,
):
    if len(selected_intervals) == 0:
        return "skip", {
            "reason": "no_selected_intervals",
            "classified_inner_intervals": [],
        }

    selected_sorted = sorted(selected_intervals, key=lambda x: x["start"])
    span_start = safe_float(selected_sorted[0]["start"])
    span_end = safe_float(selected_sorted[-1]["end"])

    if span_end <= span_start:
        return "skip", {
            "reason": "invalid_selected_span",
            "classified_inner_intervals": [],
        }

    classified = []

    vad_gaps = find_vad_gaps_inside_span(
        speech_timestamps=speech_timestamps_original,
        span_start=span_start,
        span_end=span_end,
        min_gap_sec=non_speech_min_gap_sec,
    )

    for gap in vad_gaps:
        c = classify_pause_or_laughter_acoustically(
            y_full=y_full,
            sr=sr,
            start_sec=gap["start"],
            end_sec=gap["end"],
        )
        c["interval_kind"] = "vad_gap"
        classified.append(c)

    for rej in rejected_intervals:
        r_start = safe_float(rej["start"])
        r_end = safe_float(rej["end"])

        inter_start = max(r_start, span_start)
        inter_end = min(r_end, span_end)

        if inter_end <= inter_start:
            continue

        c = classify_pause_or_laughter_acoustically(
            y_full=y_full,
            sr=sr,
            start_sec=inter_start,
            end_sec=inter_end,
        )
        c["interval_kind"] = "rejected_vad"
        c["original_rejected_interval"] = {
            "start": round(r_start, 3),
            "end": round(r_end, 3),
        }
        classified.append(c)

    removable_middle = []
    keepable_middle = []

    for c in classified:
        dur = safe_float(c["duration"])

        if not c["keep_in_continuous_crop"] and dur >= inner_remove_sec_threshold:
            removable_middle.append(c)
        else:
            keepable_middle.append(c)

    if len(removable_middle) > 0:
        mode = "rebuild_chunks"
        reason = "long_active_non_target_region_inside_target_span"
    else:
        mode = "continuous_crop"
        reason = "only_silence_sigh_breath_or_short_uncertain_regions_inside_target_span"

    return mode, {
        "reason": reason,
        "target_span_start": round(span_start, 3),
        "target_span_end": round(span_end, 3),
        "inner_remove_sec_threshold": inner_remove_sec_threshold,
        "non_speech_min_gap_sec": non_speech_min_gap_sec,
        "classified_inner_intervals": sorted(classified, key=lambda x: x["start"]),
        "removable_middle_intervals": removable_middle,
        "keepable_middle_intervals": keepable_middle,
    }


# =========================
# Cleaning audio builders
# =========================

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



def accept_full_utterance_audio(
    out_wav_path: Path,
    y_full: np.ndarray,
    sr: int,
):
    """
    Accept the full original MELD utterance clip as the final training audio.
    Used only when full-clip Whisper matches the gold utterance strongly.
    """
    out_wav_path.parent.mkdir(parents=True, exist_ok=True)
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
        "cleaning_mode": "full_utterance_accept",
    }


# =========================
# Verification
# =========================

def verify_cleaned_audio_matches_utterance(
    cleaned_wav_path: Path,
    utterance_text: str,
    whisper_model,
    min_final_similarity: float = 0.70,
    min_final_f1: float = 0.55,
    min_final_recall: float = 0.60,
):
    cleaned_text, _ = transcribe_audio_whisper(
        cleaned_wav_path,
        whisper_model=whisper_model,
        language="en",
    )

    overlap = token_overlap_stats(cleaned_text, utterance_text)
    sim = sequence_similarity(cleaned_text, utterance_text)

    ok = (
        (sim >= min_final_similarity and overlap["recall"] >= min_final_recall)
        or
        (overlap["f1"] >= min_final_f1 and overlap["recall"] >= min_final_recall)
    )

    return {
        "ok": ok,
        "cleaned_asr_text": cleaned_text,
        "cleaned_similarity": sim,
        "cleaned_f1": overlap["f1"],
        "cleaned_precision": overlap["precision"],
        "cleaned_recall": overlap["recall"],
        "cleaned_matched_tokens": overlap["matched_tokens"],
    }


# =========================
# Optional WhisperX refinement
# =========================

def refine_rebuilt_audio_with_alignment(
    rebuilt_wav_path: Path,
    utterance_text: str,
    whisperx_module,
    whisperx_asr_model,
    whisperx_device,
    original_source_intervals,
    output_refined_wav_path: Path,
    sr: int = 16000,
    align_left_pad_sec: float = 0.06,
    align_right_pad_sec: float = 0.10,
    align_merge_gap_sec: float = 0.08,  # kept for backward compatibility; ignored in contiguous mode
    silence_between_segments_sec: float = 0.10,
    input_cleaning_mode: str | None = None,
    input_span_start_original_audio: float | None = None,
):
    """
    Contiguous WhisperX boundary refinement.

    The older version force-aligned the utterance, padded every word, then
    rebuilt the final audio from many word-level chunks. That often created
    choppy/broken speech because natural gaps, breaths, and coarticulation were
    removed and artificial silence was inserted between words.

    This version uses WhisperX only to estimate the outer utterance boundaries:
        first aligned word start -> last aligned word end
    Then it crops ONE continuous span from the already-cleaned audio.

    This preserves natural pauses/prosody and only trims leading/trailing
    contamination. It intentionally does not remove middle cross-talk.
    """
    y_rebuilt, rebuilt_sr = load_wav_mono(rebuilt_wav_path)
    if rebuilt_sr != sr:
        raise ValueError(f"Expected {sr} Hz but got {rebuilt_sr}")

    rebuilt_duration = len(y_rebuilt) / sr
    if rebuilt_duration <= 0:
        return None

    aligned = align_known_utterance_text_with_whisperx(
        wav_path=rebuilt_wav_path,
        utterance_text=utterance_text,
        whisperx_module=whisperx_module,
        asr_model=whisperx_asr_model,
        device=whisperx_device,
        speech_start=0.0,
        speech_end=rebuilt_duration,
    )
    if aligned is None:
        return None

    aligned_word_intervals = extract_word_intervals_from_alignment(aligned)
    valid_words = [
        w for w in aligned_word_intervals
        if w.get("start") is not None
        and w.get("end") is not None
        and safe_float(w.get("end"), 0.0) > safe_float(w.get("start"), 0.0)
    ]

    if len(valid_words) == 0:
        return None

    first_word_start = min(safe_float(w["start"]) for w in valid_words)
    last_word_end = max(safe_float(w["end"]) for w in valid_words)

    crop_start = max(0.0, first_word_start - align_left_pad_sec)
    crop_end = min(rebuilt_duration, last_word_end + align_right_pad_sec)

    if crop_end <= crop_start:
        return None

    s = max(0, int(round(crop_start * sr)))
    e = min(len(y_rebuilt), int(round(crop_end * sr)))
    if e <= s:
        return None

    y_refined = y_rebuilt[s:e].astype(np.float32)
    output_refined_wav_path.parent.mkdir(parents=True, exist_ok=True)
    write_wav(output_refined_wav_path, y_refined, sr)

    refined_duration = len(y_refined) / sr

    # ------------------------------------------------------------
    # Map the contiguous crop boundaries back to original audio time.
    #
    # For continuous_crop input, final-audio time is simply:
    #   original_time = input_span_start_original_audio + final_audio_time
    #
    # For rebuild_chunks input, final-audio time walks through the original
    # source chunks with inserted silence between chunks. We intersect the
    # crop with those chunk timelines and skip artificial-silence regions.
    # ------------------------------------------------------------
    source_segments = sorted(original_source_intervals or [], key=lambda x: safe_float(x.get("start"), 0.0))
    refined_source_intervals = []
    mode = str(input_cleaning_mode or "").strip().lower()

    if mode == "continuous_crop" and input_span_start_original_audio is not None:
        refined_source_intervals = [{
            "start": round(safe_float(input_span_start_original_audio) + crop_start, 3),
            "end": round(safe_float(input_span_start_original_audio) + crop_end, 3),
        }]
    else:
        cursor = 0.0
        for src in source_segments:
            src_start = safe_float(src.get("start"), 0.0)
            src_end = safe_float(src.get("end"), 0.0)
            src_dur = max(0.0, src_end - src_start)

            if src_dur <= 0:
                continue

            src_timeline_start = cursor
            src_timeline_end = cursor + src_dur

            inter_start = max(crop_start, src_timeline_start)
            inter_end = min(crop_end, src_timeline_end)

            if inter_end > inter_start:
                offset_start = inter_start - src_timeline_start
                offset_end = inter_end - src_timeline_start
                refined_source_intervals.append({
                    "start": round(src_start + offset_start, 3),
                    "end": round(src_start + offset_end, 3),
                })

            cursor += src_dur + silence_between_segments_sec

    refined_source_intervals = merge_intervals(refined_source_intervals, gap_sec=0.01)

    return {
        "audio_path": str(output_refined_wav_path),
        "duration": round(refined_duration, 3),
        "speech_timestamps_final": [{
            "start": 0.0,
            "end": round(refined_duration, 3),
            "source_start": round(crop_start, 3),
            "source_end": round(crop_end, 3),
        }],
        "aligned_word_spans_rebuilt_audio": valid_words,
        "refined_source_intervals": refined_source_intervals,
        "reiteration_refinement_mode": "contiguous_boundary_refinement",
        "contiguous_crop_start_rebuilt_audio": round(crop_start, 3),
        "contiguous_crop_end_rebuilt_audio": round(crop_end, 3),
        "contiguous_crop_left_pad_sec": round(align_left_pad_sec, 3),
        "contiguous_crop_right_pad_sec": round(align_right_pad_sec, 3),
        "ignored_word_chunk_rebuild_params": {
            "align_merge_gap_sec": round(safe_float(align_merge_gap_sec, 0.0), 3),
            "silence_between_segments_sec": round(safe_float(silence_between_segments_sec, 0.0), 3),
        },
    }



# =========================
# Main MELD audio-building pipeline
# =========================

def build_meld_final_audio_files(
    meld_csv_root: Path,
    meld_media_root: Path,
    output_root: Path,
    sr: int = 16000,

    allowed_emotions=None,
    allowed_splits=("train", "dev", "test"),
    max_samples: int | None = None,
    skip_bad_emotions: bool = True,

    # VAD
    vad_backend: str = "silero",  # "silero" or "rvad"
    vad_threshold: float = 0.35,  # used by Silero only; ignored by rVADfast
    min_speech_duration_ms: int = 120,
    speech_pad_ms: int = 20,
    rvad_merge_gap_ms: int = 80,  # fixed rVAD merge only; no acoustic merge before chunk selection
    # Post-selection acoustic gap check. This does not change rVAD chunks before
    # Whisper selection; it only decides whether to keep gaps between selected chunks.
    rvad_acoustic_gap_merge: bool = True,
    rvad_acoustic_gap_merge_max_ms: int = 700,
    rvad_acoustic_gap_merge_min_ms: int = 30,
    silero_use_onnx: bool = False,

    # chunk select
    whisper_model_name: str = "large-v3",
    min_chunk_sec: float = 0.20,
    min_chunk_precision: float = 0.55,
    min_chunk_recall: float = 0.25,
    min_chunk_substring_similarity: float = 0.70,

    # post-selection asymmetric padding and grid boundary repair
    use_asymmetric_padding: bool = True,
    selected_left_pad_sec: float = 0.06,
    selected_right_pad_sec: float = 0.02,
    enable_whisper_boundary_trim: bool = True,
    enable_head_trim: bool = True,
    enable_tail_trim: bool = True,
    head_trim_sec: float = 0.30,
    tail_trim_sec: float = 0.30,
    trim_min_recall: float | None = None,  # deprecated/ignored: relative comparison only
    trim_min_similarity: float | None = None,  # deprecated/ignored: relative comparison only
    trim_recall_drop_tolerance: float = 0.10,
    trim_similarity_drop_tolerance: float = 0.10,
    trim_f1_drop_tolerance: float = 0.15,

    # selected-text coverage / fragmentation checks
    min_selection_recall: float = 0.55,
    min_selection_f1: float = 0.45,
    min_selection_similarity: float = 0.55,
    fragmented_coverage_threshold: float = 0.45,
    fragmented_min_recall: float = 0.65,

    # full-utterance safe accept before VAD/chunk trimming
    use_full_utterance_acceptance: bool = True,
    full_accept_min_similarity: float = 0.82,
    full_accept_min_f1: float = 0.75,
    full_accept_min_recall: float = 0.75,
    full_accept_max_extra_token_ratio: float = 0.0,
    full_accept_max_extra_tokens_abs: int = 0,
    full_accept_max_insertions_abs: int = 0,
    full_accept_max_non_insertion_edits_abs: int = 2,
    full_accept_max_non_insertion_edits_ratio: float = 0.25,

    # full-utterance middle activity/laughter guard
    full_accept_middle_edge_ignore_sec: float = 0.12,
    full_accept_middle_min_gap_sec: float = 0.15,
    full_accept_middle_min_suspicious_sec: float = 0.20,

    # hybrid cleaning
    inner_remove_sec_threshold: float = 0.25,
    non_speech_min_gap_sec: float = 0.08,
    continuous_left_pad_sec: float = 0.04,
    continuous_right_pad_sec: float = 0.06,
    chunk_merge_gap_sec: float = 0.0,
    chunk_silence_between_segments_sec: float = 0.0,

    # verify cleaned audio
    min_final_similarity: float = 0.70,
    min_final_f1: float = 0.55,
    min_final_recall: float = 0.60,

    # final alignment on rebuilt audio
    use_final_alignment_refinement: bool = False,
    whisperx_model_name: str = "large-v3",
    align_left_pad_sec: float = 0.06,
    align_right_pad_sec: float = 0.10,
    align_merge_gap_sec: float = 0.08,  # kept for compatibility; ignored by contiguous refinement
    align_silence_between_segments_sec: float = 0.10,  # only used for mapping rebuilt-chunk timelines

    # filtering
    min_total_speech_sec: float = 0.8,
    min_speech_ratio: float = 0.10,

    overwrite_audio: bool = False,
):
    """
    Script 1: create the final audio files and a pending JSONL for tone annotation.

    This keeps the audio-cleaning logic from the original script, but stops before
    Flamingo/Qwen tone generation. The output JSONL is the handoff file consumed
    by `meld_02_tone_annotation.py`.
    """
    output_utt_audio_dir = output_root / "utterance_audio"
    output_clean_dir = output_root / "hybrid_cleaned_speech"
    output_refined_dir = output_root / "aligned_refined_speech"

    pending_jsonl = output_root / "meld_final_audio_for_tone_annotation.jsonl"
    skipped_jsonl = output_root / "meld_final_audio_skipped.jsonl"
    debug_jsonl = output_root / "meld_final_audio_debug.jsonl"

    output_utt_audio_dir.mkdir(parents=True, exist_ok=True)
    output_clean_dir.mkdir(parents=True, exist_ok=True)
    output_refined_dir.mkdir(parents=True, exist_ok=True)

    print("Collecting MELD items...")
    items = collect_meld_items(meld_csv_root)

    if allowed_splits is not None:
        allowed_splits = set(allowed_splits)
        items = [x for x in items if x["split"] in allowed_splits]

    if skip_bad_emotions:
        items = [x for x in items if not is_bad_emotion_label(x.get("emotion"))]

    if allowed_emotions is not None:
        allowed_emotions = {str(x).strip().lower() for x in allowed_emotions}
        items = [x for x in items if str(x["emotion"]).strip().lower() in allowed_emotions]

    items = sorted(items, key=lambda x: (x["split"], x["dialogue_id"], x["utterance_id"]))

    if max_samples is not None:
        items = items[:max_samples]

    print(f"Collected MELD utterances: {len(items)}")
    if len(items) == 0:
        print("[WARN] No MELD items found.")
        return

    print("Indexing MELD media files...")
    media_index = build_media_stem_index(meld_media_root)

    print(f"Loading VAD backend: {vad_backend}")
    vad_state = load_vad_backend(
        vad_backend=vad_backend,
        silero_use_onnx=silero_use_onnx,
    )

    print("Loading Whisper...")
    whisper_model = load_whisper_asr(model_name=whisper_model_name)

    if use_final_alignment_refinement:
        print("Loading WhisperX...")
        whisperx_module, whisperx_asr_model, whisperx_device = load_whisperx_models(
            asr_model_name=whisperx_model_name,
        )
    else:
        whisperx_module, whisperx_asr_model, whisperx_device = None, None, None

    stats = {
        "num_missing_media": 0,
        "num_extract_failed": 0,
        "num_skipped_no_speech": 0,
        "num_skipped_no_selected_chunks": 0,
        "num_skipped_low_selection_coverage": 0,
        "num_skipped_fragmented_selection": 0,
        "num_full_utterance_accept": 0,
        "num_full_utterance_fallback_middle_activity": 0,
        "num_skipped_verification_failed": 0,
        "num_skipped_low_speech_ratio": 0,
        "num_skipped_low_final_speech": 0,
        "num_continuous_crop": 0,
        "num_rebuild_chunks": 0,
        "num_written_pending": 0,
    }

    def write_skipped(fskip, item, sample_id, reason, extra=None):
        rec = {
            "id": sample_id,
            "dataset": "MELD",
            "split": item.get("split"),
            "dialogue_id": item.get("dialogue_id"),
            "utterance_id": item.get("utterance_id"),
            "speaker_name": item.get("speaker_name"),
            "utterance": item.get("utterance"),
            "emotion": item.get("emotion"),
            "sentiment": item.get("sentiment"),
            "source_csv": item.get("source_csv"),
            "skip_reason": reason,
        }
        if extra is not None:
            rec["debug"] = extra
        fskip.write(json.dumps(rec, ensure_ascii=False) + "\n")

    with (
        pending_jsonl.open("w", encoding="utf-8") as f,
        skipped_jsonl.open("w", encoding="utf-8") as fskip,
        debug_jsonl.open("w", encoding="utf-8") as fdebug,
    ):
        for idx, item in enumerate(items):
            sample_id = make_safe_id(
                f"meld_{item['split']}_dia{item['dialogue_id']}_utt{item['utterance_id']}"
            )

            media_path = find_meld_media_path(item, media_index)
            if media_path is None:
                print(f"[SKIP] Missing MELD media for dia{item['dialogue_id']}_utt{item['utterance_id']}")
                stats["num_missing_media"] += 1
                write_skipped(fskip, item, sample_id, "missing_media")
                continue

            source_wav_path = output_utt_audio_dir / f"{sample_id}.wav"
            cleaned_wav_path = output_clean_dir / f"{sample_id}_hybrid.wav"
            refined_wav_path = output_refined_dir / f"{sample_id}_refined.wav"

            ok = extract_audio_to_wav(
                source_media=media_path,
                out_wav=source_wav_path,
                sr=sr,
                overwrite=overwrite_audio,
            )
            if not ok:
                print(f"[SKIP] Failed audio extraction: {sample_id}")
                stats["num_extract_failed"] += 1
                write_skipped(fskip, item, sample_id, "extract_or_read_failed")
                continue

            try:
                y_full, loaded_sr = load_wav_mono(source_wav_path)
                if loaded_sr != sr:
                    raise ValueError(f"Expected {sr} Hz but found {loaded_sr}")
            except Exception as ex:
                print(f"[SKIP] Could not read WAV {source_wav_path}: {ex}")
                stats["num_extract_failed"] += 1
                write_skipped(fskip, item, sample_id, "extract_or_read_failed")
                continue

            original_duration = len(y_full) / sr
            if original_duration <= 0:
                print(f"[SKIP] Empty audio: {sample_id}")
                stats["num_extract_failed"] += 1
                write_skipped(fskip, item, sample_id, "extract_or_read_failed")
                continue

            speech_timestamps_original = get_speech_timestamps_vad_backend(
                wav_path=source_wav_path,
                vad_state=vad_state,
                sr=sr,
                threshold=vad_threshold,
                min_speech_duration_ms=min_speech_duration_ms,
                speech_pad_ms=speech_pad_ms,
                rvad_merge_gap_ms=rvad_merge_gap_ms,
            )

            if len(speech_timestamps_original) == 0:
                print(f"[SKIP] No speech detected: {sample_id}")
                stats["num_skipped_no_speech"] += 1
                write_skipped(fskip, item, sample_id, "no_speech_detected", {
                    "source_wav": str(source_wav_path),
                    "media_path": str(media_path),
                })
                continue

            full_acceptance = {"accept": False, "reason": "full_utterance_acceptance_disabled"}
            middle_suspicious = False
            middle_debug = {
                "reason": "full_utterance_acceptance_disabled",
                "suspicious_intervals": [],
                "classified_middle_intervals": [],
            }

            if use_full_utterance_acceptance:
                full_acceptance = full_utterance_whisper_acceptance_check(
                    wav_path=source_wav_path,
                    utterance_text=item["utterance"],
                    whisper_model=whisper_model,
                    language="en",
                    min_similarity=full_accept_min_similarity,
                    min_f1=full_accept_min_f1,
                    min_recall=full_accept_min_recall,
                    max_extra_token_ratio=full_accept_max_extra_token_ratio,
                    max_extra_tokens_abs=full_accept_max_extra_tokens_abs,
                    max_insertions_abs=full_accept_max_insertions_abs,
                    max_non_insertion_edits_abs=full_accept_max_non_insertion_edits_abs,
                    max_non_insertion_edits_ratio=full_accept_max_non_insertion_edits_ratio,
                )

                middle_suspicious, middle_debug = has_suspicious_middle_laughter_or_activity(
                    y_full=y_full,
                    sr=sr,
                    speech_timestamps_original=speech_timestamps_original,
                    audio_duration=original_duration,
                    edge_ignore_sec=full_accept_middle_edge_ignore_sec,
                    min_middle_gap_sec=full_accept_middle_min_gap_sec,
                    min_suspicious_sec=full_accept_middle_min_suspicious_sec,
                    whisper_model=whisper_model,
                    utterance_text=item["utterance"],
                    language="en",
                )
                full_acceptance["middle_activity_check"] = middle_debug

            accepted_full_utterance = bool(full_acceptance.get("accept", False)) and not middle_suspicious

            if accepted_full_utterance:
                cleaned_build = accept_full_utterance_audio(
                    out_wav_path=cleaned_wav_path,
                    y_full=y_full,
                    sr=sr,
                )

                selected_intervals = [{"start": 0.0, "end": round(original_duration, 3)}]
                rejected_intervals = []
                chunk_debug = [
                    {
                        "start": 0.0,
                        "end": round(original_duration, 3),
                        "duration": round(original_duration, 3),
                        "asr_text": full_acceptance.get("full_asr_text", ""),
                        "label": "keep",
                        "reason": "full_utterance_high_match_no_middle_activity",
                        "precision": full_acceptance.get("precision", 0.0),
                        "recall": full_acceptance.get("recall", 0.0),
                        "f1": full_acceptance.get("f1", 0.0),
                        "substring_similarity": full_acceptance.get("similarity", 0.0),
                        "best_substring": normalize_text(item["utterance"]),
                        "matched_tokens": full_acceptance.get("matched_tokens", []),
                        "extra_tokens": full_acceptance.get("extra_tokens", []),
                        "missing_tokens": full_acceptance.get("missing_tokens", []),
                        "extra_token_ratio": full_acceptance.get("extra_token_ratio", 0.0),
                        "token_edit_distance": full_acceptance.get("token_edit_distance", None),
                        "token_edit_distance_ratio": full_acceptance.get("token_edit_distance_ratio", None),
                        "token_substitutions": full_acceptance.get("token_substitutions", None),
                        "token_deletions": full_acceptance.get("token_deletions", None),
                        "token_insertions": full_acceptance.get("token_insertions", None),
                        "token_non_insertion_edits": full_acceptance.get("token_non_insertion_edits", None),
                        "token_non_insertion_edits_ratio": full_acceptance.get("token_non_insertion_edits_ratio", None),
                        "has_laughter_marker": full_acceptance.get("has_laughter_marker", False),
                        "middle_activity_check": middle_debug,
                    }
                ]

                selected_asr_text = full_acceptance.get("full_asr_text", "")
                selected_overlap = token_overlap_stats(selected_asr_text, item["utterance"])
                selected_similarity = sequence_similarity(selected_asr_text, item["utterance"])

                selection_debug = {
                    "selected_asr_text": selected_asr_text,
                    "selected_similarity": selected_similarity,
                    "selected_precision": selected_overlap["precision"],
                    "selected_recall": selected_overlap["recall"],
                    "selected_f1": selected_overlap["f1"],
                    "selected_matched_tokens": selected_overlap["matched_tokens"],
                    "target_tokens": selected_overlap["target_tokens"],
                    "full_acceptance": full_acceptance,
                    "middle_activity_check": middle_debug,
                }

                cleaning_mode = "full_utterance_accept"
                cleaning_decision = {
                    "reason": "full_utterance_whisper_high_match_no_excess_extra_words_no_middle_activity",
                    "full_acceptance": full_acceptance,
                    "middle_activity_check": middle_debug,
                }
                stats["num_full_utterance_accept"] += 1

            else:
                if full_acceptance.get("accept", False) and middle_suspicious:
                    print(
                        f"[FALLBACK] Full utterance matched text but has suspicious middle activity: {sample_id}"
                    )
                    stats["num_full_utterance_fallback_middle_activity"] += 1

                selected_intervals, rejected_intervals, chunk_debug = select_target_chunks(
                    y_full=y_full,
                    sr=sr,
                    speech_timestamps_original=speech_timestamps_original,
                    utterance_text=item["utterance"],
                    whisper_model=whisper_model,
                    min_chunk_sec=min_chunk_sec,
                    min_chunk_precision=min_chunk_precision,
                    min_chunk_recall=min_chunk_recall,
                    min_chunk_substring_similarity=min_chunk_substring_similarity,
                    use_asymmetric_padding=use_asymmetric_padding,
                    selected_left_pad_sec=selected_left_pad_sec,
                    selected_right_pad_sec=selected_right_pad_sec,
                    enable_whisper_boundary_trim=enable_whisper_boundary_trim,
                    enable_head_trim=enable_head_trim,
                    enable_tail_trim=enable_tail_trim,
                    head_trim_sec=head_trim_sec,
                    tail_trim_sec=tail_trim_sec,
                    trim_min_recall=trim_min_recall,
                    trim_min_similarity=trim_min_similarity,
                    trim_recall_drop_tolerance=trim_recall_drop_tolerance,
                    trim_similarity_drop_tolerance=trim_similarity_drop_tolerance,
                    trim_f1_drop_tolerance=trim_f1_drop_tolerance,
                )

                if len(selected_intervals) == 0:
                    print(f"[SKIP] No selected chunks after text matching: {sample_id}")
                    stats["num_skipped_no_selected_chunks"] += 1
                    write_skipped(fskip, item, sample_id, "no_selected_chunks_after_text_matching", {
                        "source_wav": str(source_wav_path),
                        "media_path": str(media_path),
                        "full_acceptance": full_acceptance,
                        "speech_timestamps_original": speech_timestamps_original,
                        "chunk_debug": chunk_debug,
                    })
                    continue

                # Post-selection acoustic gap check. This preserves the old chunk
                # selection behavior, then only decides whether the audio between
                # two consecutive selected chunks should be kept.
                selected_intervals_before_post_gap_merge = [dict(x) for x in selected_intervals]
                selected_intervals, post_selected_gap_merge_debug = merge_selected_intervals_by_acoustic_gaps(
                    y_full=y_full,
                    sr=sr,
                    selected_intervals=selected_intervals,
                    acoustic_gap_merge=rvad_acoustic_gap_merge,
                    acoustic_gap_merge_max_ms=rvad_acoustic_gap_merge_max_ms,
                    acoustic_gap_merge_min_ms=rvad_acoustic_gap_merge_min_ms,
                )

                selected_asr_text = " ".join(
                    rec.get("final_selected_asr_text") or rec.get("asr_text", "")
                    for rec in chunk_debug
                    if rec.get("label") == "keep"
                ).strip()

                selected_overlap = token_overlap_stats(selected_asr_text, item["utterance"])
                selected_similarity = sequence_similarity(selected_asr_text, item["utterance"])

                selection_recall_ok = selected_overlap["recall"] >= min_selection_recall
                selection_f1_ok = selected_overlap["f1"] >= min_selection_f1
                selection_similarity_ok = selected_similarity >= min_selection_similarity

                selection_debug = {
                    "selected_asr_text": selected_asr_text,
                    "selected_similarity": selected_similarity,
                    "selected_precision": selected_overlap["precision"],
                    "selected_recall": selected_overlap["recall"],
                    "selected_f1": selected_overlap["f1"],
                    "selected_matched_tokens": selected_overlap["matched_tokens"],
                    "target_tokens": selected_overlap["target_tokens"],
                    "full_acceptance": full_acceptance,
                    "selected_intervals_before_post_gap_merge": selected_intervals_before_post_gap_merge,
                    "post_selected_gap_merge": post_selected_gap_merge_debug,
                }

                if not (selection_recall_ok or selection_f1_ok or selection_similarity_ok):
                    print(
                        f"[SKIP] Low selected-text coverage: {sample_id} "
                        f"recall={selected_overlap['recall']:.2f}, "
                        f"f1={selected_overlap['f1']:.2f}, "
                        f"sim={selected_similarity:.2f}"
                    )
                    stats["num_skipped_low_selection_coverage"] += 1
                    write_skipped(fskip, item, sample_id, "low_selected_text_coverage", {
                        "source_wav": str(source_wav_path),
                        "media_path": str(media_path),
                        "full_acceptance": full_acceptance,
                        "speech_timestamps_original": speech_timestamps_original,
                        "selected_chunk_intervals_original_audio": selected_intervals,
                        "rejected_chunk_intervals_original_audio": rejected_intervals,
                        "selection_debug": selection_debug,
                        "chunk_debug": chunk_debug,
                    })
                    continue

                if len(selected_intervals) >= 2:
                    selected_sorted_for_fragment = sorted(selected_intervals, key=lambda x: x["start"])
                    selected_span_start = selected_sorted_for_fragment[0]["start"]
                    selected_span_end = selected_sorted_for_fragment[-1]["end"]
                    selected_duration = sum(
                        max(0.0, x["end"] - x["start"])
                        for x in selected_sorted_for_fragment
                    )
                    selected_span_duration = max(1e-6, selected_span_end - selected_span_start)
                    selected_coverage_ratio = selected_duration / selected_span_duration

                    if (
                        selected_coverage_ratio < fragmented_coverage_threshold
                        and selected_overlap["recall"] < fragmented_min_recall
                    ):
                        print(
                            f"[SKIP] Fragmented weak selection: {sample_id} "
                            f"coverage={selected_coverage_ratio:.2f}, "
                            f"recall={selected_overlap['recall']:.2f}"
                        )
                        stats["num_skipped_fragmented_selection"] += 1
                        write_skipped(fskip, item, sample_id, "fragmented_weak_selection", {
                            "source_wav": str(source_wav_path),
                            "media_path": str(media_path),
                            "full_acceptance": full_acceptance,
                            "speech_timestamps_original": speech_timestamps_original,
                            "selected_chunk_intervals_original_audio": selected_intervals,
                            "rejected_chunk_intervals_original_audio": rejected_intervals,
                            "selected_duration": round(selected_duration, 3),
                            "selected_span_duration": round(selected_span_duration, 3),
                            "selected_coverage_ratio": round(selected_coverage_ratio, 4),
                            "fragmented_coverage_threshold": fragmented_coverage_threshold,
                            "fragmented_min_recall": fragmented_min_recall,
                            "selection_debug": selection_debug,
                            "chunk_debug": chunk_debug,
                        })
                        continue

                cleaning_mode, cleaning_decision = decide_meld_hybrid_cleaning_mode(
                    y_full=y_full,
                    sr=sr,
                    selected_intervals=selected_intervals,
                    rejected_intervals=rejected_intervals,
                    speech_timestamps_original=speech_timestamps_original,
                    inner_remove_sec_threshold=inner_remove_sec_threshold,
                    non_speech_min_gap_sec=non_speech_min_gap_sec,
                )
                cleaning_decision["post_selected_gap_merge"] = post_selected_gap_merge_debug

                # If any gap between consecutive selected chunks was blocked,
                # do not use continuous crop, because that would keep the
                # active/laughter-like region. Rebuild the selected intervals
                # instead, with silence_between_segments_sec=0.0 to concatenate
                # the remaining chunks directly.
                if post_selected_gap_merge_debug.get("num_blocked_gaps", 0) > 0:
                    cleaning_mode = "rebuild_chunks"
                    cleaning_decision["forced_rebuild_due_to_blocked_post_selected_gap"] = True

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
                        # The post-selected gap checker already decided which
                        # gaps are safe to keep. Do not do another blind merge
                        # here, otherwise a short active/laughter gap could be
                        # reintroduced by chunk_merge_gap_sec.
                        merge_gap_sec=(0.0 if rvad_acoustic_gap_merge else chunk_merge_gap_sec),
                        silence_between_segments_sec=chunk_silence_between_segments_sec,
                    )
                    stats["num_rebuild_chunks"] += 1

                else:
                    cleaned_build = None

                if cleaned_build is None:
                    print(f"[SKIP] Failed hybrid cleaning audio: {sample_id}")
                    stats["num_extract_failed"] += 1
                    write_skipped(fskip, item, sample_id, "failed_hybrid_cleaning_audio", {
                        "source_wav": str(source_wav_path),
                        "media_path": str(media_path),
                        "full_acceptance": full_acceptance,
                        "cleaning_mode": cleaning_mode,
                        "cleaning_decision": cleaning_decision,
                        "selected_chunk_intervals_original_audio": selected_intervals,
                        "rejected_chunk_intervals_original_audio": rejected_intervals,
                        "selection_debug": selection_debug,
                        "chunk_debug": chunk_debug,
                    })
                    continue

            verify = verify_cleaned_audio_matches_utterance(
                cleaned_wav_path=Path(cleaned_build["audio_path"]),
                utterance_text=item["utterance"],
                whisper_model=whisper_model,
                min_final_similarity=min_final_similarity,
                min_final_f1=min_final_f1,
                min_final_recall=min_final_recall,
            )

            if not verify["ok"]:
                print(f"[SKIP] Cleaned audio does not match utterance well enough: {sample_id}")
                stats["num_skipped_verification_failed"] += 1
                write_skipped(fskip, item, sample_id, "cleaned_audio_verification_failed", {
                    "source_wav": str(source_wav_path),
                    "media_path": str(media_path),
                    "cleaned_wav": str(cleaned_build["audio_path"]),
                    "cleaning_mode": cleaning_mode,
                    "cleaning_decision": cleaning_decision,
                    "verify": verify,
                    "selected_chunk_intervals_original_audio": selected_intervals,
                    "rejected_chunk_intervals_original_audio": rejected_intervals,
                    "selection_debug": selection_debug,
                    "chunk_debug": chunk_debug,
                })
                continue

            pre_whisperx_audio_path = Path(cleaned_build["audio_path"])
            pre_whisperx_speech_timestamps = cleaned_build["speech_timestamps_final"]
            pre_whisperx_source_intervals = cleaned_build["selected_merged_source_intervals"]
            pre_whisperx_audio_duration = cleaned_build["duration"]

            final_audio_path = pre_whisperx_audio_path
            final_speech_timestamps = pre_whisperx_speech_timestamps
            final_source_intervals = pre_whisperx_source_intervals
            final_audio_duration = pre_whisperx_audio_duration

            aligned_word_spans_rebuilt_audio = []
            refined = None
            whisperx_refinement_applied = False
            whisperx_refined_audio_path = None

            if use_final_alignment_refinement:
                refined = refine_rebuilt_audio_with_alignment(
                    rebuilt_wav_path=final_audio_path,
                    utterance_text=item["utterance"],
                    whisperx_module=whisperx_module,
                    whisperx_asr_model=whisperx_asr_model,
                    whisperx_device=whisperx_device,
                    original_source_intervals=final_source_intervals,
                    output_refined_wav_path=refined_wav_path,
                    sr=sr,
                    align_left_pad_sec=align_left_pad_sec,
                    align_right_pad_sec=align_right_pad_sec,
                    align_merge_gap_sec=align_merge_gap_sec,
                    silence_between_segments_sec=align_silence_between_segments_sec,
                    input_cleaning_mode=cleaned_build.get("cleaning_mode"),
                    input_span_start_original_audio=cleaned_build.get("span_start_original_audio"),
                )

                if refined is not None and len(refined["refined_source_intervals"]) > 0:
                    final_audio_path = Path(refined["audio_path"])
                    final_speech_timestamps = refined["speech_timestamps_final"]
                    final_source_intervals = refined["refined_source_intervals"]
                    final_audio_duration = refined["duration"]
                    aligned_word_spans_rebuilt_audio = refined["aligned_word_spans_rebuilt_audio"]
                    whisperx_refinement_applied = True
                    whisperx_refined_audio_path = refined["audio_path"]
                    cleaning_mode = f"{cleaning_mode}_contiguous_alignment_refined"

            speech_content_duration = round(
                sum(x["source_end"] - x["source_start"] for x in final_speech_timestamps),
                3,
            )

            final_audio_ratio_vs_original = final_audio_duration / max(original_duration, 1e-6)
            speech_ratio_final = speech_content_duration / max(final_audio_duration, 1e-6)

            if final_audio_duration < min_total_speech_sec:
                print(f"[SKIP] Total final audio < {min_total_speech_sec:.2f}s: {sample_id}")
                stats["num_skipped_low_final_speech"] += 1
                write_skipped(fskip, item, sample_id, "total_final_audio_too_short", {
                    "final_audio_path": str(final_audio_path),
                    "final_audio_duration": final_audio_duration,
                    "min_total_speech_sec": min_total_speech_sec,
                    "verify": verify,
                    "selection_debug": selection_debug,
                })
                continue

            if speech_ratio_final < min_speech_ratio:
                print(f"[SKIP] Low internal speech ratio ({speech_ratio_final:.2f}): {sample_id}")
                stats["num_skipped_low_speech_ratio"] += 1
                write_skipped(fskip, item, sample_id, "low_internal_speech_ratio", {
                    "final_audio_path": str(final_audio_path),
                    "speech_ratio_final": round(speech_ratio_final, 3),
                    "min_speech_ratio": min_speech_ratio,
                    "verify": verify,
                    "selection_debug": selection_debug,
                })
                continue

            speech_start_original_audio, speech_end_original_audio = get_span_from_intervals(final_source_intervals)
            if speech_start_original_audio is None or speech_end_original_audio is None:
                print(f"[SKIP] Could not recover final source span: {sample_id}")
                stats["num_extract_failed"] += 1
                write_skipped(fskip, item, sample_id, "could_not_recover_final_source_span", {
                    "final_audio_path": str(final_audio_path),
                    "final_source_intervals": final_source_intervals,
                    "selection_debug": selection_debug,
                })
                continue

            pending_record = {
                "id": sample_id,
                "dataset": "MELD",
                "split": item["split"],
                "dialogue_id": item["dialogue_id"],
                "utterance_id": item["utterance_id"],
                "speaker_name": item["speaker_name"],
                "utterance": item["utterance"],
                "emotion": item["emotion"],
                "sentiment": item["sentiment"],

                "audio_path": str(final_audio_path),
                "pre_whisperx_audio_path": str(pre_whisperx_audio_path),
                "whisperx_refined_audio_path": whisperx_refined_audio_path,
                "whisperx_refinement_applied": bool(whisperx_refinement_applied),
                "original_audio_path": str(source_wav_path),
                "media_path": str(media_path),
                "source_csv": item["source_csv"],

                "start": 0.0,
                "end": round(final_audio_duration, 3),
                "speech_start_original_audio": speech_start_original_audio,
                "speech_end_original_audio": speech_end_original_audio,

                "cleaning_mode": cleaning_mode,
                "cleaning_status": "hybrid_precision_pause_aware",
                "vad_backend": vad_state["backend"],
                "vad_params": {
                    "vad_threshold": vad_threshold,
                    "min_speech_duration_ms": min_speech_duration_ms,
                    "speech_pad_ms": speech_pad_ms,
                    "rvad_merge_gap_ms": rvad_merge_gap_ms,
                    "rvad_merge_gap_sec": round(max(0.0, safe_float(rvad_merge_gap_ms, 0.0) / 1000.0), 3),
                    "silero_use_onnx": silero_use_onnx,
                },
                "pre_whisperx_audio_duration": round(pre_whisperx_audio_duration, 3),
                "pre_whisperx_speech_timestamps": pre_whisperx_speech_timestamps,
                "pre_whisperx_source_intervals": pre_whisperx_source_intervals,
                "speech_timestamps_final": final_speech_timestamps,
                "selected_merged_source_intervals": cleaned_build["selected_merged_source_intervals"],
                "final_audio_duration": round(final_audio_duration, 3),
                "speech_duration_final": speech_content_duration,
                "speech_ratio_final": round(speech_ratio_final, 3),
                "final_audio_ratio_vs_original": round(final_audio_ratio_vs_original, 3),
            }

            debug_record = {
                "id": sample_id,
                "dataset": "MELD",
                "split": item["split"],
                "index": idx,
                "dialogue_id": item["dialogue_id"],
                "utterance_id": item["utterance_id"],
                "speaker_name": item["speaker_name"],
                "utterance": item["utterance"],
                "emotion": item["emotion"],
                "sentiment": item["sentiment"],

                "audio_path": str(final_audio_path),
                "pre_whisperx_audio_path": str(pre_whisperx_audio_path),
                "whisperx_refined_audio_path": whisperx_refined_audio_path,
                "whisperx_refinement_applied": bool(whisperx_refinement_applied),
                "original_audio_path": str(source_wav_path),
                "media_path": str(media_path),
                "source_csv": item["source_csv"],

                "cleaning_mode": cleaning_mode,
                "cleaning_status": "hybrid_precision_pause_aware",
                "vad_backend": vad_state["backend"],
                "vad_params": {
                    "vad_threshold": vad_threshold,
                    "min_speech_duration_ms": min_speech_duration_ms,
                    "speech_pad_ms": speech_pad_ms,
                    "rvad_merge_gap_ms": rvad_merge_gap_ms,
                    "rvad_merge_gap_sec": round(max(0.0, safe_float(rvad_merge_gap_ms, 0.0) / 1000.0), 3),
                    "silero_use_onnx": silero_use_onnx,
                },
                "pre_whisperx_audio_duration": round(pre_whisperx_audio_duration, 3),
                "pre_whisperx_speech_timestamps": pre_whisperx_speech_timestamps,
                "pre_whisperx_source_intervals": pre_whisperx_source_intervals,
                "cleaning_decision": cleaning_decision,
                "selected_merged_source_intervals": cleaned_build["selected_merged_source_intervals"],

                "speech_timestamps_original": speech_timestamps_original,
                "speech_timestamps_final": final_speech_timestamps,
                "selected_chunk_intervals_original_audio": selected_intervals,
                "rejected_chunk_intervals_original_audio": rejected_intervals,
                "chunk_debug": chunk_debug,
                "selection_debug": selection_debug,

                "original_audio_start": 0.0,
                "original_audio_end": round(original_duration, 3),
                "speech_start_original_audio": speech_start_original_audio,
                "speech_end_original_audio": speech_end_original_audio,
                "aligned_word_spans_rebuilt_audio": aligned_word_spans_rebuilt_audio,
                "refined_source_intervals_original_audio": final_source_intervals,
                "whisperx_refinement_applied": bool(whisperx_refinement_applied),
                "whisperx_refinement_debug": refined,
                "reiteration_refinement_mode": refined.get("reiteration_refinement_mode") if refined else None,
                "contiguous_crop_start_rebuilt_audio": refined.get("contiguous_crop_start_rebuilt_audio") if refined else None,
                "contiguous_crop_end_rebuilt_audio": refined.get("contiguous_crop_end_rebuilt_audio") if refined else None,

                "cleaned_asr_text": verify["cleaned_asr_text"],
                "cleaned_similarity": verify["cleaned_similarity"],
                "cleaned_f1": verify["cleaned_f1"],
                "cleaned_precision": verify["cleaned_precision"],
                "cleaned_recall": verify["cleaned_recall"],
                "cleaned_matched_tokens": verify["cleaned_matched_tokens"],

                "final_audio_duration": round(final_audio_duration, 3),
                "speech_duration_final": speech_content_duration,
                "speech_ratio_final": round(speech_ratio_final, 3),
                "final_audio_ratio_vs_original": round(final_audio_ratio_vs_original, 3),
            }

            f.write(json.dumps(pending_record, ensure_ascii=False) + "\n")
            fdebug.write(json.dumps(debug_record, ensure_ascii=False) + "\n")
            stats["num_written_pending"] += 1

            if stats["num_written_pending"] % 25 == 0:
                print(f"[OK] Written {stats['num_written_pending']} pending audio records")

    print(f"Saved pending tone JSONL: {pending_jsonl}")
    print(f"Saved skipped JSONL: {skipped_jsonl}")
    print(f"Saved debug JSONL: {debug_jsonl}")
    print(f"Saved utterance audio to: {output_utt_audio_dir}")
    print(f"Saved hybrid cleaned speech audio to: {output_clean_dir}")
    print(f"Saved refined speech audio to: {output_refined_dir}")
    print(f"Pending written: {stats['num_written_pending']}")
    print(f"Continuous crop: {stats['num_continuous_crop']}")
    print(f"Rebuilt chunks: {stats['num_rebuild_chunks']}")
    print(f"Full utterance accept: {stats['num_full_utterance_accept']}")
    print(f"Full accept fallback due to middle activity: {stats['num_full_utterance_fallback_middle_activity']}")
    print(f"Missing media: {stats['num_missing_media']}")
    print(f"Failed extraction/read: {stats['num_extract_failed']}")
    print(f"Skipped no speech: {stats['num_skipped_no_speech']}")
    print(f"Skipped no selected chunks: {stats['num_skipped_no_selected_chunks']}")
    print(f"Skipped low selected-text coverage: {stats['num_skipped_low_selection_coverage']}")
    print(f"Skipped fragmented selection: {stats['num_skipped_fragmented_selection']}")
    print(f"Skipped verification failed: {stats['num_skipped_verification_failed']}")
    print(f"Skipped low internal speech ratio: {stats['num_skipped_low_speech_ratio']}")
    print(f"Skipped total final audio < {min_total_speech_sec:.2f}s: {stats['num_skipped_low_final_speech']}")


if __name__ == "__main__":
    import torch
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    build_meld_final_audio_files(
        meld_csv_root=Path("./MELD/MELD.Raw"),
        meld_media_root=Path("./MELD/MELD.Raw/train_splits"),
        output_root=Path("./meld_train_final_GOLD"),
        sr=16000,

        allowed_emotions=None,
        allowed_splits=("train",),
        max_samples=None,
        skip_bad_emotions=True,

        # VAD
        # Options:
        #   "silero" -> uses Silero VAD and vad_threshold
        #   "rvad"   -> uses rVADfast; vad_threshold is ignored
        vad_backend="rvad",
        vad_threshold=0.25,
        min_speech_duration_ms=60,
        speech_pad_ms=25,
        rvad_merge_gap_ms=80,
        rvad_acoustic_gap_merge=True,
        rvad_acoustic_gap_merge_max_ms=700,
        rvad_acoustic_gap_merge_min_ms=30,
        silero_use_onnx=False,

        # recall-aware chunk selection
        whisper_model_name="large-v3",
        min_chunk_sec=0.20,
        min_chunk_precision=0.55,
        min_chunk_recall=0.25,
        min_chunk_substring_similarity=0.60,

        # post-selection asymmetric padding and one-pass head/tail repair
        use_asymmetric_padding=True,
        selected_left_pad_sec=0.06,
        selected_right_pad_sec=0.02,
        enable_whisper_boundary_trim=True,
        enable_head_trim=True,
        enable_tail_trim=True,
        head_trim_sec=0.30,
        tail_trim_sec=0.30,
        trim_recall_drop_tolerance=0.10,
        trim_similarity_drop_tolerance=0.05,
        trim_f1_drop_tolerance=0.05,

        # selected-text coverage / fragmentation checks
        min_selection_recall=0.55,
        min_selection_f1=0.45,
        min_selection_similarity=0.55,
        fragmented_coverage_threshold=0.45,
        fragmented_min_recall=0.65,

        # hybrid cleaning
        inner_remove_sec_threshold=0.25,
        non_speech_min_gap_sec=0.08,
        continuous_left_pad_sec=0.04,
        continuous_right_pad_sec=0.06,
        chunk_merge_gap_sec=0.0,
        chunk_silence_between_segments_sec=0.0,

        # verify cleaned audio
        min_final_similarity=0.60,
        min_final_f1=0.45,
        min_final_recall=0.50,

        # WhisperX only does outer-boundary contiguous refinement.
        # It keeps middle pauses because it crops from first aligned word to last aligned word.
        use_final_alignment_refinement=True,
        whisperx_model_name="large-v3",
        align_left_pad_sec=0.06,
        align_right_pad_sec=0.10,
        align_merge_gap_sec=0.08,  # ignored by contiguous refinement; kept for compatibility
        align_silence_between_segments_sec=0.10,

        # filtering
        # For full MELD, consider 0.35 instead of 0.8 if you want to keep short utterances.
        min_total_speech_sec=0.35,
        min_speech_ratio=0.10,
        overwrite_audio=False,
    )


