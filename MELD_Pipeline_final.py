
# # from pathlib import Path
# # from collections import defaultdict
# # import json
# # import re
# # import subprocess
# # import math
# # import difflib
# # import tempfile

# # import numpy as np
# # import pandas as pd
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


# # def normalize_name(x: str) -> str:
# #     return re.sub(r"\s+", " ", str(x).strip())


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


# # def interval_duration(intervals):
# #     return round(sum(max(0.0, x["end"] - x["start"]) for x in intervals), 3)


# # def get_span_from_intervals(intervals):
# #     if len(intervals) == 0:
# #         return None, None
# #     intervals = sorted(intervals, key=lambda x: x["start"])
# #     return round(intervals[0]["start"], 3), round(intervals[-1]["end"], 3)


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



# # def token_edit_distance(a_tokens, b_tokens):
# #     """
# #     Levenshtein edit distance over token lists.

# #     This returns only the total edit distance. For full-utterance acceptance,
# #     use token_edit_operation_counts(...) below so insertions can be rejected
# #     while still allowing one or two substitutions/deletions.
# #     """
# #     n = len(a_tokens)
# #     m = len(b_tokens)

# #     dp = [[0] * (m + 1) for _ in range(n + 1)]

# #     for i in range(n + 1):
# #         dp[i][0] = i
# #     for j in range(m + 1):
# #         dp[0][j] = j

# #     for i in range(1, n + 1):
# #         for j in range(1, m + 1):
# #             cost = 0 if a_tokens[i - 1] == b_tokens[j - 1] else 1
# #             dp[i][j] = min(
# #                 dp[i - 1][j] + 1,
# #                 dp[i][j - 1] + 1,
# #                 dp[i - 1][j - 1] + cost,
# #             )

# #     return dp[n][m]


# # def token_edit_operation_counts(target_tokens, asr_tokens):
# #     """
# #     Compute token-level edit operation counts from target -> ASR.

# #     Operation meanings:
# #     - insertion: ASR has an extra token that is not needed to transform
# #       the gold target into the ASR transcript. For the full-utterance shortcut,
# #       insertion must be zero because inserted words can indicate extra speech.
# #     - deletion: ASR missed a token from the gold target.
# #     - substitution: ASR misheard one target token as another token.

# #     This catches cases that simple set-based extra_tokens misses, such as:
# #         target:  "I want coffee"
# #         ASR:     "I I want coffee"
# #     The second "I" is an insertion even though "I" exists in the target set.
# #     """
# #     n = len(target_tokens)
# #     m = len(asr_tokens)

# #     # Each cell stores a tuple:
# #     # (total_cost, substitutions, deletions, insertions)
# #     dp = [[None] * (m + 1) for _ in range(n + 1)]
# #     dp[0][0] = (0, 0, 0, 0)

# #     for i in range(1, n + 1):
# #         cost, sub, dele, ins = dp[i - 1][0]
# #         dp[i][0] = (cost + 1, sub, dele + 1, ins)

# #     for j in range(1, m + 1):
# #         cost, sub, dele, ins = dp[0][j - 1]
# #         dp[0][j] = (cost + 1, sub, dele, ins + 1)

# #     def better(candidate, current):
# #         if current is None:
# #             return candidate

# #         # Primary: lower total edit distance.
# #         if candidate[0] != current[0]:
# #             return candidate if candidate[0] < current[0] else current

# #         # Tie-breaker for this task:
# #         # prefer alignments with fewer insertions, because insertions are
# #         # the dangerous operation for full-utterance acceptance.
# #         if candidate[3] != current[3]:
# #             return candidate if candidate[3] < current[3] else current

# #         # Then prefer fewer substitutions, then fewer deletions.
# #         if candidate[1] != current[1]:
# #             return candidate if candidate[1] < current[1] else current
# #         if candidate[2] != current[2]:
# #             return candidate if candidate[2] < current[2] else current

# #         return current

# #     for i in range(1, n + 1):
# #         for j in range(1, m + 1):
# #             best = None

# #             # Match or substitution.
# #             prev_cost, prev_sub, prev_del, prev_ins = dp[i - 1][j - 1]
# #             if target_tokens[i - 1] == asr_tokens[j - 1]:
# #                 cand = (prev_cost, prev_sub, prev_del, prev_ins)
# #             else:
# #                 cand = (prev_cost + 1, prev_sub + 1, prev_del, prev_ins)
# #             best = better(cand, best)

# #             # Deletion: ASR missed a target token.
# #             prev_cost, prev_sub, prev_del, prev_ins = dp[i - 1][j]
# #             cand = (prev_cost + 1, prev_sub, prev_del + 1, prev_ins)
# #             best = better(cand, best)

# #             # Insertion: ASR added an extra token.
# #             prev_cost, prev_sub, prev_del, prev_ins = dp[i][j - 1]
# #             cand = (prev_cost + 1, prev_sub, prev_del, prev_ins + 1)
# #             best = better(cand, best)

# #             dp[i][j] = best

# #     total, substitutions, deletions, insertions = dp[n][m]
# #     non_insertion_edits = substitutions + deletions

# #     return {
# #         "edit_distance": int(total),
# #         "substitutions": int(substitutions),
# #         "deletions": int(deletions),
# #         "insertions": int(insertions),
# #         "non_insertion_edits": int(non_insertion_edits),
# #     }


# # LAUGHTER_TOKENS = {
# #     "laugh", "laughs", "laughed", "laughing", "laughter",
# #     "giggle", "giggles", "giggling", "chuckle", "chuckles", "chuckling",
# #     "haha", "hahaha", "hehe", "heh",
# # }


# # def contains_laughter_marker(text: str):
# #     tokens = tokenize_text(text)
# #     return any(t in LAUGHTER_TOKENS for t in tokens)


# # def full_utterance_whisper_acceptance_check(
# #     wav_path: Path,
# #     utterance_text: str,
# #     whisper_model,
# #     language: str = "en",

# #     min_similarity: float = 0.82,
# #     min_f1: float = 0.75,
# #     min_recall: float = 0.75,

# #     max_extra_token_ratio: float = 0.0,
# #     max_extra_tokens_abs: int = 0,

# #     max_insertions_abs: int = 0,
# #     max_non_insertion_edits_abs: int = 2,
# #     max_non_insertion_edits_ratio: float = 0.25,
# # ):
# #     """
# #     Accept the full original MELD utterance clip directly if Whisper large-v3
# #     matches the gold utterance strongly.

# #     This is conservative:
# #     - allows Whisper to mishear or miss one or two words
# #       through substitutions/deletions
# #     - does not allow insertions, because inserted ASR tokens may indicate
# #       extra speech inside or around the utterance
# #     - rejects if Whisper explicitly hears laughter/laughing tokens
# #     - otherwise falls back to the normal VAD/chunk pipeline
# #     """
# #     full_asr_text, _ = transcribe_audio_whisper(
# #         wav_path=wav_path,
# #         whisper_model=whisper_model,
# #         language=language,
# #     )

# #     target_tokens = tokenize_text(utterance_text)
# #     asr_tokens = tokenize_text(full_asr_text)

# #     overlap = token_overlap_stats(full_asr_text, utterance_text)
# #     sim = sequence_similarity(full_asr_text, utterance_text)

# #     target_set = set(target_tokens)
# #     asr_set = set(asr_tokens)

# #     extra_tokens = [t for t in asr_tokens if t not in target_set]
# #     missing_tokens = [t for t in target_tokens if t not in asr_set]

# #     extra_token_ratio = len(extra_tokens) / max(1, len(target_tokens))

# #     edit_counts = token_edit_operation_counts(target_tokens, asr_tokens)
# #     edit_dist = edit_counts["edit_distance"]
# #     edit_dist_ratio = edit_dist / max(1, len(target_tokens))
# #     insertion_count = edit_counts["insertions"]
# #     non_insertion_edits = edit_counts["non_insertion_edits"]
# #     non_insertion_edits_ratio = non_insertion_edits / max(1, len(target_tokens))

# #     has_laughter_marker = contains_laughter_marker(full_asr_text)

# #     # Very short utterances are dangerous because one extra token can be a full extra phrase.
# #     if len(target_tokens) <= 3:
# #         local_max_extra_tokens_abs = 0
# #         local_max_extra_token_ratio = 0.0
# #         local_max_insertions_abs = 0
# #         local_max_non_insertion_edits_abs = 1
# #         local_min_similarity = 0.86
# #         local_min_f1 = 0.80
# #         local_min_recall = 0.80
# #     else:
# #         local_max_extra_tokens_abs = max_extra_tokens_abs
# #         local_max_extra_token_ratio = max_extra_token_ratio
# #         local_max_insertions_abs = max_insertions_abs
# #         local_max_non_insertion_edits_abs = max_non_insertion_edits_abs
# #         local_min_similarity = min_similarity
# #         local_min_f1 = min_f1
# #         local_min_recall = min_recall

# #     high_text_match = (
# #         sim >= local_min_similarity
# #         or overlap["f1"] >= local_min_f1
# #     )

# #     enough_target_coverage = overlap["recall"] >= local_min_recall

# #     no_insertions = insertion_count <= local_max_insertions_abs

# #     # Kept as an extra safety/debug check. With no_insertions=True, this should
# #     # usually also be true, but this catches unordered/set-level extra words too.
# #     not_too_many_extra_words = (
# #         len(extra_tokens) <= local_max_extra_tokens_abs
# #         and extra_token_ratio <= local_max_extra_token_ratio
# #     )

# #     non_insertion_edit_distance_ok = (
# #         non_insertion_edits <= local_max_non_insertion_edits_abs
# #         or non_insertion_edits_ratio <= max_non_insertion_edits_ratio
# #     )

# #     accept = (
# #         high_text_match
# #         and enough_target_coverage
# #         and no_insertions
# #         and not_too_many_extra_words
# #         and non_insertion_edit_distance_ok
# #         and not has_laughter_marker
# #     )

# #     if accept:
# #         reason = "full_utterance_high_match_no_excess_extra_words"
# #     elif has_laughter_marker:
# #         reason = "full_utterance_laughter_marker_detected"
# #     elif not no_insertions:
# #         reason = "full_utterance_has_inserted_tokens"
# #     elif not not_too_many_extra_words:
# #         reason = "full_utterance_too_many_extra_words"
# #     elif not enough_target_coverage:
# #         reason = "full_utterance_low_recall"
# #     elif not non_insertion_edit_distance_ok:
# #         reason = "full_utterance_high_non_insertion_edit_distance"
# #     else:
# #         reason = "full_utterance_low_match"

# #     return {
# #         "accept": bool(accept),
# #         "full_asr_text": full_asr_text,
# #         "similarity": sim,
# #         "precision": overlap["precision"],
# #         "recall": overlap["recall"],
# #         "f1": overlap["f1"],
# #         "matched_tokens": overlap["matched_tokens"],
# #         "target_tokens": target_tokens,
# #         "asr_tokens": asr_tokens,
# #         "extra_tokens": extra_tokens,
# #         "missing_tokens": missing_tokens,
# #         "extra_token_ratio": round(extra_token_ratio, 4),
# #         "token_edit_distance": edit_dist,
# #         "token_edit_distance_ratio": round(edit_dist_ratio, 4),
# #         "token_substitutions": edit_counts["substitutions"],
# #         "token_deletions": edit_counts["deletions"],
# #         "token_insertions": edit_counts["insertions"],
# #         "token_non_insertion_edits": edit_counts["non_insertion_edits"],
# #         "token_non_insertion_edits_ratio": round(non_insertion_edits_ratio, 4),
# #         "has_laughter_marker": bool(has_laughter_marker),
# #         "reason": reason,
# #     }


# # # =========================
# # # MELD metadata parsing
# # # =========================

# # def read_meld_csv(csv_path: Path, split_name: str):
# #     df = pd.read_csv(csv_path)
# #     df.columns = [str(c).strip() for c in df.columns]

# #     def pick_col(candidates, required=True):
# #         for c in candidates:
# #             if c in df.columns:
# #                 return c
# #         if required:
# #             raise ValueError(f"Missing required MELD column. Tried: {candidates}")
# #         return None

# #     dialogue_col = pick_col(["Dialogue_ID", "Old_Dialogue_ID"])
# #     utterance_id_col = pick_col(["Utterance_ID", "Old_Utterance_ID"])
# #     speaker_col = pick_col(["Speaker", "Actor", "Actor_Name", "Speaker_Name"])
# #     utterance_col = pick_col(["Utterance", "Text"], required=False)
# #     emotion_col = pick_col(["Emotion"], required=False)
# #     sentiment_col = pick_col(["Sentiment"], required=False)
# #     season_col = pick_col(["Season"], required=False)
# #     episode_col = pick_col(["Episode"], required=False)

# #     items = []
# #     for idx, row in df.iterrows():
# #         emotion = row[emotion_col] if emotion_col is not None else None
# #         speaker = row[speaker_col]
# #         utterance_text = row[utterance_col] if utterance_col is not None else ""

# #         items.append({
# #             "split": split_name,
# #             "row_index": int(idx),
# #             "dialogue_id": int(row[dialogue_col]),
# #             "utterance_id": int(row[utterance_id_col]),
# #             "speaker_name": normalize_name(speaker),
# #             "utterance": "" if pd.isna(utterance_text) else str(utterance_text).strip(),
# #             "emotion": None if emotion_col is None or pd.isna(emotion) else str(emotion).strip(),
# #             "sentiment": None if sentiment_col is None or pd.isna(row[sentiment_col]) else str(row[sentiment_col]).strip(),
# #             "season": None if season_col is None or pd.isna(row[season_col]) else int(row[season_col]),
# #             "episode": None if episode_col is None or pd.isna(row[episode_col]) else int(row[episode_col]),
# #             "source_csv": str(csv_path),
# #         })

# #     return items


# # def collect_meld_items(meld_csv_root: Path):
# #     split_files = [
# #         ("train", meld_csv_root / "train_sent_emo.csv"),
# #         ("dev", meld_csv_root / "dev_sent_emo.csv"),
# #         ("test", meld_csv_root / "test_sent_emo.csv"),
# #     ]

# #     all_items = []
# #     for split_name, csv_path in split_files:
# #         if not csv_path.exists():
# #             print(f"[WARN] Missing MELD CSV: {csv_path}")
# #             continue
# #         all_items.extend(read_meld_csv(csv_path, split_name))

# #     return all_items


# # # =========================
# # # MELD media lookup
# # # =========================

# # def build_media_stem_index(media_root: Path):
# #     exts = {".wav", ".mp3", ".flac", ".m4a", ".mp4", ".avi", ".mov", ".mkv"}
# #     index = defaultdict(list)

# #     for p in media_root.rglob("*"):
# #         if p.is_file() and p.suffix.lower() in exts:
# #             index[p.stem.lower()].append(p)

# #     return dict(index)


# # def find_meld_media_path(item, media_index):
# #     d = item["dialogue_id"]
# #     u = item["utterance_id"]

# #     candidate_stems = [
# #         f"dia{d}_utt{u}",
# #         f"dia{d}_utt{u:04d}",
# #         f"dialogue_{d}_utt_{u}",
# #         f"dialogue{d}_utt{u}",
# #         f"{d}_{u}",
# #     ]

# #     for stem in candidate_stems:
# #         paths = media_index.get(stem.lower(), [])
# #         if paths:
# #             paths = sorted(
# #                 paths,
# #                 key=lambda p: (
# #                     p.suffix.lower() not in {".wav", ".flac", ".mp3", ".m4a"},
# #                     str(p),
# #                 ),
# #             )
# #             return paths[0]

# #     return None


# # # =========================
# # # Audio extraction / loading
# # # =========================

# # def extract_audio_to_wav(
# #     source_media: Path,
# #     out_wav: Path,
# #     sr: int = 16000,
# #     overwrite: bool = False,
# # ):
# #     out_wav.parent.mkdir(parents=True, exist_ok=True)

# #     if out_wav.exists() and not overwrite:
# #         return True

# #     cmd = [
# #         "ffmpeg", "-y",
# #         "-i", str(source_media),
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
# #     threshold: float = 0.35,
# #     min_speech_duration_ms: int = 120,
# #     speech_pad_ms: int = 60,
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
# # # rVAD debug chunks (not used by the pipeline)
# # # =========================

# # def load_rvad_debug_detector():
# #     """
# #     Load rVADfast for debug-only VAD chunk export.

# #     The main pipeline still uses Silero timestamps. rVAD is used only to save
# #     side-by-side chunks so you can listen to what rVAD would have selected.
# #     Install if needed:
# #         pip install rVADfast audiofile
# #     """
# #     try:
# #         from rVADfast import rVADfast
# #         return rVADfast()
# #     except Exception as ex:
# #         print(f"[WARN] Could not load rVADfast. rVAD debug chunks will be skipped: {ex}")
# #         return None


# # def _merge_and_filter_vad_intervals(intervals, audio_duration, min_speech_sec=0.06, merge_gap_sec=0.08, pad_sec=0.0):
# #     cleaned = []
# #     for seg in intervals:
# #         start = max(0.0, safe_float(seg.get("start"), 0.0) - pad_sec)
# #         end = min(audio_duration, safe_float(seg.get("end"), 0.0) + pad_sec)
# #         if end <= start:
# #             continue
# #         if end - start < min_speech_sec:
# #             continue
# #         cleaned.append({"start": round(start, 3), "end": round(end, 3)})
# #     return merge_intervals(cleaned, gap_sec=merge_gap_sec)


# # def get_speech_timestamps_rvad_debug(
# #     y_full: np.ndarray,
# #     sr: int,
# #     rvad_detector,
# #     min_speech_duration_ms: int = 60,
# #     merge_gap_ms: int = 80,
# #     speech_pad_ms: int = 0,
# # ):
# #     """
# #     Return rVAD timestamps in the same format as Silero:
# #         [{"start": seconds, "end": seconds}, ...]

# #     This function is intentionally debug-only. Its output is not used for
# #     filtering, selection, trimming, or final audio creation.
# #     """
# #     if rvad_detector is None:
# #         return []

# #     audio_duration = len(y_full) / sr
# #     if audio_duration <= 0:
# #         return []

# #     try:
# #         out = rvad_detector(y_full.astype(np.float32), sr)
# #     except TypeError:
# #         out = rvad_detector(y_full.astype(np.float32), sampling_rate=sr)
# #     except Exception as ex:
# #         print(f"[WARN] rVAD failed: {ex}")
# #         return []

# #     intervals = []

# #     # Common rVADfast style: (vad_labels, vad_timestamps), where timestamps
# #     # may already contain start/end pairs.
# #     if isinstance(out, tuple) and len(out) >= 2:
# #         labels, timestamps = out[0], out[1]

# #         # Case A: timestamps are already intervals.
# #         try:
# #             for t in timestamps:
# #                 if isinstance(t, dict) and "start" in t and "end" in t:
# #                     intervals.append({"start": float(t["start"]), "end": float(t["end"])})
# #                 elif isinstance(t, (list, tuple, np.ndarray)) and len(t) >= 2:
# #                     intervals.append({"start": float(t[0]), "end": float(t[1])})
# #         except Exception:
# #             intervals = []

# #         # Case B: labels are frame-level labels and timestamps are frame times.
# #         if not intervals:
# #             labels = np.asarray(labels).astype(int).reshape(-1)
# #             timestamps = np.asarray(timestamps).reshape(-1)
# #             if len(labels) == len(timestamps) and len(labels) > 0:
# #                 in_speech = False
# #                 start = None
# #                 for lab, ts in zip(labels, timestamps):
# #                     ts = float(ts)
# #                     if lab == 1 and not in_speech:
# #                         start = ts
# #                         in_speech = True
# #                     elif lab == 0 and in_speech:
# #                         intervals.append({"start": float(start), "end": ts})
# #                         in_speech = False
# #                 if in_speech and start is not None:
# #                     intervals.append({"start": float(start), "end": audio_duration})

# #     # Some wrappers may return only intervals.
# #     elif isinstance(out, (list, tuple)):
# #         for t in out:
# #             if isinstance(t, dict) and "start" in t and "end" in t:
# #                 intervals.append({"start": float(t["start"]), "end": float(t["end"])})
# #             elif isinstance(t, (list, tuple, np.ndarray)) and len(t) >= 2:
# #                 intervals.append({"start": float(t[0]), "end": float(t[1])})

# #     return _merge_and_filter_vad_intervals(
# #         intervals=intervals,
# #         audio_duration=audio_duration,
# #         min_speech_sec=min_speech_duration_ms / 1000.0,
# #         merge_gap_sec=merge_gap_ms / 1000.0,
# #         pad_sec=speech_pad_ms / 1000.0,
# #     )


# # def save_vad_debug_chunks(
# #     y_full: np.ndarray,
# #     sr: int,
# #     intervals,
# #     out_dir: Path,
# #     sample_id: str,
# #     vad_name: str,
# # ):
# #     """
# #     Save all VAD chunks for listening/debugging.
# #     This does not affect the pipeline decisions.
# #     """
# #     out_dir.mkdir(parents=True, exist_ok=True)
# #     saved = []

# #     for i, seg in enumerate(intervals):
# #         start = safe_float(seg.get("start"), 0.0)
# #         end = safe_float(seg.get("end"), 0.0)
# #         s = max(0, int(round(start * sr)))
# #         e = min(len(y_full), int(round(end * sr)))
# #         if e <= s:
# #             continue

# #         chunk = y_full[s:e].astype(np.float32)
# #         path = out_dir / f"{sample_id}_{vad_name}_chunk{i:03d}_{start:.3f}_{end:.3f}.wav"
# #         write_wav(path, chunk, sr)
# #         saved.append({
# #             "chunk_idx": i,
# #             "vad_name": vad_name,
# #             "audio_path": str(path),
# #             "start": round(start, 3),
# #             "end": round(end, 3),
# #             "duration": round((e - s) / sr, 3),
# #         })

# #     return saved


# # # =========================
# # # Whisper / WhisperX
# # # =========================

# # def load_whisper_asr(
# #     model_name: str = "large-v3",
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
# #             temperature=0.0,
# #             condition_on_previous_text=False,
# #             word_timestamps=False,
# #             no_speech_threshold=0.60,
# #             logprob_threshold=-1.0,
# #             compression_ratio_threshold=2.4,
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

# #     try:
# #         asr_result = asr_model.transcribe(audio, batch_size=1)
# #     except Exception as e:
# #         print(f"[WARN] WhisperX ASR failed: {e}")
# #         return None

# #     language = "en"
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
# # # Chunk selection
# # # =========================

# # def apply_asymmetric_padding_to_interval(
# #     start_sec: float,
# #     end_sec: float,
# #     audio_duration: float,
# #     left_pad_sec: float = 0.06,
# #     right_pad_sec: float = 0.02,
# # ):
# #     """
# #     Add more padding before the selected speech chunk than after it.

# #     Motivation:
# #     - keep word onsets and emotional lead-in breaths
# #     - avoid keeping long laughter/noise tails caused by VAD right padding
# #     """
# #     start_sec = safe_float(start_sec, 0.0)
# #     end_sec = safe_float(end_sec, 0.0)
# #     audio_duration = max(0.0, safe_float(audio_duration, 0.0))

# #     start = max(0.0, start_sec - left_pad_sec)
# #     end = min(audio_duration, end_sec + right_pad_sec)

# #     if end <= start:
# #         return None

# #     return {
# #         "start": round(start, 3),
# #         "end": round(end, 3),
# #         "left_pad_sec": round(left_pad_sec, 3),
# #         "right_pad_sec": round(right_pad_sec, 3),
# #     }


# # def score_audio_interval_against_target(
# #     y_full: np.ndarray,
# #     sr: int,
# #     start_sec: float,
# #     end_sec: float,
# #     utterance_text: str,
# #     whisper_model,
# #     language: str = "en",
# # ):
# #     """
# #     Transcribe an interval with Whisper and score it against the gold utterance.

# #     This is used after a chunk is already selected to decide whether boundary
# #     trimming helped or hurt. It explicitly tracks inserted/extra tokens because
# #     those usually indicate non-target speech around the head/tail.
# #     """
# #     start_sec = safe_float(start_sec, 0.0)
# #     end_sec = safe_float(end_sec, 0.0)

# #     s = max(0, int(round(start_sec * sr)))
# #     e = min(len(y_full), int(round(end_sec * sr)))

# #     if e <= s:
# #         return {
# #             "asr_text": "",
# #             "similarity": 0.0,
# #             "precision": 0.0,
# #             "recall": 0.0,
# #             "f1": 0.0,
# #             "matched_tokens": [],
# #             "target_tokens": tokenize_text(utterance_text),
# #             "asr_tokens": [],
# #             "extra_tokens": [],
# #             "missing_tokens": tokenize_text(utterance_text),
# #             "token_edit_distance": 999,
# #             "token_substitutions": 999,
# #             "token_deletions": 999,
# #             "token_insertions": 999,
# #             "token_non_insertion_edits": 999,
# #             "has_laughter_marker": False,
# #             "contamination_score": 999,
# #             "interval_start": round(start_sec, 3),
# #             "interval_end": round(end_sec, 3),
# #             "duration": 0.0,
# #             "valid_audio": False,
# #         }

# #     interval_y = y_full[s:e]
# #     asr_text, _ = transcribe_chunk_array_with_whisper(
# #         interval_y,
# #         sr=sr,
# #         whisper_model=whisper_model,
# #         language=language,
# #     )

# #     target_tokens = tokenize_text(utterance_text)
# #     asr_tokens = tokenize_text(asr_text)

# #     overlap = token_overlap_stats(asr_text, utterance_text)
# #     sim = sequence_similarity(asr_text, utterance_text)

# #     target_set = set(target_tokens)
# #     asr_set = set(asr_tokens)

# #     extra_tokens = [t for t in asr_tokens if t not in target_set]
# #     missing_tokens = [t for t in target_tokens if t not in asr_set]

# #     edit_counts = token_edit_operation_counts(target_tokens, asr_tokens)
# #     has_laughter_marker = contains_laughter_marker(asr_text)

# #     # Insertions are counted twice because repeated/inserted words are more
# #     # dangerous than set-level extra tokens for this cleaning task.
# #     contamination_score = (
# #         len(extra_tokens)
# #         + 2 * edit_counts["insertions"]
# #         + (3 if has_laughter_marker else 0)
# #     )

# #     return {
# #         "asr_text": asr_text,
# #         "similarity": sim,
# #         "precision": overlap["precision"],
# #         "recall": overlap["recall"],
# #         "f1": overlap["f1"],
# #         "matched_tokens": overlap["matched_tokens"],
# #         "target_tokens": target_tokens,
# #         "asr_tokens": asr_tokens,
# #         "extra_tokens": extra_tokens,
# #         "missing_tokens": missing_tokens,
# #         "token_edit_distance": edit_counts["edit_distance"],
# #         "token_substitutions": edit_counts["substitutions"],
# #         "token_deletions": edit_counts["deletions"],
# #         "token_insertions": edit_counts["insertions"],
# #         "token_non_insertion_edits": edit_counts["non_insertion_edits"],
# #         "has_laughter_marker": bool(has_laughter_marker),
# #         "contamination_score": int(contamination_score),
# #         "interval_start": round(start_sec, 3),
# #         "interval_end": round(end_sec, 3),
# #         "duration": round((e - s) / sr, 3),
# #         "valid_audio": True,
# #     }


# # def score_needs_boundary_trim(score: dict):
# #     """
# #     Decide whether an interval is worth trying to trim at the head/tail.
# #     """
# #     return (
# #         len(score.get("extra_tokens", [])) > 0
# #         or safe_float(score.get("token_insertions", 0), 0) > 0
# #         or bool(score.get("has_laughter_marker", False))
# #     )


# # def boundary_trim_is_safe_and_better(
# #     original_score: dict,
# #     candidate_score: dict,
# #     trim_min_recall: float = 0.50,
# #     trim_min_similarity: float = 0.60,
# #     trim_recall_drop_tolerance: float = 0.10,
# #     trim_similarity_drop_tolerance: float = 0.10,
# #     trim_f1_drop_tolerance: float = 0.15,
# # ):
# #     """
# #     Accept a proposed head/tail trim only if it reduces contamination without
# #     substantially hurting target-utterance coverage.

# #     This protects against cutting normal speech endings/beginnings.
# #     """
# #     if not candidate_score.get("valid_audio", False):
# #         return False

# #     original_contamination = safe_float(original_score.get("contamination_score", 0), 0)
# #     candidate_contamination = safe_float(candidate_score.get("contamination_score", 0), 0)

# #     fewer_extra_or_inserted_words = candidate_contamination < original_contamination
# #     removes_laughter = (
# #         bool(original_score.get("has_laughter_marker", False))
# #         and not bool(candidate_score.get("has_laughter_marker", False))
# #     )

# #     recall_drop = safe_float(original_score.get("recall", 0.0), 0.0) - safe_float(candidate_score.get("recall", 0.0), 0.0)
# #     similarity_drop = safe_float(original_score.get("similarity", 0.0), 0.0) - safe_float(candidate_score.get("similarity", 0.0), 0.0)
# #     f1_drop = safe_float(original_score.get("f1", 0.0), 0.0) - safe_float(candidate_score.get("f1", 0.0), 0.0)

# #     target_recall_floor = max(
# #         trim_min_recall,
# #         safe_float(original_score.get("recall", 0.0), 0.0) - trim_recall_drop_tolerance,
# #     )
# #     target_similarity_floor = max(
# #         trim_min_similarity,
# #         safe_float(original_score.get("similarity", 0.0), 0.0) - trim_similarity_drop_tolerance,
# #     )

# #     target_still_ok = (
# #         safe_float(candidate_score.get("recall", 0.0), 0.0) >= target_recall_floor
# #         and safe_float(candidate_score.get("similarity", 0.0), 0.0) >= target_similarity_floor
# #         and recall_drop <= trim_recall_drop_tolerance
# #         and similarity_drop <= trim_similarity_drop_tolerance
# #         and f1_drop <= trim_f1_drop_tolerance
# #     )

# #     return bool(target_still_ok and (fewer_extra_or_inserted_words or removes_laughter))


# # def maybe_trim_chunk_boundaries_with_whisper(
# #     y_full: np.ndarray,
# #     sr: int,
# #     start_sec: float,
# #     end_sec: float,
# #     utterance_text: str,
# #     whisper_model,
# #     language: str = "en",
# #     enable_head_trim: bool = True,
# #     enable_tail_trim: bool = True,
# #     head_trim_sec: float = 0.30,
# #     tail_trim_sec: float = 0.30,
# #     min_remaining_sec: float = 0.20,
# #     trim_min_recall: float = 0.50,
# #     trim_min_similarity: float = 0.60,
# #     trim_recall_drop_tolerance: float = 0.10,
# #     trim_similarity_drop_tolerance: float = 0.10,
# #     trim_f1_drop_tolerance: float = 0.15,
# # ):
# #     """
# #     One-pass boundary repair for selected chunks.

# #     It can trim the head if Whisper detects an inserted/extra word at the start,
# #     or trim the tail if Whisper detects extra words/laughter at the end. Because
# #     Whisper does not tell us where the extra word is, both candidates are tried
# #     independently and only the best safe improvement is accepted.

# #     Important: this does NOT repeatedly trim. It tries one head candidate and
# #     one tail candidate, then picks the safest/best candidate.
# #     """
# #     start_sec = safe_float(start_sec, 0.0)
# #     end_sec = safe_float(end_sec, 0.0)

# #     debug = {
# #         "enabled": bool(enable_head_trim or enable_tail_trim),
# #         "input_start": round(start_sec, 3),
# #         "input_end": round(end_sec, 3),
# #         "head_trim_sec": round(head_trim_sec, 3),
# #         "tail_trim_sec": round(tail_trim_sec, 3),
# #         "trim_attempted": False,
# #         "trim_accepted": False,
# #         "accepted_trim_type": None,
# #         "original_score": None,
# #         "head_candidate_score": None,
# #         "tail_candidate_score": None,
# #         "reason": "not_checked",
# #     }

# #     if end_sec <= start_sec or (end_sec - start_sec) < min_remaining_sec:
# #         debug["reason"] = "interval_too_short_or_invalid"
# #         return start_sec, end_sec, debug

# #     original_score = score_audio_interval_against_target(
# #         y_full=y_full,
# #         sr=sr,
# #         start_sec=start_sec,
# #         end_sec=end_sec,
# #         utterance_text=utterance_text,
# #         whisper_model=whisper_model,
# #         language=language,
# #     )
# #     debug["original_score"] = original_score

# #     if not score_needs_boundary_trim(original_score):
# #         debug["reason"] = "no_extra_inserted_or_laughter_tokens"
# #         return start_sec, end_sec, debug

# #     debug["trim_attempted"] = True

# #     candidates = []

# #     if enable_head_trim:
# #         candidate_start = min(end_sec - min_remaining_sec, start_sec + head_trim_sec)
# #         candidate_start = max(start_sec, candidate_start)
# #         if end_sec - candidate_start >= min_remaining_sec and candidate_start > start_sec:
# #             head_score = score_audio_interval_against_target(
# #                 y_full=y_full,
# #                 sr=sr,
# #                 start_sec=candidate_start,
# #                 end_sec=end_sec,
# #                 utterance_text=utterance_text,
# #                 whisper_model=whisper_model,
# #                 language=language,
# #             )
# #             debug["head_candidate_score"] = head_score
# #             if boundary_trim_is_safe_and_better(
# #                 original_score=original_score,
# #                 candidate_score=head_score,
# #                 trim_min_recall=trim_min_recall,
# #                 trim_min_similarity=trim_min_similarity,
# #                 trim_recall_drop_tolerance=trim_recall_drop_tolerance,
# #                 trim_similarity_drop_tolerance=trim_similarity_drop_tolerance,
# #                 trim_f1_drop_tolerance=trim_f1_drop_tolerance,
# #             ):
# #                 candidates.append({
# #                     "trim_type": "head",
# #                     "start": candidate_start,
# #                     "end": end_sec,
# #                     "score": head_score,
# #                 })

# #     if enable_tail_trim:
# #         candidate_end = max(start_sec + min_remaining_sec, end_sec - tail_trim_sec)
# #         candidate_end = min(end_sec, candidate_end)
# #         if candidate_end - start_sec >= min_remaining_sec and candidate_end < end_sec:
# #             tail_score = score_audio_interval_against_target(
# #                 y_full=y_full,
# #                 sr=sr,
# #                 start_sec=start_sec,
# #                 end_sec=candidate_end,
# #                 utterance_text=utterance_text,
# #                 whisper_model=whisper_model,
# #                 language=language,
# #             )
# #             debug["tail_candidate_score"] = tail_score
# #             if boundary_trim_is_safe_and_better(
# #                 original_score=original_score,
# #                 candidate_score=tail_score,
# #                 trim_min_recall=trim_min_recall,
# #                 trim_min_similarity=trim_min_similarity,
# #                 trim_recall_drop_tolerance=trim_recall_drop_tolerance,
# #                 trim_similarity_drop_tolerance=trim_similarity_drop_tolerance,
# #                 trim_f1_drop_tolerance=trim_f1_drop_tolerance,
# #             ):
# #                 candidates.append({
# #                     "trim_type": "tail",
# #                     "start": start_sec,
# #                     "end": candidate_end,
# #                     "score": tail_score,
# #                 })

# #     if not candidates:
# #         debug["reason"] = "no_safe_better_boundary_trim"
# #         return start_sec, end_sec, debug

# #     # Pick the candidate with the lowest contamination. Tie-break by higher
# #     # recall, then higher similarity.
# #     candidates = sorted(
# #         candidates,
# #         key=lambda c: (
# #             safe_float(c["score"].get("contamination_score", 999), 999),
# #             -safe_float(c["score"].get("recall", 0.0), 0.0),
# #             -safe_float(c["score"].get("similarity", 0.0), 0.0),
# #         ),
# #     )
# #     best = candidates[0]

# #     debug["trim_accepted"] = True
# #     debug["accepted_trim_type"] = best["trim_type"]
# #     debug["output_start"] = round(best["start"], 3)
# #     debug["output_end"] = round(best["end"], 3)
# #     debug["trimmed_head_sec"] = round(best["start"] - start_sec, 3)
# #     debug["trimmed_tail_sec"] = round(end_sec - best["end"], 3)
# #     debug["accepted_score"] = best["score"]
# #     debug["reason"] = "accepted_safe_better_boundary_trim"

# #     return round(best["start"], 3), round(best["end"], 3), debug


# # def select_target_chunks(
# #     y_full: np.ndarray,
# #     sr: int,
# #     speech_timestamps_original,
# #     utterance_text: str,
# #     whisper_model,
# #     min_chunk_sec: float = 0.20,
# #     min_chunk_precision: float = 0.55,
# #     min_chunk_recall: float = 0.25,
# #     min_chunk_substring_similarity: float = 0.70,

# #     # post-selection interval shaping
# #     use_asymmetric_padding: bool = True,
# #     selected_left_pad_sec: float = 0.06,
# #     selected_right_pad_sec: float = 0.02,

# #     # one-pass Whisper-validated boundary repair
# #     enable_whisper_boundary_trim: bool = True,
# #     enable_head_trim: bool = True,
# #     enable_tail_trim: bool = True,
# #     head_trim_sec: float = 0.30,
# #     tail_trim_sec: float = 0.30,
# #     trim_min_recall: float = 0.50,
# #     trim_min_similarity: float = 0.60,
# #     trim_recall_drop_tolerance: float = 0.10,
# #     trim_similarity_drop_tolerance: float = 0.10,
# #     trim_f1_drop_tolerance: float = 0.15,
# # ):
# #     selected = []
# #     rejected = []
# #     chunk_debug = []
# #     audio_duration = len(y_full) / sr

# #     for seg in speech_timestamps_original:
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
# #                 "post_selection_interval_debug": None,
# #                 "boundary_trim_debug": None,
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

# #         target_tokens = overlap["target_tokens"]
# #         short_utterance_debug = None

# #         if len(target_tokens) <= 3:
# #             sim = sequence_similarity(chunk_text, utterance_text)
# #             edit_counts = token_edit_operation_counts(target_tokens, overlap["chunk_tokens"])
# #             target_set = set(target_tokens)
# #             extra_tokens = [t for t in overlap["chunk_tokens"] if t not in target_set]

# #             keep = (
# #                 (
# #                     len(overlap["matched_tokens"]) >= 1
# #                     and overlap["precision"] >= 0.70
# #                 )
# #                 or sim >= 0.78
# #             ) and (
# #                 edit_counts["insertions"] <= 1
# #                 and len(extra_tokens) <= 1
# #             )

# #             short_utterance_debug = {
# #                 "similarity": sim,
# #                 "edit_counts": edit_counts,
# #                 "extra_tokens": extra_tokens,
# #                 "reason": "short_utterance_relaxed_precision_similarity_with_insertion_guard",
# #             }
# #         else:
# #             keep = (
# #                 (
# #                     overlap["precision"] >= min_chunk_precision
# #                     and overlap["recall"] >= min_chunk_recall
# #                 )
# #                 or substring["best_similarity"] >= min_chunk_substring_similarity
# #             )

# #         final_start = start
# #         final_end = end
# #         post_selection_interval_debug = None
# #         boundary_trim_debug = None
# #         final_score = None

# #         if keep:
# #             if use_asymmetric_padding:
# #                 padded = apply_asymmetric_padding_to_interval(
# #                     start_sec=start,
# #                     end_sec=end,
# #                     audio_duration=audio_duration,
# #                     left_pad_sec=selected_left_pad_sec,
# #                     right_pad_sec=selected_right_pad_sec,
# #                 )
# #                 if padded is None:
# #                     keep = False
# #                     post_selection_interval_debug = {
# #                         "use_asymmetric_padding": True,
# #                         "reason": "asymmetric_padding_created_invalid_interval",
# #                     }
# #                 else:
# #                     final_start = padded["start"]
# #                     final_end = padded["end"]
# #                     post_selection_interval_debug = {
# #                         "use_asymmetric_padding": True,
# #                         "original_start": round(start, 3),
# #                         "original_end": round(end, 3),
# #                         "padded_start": round(final_start, 3),
# #                         "padded_end": round(final_end, 3),
# #                         "selected_left_pad_sec": round(selected_left_pad_sec, 3),
# #                         "selected_right_pad_sec": round(selected_right_pad_sec, 3),
# #                     }
# #             else:
# #                 post_selection_interval_debug = {
# #                     "use_asymmetric_padding": False,
# #                     "original_start": round(start, 3),
# #                     "original_end": round(end, 3),
# #                 }

# #         if keep and enable_whisper_boundary_trim:
# #             final_start, final_end, boundary_trim_debug = maybe_trim_chunk_boundaries_with_whisper(
# #                 y_full=y_full,
# #                 sr=sr,
# #                 start_sec=final_start,
# #                 end_sec=final_end,
# #                 utterance_text=utterance_text,
# #                 whisper_model=whisper_model,
# #                 language="en",
# #                 enable_head_trim=enable_head_trim,
# #                 enable_tail_trim=enable_tail_trim,
# #                 head_trim_sec=head_trim_sec,
# #                 tail_trim_sec=tail_trim_sec,
# #                 min_remaining_sec=min_chunk_sec,
# #                 trim_min_recall=trim_min_recall,
# #                 trim_min_similarity=trim_min_similarity,
# #                 trim_recall_drop_tolerance=trim_recall_drop_tolerance,
# #                 trim_similarity_drop_tolerance=trim_similarity_drop_tolerance,
# #                 trim_f1_drop_tolerance=trim_f1_drop_tolerance,
# #             )
# #             final_score = (
# #                 boundary_trim_debug.get("accepted_score")
# #                 if boundary_trim_debug and boundary_trim_debug.get("trim_accepted")
# #                 else boundary_trim_debug.get("original_score") if boundary_trim_debug else None
# #             )
# #         elif keep:
# #             final_score = score_audio_interval_against_target(
# #                 y_full=y_full,
# #                 sr=sr,
# #                 start_sec=final_start,
# #                 end_sec=final_end,
# #                 utterance_text=utterance_text,
# #                 whisper_model=whisper_model,
# #                 language="en",
# #             )

# #         if keep and final_end <= final_start:
# #             keep = False

# #         rec = {
# #             "start": round(start, 3),
# #             "end": round(end, 3),
# #             "duration": round(dur, 3),
# #             "asr_text": chunk_text,
# #             "label": "keep" if keep else "reject",
# #             "reason": "recall_aware_text_match" if keep else "low_recall_or_low_text_match",
# #             "precision": overlap["precision"],
# #             "recall": overlap["recall"],
# #             "f1": overlap["f1"],
# #             "substring_similarity": substring["best_similarity"],
# #             "best_substring": substring["best_substring"],
# #             "matched_tokens": overlap["matched_tokens"],
# #             "short_utterance_debug": short_utterance_debug,
# #             "post_selection_interval_debug": post_selection_interval_debug,
# #             "boundary_trim_debug": boundary_trim_debug,
# #             "final_selected_start": round(final_start, 3) if keep else None,
# #             "final_selected_end": round(final_end, 3) if keep else None,
# #             "final_selected_asr_text": final_score.get("asr_text", "") if final_score else None,
# #             "final_selected_precision": final_score.get("precision") if final_score else None,
# #             "final_selected_recall": final_score.get("recall") if final_score else None,
# #             "final_selected_f1": final_score.get("f1") if final_score else None,
# #             "final_selected_similarity": final_score.get("similarity") if final_score else None,
# #             "final_selected_extra_tokens": final_score.get("extra_tokens", []) if final_score else [],
# #             "final_selected_insertions": final_score.get("token_insertions") if final_score else None,
# #             "final_selected_has_laughter_marker": final_score.get("has_laughter_marker") if final_score else None,
# #         }
# #         chunk_debug.append(rec)

# #         if keep:
# #             selected.append({
# #                 "start": round(final_start, 3),
# #                 "end": round(final_end, 3),
# #             })
# #         else:
# #             rejected.append({
# #                 "start": round(start, 3),
# #                 "end": round(end, 3),
# #             })

# #     return selected, rejected, chunk_debug


# # # =========================
# # # Pause/laughter acoustic classification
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


# # def classify_pause_or_laughter_acoustically(
# #     y_full: np.ndarray,
# #     sr: int,
# #     start_sec: float,
# #     end_sec: float,

# #     silence_rms_db: float = -45.0,
# #     silence_peak_db: float = -35.0,

# #     sigh_rms_db: float = -32.0,
# #     sigh_peak_db: float = -22.0,

# #     active_rms_db: float = -30.0,
# #     active_peak_db: float = -18.0,
# #     active_frame_std_db: float = 5.0,
# #     active_frame_range_db: float = 14.0,
# #     active_voiced_ratio: float = 0.30,
# # ):
# #     feats = extract_interval_acoustic_features(
# #         y_full=y_full,
# #         sr=sr,
# #         start_sec=start_sec,
# #         end_sec=end_sec,
# #     )

# #     rms_db = feats["rms_db"]
# #     peak_db = feats["peak_db"]
# #     frame_std = feats["frame_rms_std_db"]
# #     frame_range = feats["frame_rms_range_db"]
# #     voiced_ratio = feats["voiced_ratio"]
# #     duration = feats["duration"]

# #     if duration <= 0:
# #         label = "empty"
# #         keep = True
# #         reason = "empty_interval"

# #     elif rms_db <= silence_rms_db and peak_db <= silence_peak_db:
# #         label = "silence"
# #         keep = True
# #         reason = "very_low_energy"

# #     elif rms_db <= sigh_rms_db and peak_db <= sigh_peak_db:
# #         label = "sigh_or_breath_like"
# #         keep = True
# #         reason = "low_energy_non_speech_like"

# #     elif (
# #         rms_db >= active_rms_db
# #         or peak_db >= active_peak_db
# #         or frame_std >= active_frame_std_db
# #         or frame_range >= active_frame_range_db
# #     ):
# #         label = "laughter_or_active_non_target"
# #         keep = False
# #         reason = "high_energy_or_bursty_interval"

# #     elif voiced_ratio >= active_voiced_ratio and rms_db > sigh_rms_db:
# #         label = "speech_or_voiced_non_target"
# #         keep = False
# #         reason = "voiced_and_not_low_energy"

# #     else:
# #         label = "uncertain_low_activity"
# #         keep = True
# #         reason = "conservative_keep"

# #     return {
# #         "start": round(start_sec, 3),
# #         "end": round(end_sec, 3),
# #         "duration": round(max(0.0, end_sec - start_sec), 3),
# #         "class": label,
# #         "keep_in_continuous_crop": keep,
# #         "reason": reason,
# #         "features": feats,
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


# # def has_suspicious_middle_laughter_or_activity(
# #     y_full: np.ndarray,
# #     sr: int,
# #     speech_timestamps_original,
# #     audio_duration: float,
# #     edge_ignore_sec: float = 0.12,
# #     min_middle_gap_sec: float = 0.15,
# #     min_suspicious_sec: float = 0.20,
# #     whisper_model=None,
# #     utterance_text: str | None = None,
# #     language: str = "en",
# # ):
# #     """
# #     Guard for the full-utterance shortcut.

# #     Whisper can ignore laughter/non-verbal activity and still match the gold
# #     transcript. This check rejects direct full-clip acceptance when there is a
# #     suspicious active middle interval.

# #     It checks two things:
# #     1. VAD gaps inside the full clip. If a gap is acoustically active/bursty,
# #        it is suspicious.
# #     2. VAD speech segments inside the full clip. If a segment is acoustically
# #        active but has empty/low-match ASR relative to the gold utterance, it is
# #        suspicious. This catches laughter that Silero treats as speech and
# #        Whisper ignores.

# #     This only affects the shortcut. If suspicious middle activity is found, the
# #     sample falls back to the normal VAD/chunk-selection/rebuild pipeline.
# #     """
# #     if audio_duration <= 0:
# #         return False, {
# #             "reason": "empty_audio",
# #             "suspicious_intervals": [],
# #             "classified_middle_intervals": [],
# #             "classified_middle_vad_segments": [],
# #         }

# #     span_start = min(edge_ignore_sec, audio_duration)
# #     span_end = max(span_start, audio_duration - edge_ignore_sec)

# #     if span_end <= span_start:
# #         return False, {
# #             "reason": "too_short_for_middle_check",
# #             "suspicious_intervals": [],
# #             "classified_middle_intervals": [],
# #             "classified_middle_vad_segments": [],
# #         }

# #     classified_gaps = []
# #     classified_vad_segments = []

# #     # ------------------------------------------------------------
# #     # 1) Check active VAD gaps.
# #     # ------------------------------------------------------------
# #     middle_gaps = find_vad_gaps_inside_span(
# #         speech_timestamps=speech_timestamps_original,
# #         span_start=span_start,
# #         span_end=span_end,
# #         min_gap_sec=min_middle_gap_sec,
# #     )

# #     for gap in middle_gaps:
# #         c = classify_pause_or_laughter_acoustically(
# #             y_full=y_full,
# #             sr=sr,
# #             start_sec=gap["start"],
# #             end_sec=gap["end"],
# #         )
# #         c["interval_kind"] = "middle_vad_gap"
# #         classified_gaps.append(c)

# #     suspicious_gaps = [
# #         c for c in classified_gaps
# #         if (
# #             not c["keep_in_continuous_crop"]
# #             and safe_float(c["duration"]) >= min_suspicious_sec
# #         )
# #     ]

# #     # ------------------------------------------------------------
# #     # 2) Check VAD speech segments that may actually be laughter.
# #     #    We only do this if a Whisper model and target text are available.
# #     # ------------------------------------------------------------
# #     suspicious_vad_segments = []

# #     if whisper_model is not None and utterance_text is not None:
# #         for seg in speech_timestamps_original:
# #             seg_start = max(span_start, safe_float(seg["start"], 0.0))
# #             seg_end = min(span_end, safe_float(seg["end"], 0.0))
# #             seg_dur = seg_end - seg_start

# #             if seg_dur < min_suspicious_sec:
# #                 continue

# #             s = max(0, int(round(seg_start * sr)))
# #             e = min(len(y_full), int(round(seg_end * sr)))
# #             if e <= s:
# #                 continue

# #             c = classify_pause_or_laughter_acoustically(
# #                 y_full=y_full,
# #                 sr=sr,
# #                 start_sec=seg_start,
# #                 end_sec=seg_end,
# #             )
# #             c["interval_kind"] = "middle_vad_speech_segment"

# #             chunk_text, _ = transcribe_chunk_array_with_whisper(
# #                 y_full[s:e],
# #                 sr=sr,
# #                 whisper_model=whisper_model,
# #                 language=language,
# #             )

# #             overlap = token_overlap_stats(chunk_text, utterance_text)
# #             substring = best_substring_similarity(chunk_text, utterance_text)
# #             has_laugh = contains_laughter_marker(chunk_text)

# #             # A normal target-speech chunk should have at least some match to
# #             # the gold utterance. Laughter often has empty ASR, laughter words,
# #             # or low match despite high/bursty acoustic activity.
# #             text_match_ok = (
# #                 overlap["precision"] >= 0.45
# #                 or overlap["recall"] >= 0.20
# #                 or substring["best_similarity"] >= 0.45
# #             )

# #             active_acoustically = not c["keep_in_continuous_crop"]
# #             empty_or_low_match = (not normalize_text(chunk_text)) or (not text_match_ok)

# #             suspicious = (
# #                 has_laugh
# #                 or (
# #                     active_acoustically
# #                     and empty_or_low_match
# #                     and seg_dur >= min_suspicious_sec
# #                 )
# #             )

# #             c.update({
# #                 "asr_text": chunk_text,
# #                 "precision": overlap["precision"],
# #                 "recall": overlap["recall"],
# #                 "f1": overlap["f1"],
# #                 "substring_similarity": substring["best_similarity"],
# #                 "best_substring": substring["best_substring"],
# #                 "matched_tokens": overlap["matched_tokens"],
# #                 "has_laughter_marker": bool(has_laugh),
# #                 "text_match_ok": bool(text_match_ok),
# #                 "active_acoustically": bool(active_acoustically),
# #                 "suspicious": bool(suspicious),
# #             })
# #             classified_vad_segments.append(c)

# #             if suspicious:
# #                 suspicious_vad_segments.append(c)

# #     suspicious_all = suspicious_gaps + suspicious_vad_segments

# #     if len(suspicious_all) > 0:
# #         return True, {
# #             "reason": "suspicious_active_middle_gap_or_vad_segment",
# #             "suspicious_intervals": suspicious_all,
# #             "classified_middle_intervals": classified_gaps,
# #             "classified_middle_vad_segments": classified_vad_segments,
# #             "edge_ignore_sec": edge_ignore_sec,
# #             "min_middle_gap_sec": min_middle_gap_sec,
# #             "min_suspicious_sec": min_suspicious_sec,
# #         }

# #     return False, {
# #         "reason": "no_suspicious_middle_activity",
# #         "suspicious_intervals": [],
# #         "classified_middle_intervals": classified_gaps,
# #         "classified_middle_vad_segments": classified_vad_segments,
# #         "edge_ignore_sec": edge_ignore_sec,
# #         "min_middle_gap_sec": min_middle_gap_sec,
# #         "min_suspicious_sec": min_suspicious_sec,
# #     }

# # def decide_meld_hybrid_cleaning_mode(
# #     y_full: np.ndarray,
# #     sr: int,
# #     selected_intervals,
# #     rejected_intervals,
# #     speech_timestamps_original,
# #     inner_remove_sec_threshold: float = 0.35,
# #     non_speech_min_gap_sec: float = 0.08,
# # ):
# #     if len(selected_intervals) == 0:
# #         return "skip", {
# #             "reason": "no_selected_intervals",
# #             "classified_inner_intervals": [],
# #         }

# #     selected_sorted = sorted(selected_intervals, key=lambda x: x["start"])
# #     span_start = safe_float(selected_sorted[0]["start"])
# #     span_end = safe_float(selected_sorted[-1]["end"])

# #     if span_end <= span_start:
# #         return "skip", {
# #             "reason": "invalid_selected_span",
# #             "classified_inner_intervals": [],
# #         }

# #     classified = []

# #     vad_gaps = find_vad_gaps_inside_span(
# #         speech_timestamps=speech_timestamps_original,
# #         span_start=span_start,
# #         span_end=span_end,
# #         min_gap_sec=non_speech_min_gap_sec,
# #     )

# #     for gap in vad_gaps:
# #         c = classify_pause_or_laughter_acoustically(
# #             y_full=y_full,
# #             sr=sr,
# #             start_sec=gap["start"],
# #             end_sec=gap["end"],
# #         )
# #         c["interval_kind"] = "vad_gap"
# #         classified.append(c)

# #     for rej in rejected_intervals:
# #         r_start = safe_float(rej["start"])
# #         r_end = safe_float(rej["end"])

# #         inter_start = max(r_start, span_start)
# #         inter_end = min(r_end, span_end)

# #         if inter_end <= inter_start:
# #             continue

# #         c = classify_pause_or_laughter_acoustically(
# #             y_full=y_full,
# #             sr=sr,
# #             start_sec=inter_start,
# #             end_sec=inter_end,
# #         )
# #         c["interval_kind"] = "rejected_vad"
# #         c["original_rejected_interval"] = {
# #             "start": round(r_start, 3),
# #             "end": round(r_end, 3),
# #         }
# #         classified.append(c)

# #     removable_middle = []
# #     keepable_middle = []

# #     for c in classified:
# #         dur = safe_float(c["duration"])

# #         if not c["keep_in_continuous_crop"] and dur >= inner_remove_sec_threshold:
# #             removable_middle.append(c)
# #         else:
# #             keepable_middle.append(c)

# #     if len(removable_middle) > 0:
# #         mode = "rebuild_chunks"
# #         reason = "long_active_non_target_region_inside_target_span"
# #     else:
# #         mode = "continuous_crop"
# #         reason = "only_silence_sigh_breath_or_short_uncertain_regions_inside_target_span"

# #     return mode, {
# #         "reason": reason,
# #         "target_span_start": round(span_start, 3),
# #         "target_span_end": round(span_end, 3),
# #         "inner_remove_sec_threshold": inner_remove_sec_threshold,
# #         "non_speech_min_gap_sec": non_speech_min_gap_sec,
# #         "classified_inner_intervals": sorted(classified, key=lambda x: x["start"]),
# #         "removable_middle_intervals": removable_middle,
# #         "keepable_middle_intervals": keepable_middle,
# #     }


# # # =========================
# # # Cleaning audio builders
# # # =========================

# # def crop_continuous_audio_from_selected_span(
# #     y_full: np.ndarray,
# #     sr: int,
# #     selected_intervals,
# #     out_wav_path: Path,
# #     left_pad_sec: float = 0.05,
# #     right_pad_sec: float = 0.08,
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
# #         "span_start_original_audio": round(span_start, 3),
# #         "span_end_original_audio": round(span_end, 3),
# #         "speech_timestamps_final": speech_timestamps_final,
# #         "selected_merged_source_intervals": merge_intervals(selected_intervals, gap_sec=0.01),
# #         "cleaning_mode": "continuous_crop",
# #     }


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
# #         "span_start_original_audio": round(merged_intervals[0]["start"], 3),
# #         "span_end_original_audio": round(merged_intervals[-1]["end"], 3),
# #         "speech_timestamps_final": final_timestamps,
# #         "selected_merged_source_intervals": merged_intervals,
# #         "cleaning_mode": "rebuild_chunks",
# #     }



# # def accept_full_utterance_audio(
# #     out_wav_path: Path,
# #     y_full: np.ndarray,
# #     sr: int,
# # ):
# #     """
# #     Accept the full original MELD utterance clip as the final training audio.
# #     Used only when full-clip Whisper matches the gold utterance strongly.
# #     """
# #     out_wav_path.parent.mkdir(parents=True, exist_ok=True)
# #     write_wav(out_wav_path, y_full, sr)

# #     duration = len(y_full) / sr

# #     return {
# #         "audio_path": str(out_wav_path),
# #         "duration": round(duration, 3),
# #         "span_start_original_audio": 0.0,
# #         "span_end_original_audio": round(duration, 3),
# #         "speech_timestamps_final": [
# #             {
# #                 "start": 0.0,
# #                 "end": round(duration, 3),
# #                 "source_start": 0.0,
# #                 "source_end": round(duration, 3),
# #             }
# #         ],
# #         "selected_merged_source_intervals": [
# #             {
# #                 "start": 0.0,
# #                 "end": round(duration, 3),
# #             }
# #         ],
# #         "cleaning_mode": "full_utterance_accept",
# #     }


# # # =========================
# # # Verification
# # # =========================

# # def verify_cleaned_audio_matches_utterance(
# #     cleaned_wav_path: Path,
# #     utterance_text: str,
# #     whisper_model,
# #     min_final_similarity: float = 0.70,
# #     min_final_f1: float = 0.55,
# #     min_final_recall: float = 0.60,
# # ):
# #     cleaned_text, _ = transcribe_audio_whisper(
# #         cleaned_wav_path,
# #         whisper_model=whisper_model,
# #         language="en",
# #     )

# #     overlap = token_overlap_stats(cleaned_text, utterance_text)
# #     sim = sequence_similarity(cleaned_text, utterance_text)

# #     ok = (
# #         (sim >= min_final_similarity and overlap["recall"] >= min_final_recall)
# #         or
# #         (overlap["f1"] >= min_final_f1 and overlap["recall"] >= min_final_recall)
# #     )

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
# # # Optional WhisperX refinement
# # # =========================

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
# #     if aligned is None:
# #         return None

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


# # # =========================
# # # Praat / Parselmouth features for final audio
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
# #         "Listen to the speech and extract the spoken words and vocal tone. "
# #         "Do not infer the emotion label. "
# #         "For [Tone], mention emotional cues such as pitch, loudness, speaking rate, pauses, tension, laughter, pace, delivery,"
# #         "sighing, uncertainty, crying, shouting, whispering, or breathiness if audible. "
# #         "Be descriptive but do not add details not supported by the audio. "
# #         # "Final answer after thinking must be one phrase in the format "
# #         # "[tone]: description."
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
# #     model_id: str = "Qwen/Qwen3-14B",
# #     dtype=torch.bfloat16,
# # ):
# #     tokenizer = AutoTokenizer.from_pretrained(model_id)

# #     model_llm = AutoModelForCausalLM.from_pretrained(
# #         model_id,
# #         torch_dtype=dtype,
# #         device_map="cuda" if torch.cuda.is_available() else "auto",
# #     ).eval()

# #     return model_llm, tokenizer


# # def _extract_first_json_object(text: str):
# #     """
# #     Extract the first valid JSON object from a model output.
# #     Handles outputs with extra text, markdown fences, or Qwen thinking text.
# #     """
# #     text = str(text or "").strip()

# #     text = re.sub(r"^```(?:json)?", "", text.strip(), flags=re.IGNORECASE).strip()
# #     text = re.sub(r"```$", "", text.strip()).strip()

# #     decoder = json.JSONDecoder()

# #     for i, ch in enumerate(text):
# #         if ch != "{":
# #             continue
# #         try:
# #             obj, _ = decoder.raw_decode(text[i:])
# #             if isinstance(obj, dict):
# #                 return obj
# #         except json.JSONDecodeError:
# #             continue

# #     return None


# # def _normalize_extracted_field(x) -> str:
# #     if x is None:
# #         return ""
# #     x = str(x).strip()
# #     x = re.sub(r"\s+", " ", x)
# #     return x.strip()


# # def is_wrong_tone_output(tone: str) -> bool:
# #     """
# #     True only when the Qwen extractor explicitly outputs wrong tone.
# #     This is intentionally strict so normal descriptions containing the words
# #     wrong/tone are not skipped accidentally.
# #     """
# #     x = strip_tone_prefix(str(tone or "")).strip().lower()
# #     x = re.sub(r"[\s\.!,;:]+$", "", x).strip()
# #     return x == "wrong tone"


# # @torch.inference_mode()
# # def extract_speech_tone_from_flamingo_raw_with_qwen(
# #     flamingo_raw: str,
# #     emotion: str,
# #     model,
# #     tokenizer,
# #     max_new_tokens: int = 256,
# # ):
# #     flamingo_raw = str(flamingo_raw or "").strip()
# #     emotion = str(emotion or "").strip()

# #     if not flamingo_raw:
# #         return {
# #             "speech": "",
# #             "tone": "",
# #             "ok": False,
# #             "reason": "empty_flamingo_raw",
# #             "qwen_raw": "",
# #         }

# #     system_prompt = (
# #         "You are an affective and emotionally aware extraction model. "
# #         "Do not invent missing tone or speech."
# #     )

# #     user_prompt = f"""
# # Extract the spoken speech and vocal tone from below.

# # Return ONLY valid JSON with exactly these keys:
# # {{
# #   "speech": "...",
# #   "tone": "..."
# # }}

# # Rules:
# # - Use the full text, including any <think> trace and final answer.
# # - The speech is the transcript/spoken words if present.
# # - The speech is usually scattered in segments between quotation marks; concatenate quoted speech spans without repetition.
# # - Be descriptive, but without unnecessary preamble.
# # - Do not use the tone if mentioned explicitly, extract the tone from the full text.
# # - Be descriptive, mention the vocal delivery, including any acoustic/emotional cues such as pitch, loudness, pace, pauses, tension, laughter, sighing, crying, shouting, whispering, breathiness, or uncertainty if present.
# # - Do not add details not supported by the text.
# # - The extracted tone should be consistent with the given emotion.
# # - If the tone is clearly inconsistent with the given emotion, output "wrong tone" as the tone.

# # Emotion:
# # {emotion}

# # Text:
# # {flamingo_raw}
# # """.strip()

# #     messages = [
# #         {"role": "system", "content": system_prompt},
# #         {"role": "user", "content": user_prompt},
# #     ]

# #     # Qwen3 supports enable_thinking=True in recent Transformers versions.
# #     # The fallback keeps the script compatible with older tokenizer wrappers.
# #     try:
# #         text = tokenizer.apply_chat_template(
# #             messages,
# #             tokenize=False,
# #             add_generation_prompt=True,
# #             enable_thinking=True,
# #         )
# #     except TypeError:
# #         text = tokenizer.apply_chat_template(
# #             messages,
# #             tokenize=False,
# #             add_generation_prompt=True,
# #         )

# #     model_inputs = tokenizer(
# #         [text],
# #         return_tensors="pt",
# #     )

# #     model_inputs = {
# #         k: v.to(model.device)
# #         for k, v in model_inputs.items()
# #     }

# #     generated_ids = model.generate(
# #         **model_inputs,
# #         max_new_tokens=max_new_tokens,
# #         do_sample=False,
# #     )

# #     completion_ids = [
# #         output_ids[len(input_ids):]
# #         for input_ids, output_ids in zip(model_inputs["input_ids"], generated_ids)
# #     ]

# #     qwen_raw = tokenizer.batch_decode(
# #         completion_ids,
# #         skip_special_tokens=True,
# #         clean_up_tokenization_spaces=False,
# #     )[0].strip()

# #     obj = _extract_first_json_object(qwen_raw)

# #     if not isinstance(obj, dict):
# #         return {
# #             "speech": "",
# #             "tone": "",
# #             "ok": False,
# #             "reason": "qwen_output_not_valid_json",
# #             "qwen_raw": qwen_raw,
# #         }

# #     speech = _normalize_extracted_field(obj.get("speech", ""))
# #     tone = _normalize_extracted_field(obj.get("tone", ""))

# #     return {
# #         "speech": speech,
# #         "tone": tone,
# #         "ok": True,
# #         "reason": "ok",
# #         "qwen_raw": qwen_raw,
# #     }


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

# # def build_original_timeline_target_text(event):
# #     """
# #     Alternative/audit target using timestamps relative to the original MELD clip.

# #     This is mainly useful for continuous_crop cases, because the continuous crop
# #     preserves the original source span. It is NOT the main training target.
# #     """
# #     tone = strip_tone_prefix(event["tone"])

# #     start = safe_float(event["speech_start_original_audio"], 0.0)
# #     end = safe_float(event["speech_end_original_audio"], 0.0)

# #     text = (
# #         f'[speech] <speaker1>: "{event["utterance"]}" '
# #         f'from <|{start:.2f}|>s to <|{end:.2f}|>s, '
# #         f'[tone] {tone}, '
# #         f'[emotion] {event["emotion"]}.'
# #     )
# #     return text


# # def build_cut_audio_target_text(event):
# #     """
# #     Main target using timestamps relative to the final cropped/rebuilt audio.

# #     This should match record["audio_path"].
# #     Use this for both:
# #         - continuous_crop
# #         - rebuild_chunks
# #     """
# #     tone = strip_tone_prefix(event["tone"])

# #     start = safe_float(event["start"], 0.0)
# #     end = safe_float(event["end"], 0.0)

# #     text = (
# #         f'[speech] <speaker1>: "{event["utterance"]}" '
# #         f'from <|{start:.2f}|>s to <|{end:.2f}|>s, '
# #         f'[tone] {tone}, '
# #         f'[emotion] {event["emotion"]}.'
# #     )
# #     return text


# # # =========================
# # # Main MELD pipeline
# # # =========================

# # def build_meld_utterance_audio(
# #     meld_csv_root: Path,
# #     meld_media_root: Path,
# #     output_root: Path,
# #     sr: int = 16000,

# #     allowed_emotions=None,
# #     allowed_splits=("train", "dev", "test"),
# #     max_samples: int | None = None,
# #     skip_bad_emotions: bool = True,

# #     # VAD
# #     vad_threshold: float = 0.35,
# #     min_speech_duration_ms: int = 120,
# #     speech_pad_ms: int = 20,

# #     # Debug-only VAD chunk export.
# #     # Silero remains the pipeline VAD. rVAD is computed only for saved chunks.
# #     save_vad_debug_chunks_enabled: bool = True,
# #     save_silero_debug_chunks: bool = True,
# #     save_rvad_debug_chunks: bool = True,
# #     rvad_min_speech_duration_ms: int = 60,
# #     rvad_merge_gap_ms: int = 80,
# #     rvad_speech_pad_ms: int = 0,

# #     # chunk select
# #     whisper_model_name: str = "large-v3",
# #     min_chunk_sec: float = 0.20,
# #     min_chunk_precision: float = 0.55,
# #     min_chunk_recall: float = 0.25,
# #     min_chunk_substring_similarity: float = 0.70,

# #     # post-selection asymmetric padding and one-pass boundary repair
# #     use_asymmetric_padding: bool = True,
# #     selected_left_pad_sec: float = 0.06,
# #     selected_right_pad_sec: float = 0.02,
# #     enable_whisper_boundary_trim: bool = True,
# #     enable_head_trim: bool = True,
# #     enable_tail_trim: bool = True,
# #     head_trim_sec: float = 0.30,
# #     tail_trim_sec: float = 0.30,
# #     trim_min_recall: float = 0.50,
# #     trim_min_similarity: float = 0.60,
# #     trim_recall_drop_tolerance: float = 0.10,
# #     trim_similarity_drop_tolerance: float = 0.10,
# #     trim_f1_drop_tolerance: float = 0.15,

# #     # selected-text coverage / fragmentation checks
# #     min_selection_recall: float = 0.55,
# #     min_selection_f1: float = 0.45,
# #     min_selection_similarity: float = 0.55,
# #     fragmented_coverage_threshold: float = 0.45,
# #     fragmented_min_recall: float = 0.65,

# #     # full-utterance safe accept before VAD/chunk trimming
# #     use_full_utterance_acceptance: bool = True,
# #     full_accept_min_similarity: float = 0.82,
# #     full_accept_min_f1: float = 0.75,
# #     full_accept_min_recall: float = 0.75,
# #     full_accept_max_extra_token_ratio: float = 0.0,
# #     full_accept_max_extra_tokens_abs: int = 0,
# #     full_accept_max_insertions_abs: int = 0,
# #     full_accept_max_non_insertion_edits_abs: int = 2,
# #     full_accept_max_non_insertion_edits_ratio: float = 0.25,

# #     # full-utterance middle activity/laughter guard
# #     full_accept_middle_edge_ignore_sec: float = 0.12,
# #     full_accept_middle_min_gap_sec: float = 0.15,
# #     full_accept_middle_min_suspicious_sec: float = 0.20,

# #     # hybrid cleaning
# #     inner_remove_sec_threshold: float = 0.25,
# #     non_speech_min_gap_sec: float = 0.08,
# #     continuous_left_pad_sec: float = 0.04,
# #     continuous_right_pad_sec: float = 0.06,
# #     chunk_merge_gap_sec: float = 0.10,
# #     chunk_silence_between_segments_sec: float = 0.10,

# #     # verify cleaned audio
# #     min_final_similarity: float = 0.70,
# #     min_final_f1: float = 0.55,
# #     min_final_recall: float = 0.60,

# #     # final alignment on rebuilt audio
# #     use_final_alignment_refinement: bool = False,
# #     whisperx_model_name: str = "large-v3",
# #     align_left_pad_sec: float = 0.02,
# #     align_right_pad_sec: float = 0.06,
# #     align_merge_gap_sec: float = 0.08,
# #     align_silence_between_segments_sec: float = 0.10,

# #     # filtering
# #     min_total_speech_sec: float = 0.8,
# #     min_speech_ratio: float = 0.10,

# #     # models
# #     use_flamingo: bool = True,
# #     flamingo_model_id: str = "nvidia/audio-flamingo-next-think-hf",
# #     use_tone_extractor_llm: bool = True,
# #     tone_extractor_model_id: str = "Qwen/Qwen3-14B",

# #     overwrite_audio: bool = False,
# # ):
# #     output_utt_audio_dir = output_root / "utterance_audio"
# #     output_clean_dir = output_root / "hybrid_cleaned_speech"
# #     output_refined_dir = output_root / "aligned_refined_speech"
# #     debug_chunks_dir = output_root / "debug_vad_chunks"
# #     debug_silero_chunks_dir = debug_chunks_dir / "silero"
# #     debug_rvad_chunks_dir = debug_chunks_dir / "rvad"
# #     output_jsonl = output_root / "meld_hybrid_pause_aware_audio_timeline.jsonl"
# #     skipped_jsonl = output_root / "meld_hybrid_pause_aware_skipped.jsonl"
# #     wrong_tone_jsonl = output_root / "meld_hybrid_pause_aware_wrong_tone_skipped.jsonl"
# #     debug_jsonl = output_root / "meld_hybrid_pause_aware_debug.jsonl"

# #     output_utt_audio_dir.mkdir(parents=True, exist_ok=True)
# #     output_clean_dir.mkdir(parents=True, exist_ok=True)
# #     output_refined_dir.mkdir(parents=True, exist_ok=True)
# #     debug_silero_chunks_dir.mkdir(parents=True, exist_ok=True)
# #     debug_rvad_chunks_dir.mkdir(parents=True, exist_ok=True)

# #     print("Collecting MELD items...")
# #     items = collect_meld_items(meld_csv_root)

# #     if allowed_splits is not None:
# #         allowed_splits = set(allowed_splits)
# #         items = [x for x in items if x["split"] in allowed_splits]

# #     if skip_bad_emotions:
# #         items = [x for x in items if not is_bad_emotion_label(x.get("emotion"))]

# #     if allowed_emotions is not None:
# #         allowed_emotions = {str(x).strip().lower() for x in allowed_emotions}
# #         items = [x for x in items if str(x["emotion"]).strip().lower() in allowed_emotions]

# #     items = sorted(items, key=lambda x: (x["split"], x["dialogue_id"], x["utterance_id"]))

# #     if max_samples is not None:
# #         items = items[:max_samples]

# #     print(f"Collected MELD utterances: {len(items)}")
# #     if len(items) == 0:
# #         print("[WARN] No MELD items found.")
# #         return

# #     print("Indexing MELD media files...")
# #     media_index = build_media_stem_index(meld_media_root)

# #     print("Loading Silero VAD...")
# #     vad_model, get_speech_timestamps, read_audio = load_silero_vad()

# #     if save_vad_debug_chunks_enabled and save_rvad_debug_chunks:
# #         print("Loading rVAD for debug chunk export only...")
# #         rvad_detector = load_rvad_debug_detector()
# #     else:
# #         rvad_detector = None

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

# #     # Do NOT load Qwen here.
# #     # Qwen speech/tone extraction is intentionally deferred until after the
# #     # first pass finishes and Flamingo has been offloaded from GPU memory.
# #     model_llm, tokenizer_llm = None, None

# #     stats = {
# #         "num_missing_media": 0,
# #         "num_extract_failed": 0,
# #         "num_skipped_no_speech": 0,
# #         "num_skipped_no_selected_chunks": 0,
# #         "num_skipped_low_selection_coverage": 0,
# #         "num_skipped_fragmented_selection": 0,
# #         "num_full_utterance_accept": 0,
# #         "num_full_utterance_fallback_middle_activity": 0,
# #         "num_skipped_verification_failed": 0,
# #         "num_skipped_low_speech_ratio": 0,
# #         "num_skipped_low_final_speech": 0,
# #         "num_skipped_wrong_tone": 0,
# #         "num_continuous_crop": 0,
# #         "num_rebuild_chunks": 0,
# #         "num_silero_debug_chunks_saved": 0,
# #         "num_rvad_debug_chunks_saved": 0,
# #         "num_written": 0,
# #     }

# #     def write_skipped(fskip, item, sample_id, reason, extra=None):
# #         rec = {
# #             "id": sample_id,
# #             "dataset": "MELD",
# #             "split": item.get("split"),
# #             "dialogue_id": item.get("dialogue_id"),
# #             "utterance_id": item.get("utterance_id"),
# #             "speaker_name": item.get("speaker_name"),
# #             "utterance": item.get("utterance"),
# #             "emotion": item.get("emotion"),
# #             "sentiment": item.get("sentiment"),
# #             "source_csv": item.get("source_csv"),
# #             "skip_reason": reason,
# #         }
# #         if extra is not None:
# #             rec["debug"] = extra
# #         fskip.write(json.dumps(rec, ensure_ascii=False) + "\n")

# #     with (
# #         output_jsonl.open("w", encoding="utf-8") as f,
# #         skipped_jsonl.open("w", encoding="utf-8") as fskip,
# #         wrong_tone_jsonl.open("w", encoding="utf-8") as fwrong,
# #         debug_jsonl.open("w", encoding="utf-8") as fdebug,
# #     ):
# #         pending_qwen_records = []

# #         for idx, item in enumerate(items):
# #             sample_id = make_safe_id(
# #                 f"meld_{item['split']}_dia{item['dialogue_id']}_utt{item['utterance_id']}"
# #             )

# #             media_path = find_meld_media_path(item, media_index)
# #             if media_path is None:
# #                 print(f"[SKIP] Missing MELD media for dia{item['dialogue_id']}_utt{item['utterance_id']}")
# #                 stats["num_missing_media"] += 1
# #                 write_skipped(fskip, item, sample_id, "missing_media")
# #                 continue

# #             source_wav_path = output_utt_audio_dir / f"{sample_id}.wav"
# #             cleaned_wav_path = output_clean_dir / f"{sample_id}_hybrid.wav"
# #             refined_wav_path = output_refined_dir / f"{sample_id}_refined.wav"

# #             ok = extract_audio_to_wav(
# #                 source_media=media_path,
# #                 out_wav=source_wav_path,
# #                 sr=sr,
# #                 overwrite=overwrite_audio,
# #             )
# #             if not ok:
# #                 print(f"[SKIP] Failed audio extraction: {sample_id}")
# #                 stats["num_extract_failed"] += 1
# #                 write_skipped(fskip, item, sample_id, "extract_or_read_failed")
# #                 continue

# #             try:
# #                 y_full, loaded_sr = load_wav_mono(source_wav_path)
# #                 if loaded_sr != sr:
# #                     raise ValueError(f"Expected {sr} Hz but found {loaded_sr}")
# #             except Exception as ex:
# #                 print(f"[SKIP] Could not read WAV {source_wav_path}: {ex}")
# #                 stats["num_extract_failed"] += 1
# #                 write_skipped(fskip, item, sample_id, "extract_or_read_failed")
# #                 continue

# #             original_duration = len(y_full) / sr
# #             if original_duration <= 0:
# #                 print(f"[SKIP] Empty audio: {sample_id}")
# #                 stats["num_extract_failed"] += 1
# #                 write_skipped(fskip, item, sample_id, "extract_or_read_failed")
# #                 continue

# #             # ============================================================
# #             # Full-utterance shortcut with middle-activity guard.
# #             #
# #             # We still run VAD first because Whisper can ignore laughter or
# #             # non-verbal activity in the middle and return a clean transcript.
# #             # The shortcut is accepted only if:
# #             #   1) full-clip Whisper matches the gold utterance strongly
# #             #   2) Whisper does not contain too many extra words
# #             #   3) no suspicious active/laughter-like middle gap is detected
# #             # Otherwise, we fall back to the normal VAD/chunk/rebuild pipeline.
# #             # ============================================================
# #             speech_timestamps_original = get_speech_timestamps_silero(
# #                 wav_path=source_wav_path,
# #                 model=vad_model,
# #                 get_speech_timestamps=get_speech_timestamps,
# #                 read_audio=read_audio,
# #                 sr=sr,
# #                 threshold=vad_threshold,
# #                 min_speech_duration_ms=min_speech_duration_ms,
# #                 speech_pad_ms=speech_pad_ms,
# #             )

# #             # ------------------------------------------------------------
# #             # Debug-only chunk export.
# #             # IMPORTANT: the pipeline below still uses speech_timestamps_original,
# #             # which is Silero. rVAD is computed only to save side-by-side chunks
# #             # for listening and comparison.
# #             # ------------------------------------------------------------
# #             rvad_speech_timestamps_debug = []
# #             silero_debug_chunk_wavs = []
# #             rvad_debug_chunk_wavs = []

# #             if save_vad_debug_chunks_enabled:
# #                 if save_silero_debug_chunks:
# #                     silero_debug_chunk_wavs = save_vad_debug_chunks(
# #                         y_full=y_full,
# #                         sr=sr,
# #                         intervals=speech_timestamps_original,
# #                         out_dir=debug_silero_chunks_dir / sample_id,
# #                         sample_id=sample_id,
# #                         vad_name="silero",
# #                     )
# #                     stats["num_silero_debug_chunks_saved"] += len(silero_debug_chunk_wavs)

# #                 if save_rvad_debug_chunks and rvad_detector is not None:
# #                     rvad_speech_timestamps_debug = get_speech_timestamps_rvad_debug(
# #                         y_full=y_full,
# #                         sr=sr,
# #                         rvad_detector=rvad_detector,
# #                         min_speech_duration_ms=rvad_min_speech_duration_ms,
# #                         merge_gap_ms=rvad_merge_gap_ms,
# #                         speech_pad_ms=rvad_speech_pad_ms,
# #                     )
# #                     rvad_debug_chunk_wavs = save_vad_debug_chunks(
# #                         y_full=y_full,
# #                         sr=sr,
# #                         intervals=rvad_speech_timestamps_debug,
# #                         out_dir=debug_rvad_chunks_dir / sample_id,
# #                         sample_id=sample_id,
# #                         vad_name="rvad",
# #                     )
# #                     stats["num_rvad_debug_chunks_saved"] += len(rvad_debug_chunk_wavs)

# #             if len(speech_timestamps_original) == 0:
# #                 print(f"[SKIP] No speech detected: {sample_id}")
# #                 stats["num_skipped_no_speech"] += 1
# #                 write_skipped(fskip, item, sample_id, "no_speech_detected", {
# #                     "source_wav": str(source_wav_path),
# #                     "media_path": str(media_path),
# #                     "speech_timestamps_silero": speech_timestamps_original,
# #                     "speech_timestamps_rvad_debug": rvad_speech_timestamps_debug,
# #                     "silero_debug_chunk_wavs": silero_debug_chunk_wavs,
# #                     "rvad_debug_chunk_wavs": rvad_debug_chunk_wavs,
# #                 })
# #                 continue

# #             full_acceptance = {"accept": False, "reason": "full_utterance_acceptance_disabled"}
# #             middle_suspicious = False
# #             middle_debug = {
# #                 "reason": "full_utterance_acceptance_disabled",
# #                 "suspicious_intervals": [],
# #                 "classified_middle_intervals": [],
# #             }

# #             if use_full_utterance_acceptance:
# #                 full_acceptance = full_utterance_whisper_acceptance_check(
# #                     wav_path=source_wav_path,
# #                     utterance_text=item["utterance"],
# #                     whisper_model=whisper_model,
# #                     language="en",
# #                     min_similarity=full_accept_min_similarity,
# #                     min_f1=full_accept_min_f1,
# #                     min_recall=full_accept_min_recall,
# #                     max_extra_token_ratio=full_accept_max_extra_token_ratio,
# #                     max_extra_tokens_abs=full_accept_max_extra_tokens_abs,
# #                     max_insertions_abs=full_accept_max_insertions_abs,
# #                     max_non_insertion_edits_abs=full_accept_max_non_insertion_edits_abs,
# #                     max_non_insertion_edits_ratio=full_accept_max_non_insertion_edits_ratio,
# #                 )

# #                 middle_suspicious, middle_debug = has_suspicious_middle_laughter_or_activity(
# #                     y_full=y_full,
# #                     sr=sr,
# #                     speech_timestamps_original=speech_timestamps_original,
# #                     audio_duration=original_duration,
# #                     edge_ignore_sec=full_accept_middle_edge_ignore_sec,
# #                     min_middle_gap_sec=full_accept_middle_min_gap_sec,
# #                     min_suspicious_sec=full_accept_middle_min_suspicious_sec,
# #                     whisper_model=whisper_model,
# #                     utterance_text=item["utterance"],
# #                     language="en",
# #                 )
# #                 full_acceptance["middle_activity_check"] = middle_debug

# #             accepted_full_utterance = bool(full_acceptance.get("accept", False)) and not middle_suspicious

# #             if accepted_full_utterance:
# #                 cleaned_build = accept_full_utterance_audio(
# #                     out_wav_path=cleaned_wav_path,
# #                     y_full=y_full,
# #                     sr=sr,
# #                 )

# #                 selected_intervals = [
# #                     {
# #                         "start": 0.0,
# #                         "end": round(original_duration, 3),
# #                     }
# #                 ]
# #                 rejected_intervals = []

# #                 chunk_debug = [
# #                     {
# #                         "start": 0.0,
# #                         "end": round(original_duration, 3),
# #                         "duration": round(original_duration, 3),
# #                         "asr_text": full_acceptance.get("full_asr_text", ""),
# #                         "label": "keep",
# #                         "reason": "full_utterance_high_match_no_middle_activity",
# #                         "precision": full_acceptance.get("precision", 0.0),
# #                         "recall": full_acceptance.get("recall", 0.0),
# #                         "f1": full_acceptance.get("f1", 0.0),
# #                         "substring_similarity": full_acceptance.get("similarity", 0.0),
# #                         "best_substring": normalize_text(item["utterance"]),
# #                         "matched_tokens": full_acceptance.get("matched_tokens", []),
# #                         "extra_tokens": full_acceptance.get("extra_tokens", []),
# #                         "missing_tokens": full_acceptance.get("missing_tokens", []),
# #                         "extra_token_ratio": full_acceptance.get("extra_token_ratio", 0.0),
# #                         "token_edit_distance": full_acceptance.get("token_edit_distance", None),
# #                         "token_edit_distance_ratio": full_acceptance.get("token_edit_distance_ratio", None),
# #                         "token_substitutions": full_acceptance.get("token_substitutions", None),
# #                         "token_deletions": full_acceptance.get("token_deletions", None),
# #                         "token_insertions": full_acceptance.get("token_insertions", None),
# #                         "token_non_insertion_edits": full_acceptance.get("token_non_insertion_edits", None),
# #                         "token_non_insertion_edits_ratio": full_acceptance.get("token_non_insertion_edits_ratio", None),
# #                         "has_laughter_marker": full_acceptance.get("has_laughter_marker", False),
# #                         "middle_activity_check": middle_debug,
# #                     }
# #                 ]

# #                 selected_asr_text = full_acceptance.get("full_asr_text", "")
# #                 selected_overlap = token_overlap_stats(selected_asr_text, item["utterance"])
# #                 selected_similarity = sequence_similarity(selected_asr_text, item["utterance"])

# #                 selection_debug = {
# #                     "selected_asr_text": selected_asr_text,
# #                     "selected_similarity": selected_similarity,
# #                     "selected_precision": selected_overlap["precision"],
# #                     "selected_recall": selected_overlap["recall"],
# #                     "selected_f1": selected_overlap["f1"],
# #                     "selected_matched_tokens": selected_overlap["matched_tokens"],
# #                     "target_tokens": selected_overlap["target_tokens"],
# #                     "full_acceptance": full_acceptance,
# #                     "middle_activity_check": middle_debug,
# #                 }

# #                 cleaning_mode = "full_utterance_accept"
# #                 cleaning_decision = {
# #                     "reason": "full_utterance_whisper_high_match_no_excess_extra_words_no_middle_activity",
# #                     "full_acceptance": full_acceptance,
# #                     "middle_activity_check": middle_debug,
# #                 }
# #                 stats["num_full_utterance_accept"] += 1

# #             else:
# #                 if full_acceptance.get("accept", False) and middle_suspicious:
# #                     print(
# #                         f"[FALLBACK] Full utterance matched text but has suspicious middle activity: {sample_id}"
# #                     )
# #                     stats["num_full_utterance_fallback_middle_activity"] += 1

# #                 selected_intervals, rejected_intervals, chunk_debug = select_target_chunks(
# #                     y_full=y_full,
# #                     sr=sr,
# #                     speech_timestamps_original=speech_timestamps_original,
# #                     utterance_text=item["utterance"],
# #                     whisper_model=whisper_model,
# #                     min_chunk_sec=min_chunk_sec,
# #                     min_chunk_precision=min_chunk_precision,
# #                     min_chunk_recall=min_chunk_recall,
# #                     min_chunk_substring_similarity=min_chunk_substring_similarity,
# #                     use_asymmetric_padding=use_asymmetric_padding,
# #                     selected_left_pad_sec=selected_left_pad_sec,
# #                     selected_right_pad_sec=selected_right_pad_sec,
# #                     enable_whisper_boundary_trim=enable_whisper_boundary_trim,
# #                     enable_head_trim=enable_head_trim,
# #                     enable_tail_trim=enable_tail_trim,
# #                     head_trim_sec=head_trim_sec,
# #                     tail_trim_sec=tail_trim_sec,
# #                     trim_min_recall=trim_min_recall,
# #                     trim_min_similarity=trim_min_similarity,
# #                     trim_recall_drop_tolerance=trim_recall_drop_tolerance,
# #                     trim_similarity_drop_tolerance=trim_similarity_drop_tolerance,
# #                     trim_f1_drop_tolerance=trim_f1_drop_tolerance,
# #                 )

# #                 if len(selected_intervals) == 0:
# #                     print(f"[SKIP] No selected chunks after text matching: {sample_id}")
# #                     stats["num_skipped_no_selected_chunks"] += 1
# #                     write_skipped(fskip, item, sample_id, "no_selected_chunks_after_text_matching", {
# #                         "source_wav": str(source_wav_path),
# #                         "media_path": str(media_path),
# #                         "full_acceptance": full_acceptance,
# #                         "speech_timestamps_original": speech_timestamps_original,
# #                         "speech_timestamps_rvad_debug": rvad_speech_timestamps_debug,
# #                         "silero_debug_chunk_wavs": silero_debug_chunk_wavs,
# #                         "rvad_debug_chunk_wavs": rvad_debug_chunk_wavs,
# #                         "chunk_debug": chunk_debug,
# #                     })
# #                     continue

# #                 selected_asr_text = " ".join(
# #                     rec.get("final_selected_asr_text") or rec.get("asr_text", "")
# #                     for rec in chunk_debug
# #                     if rec.get("label") == "keep"
# #                 ).strip()

# #                 selected_overlap = token_overlap_stats(selected_asr_text, item["utterance"])
# #                 selected_similarity = sequence_similarity(selected_asr_text, item["utterance"])

# #                 selection_recall_ok = selected_overlap["recall"] >= min_selection_recall
# #                 selection_f1_ok = selected_overlap["f1"] >= min_selection_f1
# #                 selection_similarity_ok = selected_similarity >= min_selection_similarity

# #                 selection_debug = {
# #                     "selected_asr_text": selected_asr_text,
# #                     "selected_similarity": selected_similarity,
# #                     "selected_precision": selected_overlap["precision"],
# #                     "selected_recall": selected_overlap["recall"],
# #                     "selected_f1": selected_overlap["f1"],
# #                     "selected_matched_tokens": selected_overlap["matched_tokens"],
# #                     "target_tokens": selected_overlap["target_tokens"],
# #                     "full_acceptance": full_acceptance,
# #                 }

# #                 if not (selection_recall_ok or selection_f1_ok or selection_similarity_ok):
# #                     print(
# #                         f"[SKIP] Low selected-text coverage: {sample_id} "
# #                         f"recall={selected_overlap['recall']:.2f}, "
# #                         f"f1={selected_overlap['f1']:.2f}, "
# #                         f"sim={selected_similarity:.2f}"
# #                     )
# #                     stats["num_skipped_low_selection_coverage"] += 1
# #                     write_skipped(fskip, item, sample_id, "low_selected_text_coverage", {
# #                         "source_wav": str(source_wav_path),
# #                         "media_path": str(media_path),
# #                         "full_acceptance": full_acceptance,
# #                         "speech_timestamps_original": speech_timestamps_original,
# #                         "selected_chunk_intervals_original_audio": selected_intervals,
# #                         "rejected_chunk_intervals_original_audio": rejected_intervals,
# #                         "selection_debug": selection_debug,
# #                         "chunk_debug": chunk_debug,
# #                     })
# #                     continue

# #                 if len(selected_intervals) >= 2:
# #                     selected_sorted_for_fragment = sorted(selected_intervals, key=lambda x: x["start"])
# #                     selected_span_start = selected_sorted_for_fragment[0]["start"]
# #                     selected_span_end = selected_sorted_for_fragment[-1]["end"]
# #                     selected_duration = sum(
# #                         max(0.0, x["end"] - x["start"])
# #                         for x in selected_sorted_for_fragment
# #                     )
# #                     selected_span_duration = max(1e-6, selected_span_end - selected_span_start)
# #                     selected_coverage_ratio = selected_duration / selected_span_duration

# #                     if (
# #                         selected_coverage_ratio < fragmented_coverage_threshold
# #                         and selected_overlap["recall"] < fragmented_min_recall
# #                     ):
# #                         print(
# #                             f"[SKIP] Fragmented weak selection: {sample_id} "
# #                             f"coverage={selected_coverage_ratio:.2f}, "
# #                             f"recall={selected_overlap['recall']:.2f}"
# #                         )
# #                         stats["num_skipped_fragmented_selection"] += 1
# #                         write_skipped(fskip, item, sample_id, "fragmented_weak_selection", {
# #                             "source_wav": str(source_wav_path),
# #                             "media_path": str(media_path),
# #                             "full_acceptance": full_acceptance,
# #                             "speech_timestamps_original": speech_timestamps_original,
# #                             "selected_chunk_intervals_original_audio": selected_intervals,
# #                             "rejected_chunk_intervals_original_audio": rejected_intervals,
# #                             "selected_duration": round(selected_duration, 3),
# #                             "selected_span_duration": round(selected_span_duration, 3),
# #                             "selected_coverage_ratio": round(selected_coverage_ratio, 4),
# #                             "fragmented_coverage_threshold": fragmented_coverage_threshold,
# #                             "fragmented_min_recall": fragmented_min_recall,
# #                             "selection_debug": selection_debug,
# #                             "chunk_debug": chunk_debug,
# #                         })
# #                         continue

# #                 cleaning_mode, cleaning_decision = decide_meld_hybrid_cleaning_mode(
# #                     y_full=y_full,
# #                     sr=sr,
# #                     selected_intervals=selected_intervals,
# #                     rejected_intervals=rejected_intervals,
# #                     speech_timestamps_original=speech_timestamps_original,
# #                     inner_remove_sec_threshold=inner_remove_sec_threshold,
# #                     non_speech_min_gap_sec=non_speech_min_gap_sec,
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

# #                 else:
# #                     cleaned_build = None

# #                 if cleaned_build is None:
# #                     print(f"[SKIP] Failed hybrid cleaning audio: {sample_id}")
# #                     stats["num_extract_failed"] += 1
# #                     write_skipped(fskip, item, sample_id, "failed_hybrid_cleaning_audio", {
# #                         "source_wav": str(source_wav_path),
# #                         "media_path": str(media_path),
# #                         "full_acceptance": full_acceptance,
# #                         "cleaning_mode": cleaning_mode,
# #                         "cleaning_decision": cleaning_decision,
# #                         "selected_chunk_intervals_original_audio": selected_intervals,
# #                         "rejected_chunk_intervals_original_audio": rejected_intervals,
# #                         "selection_debug": selection_debug,
# #                         "chunk_debug": chunk_debug,
# #                     })
# #                     continue

# #             verify = verify_cleaned_audio_matches_utterance(
# #                 cleaned_wav_path=Path(cleaned_build["audio_path"]),
# #                 utterance_text=item["utterance"],
# #                 whisper_model=whisper_model,
# #                 min_final_similarity=min_final_similarity,
# #                 min_final_f1=min_final_f1,
# #                 min_final_recall=min_final_recall,
# #             )

# #             if not verify["ok"]:
# #                 print(f"[SKIP] Cleaned audio does not match utterance well enough: {sample_id}")
# #                 stats["num_skipped_verification_failed"] += 1
# #                 write_skipped(fskip, item, sample_id, "cleaned_audio_verification_failed", {
# #                     "source_wav": str(source_wav_path),
# #                     "media_path": str(media_path),
# #                     "cleaned_wav": str(cleaned_build["audio_path"]),
# #                     "cleaning_mode": cleaning_mode,
# #                     "cleaning_decision": cleaning_decision,
# #                     "verify": verify,
# #                     "selected_chunk_intervals_original_audio": selected_intervals,
# #                     "rejected_chunk_intervals_original_audio": rejected_intervals,
# #                     "selection_debug": selection_debug,
# #                     "chunk_debug": chunk_debug,
# #                 })
# #                 continue

# #             final_audio_path = Path(cleaned_build["audio_path"])
# #             final_speech_timestamps = cleaned_build["speech_timestamps_final"]
# #             final_source_intervals = cleaned_build["selected_merged_source_intervals"]
# #             final_audio_duration = cleaned_build["duration"]
# #             aligned_word_spans_rebuilt_audio = []
# #             refined = None

# #             if use_final_alignment_refinement:
# #                 refined = refine_rebuilt_audio_with_alignment(
# #                     rebuilt_wav_path=final_audio_path,
# #                     utterance_text=item["utterance"],
# #                     whisperx_module=whisperx_module,
# #                     whisperx_asr_model=whisperx_asr_model,
# #                     whisperx_device=whisperx_device,
# #                     original_source_intervals=final_source_intervals,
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
# #                     final_source_intervals = refined["refined_source_intervals"]
# #                     final_audio_duration = refined["duration"]
# #                     aligned_word_spans_rebuilt_audio = refined["aligned_word_spans_rebuilt_audio"]

# #             speech_content_duration = round(
# #                 sum(x["source_end"] - x["source_start"] for x in final_speech_timestamps),
# #                 3,
# #             )

# #             final_audio_ratio_vs_original = final_audio_duration / max(original_duration, 1e-6)
# #             speech_ratio_final = speech_content_duration / max(final_audio_duration, 1e-6)

# #             if final_audio_duration < min_total_speech_sec:
# #                 print(f"[SKIP] Total final audio < {min_total_speech_sec:.2f}s: {sample_id}")
# #                 stats["num_skipped_low_final_speech"] += 1
# #                 write_skipped(fskip, item, sample_id, "total_final_audio_too_short", {
# #                     "final_audio_path": str(final_audio_path),
# #                     "final_audio_duration": final_audio_duration,
# #                     "min_total_speech_sec": min_total_speech_sec,
# #                     "verify": verify,
# #                     "selection_debug": selection_debug,
# #                 })
# #                 continue

# #             if speech_ratio_final < min_speech_ratio:
# #                 print(f"[SKIP] Low internal speech ratio ({speech_ratio_final:.2f}): {sample_id}")
# #                 stats["num_skipped_low_speech_ratio"] += 1
# #                 write_skipped(fskip, item, sample_id, "low_internal_speech_ratio", {
# #                     "final_audio_path": str(final_audio_path),
# #                     "speech_ratio_final": round(speech_ratio_final, 3),
# #                     "min_speech_ratio": min_speech_ratio,
# #                     "verify": verify,
# #                     "selection_debug": selection_debug,
# #                 })
# #                 continue

# #             speech_start_original_audio, speech_end_original_audio = get_span_from_intervals(final_source_intervals)
# #             if speech_start_original_audio is None or speech_end_original_audio is None:
# #                 print(f"[SKIP] Could not recover final source span: {sample_id}")
# #                 stats["num_extract_failed"] += 1
# #                 write_skipped(fskip, item, sample_id, "could_not_recover_final_source_span", {
# #                     "final_audio_path": str(final_audio_path),
# #                     "final_source_intervals": final_source_intervals,
# #                     "selection_debug": selection_debug,
# #                 })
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
# #                     print(f"[WARN] Flamingo original-audio failed for {sample_id}: {ex}")
# #                     tone_original_flamingo_cleaned = "unclear vocal tone"
# #                     flamingo_raw_original = ""

# #                 # Qwen extraction is deferred until after Flamingo is fully offloaded.
# #                 # During the Flamingo/audio-cleaning pass, keep placeholders and
# #                 # use the cleaned Flamingo tone as a temporary fallback tone.
# #                 qwen_extraction = {
# #                     "speech": "",
# #                     "tone": "",
# #                     "ok": False,
# #                     "reason": "deferred_until_after_flamingo_offload" if use_tone_extractor_llm else "disabled",
# #                     "qwen_raw": "",
# #                 }
# #                 extracted_speech_from_flamingo = ""
# #                 extracted_tone_from_flamingo = ""
# #                 tone_trimmed_llm_extracted = f"[tone]: {tone_trimmed_flamingo}"

# #                 # Temporary first-pass tone. If Qwen extraction is enabled, this
# #                 # is replaced in the second pass after Flamingo is offloaded.
# #                 # The older acoustic-fused LLM path is intentionally bypassed.
# #                 tone_llm_fused_with_acoustics = tone_trimmed_llm_extracted
# #                 llm_fused_raw = ""
# #                 final_tone = tone_trimmed_llm_extracted

# #                 if False and is_wrong_tone_output(extracted_tone_from_flamingo):
# #                     stats["num_skipped_wrong_tone"] += 1
# #                     wrong_tone_debug = {
# #                         "reason": "qwen_extracted_wrong_tone",
# #                         "audio_path": str(final_audio_path),
# #                         "original_audio_path": str(source_wav_path),
# #                         "media_path": str(media_path),
# #                         "target_emotion": item["emotion"],
# #                         "utterance": item["utterance"],
# #                         "qwen_extraction": qwen_extraction,
# #                         "qwen_extracted_speech": extracted_speech_from_flamingo,
# #                         "qwen_extracted_tone": extracted_tone_from_flamingo,
# #                         "tone_trimmed_flamingo": tone_trimmed_flamingo,
# #                         "flamingo_raw_trimmed": flamingo_raw_trimmed,
# #                         "tone_original_flamingo_cleaned": tone_original_flamingo_cleaned,
# #                         "flamingo_raw_original": flamingo_raw_original,
# #                         "parselmouth_features": acoustic_features,
# #                         "parselmouth_acoustic_summary": acoustic_summary,
# #                         "cleaning_mode": cleaning_mode,
# #                         "cleaning_decision": cleaning_decision,
# #                         "speech_timestamps_final": final_speech_timestamps,
# #                     }
# #                     write_skipped(fskip, item, sample_id, "qwen_extracted_wrong_tone", wrong_tone_debug)
# #                     write_skipped(fwrong, item, sample_id, "qwen_extracted_wrong_tone", wrong_tone_debug)
# #                     continue

# #             else:
# #                 tone_trimmed_flamingo = "not generated"
# #                 flamingo_raw_trimmed = ""
# #                 tone_original_flamingo_cleaned = "not generated"
# #                 flamingo_raw_original = ""
# #                 tone_trimmed_llm_extracted = "not generated"
# #                 tone_llm_fused_with_acoustics = "not generated"
# #                 llm_fused_raw = ""
# #                 qwen_extraction = {
# #                     "speech": "",
# #                     "tone": "",
# #                     "ok": False,
# #                     "reason": "flamingo_disabled",
# #                     "qwen_raw": "",
# #                 }
# #                 extracted_speech_from_flamingo = ""
# #                 extracted_tone_from_flamingo = ""
# #                 final_tone = "not generated"

# #             # ------------------------------------------------------------
# #             # Minimal final training event.
# #             # Keep this small: everything not needed by the trainer goes to
# #             # debug_record below instead of the final JSONL.
# #             # ------------------------------------------------------------
# #             event = {
# #                 "type": "speech_emotion",
# #                 "speaker": "speaker1",
# #                 "utterance": item["utterance"],
# #                 "emotion": item["emotion"],
# #                 "tone": final_tone,
# #                 "start": 0.0,
# #                 "end": round(final_audio_duration, 3),

# #                 # Needed only to build alternative_original_timeline_target.
# #                 # This target is written at record level, not inside events.
# #                 "speech_start_original_audio": speech_start_original_audio,
# #                 "speech_end_original_audio": speech_end_original_audio,
# #             }

# #             # Main target: always relative to record["audio_path"].
# #             target_text = build_cut_audio_target_text(event)

# #             # Alternative target in the original MELD clip timeline.
# #             # Meaningful only for continuous_crop because rebuild_chunks changes
# #             # the audio timeline discontinuously.
# #             if cleaning_mode == "continuous_crop":
# #                 alternative_original_timeline_target = build_original_timeline_target_text(event)
# #             else:
# #                 alternative_original_timeline_target = None

# #             record = {
# #                 "id": sample_id,
# #                 "dataset": "MELD",
# #                 "split": item["split"],
# #                 "audio_path": str(final_audio_path),
# #                 "target_text": target_text,
# #                 "alternative_original_timeline_target": alternative_original_timeline_target,
# #                 "instruction": (
# #                     "Describe the timestamped speech, vocal tone, "
# #                     "and affective event in the audio."
# #                 ),
# #                 "qwen_extracted_speech": extracted_speech_from_flamingo,
# #                 "qwen_extracted_tone": extracted_tone_from_flamingo,
# #             }

# #             # Heavy audit information is saved separately so the training JSONL
# #             # stays small and clean.
# #             debug_record = {
# #                 "id": sample_id,
# #                 "dataset": "MELD",
# #                 "split": item["split"],
# #                 "index": idx,
# #                 "dialogue_id": item["dialogue_id"],
# #                 "utterance_id": item["utterance_id"],
# #                 "speaker_name": item["speaker_name"],
# #                 "utterance": item["utterance"],
# #                 "emotion": item["emotion"],
# #                 "sentiment": item["sentiment"],

# #                 "audio_path": str(final_audio_path),
# #                 "original_audio_path": str(source_wav_path),
# #                 "media_path": str(media_path),
# #                 "source_csv": item["source_csv"],

# #                 "target_text": target_text,
# #                 "alternative_original_timeline_target": alternative_original_timeline_target,

# #                 "tone": final_tone,
# #                 "tone_trimmed_flamingo": tone_trimmed_flamingo,
# #                 "flamingo_raw_trimmed": flamingo_raw_trimmed,
# #                 "tone_original_flamingo_cleaned": tone_original_flamingo_cleaned,
# #                 "flamingo_raw_original": flamingo_raw_original,
# #                 "tone_trimmed_llm_extracted": tone_trimmed_llm_extracted,
# #                 "tone_llm_fused_with_acoustics": tone_llm_fused_with_acoustics,
# #                 "llm_fused_raw": llm_fused_raw,
# #                 "qwen_extracted_speech": extracted_speech_from_flamingo,
# #                 "qwen_extracted_tone": extracted_tone_from_flamingo,
# #                 "qwen_speech_tone_extraction": qwen_extraction,

# #                 "parselmouth_features": acoustic_features,
# #                 "parselmouth_acoustic_summary": acoustic_summary,

# #                 "cleaning_mode": cleaning_mode,
# #                 "cleaning_status": "hybrid_precision_pause_aware",
# #                 "cleaning_decision": cleaning_decision,
# #                 "selected_merged_source_intervals": cleaned_build["selected_merged_source_intervals"],

# #                 "speech_timestamps_original": speech_timestamps_original,
# #                 "speech_timestamps_silero_pipeline": speech_timestamps_original,
# #                 "speech_timestamps_rvad_debug": rvad_speech_timestamps_debug,
# #                 "silero_debug_chunk_wavs": silero_debug_chunk_wavs,
# #                 "rvad_debug_chunk_wavs": rvad_debug_chunk_wavs,
# #                 "speech_timestamps_final": final_speech_timestamps,
# #                 "selected_chunk_intervals_original_audio": selected_intervals,
# #                 "rejected_chunk_intervals_original_audio": rejected_intervals,
# #                 "chunk_debug": chunk_debug,
# #                 "selection_debug": selection_debug,

# #                 "original_audio_start": 0.0,
# #                 "original_audio_end": round(original_duration, 3),
# #                 "speech_start_original_audio": speech_start_original_audio,
# #                 "speech_end_original_audio": speech_end_original_audio,
# #                 "aligned_word_spans_rebuilt_audio": aligned_word_spans_rebuilt_audio,
# #                 "refined_source_intervals_original_audio": final_source_intervals,

# #                 "cleaned_asr_text": verify["cleaned_asr_text"],
# #                 "cleaned_similarity": verify["cleaned_similarity"],
# #                 "cleaned_f1": verify["cleaned_f1"],
# #                 "cleaned_precision": verify["cleaned_precision"],
# #                 "cleaned_recall": verify["cleaned_recall"],
# #                 "cleaned_matched_tokens": verify["cleaned_matched_tokens"],

# #                 "final_audio_duration": round(final_audio_duration, 3),
# #                 "speech_duration_final": speech_content_duration,
# #                 "speech_ratio_final": round(speech_ratio_final, 3),
# #                 "final_audio_ratio_vs_original": round(final_audio_ratio_vs_original, 3),
# #             }

# #             if use_tone_extractor_llm and use_flamingo:
# #                 pending_qwen_records.append({
# #                     "item": item,
# #                     "sample_id": sample_id,
# #                     "event": event,
# #                     "record": record,
# #                     "debug_record": debug_record,
# #                     "final_audio_path": str(final_audio_path),
# #                     "source_wav_path": str(source_wav_path),
# #                     "media_path": str(media_path),
# #                     "flamingo_raw_trimmed": flamingo_raw_trimmed,
# #                     "tone_trimmed_flamingo": tone_trimmed_flamingo,
# #                     "flamingo_raw_original": flamingo_raw_original,
# #                     "tone_original_flamingo_cleaned": tone_original_flamingo_cleaned,
# #                     "acoustic_features": acoustic_features,
# #                     "acoustic_summary": acoustic_summary,
# #                     "cleaning_mode": cleaning_mode,
# #                     "cleaning_decision": cleaning_decision,
# #                     "final_speech_timestamps": final_speech_timestamps,
# #                 })
# #             else:
# #                 f.write(json.dumps(record, ensure_ascii=False) + "\n")
# #                 fdebug.write(json.dumps(debug_record, ensure_ascii=False) + "\n")
# #                 stats["num_written"] += 1

# #                 if stats["num_written"] % 25 == 0:
# #                     print(f"[OK] Written {stats['num_written']} MELD records")

# #         # ------------------------------------------------------------
# #         # Second pass: offload Flamingo, then load Qwen and finalize the
# #         # records. This avoids keeping Flamingo and Qwen in GPU memory at
# #         # the same time.
# #         # ------------------------------------------------------------
# #         if use_tone_extractor_llm and use_flamingo:
# #             print(f"Deferred Qwen extraction records: {len(pending_qwen_records)}")

# #             if flamingo_model is not None:
# #                 print("Offloading Flamingo before loading Qwen...")
# #                 del flamingo_model
# #                 flamingo_model = None
# #             if flamingo_processor is not None:
# #                 del flamingo_processor
# #                 flamingo_processor = None

# #             if torch.cuda.is_available():
# #                 torch.cuda.empty_cache()
# #                 torch.cuda.ipc_collect()

# #             print("Loading tone extractor LLM after Flamingo offload...")
# #             model_llm, tokenizer_llm = load_tone_extractor_llm(
# #                 model_id=tone_extractor_model_id,
# #             )

# #             for pending in pending_qwen_records:
# #                 item = pending["item"]
# #                 sample_id = pending["sample_id"]
# #                 event = pending["event"]
# #                 record = pending["record"]
# #                 debug_record = pending["debug_record"]
# #                 flamingo_raw_trimmed = pending["flamingo_raw_trimmed"]
# #                 tone_trimmed_flamingo = pending["tone_trimmed_flamingo"]

# #                 if flamingo_raw_trimmed.strip():
# #                     try:
# #                         qwen_extraction = extract_speech_tone_from_flamingo_raw_with_qwen(
# #                             flamingo_raw=flamingo_raw_trimmed,
# #                             emotion=item.get("emotion", ""),
# #                             model=model_llm,
# #                             tokenizer=tokenizer_llm,
# #                             max_new_tokens=4000,
# #                         )
# #                     except Exception as ex:
# #                         print(f"[WARN] Qwen speech/tone extractor failed for {sample_id}: {ex}")
# #                         qwen_extraction = {
# #                             "speech": "",
# #                             "tone": "",
# #                             "ok": False,
# #                             "reason": "exception",
# #                             "qwen_raw": "",
# #                         }
# #                 else:
# #                     qwen_extraction = {
# #                         "speech": "",
# #                         "tone": "",
# #                         "ok": False,
# #                         "reason": "empty_flamingo_raw",
# #                         "qwen_raw": "",
# #                     }

# #                 extracted_speech_from_flamingo = qwen_extraction.get("speech", "")
# #                 extracted_tone_from_flamingo = qwen_extraction.get("tone", "")

# #                 if qwen_extraction.get("ok") and extracted_tone_from_flamingo:
# #                     final_tone = f"[tone]: {extracted_tone_from_flamingo}"
# #                 else:
# #                     final_tone = f"[tone]: {tone_trimmed_flamingo}"

# #                 if is_wrong_tone_output(extracted_tone_from_flamingo):
# #                     stats["num_skipped_wrong_tone"] += 1
# #                     wrong_tone_debug = {
# #                         "reason": "qwen_extracted_wrong_tone",
# #                         "audio_path": pending["final_audio_path"],
# #                         "original_audio_path": pending["source_wav_path"],
# #                         "media_path": pending["media_path"],
# #                         "target_emotion": item.get("emotion"),
# #                         "utterance": item.get("utterance"),
# #                         "qwen_extraction": qwen_extraction,
# #                         "qwen_extracted_speech": extracted_speech_from_flamingo,
# #                         "qwen_extracted_tone": extracted_tone_from_flamingo,
# #                         "tone_trimmed_flamingo": tone_trimmed_flamingo,
# #                         "flamingo_raw_trimmed": flamingo_raw_trimmed,
# #                         "tone_original_flamingo_cleaned": pending["tone_original_flamingo_cleaned"],
# #                         "flamingo_raw_original": pending["flamingo_raw_original"],
# #                         "parselmouth_features": pending["acoustic_features"],
# #                         "parselmouth_acoustic_summary": pending["acoustic_summary"],
# #                         "cleaning_mode": pending["cleaning_mode"],
# #                         "cleaning_decision": pending["cleaning_decision"],
# #                         "speech_timestamps_final": pending["final_speech_timestamps"],
# #                     }
# #                     write_skipped(fskip, item, sample_id, "qwen_extracted_wrong_tone", wrong_tone_debug)
# #                     write_skipped(fwrong, item, sample_id, "qwen_extracted_wrong_tone", wrong_tone_debug)
# #                     continue

# #                 # Rebuild the target now that the final tone is known.
# #                 event["tone"] = final_tone
# #                 target_text = build_cut_audio_target_text(event)
# #                 if pending["cleaning_mode"] == "continuous_crop":
# #                     alternative_original_timeline_target = build_original_timeline_target_text(event)
# #                 else:
# #                     alternative_original_timeline_target = None

# #                 record["target_text"] = target_text
# #                 record["alternative_original_timeline_target"] = alternative_original_timeline_target
# #                 record["qwen_extracted_speech"] = extracted_speech_from_flamingo
# #                 record["qwen_extracted_tone"] = extracted_tone_from_flamingo

# #                 debug_record["target_text"] = target_text
# #                 debug_record["alternative_original_timeline_target"] = alternative_original_timeline_target
# #                 debug_record["tone"] = final_tone
# #                 debug_record["tone_trimmed_llm_extracted"] = final_tone
# #                 debug_record["tone_llm_fused_with_acoustics"] = final_tone
# #                 debug_record["qwen_extracted_speech"] = extracted_speech_from_flamingo
# #                 debug_record["qwen_extracted_tone"] = extracted_tone_from_flamingo
# #                 debug_record["qwen_speech_tone_extraction"] = qwen_extraction

# #                 f.write(json.dumps(record, ensure_ascii=False) + "\n")
# #                 fdebug.write(json.dumps(debug_record, ensure_ascii=False) + "\n")
# #                 stats["num_written"] += 1

# #                 if stats["num_written"] % 25 == 0:
# #                     print(f"[OK] Written {stats['num_written']} MELD records")

# #             if model_llm is not None:
# #                 del model_llm
# #                 model_llm = None
# #             if tokenizer_llm is not None:
# #                 del tokenizer_llm
# #                 tokenizer_llm = None
# #             if torch.cuda.is_available():
# #                 torch.cuda.empty_cache()
# #                 torch.cuda.ipc_collect()

# #     print(f"Saved JSONL: {output_jsonl}")
# #     print(f"Saved skipped JSONL: {skipped_jsonl}")
# #     print(f"Saved wrong-tone skipped JSONL: {wrong_tone_jsonl}")
# #     print(f"Saved debug JSONL: {debug_jsonl}")
# #     print(f"Saved utterance audio to: {output_utt_audio_dir}")
# #     print(f"Saved hybrid cleaned speech audio to: {output_clean_dir}")
# #     print(f"Saved refined speech audio to: {output_refined_dir}")
# #     print(f"Saved Silero debug chunks to: {debug_silero_chunks_dir}")
# #     print(f"Saved rVAD debug chunks to: {debug_rvad_chunks_dir}")
# #     print(f"Written: {stats['num_written']}")
# #     print(f"Continuous crop: {stats['num_continuous_crop']}")
# #     print(f"Rebuilt chunks: {stats['num_rebuild_chunks']}")
# #     print(f"Silero debug chunks saved: {stats['num_silero_debug_chunks_saved']}")
# #     print(f"rVAD debug chunks saved: {stats['num_rvad_debug_chunks_saved']}")
# #     print(f"Missing media: {stats['num_missing_media']}")
# #     print(f"Failed extraction/read: {stats['num_extract_failed']}")
# #     print(f"Skipped no speech: {stats['num_skipped_no_speech']}")
# #     print(f"Skipped no selected chunks: {stats['num_skipped_no_selected_chunks']}")
# #     print(f"Skipped low selected-text coverage: {stats['num_skipped_low_selection_coverage']}")
# #     print(f"Skipped fragmented selection: {stats['num_skipped_fragmented_selection']}")
# #     print(f"Skipped verification failed: {stats['num_skipped_verification_failed']}")
# #     print(f"Skipped low internal speech ratio: {stats['num_skipped_low_speech_ratio']}")
# #     print(f"Skipped total final audio < {min_total_speech_sec:.2f}s: {stats['num_skipped_low_final_speech']}")
# #     print(f"Skipped wrong tone: {stats['num_skipped_wrong_tone']}")


# # if __name__ == "__main__":
# #     build_meld_utterance_audio(
# #         meld_csv_root=Path("./MELD/MELD.Raw"),
# #         meld_media_root=Path("./MELD/MELD.Raw/train_splits"),
# #         output_root=Path("./meld_train_final"),
# #         sr=16000,

# #         allowed_emotions=None,
# #         allowed_splits=("train",),
# #         max_samples=10,
# #         skip_bad_emotions=True,

# #         # VAD
# #         vad_threshold=0.25,
# #         min_speech_duration_ms=60,
# #         speech_pad_ms=20,

# #         # Debug-only VAD chunk export.
# #         # Pipeline still uses Silero. rVAD is saved only for comparison.
# #         save_vad_debug_chunks_enabled=True,
# #         save_silero_debug_chunks=True,
# #         save_rvad_debug_chunks=True,
# #         rvad_min_speech_duration_ms=60,
# #         rvad_merge_gap_ms=80,
# #         rvad_speech_pad_ms=0,

# #         # recall-aware chunk selection
# #         whisper_model_name="large-v3",
# #         min_chunk_sec=0.20,
# #         min_chunk_precision=0.55,
# #         min_chunk_recall=0.25,
# #         min_chunk_substring_similarity=0.70,

# #         # post-selection asymmetric padding and one-pass head/tail repair
# #         use_asymmetric_padding=True,
# #         selected_left_pad_sec=0.06,
# #         selected_right_pad_sec=0.02,
# #         enable_whisper_boundary_trim=True,
# #         enable_head_trim=True,
# #         enable_tail_trim=True,
# #         head_trim_sec=0.15,
# #         tail_trim_sec=0.15,
# #         trim_min_recall=0.50,
# #         trim_min_similarity=0.60,
# #         trim_recall_drop_tolerance=0.10,
# #         trim_similarity_drop_tolerance=0.10,
# #         trim_f1_drop_tolerance=0.15,

# #         # selected-text coverage / fragmentation checks
# #         min_selection_recall=0.55,
# #         min_selection_f1=0.45,
# #         min_selection_similarity=0.55,
# #         fragmented_coverage_threshold=0.45,
# #         fragmented_min_recall=0.65,

# #         # hybrid cleaning
# #         inner_remove_sec_threshold=0.25,
# #         non_speech_min_gap_sec=0.08,
# #         continuous_left_pad_sec=0.04,
# #         continuous_right_pad_sec=0.06,
# #         chunk_merge_gap_sec=0.10,
# #         chunk_silence_between_segments_sec=0.10,

# #         # verify cleaned audio
# #         min_final_similarity=0.60,
# #         min_final_f1=0.45,
# #         min_final_recall=0.50,

# #         # Keep False if pauses matter.
# #         use_final_alignment_refinement=False,
# #         whisperx_model_name="large-v3",
# #         align_left_pad_sec=0.02,
# #         align_right_pad_sec=0.06,
# #         align_merge_gap_sec=0.08,
# #         align_silence_between_segments_sec=0.10,

# #         # filtering
# #         # For full MELD, consider 0.35 instead of 0.8 if you want to keep short utterances.
# #         min_total_speech_sec=0.40,
# #         min_speech_ratio=0.10,

# #         # models
# #         use_flamingo=True,
# #         flamingo_model_id="nvidia/audio-flamingo-next-think-hf",

# #         use_tone_extractor_llm=True,
# #         tone_extractor_model_id="Qwen/Qwen3-14B",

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
# import pandas as pd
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
# # rVAD debug chunks (not used by the pipeline)
# # =========================

# def load_rvad_debug_detector():
#     """
#     Load rVADfast for debug-only VAD chunk export.

#     The main pipeline still uses Silero timestamps. rVAD is used only to save
#     side-by-side chunks so you can listen to what rVAD would have selected.
#     Install if needed:
#         pip install rVADfast audiofile
#     """
#     try:
#         from rVADfast import rVADfast
#         return rVADfast()
#     except Exception as ex:
#         print(f"[WARN] Could not load rVADfast. rVAD debug chunks will be skipped: {ex}")
#         return None


# def _merge_and_filter_vad_intervals(intervals, audio_duration, min_speech_sec=0.06, merge_gap_sec=0.08, pad_sec=0.0):
#     cleaned = []
#     for seg in intervals:
#         start = max(0.0, safe_float(seg.get("start"), 0.0) - pad_sec)
#         end = min(audio_duration, safe_float(seg.get("end"), 0.0) + pad_sec)
#         if end <= start:
#             continue
#         if end - start < min_speech_sec:
#             continue
#         cleaned.append({"start": round(start, 3), "end": round(end, 3)})
#     return merge_intervals(cleaned, gap_sec=merge_gap_sec)


# def get_speech_timestamps_rvad_debug(
#     y_full: np.ndarray,
#     sr: int,
#     rvad_detector,
#     min_speech_duration_ms: int = 60,
#     merge_gap_ms: int = 80,
#     speech_pad_ms: int = 0,
# ):
#     """
#     Return rVAD timestamps in the same format as Silero:
#         [{"start": seconds, "end": seconds}, ...]

#     This function is intentionally debug-only. Its output is not used for
#     filtering, selection, trimming, or final audio creation.
#     """
#     if rvad_detector is None:
#         return []

#     audio_duration = len(y_full) / sr
#     if audio_duration <= 0:
#         return []

#     try:
#         out = rvad_detector(y_full.astype(np.float32), sr)
#     except TypeError:
#         out = rvad_detector(y_full.astype(np.float32), sampling_rate=sr)
#     except Exception as ex:
#         print(f"[WARN] rVAD failed: {ex}")
#         return []

#     intervals = []

#     # Common rVADfast style: (vad_labels, vad_timestamps), where timestamps
#     # may already contain start/end pairs.
#     if isinstance(out, tuple) and len(out) >= 2:
#         labels, timestamps = out[0], out[1]

#         # Case A: timestamps are already intervals.
#         try:
#             for t in timestamps:
#                 if isinstance(t, dict) and "start" in t and "end" in t:
#                     intervals.append({"start": float(t["start"]), "end": float(t["end"])})
#                 elif isinstance(t, (list, tuple, np.ndarray)) and len(t) >= 2:
#                     intervals.append({"start": float(t[0]), "end": float(t[1])})
#         except Exception:
#             intervals = []

#         # Case B: labels are frame-level labels and timestamps are frame times.
#         if not intervals:
#             labels = np.asarray(labels).astype(int).reshape(-1)
#             timestamps = np.asarray(timestamps).reshape(-1)
#             if len(labels) == len(timestamps) and len(labels) > 0:
#                 in_speech = False
#                 start = None
#                 for lab, ts in zip(labels, timestamps):
#                     ts = float(ts)
#                     if lab == 1 and not in_speech:
#                         start = ts
#                         in_speech = True
#                     elif lab == 0 and in_speech:
#                         intervals.append({"start": float(start), "end": ts})
#                         in_speech = False
#                 if in_speech and start is not None:
#                     intervals.append({"start": float(start), "end": audio_duration})

#     # Some wrappers may return only intervals.
#     elif isinstance(out, (list, tuple)):
#         for t in out:
#             if isinstance(t, dict) and "start" in t and "end" in t:
#                 intervals.append({"start": float(t["start"]), "end": float(t["end"])})
#             elif isinstance(t, (list, tuple, np.ndarray)) and len(t) >= 2:
#                 intervals.append({"start": float(t[0]), "end": float(t[1])})

#     return _merge_and_filter_vad_intervals(
#         intervals=intervals,
#         audio_duration=audio_duration,
#         min_speech_sec=min_speech_duration_ms / 1000.0,
#         merge_gap_sec=merge_gap_ms / 1000.0,
#         pad_sec=speech_pad_ms / 1000.0,
#     )


# def save_vad_debug_chunks(
#     y_full: np.ndarray,
#     sr: int,
#     intervals,
#     out_dir: Path,
#     sample_id: str,
#     vad_name: str,
# ):
#     """
#     Save all VAD chunks for listening/debugging.
#     This does not affect the pipeline decisions.
#     """
#     out_dir.mkdir(parents=True, exist_ok=True)
#     saved = []

#     for i, seg in enumerate(intervals):
#         start = safe_float(seg.get("start"), 0.0)
#         end = safe_float(seg.get("end"), 0.0)
#         s = max(0, int(round(start * sr)))
#         e = min(len(y_full), int(round(end * sr)))
#         if e <= s:
#             continue

#         chunk = y_full[s:e].astype(np.float32)
#         path = out_dir / f"{sample_id}_{vad_name}_chunk{i:03d}_{start:.3f}_{end:.3f}.wav"
#         write_wav(path, chunk, sr)
#         saved.append({
#             "chunk_idx": i,
#             "vad_name": vad_name,
#             "audio_path": str(path),
#             "start": round(start, 3),
#             "end": round(end, 3),
#             "duration": round((e - s) / sr, 3),
#         })

#     return saved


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
#         asr_result = asr_model.transcribe(audio, batch_size=1)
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
#     trim_min_recall: float = 0.50,
#     trim_min_similarity: float = 0.60,
#     trim_recall_drop_tolerance: float = 0.10,
#     trim_similarity_drop_tolerance: float = 0.10,
#     trim_f1_drop_tolerance: float = 0.15,
# ):
#     """
#     Accept a proposed head/tail trim only if it reduces contamination without
#     substantially hurting target-utterance coverage.

#     This protects against cutting normal speech endings/beginnings.
#     """
#     if not candidate_score.get("valid_audio", False):
#         return False

#     original_contamination = safe_float(original_score.get("contamination_score", 0), 0)
#     candidate_contamination = safe_float(candidate_score.get("contamination_score", 0), 0)

#     fewer_extra_or_inserted_words = candidate_contamination < original_contamination
#     removes_laughter = (
#         bool(original_score.get("has_laughter_marker", False))
#         and not bool(candidate_score.get("has_laughter_marker", False))
#     )

#     recall_drop = safe_float(original_score.get("recall", 0.0), 0.0) - safe_float(candidate_score.get("recall", 0.0), 0.0)
#     similarity_drop = safe_float(original_score.get("similarity", 0.0), 0.0) - safe_float(candidate_score.get("similarity", 0.0), 0.0)
#     f1_drop = safe_float(original_score.get("f1", 0.0), 0.0) - safe_float(candidate_score.get("f1", 0.0), 0.0)

#     target_recall_floor = max(
#         trim_min_recall,
#         safe_float(original_score.get("recall", 0.0), 0.0) - trim_recall_drop_tolerance,
#     )
#     target_similarity_floor = max(
#         trim_min_similarity,
#         safe_float(original_score.get("similarity", 0.0), 0.0) - trim_similarity_drop_tolerance,
#     )

#     target_still_ok = (
#         safe_float(candidate_score.get("recall", 0.0), 0.0) >= target_recall_floor
#         and safe_float(candidate_score.get("similarity", 0.0), 0.0) >= target_similarity_floor
#         and recall_drop <= trim_recall_drop_tolerance
#         and similarity_drop <= trim_similarity_drop_tolerance
#         and f1_drop <= trim_f1_drop_tolerance
#     )

#     return bool(target_still_ok and (fewer_extra_or_inserted_words or removes_laughter))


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
#     trim_min_recall: float = 0.50,
#     trim_min_similarity: float = 0.60,
#     trim_recall_drop_tolerance: float = 0.10,
#     trim_similarity_drop_tolerance: float = 0.10,
#     trim_f1_drop_tolerance: float = 0.15,
# ):
#     """
#     One-pass boundary repair for selected chunks.

#     It can trim the head if Whisper detects an inserted/extra word at the start,
#     or trim the tail if Whisper detects extra words/laughter at the end. Because
#     Whisper does not tell us where the extra word is, both candidates are tried
#     independently and only the best safe improvement is accepted.

#     Important: this does NOT repeatedly trim. It tries one head candidate and
#     one tail candidate, then picks the safest/best candidate.
#     """
#     start_sec = safe_float(start_sec, 0.0)
#     end_sec = safe_float(end_sec, 0.0)

#     debug = {
#         "enabled": bool(enable_head_trim or enable_tail_trim),
#         "input_start": round(start_sec, 3),
#         "input_end": round(end_sec, 3),
#         "head_trim_sec": round(head_trim_sec, 3),
#         "tail_trim_sec": round(tail_trim_sec, 3),
#         "trim_attempted": False,
#         "trim_accepted": False,
#         "accepted_trim_type": None,
#         "original_score": None,
#         "head_candidate_score": None,
#         "tail_candidate_score": None,
#         "reason": "not_checked",
#     }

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

#     if not score_needs_boundary_trim(original_score):
#         debug["reason"] = "no_extra_inserted_or_laughter_tokens"
#         return start_sec, end_sec, debug

#     debug["trim_attempted"] = True

#     candidates = []

#     if enable_head_trim:
#         candidate_start = min(end_sec - min_remaining_sec, start_sec + head_trim_sec)
#         candidate_start = max(start_sec, candidate_start)
#         if end_sec - candidate_start >= min_remaining_sec and candidate_start > start_sec:
#             head_score = score_audio_interval_against_target(
#                 y_full=y_full,
#                 sr=sr,
#                 start_sec=candidate_start,
#                 end_sec=end_sec,
#                 utterance_text=utterance_text,
#                 whisper_model=whisper_model,
#                 language=language,
#             )
#             debug["head_candidate_score"] = head_score
#             if boundary_trim_is_safe_and_better(
#                 original_score=original_score,
#                 candidate_score=head_score,
#                 trim_min_recall=trim_min_recall,
#                 trim_min_similarity=trim_min_similarity,
#                 trim_recall_drop_tolerance=trim_recall_drop_tolerance,
#                 trim_similarity_drop_tolerance=trim_similarity_drop_tolerance,
#                 trim_f1_drop_tolerance=trim_f1_drop_tolerance,
#             ):
#                 candidates.append({
#                     "trim_type": "head",
#                     "start": candidate_start,
#                     "end": end_sec,
#                     "score": head_score,
#                 })

#     if enable_tail_trim:
#         candidate_end = max(start_sec + min_remaining_sec, end_sec - tail_trim_sec)
#         candidate_end = min(end_sec, candidate_end)
#         if candidate_end - start_sec >= min_remaining_sec and candidate_end < end_sec:
#             tail_score = score_audio_interval_against_target(
#                 y_full=y_full,
#                 sr=sr,
#                 start_sec=start_sec,
#                 end_sec=candidate_end,
#                 utterance_text=utterance_text,
#                 whisper_model=whisper_model,
#                 language=language,
#             )
#             debug["tail_candidate_score"] = tail_score
#             if boundary_trim_is_safe_and_better(
#                 original_score=original_score,
#                 candidate_score=tail_score,
#                 trim_min_recall=trim_min_recall,
#                 trim_min_similarity=trim_min_similarity,
#                 trim_recall_drop_tolerance=trim_recall_drop_tolerance,
#                 trim_similarity_drop_tolerance=trim_similarity_drop_tolerance,
#                 trim_f1_drop_tolerance=trim_f1_drop_tolerance,
#             ):
#                 candidates.append({
#                     "trim_type": "tail",
#                     "start": start_sec,
#                     "end": candidate_end,
#                     "score": tail_score,
#                 })

#     if not candidates:
#         debug["reason"] = "no_safe_better_boundary_trim"
#         return start_sec, end_sec, debug

#     # Pick the candidate with the lowest contamination. Tie-break by higher
#     # recall, then higher similarity.
#     candidates = sorted(
#         candidates,
#         key=lambda c: (
#             safe_float(c["score"].get("contamination_score", 999), 999),
#             -safe_float(c["score"].get("recall", 0.0), 0.0),
#             -safe_float(c["score"].get("similarity", 0.0), 0.0),
#         ),
#     )
#     best = candidates[0]

#     debug["trim_accepted"] = True
#     debug["accepted_trim_type"] = best["trim_type"]
#     debug["output_start"] = round(best["start"], 3)
#     debug["output_end"] = round(best["end"], 3)
#     debug["trimmed_head_sec"] = round(best["start"] - start_sec, 3)
#     debug["trimmed_tail_sec"] = round(end_sec - best["end"], 3)
#     debug["accepted_score"] = best["score"]
#     debug["reason"] = "accepted_safe_better_boundary_trim"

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

#     # one-pass Whisper-validated boundary repair
#     enable_whisper_boundary_trim: bool = True,
#     enable_head_trim: bool = True,
#     enable_tail_trim: bool = True,
#     head_trim_sec: float = 0.30,
#     tail_trim_sec: float = 0.30,
#     trim_min_recall: float = 0.50,
#     trim_min_similarity: float = 0.60,
#     trim_recall_drop_tolerance: float = 0.10,
#     trim_similarity_drop_tolerance: float = 0.10,
#     trim_f1_drop_tolerance: float = 0.15,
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
#     align_left_pad_sec: float = 0.02,
#     align_right_pad_sec: float = 0.06,
#     align_merge_gap_sec: float = 0.08,
#     silence_between_segments_sec: float = 0.10,
# ):
#     y_rebuilt, rebuilt_sr = load_wav_mono(rebuilt_wav_path)
#     if rebuilt_sr != sr:
#         raise ValueError(f"Expected {sr} Hz but got {rebuilt_sr}")

#     rebuilt_duration = len(y_rebuilt) / sr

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

#     rebuilt_word_intervals = extract_word_intervals_from_alignment(aligned)
#     if len(rebuilt_word_intervals) == 0:
#         return None

#     rebuilt_word_intervals = pad_word_intervals(
#         rebuilt_word_intervals,
#         audio_duration=rebuilt_duration,
#         left_pad_sec=align_left_pad_sec,
#         right_pad_sec=align_right_pad_sec,
#     )

#     rebuilt_result = rebuild_audio_from_selected_chunks(
#         y_full=y_rebuilt,
#         sr=sr,
#         selected_intervals=[{"start": w["start"], "end": w["end"]} for w in rebuilt_word_intervals],
#         out_wav_path=output_refined_wav_path,
#         merge_gap_sec=align_merge_gap_sec,
#         silence_between_segments_sec=silence_between_segments_sec,
#     )
#     if rebuilt_result is None:
#         return None

#     source_segments = original_source_intervals

#     refined_source_intervals = []
#     for seg in rebuilt_result["speech_timestamps_final"]:
#         rebuilt_source_start = seg["source_start"]
#         rebuilt_source_end = seg["source_end"]

#         cursor = 0.0
#         for src in source_segments:
#             src_dur = src["end"] - src["start"]

#             inter_start = max(rebuilt_source_start, cursor)
#             inter_end = min(rebuilt_source_end, cursor + src_dur)

#             if inter_end > inter_start:
#                 offset_start = inter_start - cursor
#                 offset_end = inter_end - cursor

#                 refined_source_intervals.append({
#                     "start": round(src["start"] + offset_start, 3),
#                     "end": round(src["start"] + offset_end, 3),
#                 })

#             cursor += src_dur + silence_between_segments_sec

#     refined_source_intervals = merge_intervals(refined_source_intervals, gap_sec=0.01)

#     return {
#         "audio_path": rebuilt_result["audio_path"],
#         "duration": rebuilt_result["duration"],
#         "speech_timestamps_final": rebuilt_result["speech_timestamps_final"],
#         "aligned_word_spans_rebuilt_audio": rebuilt_word_intervals,
#         "refined_source_intervals": refined_source_intervals,
#     }


# # =========================
# # Praat / Parselmouth features for final audio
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
#         "For [Tone], mention emotional cues such as pitch, loudness, speaking rate, pauses, tension, laughter, pace, delivery,"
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
# - Be descriptive, but without unnecessary preamble.
# - Extract the tone from the full text.
# - Be descriptive, mention the vocal delivery, including any acoustic/emotional cues such as pitch, loudness, pace, pauses, tension, laughter, sighing, crying, shouting, whispering, breathiness, or uncertainty if present.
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
#         do_sample=False,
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

# def build_original_timeline_target_text(event):
#     """
#     Alternative/audit target using timestamps relative to the original MELD clip.

#     This is mainly useful for continuous_crop cases, because the continuous crop
#     preserves the original source span. It is NOT the main training target.
#     """
#     tone = strip_tone_prefix(event["tone"])

#     start = safe_float(event["speech_start_original_audio"], 0.0)
#     end = safe_float(event["speech_end_original_audio"], 0.0)

#     text = (
#         f'[speech] <speaker1>: "{event["utterance"]}" '
#         f'from <|{start:.2f}|>s to <|{end:.2f}|>s, '
#         f'[tone] {tone}, '
#         f'[emotion] {event["emotion"]}.'
#     )
#     return text


# def build_cut_audio_target_text(event):
#     """
#     Main target using timestamps relative to the final cropped/rebuilt audio.

#     This should match record["audio_path"].
#     Use this for both:
#         - continuous_crop
#         - rebuild_chunks
#     """
#     tone = strip_tone_prefix(event["tone"])

#     start = safe_float(event["start"], 0.0)
#     end = safe_float(event["end"], 0.0)

#     text = (
#         f'[speech] <speaker1>: "{event["utterance"]}" '
#         f'from <|{start:.2f}|>s to <|{end:.2f}|>s, '
#         f'[tone] {tone}, '
#         f'[emotion] {event["emotion"]}.'
#     )
#     return text


# # =========================
# # Main MELD pipeline
# # =========================

# def build_meld_utterance_audio(
#     meld_csv_root: Path,
#     meld_media_root: Path,
#     output_root: Path,
#     sr: int = 16000,

#     allowed_emotions=None,
#     allowed_splits=("train", "dev", "test"),
#     max_samples: int | None = None,
#     skip_bad_emotions: bool = True,

#     # VAD
#     vad_threshold: float = 0.35,
#     min_speech_duration_ms: int = 120,
#     speech_pad_ms: int = 20,

#     # VAD chunk export.
#     # rVAD is the pipeline VAD. Silero is computed only for saved chunks/comparison.
#     save_vad_debug_chunks_enabled: bool = True,
#     save_silero_debug_chunks: bool = True,
#     save_rvad_debug_chunks: bool = True,
#     rvad_min_speech_duration_ms: int = 60,
#     rvad_merge_gap_ms: int = 80,
#     rvad_speech_pad_ms: int = 0,

#     # chunk select
#     whisper_model_name: str = "large-v3",
#     min_chunk_sec: float = 0.20,
#     min_chunk_precision: float = 0.55,
#     min_chunk_recall: float = 0.25,
#     min_chunk_substring_similarity: float = 0.70,

#     # post-selection asymmetric padding and one-pass boundary repair
#     use_asymmetric_padding: bool = True,
#     selected_left_pad_sec: float = 0.06,
#     selected_right_pad_sec: float = 0.02,
#     enable_whisper_boundary_trim: bool = True,
#     enable_head_trim: bool = True,
#     enable_tail_trim: bool = True,
#     head_trim_sec: float = 0.30,
#     tail_trim_sec: float = 0.30,
#     trim_min_recall: float = 0.50,
#     trim_min_similarity: float = 0.60,
#     trim_recall_drop_tolerance: float = 0.10,
#     trim_similarity_drop_tolerance: float = 0.10,
#     trim_f1_drop_tolerance: float = 0.15,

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
#     chunk_merge_gap_sec: float = 0.10,
#     chunk_silence_between_segments_sec: float = 0.10,

#     # verify cleaned audio
#     min_final_similarity: float = 0.70,
#     min_final_f1: float = 0.55,
#     min_final_recall: float = 0.60,

#     # final alignment on rebuilt audio
#     use_final_alignment_refinement: bool = False,
#     whisperx_model_name: str = "large-v3",
#     align_left_pad_sec: float = 0.02,
#     align_right_pad_sec: float = 0.06,
#     align_merge_gap_sec: float = 0.08,
#     align_silence_between_segments_sec: float = 0.10,

#     # filtering
#     min_total_speech_sec: float = 0.8,
#     min_speech_ratio: float = 0.10,

#     # models
#     use_flamingo: bool = True,
#     flamingo_model_id: str = "nvidia/audio-flamingo-next-think-hf",
#     use_tone_extractor_llm: bool = True,
#     tone_extractor_model_id: str = "Qwen/Qwen3-14B",

#     overwrite_audio: bool = False,
# ):
#     output_utt_audio_dir = output_root / "utterance_audio"
#     output_clean_dir = output_root / "hybrid_cleaned_speech"
#     output_refined_dir = output_root / "aligned_refined_speech"
#     debug_chunks_dir = output_root / "debug_vad_chunks"
#     debug_silero_chunks_dir = debug_chunks_dir / "silero"
#     debug_rvad_chunks_dir = debug_chunks_dir / "rvad"
#     output_jsonl = output_root / "meld_hybrid_pause_aware_audio_timeline.jsonl"
#     skipped_jsonl = output_root / "meld_hybrid_pause_aware_skipped.jsonl"
#     wrong_tone_jsonl = output_root / "meld_hybrid_pause_aware_wrong_tone_skipped.jsonl"
#     debug_jsonl = output_root / "meld_hybrid_pause_aware_debug.jsonl"

#     output_utt_audio_dir.mkdir(parents=True, exist_ok=True)
#     output_clean_dir.mkdir(parents=True, exist_ok=True)
#     output_refined_dir.mkdir(parents=True, exist_ok=True)
#     debug_silero_chunks_dir.mkdir(parents=True, exist_ok=True)
#     debug_rvad_chunks_dir.mkdir(parents=True, exist_ok=True)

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

#     print("Loading rVAD pipeline VAD...")
#     rvad_detector = load_rvad_debug_detector()
#     if rvad_detector is None:
#         raise RuntimeError("rVADfast could not be loaded, but rVAD is now the pipeline VAD. Install it with: pip install rVADfast audiofile")

#     if save_vad_debug_chunks_enabled and save_silero_debug_chunks:
#         print("Loading Silero VAD for debug chunk export only...")
#         vad_model, get_speech_timestamps, read_audio = load_silero_vad()
#     else:
#         vad_model, get_speech_timestamps, read_audio = None, None, None

#     print("Loading Whisper...")
#     whisper_model = load_whisper_asr(model_name=whisper_model_name)

#     if use_final_alignment_refinement:
#         print("Loading WhisperX...")
#         whisperx_module, whisperx_asr_model, whisperx_device = load_whisperx_models(
#             asr_model_name=whisperx_model_name,
#         )
#     else:
#         whisperx_module, whisperx_asr_model, whisperx_device = None, None, None

#     if use_flamingo:
#         print("Loading Flamingo...")
#         flamingo_model, flamingo_processor = load_flamingo_next(
#             model_id=flamingo_model_id,
#         )
#     else:
#         flamingo_model, flamingo_processor = None, None

#     # Do NOT load Qwen here.
#     # Qwen speech/tone extraction is intentionally deferred until after the
#     # first pass finishes and Flamingo has been offloaded from GPU memory.
#     model_llm, tokenizer_llm = None, None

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
#         "num_skipped_wrong_tone": 0,
#         "num_continuous_crop": 0,
#         "num_rebuild_chunks": 0,
#         "num_silero_debug_chunks_saved": 0,
#         "num_rvad_debug_chunks_saved": 0,
#         "num_written": 0,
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
#         output_jsonl.open("w", encoding="utf-8") as f,
#         skipped_jsonl.open("w", encoding="utf-8") as fskip,
#         wrong_tone_jsonl.open("w", encoding="utf-8") as fwrong,
#         debug_jsonl.open("w", encoding="utf-8") as fdebug,
#     ):
#         pending_qwen_records = []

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

#             # ============================================================
#             # Full-utterance shortcut with middle-activity guard.
#             #
#             # rVAD is now the pipeline VAD. Silero is computed only for
#             # side-by-side chunk saving/debugging. The shortcut is accepted only if:
#             #   1) full-clip Whisper matches the gold utterance strongly
#             #   2) Whisper does not contain too many extra words
#             #   3) no suspicious active/laughter-like middle gap is detected
#             # using the rVAD pipeline timestamps
#             # Otherwise, we fall back to the normal rVAD/chunk/rebuild pipeline.
#             # ============================================================
#             rvad_speech_timestamps_debug = get_speech_timestamps_rvad_debug(
#                 y_full=y_full,
#                 sr=sr,
#                 rvad_detector=rvad_detector,
#                 min_speech_duration_ms=rvad_min_speech_duration_ms,
#                 merge_gap_ms=rvad_merge_gap_ms,
#                 speech_pad_ms=rvad_speech_pad_ms,
#             )

#             # IMPORTANT: from this point onward, the pipeline uses rVAD.
#             speech_timestamps_original = rvad_speech_timestamps_debug

#             silero_speech_timestamps_debug = []
#             silero_debug_chunk_wavs = []
#             rvad_debug_chunk_wavs = []

#             if save_vad_debug_chunks_enabled:
#                 if save_silero_debug_chunks and vad_model is not None:
#                     silero_speech_timestamps_debug = get_speech_timestamps_silero(
#                         wav_path=source_wav_path,
#                         model=vad_model,
#                         get_speech_timestamps=get_speech_timestamps,
#                         read_audio=read_audio,
#                         sr=sr,
#                         threshold=vad_threshold,
#                         min_speech_duration_ms=min_speech_duration_ms,
#                         speech_pad_ms=speech_pad_ms,
#                     )
#                     silero_debug_chunk_wavs = save_vad_debug_chunks(
#                         y_full=y_full,
#                         sr=sr,
#                         intervals=silero_speech_timestamps_debug,
#                         out_dir=debug_silero_chunks_dir / sample_id,
#                         sample_id=sample_id,
#                         vad_name="silero",
#                     )
#                     stats["num_silero_debug_chunks_saved"] += len(silero_debug_chunk_wavs)

#                 if save_rvad_debug_chunks:
#                     rvad_debug_chunk_wavs = save_vad_debug_chunks(
#                         y_full=y_full,
#                         sr=sr,
#                         intervals=rvad_speech_timestamps_debug,
#                         out_dir=debug_rvad_chunks_dir / sample_id,
#                         sample_id=sample_id,
#                         vad_name="rvad",
#                     )
#                     stats["num_rvad_debug_chunks_saved"] += len(rvad_debug_chunk_wavs)

#             if len(speech_timestamps_original) == 0:
#                 print(f"[SKIP] No speech detected: {sample_id}")
#                 stats["num_skipped_no_speech"] += 1
#                 write_skipped(fskip, item, sample_id, "no_speech_detected", {
#                     "source_wav": str(source_wav_path),
#                     "media_path": str(media_path),
#                     "speech_timestamps_rvad_pipeline": speech_timestamps_original,
#                     "speech_timestamps_silero_debug": silero_speech_timestamps_debug,
#                     "speech_timestamps_rvad_debug": rvad_speech_timestamps_debug,
#                     "silero_debug_chunk_wavs": silero_debug_chunk_wavs,
#                     "rvad_debug_chunk_wavs": rvad_debug_chunk_wavs,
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

#                 selected_intervals = [
#                     {
#                         "start": 0.0,
#                         "end": round(original_duration, 3),
#                     }
#                 ]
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
#                 )

#                 if len(selected_intervals) == 0:
#                     print(f"[SKIP] No selected chunks after text matching: {sample_id}")
#                     stats["num_skipped_no_selected_chunks"] += 1
#                     write_skipped(fskip, item, sample_id, "no_selected_chunks_after_text_matching", {
#                         "source_wav": str(source_wav_path),
#                         "media_path": str(media_path),
#                         "full_acceptance": full_acceptance,
#                         "speech_timestamps_original": speech_timestamps_original,
#                         "speech_timestamps_rvad_pipeline": speech_timestamps_original,
#                         "speech_timestamps_silero_debug": silero_speech_timestamps_debug,
#                         "speech_timestamps_rvad_debug": rvad_speech_timestamps_debug,
#                         "silero_debug_chunk_wavs": silero_debug_chunk_wavs,
#                         "rvad_debug_chunk_wavs": rvad_debug_chunk_wavs,
#                         "chunk_debug": chunk_debug,
#                     })
#                     continue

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

#             final_audio_path = Path(cleaned_build["audio_path"])
#             final_speech_timestamps = cleaned_build["speech_timestamps_final"]
#             final_source_intervals = cleaned_build["selected_merged_source_intervals"]
#             final_audio_duration = cleaned_build["duration"]
#             aligned_word_spans_rebuilt_audio = []
#             refined = None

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
#                 )

#                 if refined is not None and len(refined["refined_source_intervals"]) > 0:
#                     final_audio_path = Path(refined["audio_path"])
#                     final_speech_timestamps = refined["speech_timestamps_final"]
#                     final_source_intervals = refined["refined_source_intervals"]
#                     final_audio_duration = refined["duration"]
#                     aligned_word_spans_rebuilt_audio = refined["aligned_word_spans_rebuilt_audio"]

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
#                     print(f"[WARN] Flamingo original-audio failed for {sample_id}: {ex}")
#                     tone_original_flamingo_cleaned = "unclear vocal tone"
#                     flamingo_raw_original = ""

#                 # Qwen extraction is deferred until after Flamingo is fully offloaded.
#                 # During the Flamingo/audio-cleaning pass, keep placeholders and
#                 # use the cleaned Flamingo tone as a temporary fallback tone.
#                 qwen_extraction = {
#                     "speech": "",
#                     "tone": "",
#                     "ok": False,
#                     "reason": "deferred_until_after_flamingo_offload" if use_tone_extractor_llm else "disabled",
#                     "qwen_raw": "",
#                 }
#                 extracted_speech_from_flamingo = ""
#                 extracted_tone_from_flamingo = ""
#                 tone_trimmed_llm_extracted = f"[tone]: {tone_trimmed_flamingo}"

#                 # Temporary first-pass tone. If Qwen extraction is enabled, this
#                 # is replaced in the second pass after Flamingo is offloaded.
#                 # The older acoustic-fused LLM path is intentionally bypassed.
#                 tone_llm_fused_with_acoustics = tone_trimmed_llm_extracted
#                 llm_fused_raw = ""
#                 final_tone = tone_trimmed_llm_extracted

#                 if False and is_wrong_tone_output(extracted_tone_from_flamingo):
#                     stats["num_skipped_wrong_tone"] += 1
#                     wrong_tone_debug = {
#                         "reason": "qwen_extracted_wrong_tone",
#                         "audio_path": str(final_audio_path),
#                         "original_audio_path": str(source_wav_path),
#                         "media_path": str(media_path),
#                         "target_emotion": item["emotion"],
#                         "utterance": item["utterance"],
#                         "qwen_extraction": qwen_extraction,
#                         "qwen_extracted_speech": extracted_speech_from_flamingo,
#                         "qwen_extracted_tone": extracted_tone_from_flamingo,
#                         "tone_trimmed_flamingo": tone_trimmed_flamingo,
#                         "flamingo_raw_trimmed": flamingo_raw_trimmed,
#                         "tone_original_flamingo_cleaned": tone_original_flamingo_cleaned,
#                         "flamingo_raw_original": flamingo_raw_original,
#                         "parselmouth_features": acoustic_features,
#                         "parselmouth_acoustic_summary": acoustic_summary,
#                         "cleaning_mode": cleaning_mode,
#                         "cleaning_decision": cleaning_decision,
#                         "speech_timestamps_final": final_speech_timestamps,
#                     }
#                     write_skipped(fskip, item, sample_id, "qwen_extracted_wrong_tone", wrong_tone_debug)
#                     write_skipped(fwrong, item, sample_id, "qwen_extracted_wrong_tone", wrong_tone_debug)
#                     continue

#             else:
#                 tone_trimmed_flamingo = "not generated"
#                 flamingo_raw_trimmed = ""
#                 tone_original_flamingo_cleaned = "not generated"
#                 flamingo_raw_original = ""
#                 tone_trimmed_llm_extracted = "not generated"
#                 tone_llm_fused_with_acoustics = "not generated"
#                 llm_fused_raw = ""
#                 qwen_extraction = {
#                     "speech": "",
#                     "tone": "",
#                     "ok": False,
#                     "reason": "flamingo_disabled",
#                     "qwen_raw": "",
#                 }
#                 extracted_speech_from_flamingo = ""
#                 extracted_tone_from_flamingo = ""
#                 final_tone = "not generated"

#             # ------------------------------------------------------------
#             # Minimal final training event.
#             # Keep this small: everything not needed by the trainer goes to
#             # debug_record below instead of the final JSONL.
#             # ------------------------------------------------------------
#             event = {
#                 "type": "speech_emotion",
#                 "speaker": "speaker1",
#                 "utterance": item["utterance"],
#                 "emotion": item["emotion"],
#                 "tone": final_tone,
#                 "start": 0.0,
#                 "end": round(final_audio_duration, 3),

#                 # Needed only to build alternative_original_timeline_target.
#                 # This target is written at record level, not inside events.
#                 "speech_start_original_audio": speech_start_original_audio,
#                 "speech_end_original_audio": speech_end_original_audio,
#             }

#             # Main target: always relative to record["audio_path"].
#             target_text = build_cut_audio_target_text(event)

#             # Alternative target in the original MELD clip timeline.
#             # Meaningful only for continuous_crop because rebuild_chunks changes
#             # the audio timeline discontinuously.
#             if cleaning_mode == "continuous_crop":
#                 alternative_original_timeline_target = build_original_timeline_target_text(event)
#             else:
#                 alternative_original_timeline_target = None

#             record = {
#                 "id": sample_id,
#                 "dataset": "MELD",
#                 "split": item["split"],
#                 "audio_path": str(final_audio_path),
#                 "target_text": target_text,
#                 "alternative_original_timeline_target": alternative_original_timeline_target,
#                 "instruction": (
#                     "Describe the timestamped speech, vocal tone, "
#                     "and affective event in the audio."
#                 ),
#                 "qwen_extracted_speech": extracted_speech_from_flamingo,
#                 "qwen_extracted_tone": extracted_tone_from_flamingo,
#             }

#             # Heavy audit information is saved separately so the training JSONL
#             # stays small and clean.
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
#                 "original_audio_path": str(source_wav_path),
#                 "media_path": str(media_path),
#                 "source_csv": item["source_csv"],

#                 "target_text": target_text,
#                 "alternative_original_timeline_target": alternative_original_timeline_target,

#                 "tone": final_tone,
#                 "tone_trimmed_flamingo": tone_trimmed_flamingo,
#                 "flamingo_raw_trimmed": flamingo_raw_trimmed,
#                 "tone_original_flamingo_cleaned": tone_original_flamingo_cleaned,
#                 "flamingo_raw_original": flamingo_raw_original,
#                 "tone_trimmed_llm_extracted": tone_trimmed_llm_extracted,
#                 "tone_llm_fused_with_acoustics": tone_llm_fused_with_acoustics,
#                 "llm_fused_raw": llm_fused_raw,
#                 "qwen_extracted_speech": extracted_speech_from_flamingo,
#                 "qwen_extracted_tone": extracted_tone_from_flamingo,
#                 "qwen_speech_tone_extraction": qwen_extraction,

#                 "parselmouth_features": acoustic_features,
#                 "parselmouth_acoustic_summary": acoustic_summary,

#                 "cleaning_mode": cleaning_mode,
#                 "cleaning_status": "hybrid_precision_pause_aware",
#                 "cleaning_decision": cleaning_decision,
#                 "selected_merged_source_intervals": cleaned_build["selected_merged_source_intervals"],

#                 "speech_timestamps_original": speech_timestamps_original,
#                 "speech_timestamps_rvad_pipeline": speech_timestamps_original,
#                 "speech_timestamps_silero_debug": silero_speech_timestamps_debug,
#                 "speech_timestamps_rvad_debug": rvad_speech_timestamps_debug,
#                 "silero_debug_chunk_wavs": silero_debug_chunk_wavs,
#                 "rvad_debug_chunk_wavs": rvad_debug_chunk_wavs,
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

#             if use_tone_extractor_llm and use_flamingo:
#                 pending_qwen_records.append({
#                     "item": item,
#                     "sample_id": sample_id,
#                     "event": event,
#                     "record": record,
#                     "debug_record": debug_record,
#                     "final_audio_path": str(final_audio_path),
#                     "source_wav_path": str(source_wav_path),
#                     "media_path": str(media_path),
#                     "flamingo_raw_trimmed": flamingo_raw_trimmed,
#                     "tone_trimmed_flamingo": tone_trimmed_flamingo,
#                     "flamingo_raw_original": flamingo_raw_original,
#                     "tone_original_flamingo_cleaned": tone_original_flamingo_cleaned,
#                     "acoustic_features": acoustic_features,
#                     "acoustic_summary": acoustic_summary,
#                     "cleaning_mode": cleaning_mode,
#                     "cleaning_decision": cleaning_decision,
#                     "final_speech_timestamps": final_speech_timestamps,
#                 })
#             else:
#                 f.write(json.dumps(record, ensure_ascii=False) + "\n")
#                 fdebug.write(json.dumps(debug_record, ensure_ascii=False) + "\n")
#                 stats["num_written"] += 1

#                 if stats["num_written"] % 25 == 0:
#                     print(f"[OK] Written {stats['num_written']} MELD records")

#         # ------------------------------------------------------------
#         # Second pass: offload Flamingo, then load Qwen and finalize the
#         # records. This avoids keeping Flamingo and Qwen in GPU memory at
#         # the same time.
#         # ------------------------------------------------------------
#         if use_tone_extractor_llm and use_flamingo:
#             print(f"Deferred Qwen extraction records: {len(pending_qwen_records)}")

#             if flamingo_model is not None:
#                 print("Offloading Flamingo before loading Qwen...")
#                 del flamingo_model
#                 flamingo_model = None
#             if flamingo_processor is not None:
#                 del flamingo_processor
#                 flamingo_processor = None

#             if torch.cuda.is_available():
#                 torch.cuda.empty_cache()
#                 torch.cuda.ipc_collect()

#             print("Loading tone extractor LLM after Flamingo offload...")
#             model_llm, tokenizer_llm = load_tone_extractor_llm(
#                 model_id=tone_extractor_model_id,
#             )

#             for pending in pending_qwen_records:
#                 item = pending["item"]
#                 sample_id = pending["sample_id"]
#                 event = pending["event"]
#                 record = pending["record"]
#                 debug_record = pending["debug_record"]
#                 flamingo_raw_trimmed = pending["flamingo_raw_trimmed"]
#                 tone_trimmed_flamingo = pending["tone_trimmed_flamingo"]

#                 if flamingo_raw_trimmed.strip():
#                     try:
#                         qwen_extraction = extract_speech_tone_from_flamingo_raw_with_qwen(
#                             flamingo_raw=flamingo_raw_trimmed,
#                             emotion=item.get("emotion", ""),
#                             model=model_llm,
#                             tokenizer=tokenizer_llm,
#                             max_new_tokens=4000,
#                         )
#                     except Exception as ex:
#                         print(f"[WARN] Qwen speech/tone extractor failed for {sample_id}: {ex}")
#                         qwen_extraction = {
#                             "speech": "",
#                             "tone": "",
#                             "ok": False,
#                             "reason": "exception",
#                             "qwen_raw": "",
#                         }
#                 else:
#                     qwen_extraction = {
#                         "speech": "",
#                         "tone": "",
#                         "ok": False,
#                         "reason": "empty_flamingo_raw",
#                         "qwen_raw": "",
#                     }

#                 extracted_speech_from_flamingo = qwen_extraction.get("speech", "")
#                 extracted_tone_from_flamingo = qwen_extraction.get("tone", "")

#                 if qwen_extraction.get("ok") and extracted_tone_from_flamingo:
#                     final_tone = f"[tone]: {extracted_tone_from_flamingo}"
#                 else:
#                     final_tone = f"[tone]: {tone_trimmed_flamingo}"

#                 if is_wrong_tone_output(extracted_tone_from_flamingo):
#                     stats["num_skipped_wrong_tone"] += 1
#                     wrong_tone_debug = {
#                         "reason": "qwen_extracted_wrong_tone",
#                         "audio_path": pending["final_audio_path"],
#                         "original_audio_path": pending["source_wav_path"],
#                         "media_path": pending["media_path"],
#                         "target_emotion": item.get("emotion"),
#                         "utterance": item.get("utterance"),
#                         "qwen_extraction": qwen_extraction,
#                         "qwen_extracted_speech": extracted_speech_from_flamingo,
#                         "qwen_extracted_tone": extracted_tone_from_flamingo,
#                         "tone_trimmed_flamingo": tone_trimmed_flamingo,
#                         "flamingo_raw_trimmed": flamingo_raw_trimmed,
#                         "tone_original_flamingo_cleaned": pending["tone_original_flamingo_cleaned"],
#                         "flamingo_raw_original": pending["flamingo_raw_original"],
#                         "parselmouth_features": pending["acoustic_features"],
#                         "parselmouth_acoustic_summary": pending["acoustic_summary"],
#                         "cleaning_mode": pending["cleaning_mode"],
#                         "cleaning_decision": pending["cleaning_decision"],
#                         "speech_timestamps_final": pending["final_speech_timestamps"],
#                     }
#                     write_skipped(fskip, item, sample_id, "qwen_extracted_wrong_tone", wrong_tone_debug)
#                     write_skipped(fwrong, item, sample_id, "qwen_extracted_wrong_tone", wrong_tone_debug)
#                     continue

#                 # Rebuild the target now that the final tone is known.
#                 event["tone"] = final_tone
#                 target_text = build_cut_audio_target_text(event)
#                 if pending["cleaning_mode"] == "continuous_crop":
#                     alternative_original_timeline_target = build_original_timeline_target_text(event)
#                 else:
#                     alternative_original_timeline_target = None

#                 record["target_text"] = target_text
#                 record["alternative_original_timeline_target"] = alternative_original_timeline_target
#                 record["qwen_extracted_speech"] = extracted_speech_from_flamingo
#                 record["qwen_extracted_tone"] = extracted_tone_from_flamingo

#                 debug_record["target_text"] = target_text
#                 debug_record["alternative_original_timeline_target"] = alternative_original_timeline_target
#                 debug_record["tone"] = final_tone
#                 debug_record["tone_trimmed_llm_extracted"] = final_tone
#                 debug_record["tone_llm_fused_with_acoustics"] = final_tone
#                 debug_record["qwen_extracted_speech"] = extracted_speech_from_flamingo
#                 debug_record["qwen_extracted_tone"] = extracted_tone_from_flamingo
#                 debug_record["qwen_speech_tone_extraction"] = qwen_extraction

#                 f.write(json.dumps(record, ensure_ascii=False) + "\n")
#                 fdebug.write(json.dumps(debug_record, ensure_ascii=False) + "\n")
#                 stats["num_written"] += 1

#                 if stats["num_written"] % 25 == 0:
#                     print(f"[OK] Written {stats['num_written']} MELD records")

#             if model_llm is not None:
#                 del model_llm
#                 model_llm = None
#             if tokenizer_llm is not None:
#                 del tokenizer_llm
#                 tokenizer_llm = None
#             if torch.cuda.is_available():
#                 torch.cuda.empty_cache()
#                 torch.cuda.ipc_collect()

#     print(f"Saved JSONL: {output_jsonl}")
#     print(f"Saved skipped JSONL: {skipped_jsonl}")
#     print(f"Saved wrong-tone skipped JSONL: {wrong_tone_jsonl}")
#     print(f"Saved debug JSONL: {debug_jsonl}")
#     print(f"Saved utterance audio to: {output_utt_audio_dir}")
#     print(f"Saved hybrid cleaned speech audio to: {output_clean_dir}")
#     print(f"Saved refined speech audio to: {output_refined_dir}")
#     print(f"Saved Silero debug chunks to: {debug_silero_chunks_dir}")
#     print(f"Saved rVAD debug chunks to: {debug_rvad_chunks_dir}")
#     print(f"Written: {stats['num_written']}")
#     print(f"Continuous crop: {stats['num_continuous_crop']}")
#     print(f"Rebuilt chunks: {stats['num_rebuild_chunks']}")
#     print(f"Silero debug chunks saved: {stats['num_silero_debug_chunks_saved']}")
#     print(f"rVAD debug chunks saved: {stats['num_rvad_debug_chunks_saved']}")
#     print(f"Missing media: {stats['num_missing_media']}")
#     print(f"Failed extraction/read: {stats['num_extract_failed']}")
#     print(f"Skipped no speech: {stats['num_skipped_no_speech']}")
#     print(f"Skipped no selected chunks: {stats['num_skipped_no_selected_chunks']}")
#     print(f"Skipped low selected-text coverage: {stats['num_skipped_low_selection_coverage']}")
#     print(f"Skipped fragmented selection: {stats['num_skipped_fragmented_selection']}")
#     print(f"Skipped verification failed: {stats['num_skipped_verification_failed']}")
#     print(f"Skipped low internal speech ratio: {stats['num_skipped_low_speech_ratio']}")
#     print(f"Skipped total final audio < {min_total_speech_sec:.2f}s: {stats['num_skipped_low_final_speech']}")
#     print(f"Skipped wrong tone: {stats['num_skipped_wrong_tone']}")


# if __name__ == "__main__":
#     build_meld_utterance_audio(
#         meld_csv_root=Path("./MELD/MELD.Raw"),
#         meld_media_root=Path("./MELD/MELD.Raw/train_splits"),
#         output_root=Path("./meld_train_final_test"),
#         sr=16000,

#         allowed_emotions=None,
#         allowed_splits=("train",),
#         max_samples=500,
#         skip_bad_emotions=True,

#         # VAD
#         vad_threshold=0.25,
#         min_speech_duration_ms=60,
#         speech_pad_ms=20,

#         # VAD chunk export.
#         # Pipeline uses rVAD. Silero is saved only for comparison.
#         save_vad_debug_chunks_enabled=True,
#         save_silero_debug_chunks=True,
#         save_rvad_debug_chunks=True,
#         rvad_min_speech_duration_ms=60,
#         rvad_merge_gap_ms=80,
#         rvad_speech_pad_ms=0,

#         # recall-aware chunk selection
#         whisper_model_name="large-v3",
#         min_chunk_sec=0.20,
#         min_chunk_precision=0.55,
#         min_chunk_recall=0.25,
#         min_chunk_substring_similarity=0.70,

#         # post-selection asymmetric padding and one-pass head/tail repair
#         use_asymmetric_padding=True,
#         selected_left_pad_sec=0.06,
#         selected_right_pad_sec=0.02,
#         enable_whisper_boundary_trim=True,
#         enable_head_trim=True,
#         enable_tail_trim=True,
#         head_trim_sec=0.15,
#         tail_trim_sec=0.15,
#         trim_min_recall=0.50,
#         trim_min_similarity=0.60,
#         trim_recall_drop_tolerance=0.10,
#         trim_similarity_drop_tolerance=0.10,
#         trim_f1_drop_tolerance=0.15,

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
#         chunk_merge_gap_sec=0.10,
#         chunk_silence_between_segments_sec=0.10,

#         # verify cleaned audio
#         min_final_similarity=0.60,
#         min_final_f1=0.45,
#         min_final_recall=0.50,

#         # Keep False if pauses matter.
#         use_final_alignment_refinement=False,
#         whisperx_model_name="large-v3",
#         align_left_pad_sec=0.02,
#         align_right_pad_sec=0.06,
#         align_merge_gap_sec=0.08,
#         align_silence_between_segments_sec=0.10,

#         # filtering
#         # For full MELD, consider 0.35 instead of 0.8 if you want to keep short utterances.
#         min_total_speech_sec=0.40,
#         min_speech_ratio=0.10,

#         # models
#         use_flamingo=True,
#         flamingo_model_id="nvidia/audio-flamingo-next-think-hf",

#         use_tone_extractor_llm=True,
#         tone_extractor_model_id="Qwen/Qwen3-14B",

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
        asr_result = asr_model.transcribe(audio, batch_size=1)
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
    trim_min_recall: float = 0.50,
    trim_min_similarity: float = 0.60,
    trim_recall_drop_tolerance: float = 0.10,
    trim_similarity_drop_tolerance: float = 0.10,
    trim_f1_drop_tolerance: float = 0.15,
):
    """
    Accept a proposed head/tail trim only if it reduces contamination without
    substantially hurting target-utterance coverage.

    This protects against cutting normal speech endings/beginnings.
    """
    if not candidate_score.get("valid_audio", False):
        return False

    original_contamination = safe_float(original_score.get("contamination_score", 0), 0)
    candidate_contamination = safe_float(candidate_score.get("contamination_score", 0), 0)

    fewer_extra_or_inserted_words = candidate_contamination < original_contamination
    removes_laughter = (
        bool(original_score.get("has_laughter_marker", False))
        and not bool(candidate_score.get("has_laughter_marker", False))
    )

    recall_drop = safe_float(original_score.get("recall", 0.0), 0.0) - safe_float(candidate_score.get("recall", 0.0), 0.0)
    similarity_drop = safe_float(original_score.get("similarity", 0.0), 0.0) - safe_float(candidate_score.get("similarity", 0.0), 0.0)
    f1_drop = safe_float(original_score.get("f1", 0.0), 0.0) - safe_float(candidate_score.get("f1", 0.0), 0.0)

    target_recall_floor = max(
        trim_min_recall,
        safe_float(original_score.get("recall", 0.0), 0.0) - trim_recall_drop_tolerance,
    )
    target_similarity_floor = max(
        trim_min_similarity,
        safe_float(original_score.get("similarity", 0.0), 0.0) - trim_similarity_drop_tolerance,
    )

    target_still_ok = (
        safe_float(candidate_score.get("recall", 0.0), 0.0) >= target_recall_floor
        and safe_float(candidate_score.get("similarity", 0.0), 0.0) >= target_similarity_floor
        and recall_drop <= trim_recall_drop_tolerance
        and similarity_drop <= trim_similarity_drop_tolerance
        and f1_drop <= trim_f1_drop_tolerance
    )

    return bool(target_still_ok and (fewer_extra_or_inserted_words or removes_laughter))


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
    trim_min_recall: float = 0.50,
    trim_min_similarity: float = 0.60,
    trim_recall_drop_tolerance: float = 0.10,
    trim_similarity_drop_tolerance: float = 0.10,
    trim_f1_drop_tolerance: float = 0.15,
):
    """
    One-pass boundary repair for selected chunks.

    It can trim the head if Whisper detects an inserted/extra word at the start,
    or trim the tail if Whisper detects extra words/laughter at the end. Because
    Whisper does not tell us where the extra word is, both candidates are tried
    independently and only the best safe improvement is accepted.

    Important: this does NOT repeatedly trim. It tries one head candidate and
    one tail candidate, then picks the safest/best candidate.
    """
    start_sec = safe_float(start_sec, 0.0)
    end_sec = safe_float(end_sec, 0.0)

    debug = {
        "enabled": bool(enable_head_trim or enable_tail_trim),
        "input_start": round(start_sec, 3),
        "input_end": round(end_sec, 3),
        "head_trim_sec": round(head_trim_sec, 3),
        "tail_trim_sec": round(tail_trim_sec, 3),
        "trim_attempted": False,
        "trim_accepted": False,
        "accepted_trim_type": None,
        "original_score": None,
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
        candidate_start = min(end_sec - min_remaining_sec, start_sec + head_trim_sec)
        candidate_start = max(start_sec, candidate_start)
        if end_sec - candidate_start >= min_remaining_sec and candidate_start > start_sec:
            head_score = score_audio_interval_against_target(
                y_full=y_full,
                sr=sr,
                start_sec=candidate_start,
                end_sec=end_sec,
                utterance_text=utterance_text,
                whisper_model=whisper_model,
                language=language,
            )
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
                    "start": candidate_start,
                    "end": end_sec,
                    "score": head_score,
                })

    if enable_tail_trim:
        candidate_end = max(start_sec + min_remaining_sec, end_sec - tail_trim_sec)
        candidate_end = min(end_sec, candidate_end)
        if candidate_end - start_sec >= min_remaining_sec and candidate_end < end_sec:
            tail_score = score_audio_interval_against_target(
                y_full=y_full,
                sr=sr,
                start_sec=start_sec,
                end_sec=candidate_end,
                utterance_text=utterance_text,
                whisper_model=whisper_model,
                language=language,
            )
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
                    "start": start_sec,
                    "end": candidate_end,
                    "score": tail_score,
                })

    if not candidates:
        debug["reason"] = "no_safe_better_boundary_trim"
        return start_sec, end_sec, debug

    # Pick the candidate with the lowest contamination. Tie-break by higher
    # recall, then higher similarity.
    candidates = sorted(
        candidates,
        key=lambda c: (
            safe_float(c["score"].get("contamination_score", 999), 999),
            -safe_float(c["score"].get("recall", 0.0), 0.0),
            -safe_float(c["score"].get("similarity", 0.0), 0.0),
        ),
    )
    best = candidates[0]

    debug["trim_accepted"] = True
    debug["accepted_trim_type"] = best["trim_type"]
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

    # one-pass Whisper-validated boundary repair
    enable_whisper_boundary_trim: bool = True,
    enable_head_trim: bool = True,
    enable_tail_trim: bool = True,
    head_trim_sec: float = 0.30,
    tail_trim_sec: float = 0.30,
    trim_min_recall: float = 0.50,
    trim_min_similarity: float = 0.60,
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
    align_left_pad_sec: float = 0.02,
    align_right_pad_sec: float = 0.06,
    align_merge_gap_sec: float = 0.08,
    silence_between_segments_sec: float = 0.10,
):
    y_rebuilt, rebuilt_sr = load_wav_mono(rebuilt_wav_path)
    if rebuilt_sr != sr:
        raise ValueError(f"Expected {sr} Hz but got {rebuilt_sr}")

    rebuilt_duration = len(y_rebuilt) / sr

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

    rebuilt_word_intervals = extract_word_intervals_from_alignment(aligned)
    if len(rebuilt_word_intervals) == 0:
        return None

    rebuilt_word_intervals = pad_word_intervals(
        rebuilt_word_intervals,
        audio_duration=rebuilt_duration,
        left_pad_sec=align_left_pad_sec,
        right_pad_sec=align_right_pad_sec,
    )

    rebuilt_result = rebuild_audio_from_selected_chunks(
        y_full=y_rebuilt,
        sr=sr,
        selected_intervals=[{"start": w["start"], "end": w["end"]} for w in rebuilt_word_intervals],
        out_wav_path=output_refined_wav_path,
        merge_gap_sec=align_merge_gap_sec,
        silence_between_segments_sec=silence_between_segments_sec,
    )
    if rebuilt_result is None:
        return None

    source_segments = original_source_intervals

    refined_source_intervals = []
    for seg in rebuilt_result["speech_timestamps_final"]:
        rebuilt_source_start = seg["source_start"]
        rebuilt_source_end = seg["source_end"]

        cursor = 0.0
        for src in source_segments:
            src_dur = src["end"] - src["start"]

            inter_start = max(rebuilt_source_start, cursor)
            inter_end = min(rebuilt_source_end, cursor + src_dur)

            if inter_end > inter_start:
                offset_start = inter_start - cursor
                offset_end = inter_end - cursor

                refined_source_intervals.append({
                    "start": round(src["start"] + offset_start, 3),
                    "end": round(src["start"] + offset_end, 3),
                })

            cursor += src_dur + silence_between_segments_sec

    refined_source_intervals = merge_intervals(refined_source_intervals, gap_sec=0.01)

    return {
        "audio_path": rebuilt_result["audio_path"],
        "duration": rebuilt_result["duration"],
        "speech_timestamps_final": rebuilt_result["speech_timestamps_final"],
        "aligned_word_spans_rebuilt_audio": rebuilt_word_intervals,
        "refined_source_intervals": refined_source_intervals,
    }


# =========================
# Praat / Parselmouth features for final audio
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
        "For [Tone], mention emotional cues such as pitch, loudness, speaking rate, pauses, tension, laughter, pace, delivery,"
        "sighing, uncertainty, crying, shouting, whispering, or breathiness if audible. "
        "Be descriptive but do not add details not supported by the audio. "
        # "Final answer after thinking must be one phrase in the format "
        # "[tone]: description."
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
- Use the full text, including any <think> trace and final answer.
- The speech is the transcript/spoken words if present.
- The speech is usually scattered in segments between quotation marks; concatenate quoted speech spans without repetition.
- Be descriptive, but without unnecessary preamble.
- Do not use the tone if mentioned explicitly, extract the tone from the full text.
- Be descriptive, mention the vocal delivery, including any acoustic/emotional cues such as pitch, loudness, pace, pauses, tension, laughter, sighing, crying, shouting, whispering, breathiness, or uncertainty if present.
- Do not add details not supported by the text.
- The extracted tone should be consistent with the given emotion.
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

    # Qwen3 supports enable_thinking=True in recent Transformers versions.
    # The fallback keeps the script compatible with older tokenizer wrappers.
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
        do_sample=False,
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

def build_original_timeline_target_text(event):
    """
    Alternative/audit target using timestamps relative to the original MELD clip.

    This is mainly useful for continuous_crop cases, because the continuous crop
    preserves the original source span. It is NOT the main training target.
    """
    tone = strip_tone_prefix(event["tone"])

    start = safe_float(event["speech_start_original_audio"], 0.0)
    end = safe_float(event["speech_end_original_audio"], 0.0)

    text = (
        f'[speech] <speaker1>: "{event["utterance"]}" '
        f'from <|{start:.2f}|>s to <|{end:.2f}|>s, '
        f'[tone] {tone}, '
        f'[emotion] {event["emotion"]}.'
    )
    return text


def build_cut_audio_target_text(event):
    """
    Main target using timestamps relative to the final cropped/rebuilt audio.

    This should match record["audio_path"].
    Use this for both:
        - continuous_crop
        - rebuild_chunks
    """
    tone = strip_tone_prefix(event["tone"])

    start = safe_float(event["start"], 0.0)
    end = safe_float(event["end"], 0.0)

    text = (
        f'[speech] <speaker1>: "{event["utterance"]}" '
        f'from <|{start:.2f}|>s to <|{end:.2f}|>s, '
        f'[tone] {tone}, '
        f'[emotion] {event["emotion"]}.'
    )
    return text


# =========================
# Main MELD pipeline
# =========================

def build_meld_utterance_audio(
    meld_csv_root: Path,
    meld_media_root: Path,
    output_root: Path,
    sr: int = 16000,

    allowed_emotions=None,
    allowed_splits=("train", "dev", "test"),
    max_samples: int | None = None,
    skip_bad_emotions: bool = True,

    # VAD
    vad_threshold: float = 0.35,
    min_speech_duration_ms: int = 120,
    speech_pad_ms: int = 20,

    # chunk select
    whisper_model_name: str = "large-v3",
    min_chunk_sec: float = 0.20,
    min_chunk_precision: float = 0.55,
    min_chunk_recall: float = 0.25,
    min_chunk_substring_similarity: float = 0.70,

    # post-selection asymmetric padding and one-pass boundary repair
    use_asymmetric_padding: bool = True,
    selected_left_pad_sec: float = 0.06,
    selected_right_pad_sec: float = 0.02,
    enable_whisper_boundary_trim: bool = True,
    enable_head_trim: bool = True,
    enable_tail_trim: bool = True,
    head_trim_sec: float = 0.30,
    tail_trim_sec: float = 0.30,
    trim_min_recall: float = 0.50,
    trim_min_similarity: float = 0.60,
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
    chunk_merge_gap_sec: float = 0.10,
    chunk_silence_between_segments_sec: float = 0.10,

    # verify cleaned audio
    min_final_similarity: float = 0.70,
    min_final_f1: float = 0.55,
    min_final_recall: float = 0.60,

    # final alignment on rebuilt audio
    use_final_alignment_refinement: bool = False,
    whisperx_model_name: str = "large-v3",
    align_left_pad_sec: float = 0.02,
    align_right_pad_sec: float = 0.06,
    align_merge_gap_sec: float = 0.08,
    align_silence_between_segments_sec: float = 0.10,

    # filtering
    min_total_speech_sec: float = 0.8,
    min_speech_ratio: float = 0.10,

    # models
    use_flamingo: bool = True,
    flamingo_model_id: str = "nvidia/audio-flamingo-next-think-hf",
    use_tone_extractor_llm: bool = True,
    tone_extractor_model_id: str = "Qwen/Qwen3-14B",

    overwrite_audio: bool = False,
):
    output_utt_audio_dir = output_root / "utterance_audio"
    output_clean_dir = output_root / "hybrid_cleaned_speech"
    output_refined_dir = output_root / "aligned_refined_speech"
    output_jsonl = output_root / "meld_hybrid_pause_aware_audio_timeline.jsonl"
    skipped_jsonl = output_root / "meld_hybrid_pause_aware_skipped.jsonl"
    wrong_tone_jsonl = output_root / "meld_hybrid_pause_aware_wrong_tone_skipped.jsonl"
    debug_jsonl = output_root / "meld_hybrid_pause_aware_debug.jsonl"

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

    print("Loading Silero VAD...")
    vad_model, get_speech_timestamps, read_audio = load_silero_vad()

    print("Loading Whisper...")
    whisper_model = load_whisper_asr(model_name=whisper_model_name)

    if use_final_alignment_refinement:
        print("Loading WhisperX...")
        whisperx_module, whisperx_asr_model, whisperx_device = load_whisperx_models(
            asr_model_name=whisperx_model_name,
        )
    else:
        whisperx_module, whisperx_asr_model, whisperx_device = None, None, None

    if use_flamingo:
        print("Loading Flamingo...")
        flamingo_model, flamingo_processor = load_flamingo_next(
            model_id=flamingo_model_id,
        )
    else:
        flamingo_model, flamingo_processor = None, None

    # Do NOT load Qwen here.
    # Qwen speech/tone extraction is intentionally deferred until after the
    # first pass finishes and Flamingo has been offloaded from GPU memory.
    model_llm, tokenizer_llm = None, None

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
        "num_skipped_wrong_tone": 0,
        "num_continuous_crop": 0,
        "num_rebuild_chunks": 0,
        "num_written": 0,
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
        output_jsonl.open("w", encoding="utf-8") as f,
        skipped_jsonl.open("w", encoding="utf-8") as fskip,
        wrong_tone_jsonl.open("w", encoding="utf-8") as fwrong,
        debug_jsonl.open("w", encoding="utf-8") as fdebug,
    ):
        pending_qwen_records = []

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

            # ============================================================
            # Full-utterance shortcut with middle-activity guard.
            #
            # We still run VAD first because Whisper can ignore laughter or
            # non-verbal activity in the middle and return a clean transcript.
            # The shortcut is accepted only if:
            #   1) full-clip Whisper matches the gold utterance strongly
            #   2) Whisper does not contain too many extra words
            #   3) no suspicious active/laughter-like middle gap is detected
            # Otherwise, we fall back to the normal VAD/chunk/rebuild pipeline.
            # ============================================================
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

            final_audio_path = Path(cleaned_build["audio_path"])
            final_speech_timestamps = cleaned_build["speech_timestamps_final"]
            final_source_intervals = cleaned_build["selected_merged_source_intervals"]
            final_audio_duration = cleaned_build["duration"]
            aligned_word_spans_rebuilt_audio = []
            refined = None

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
                )

                if refined is not None and len(refined["refined_source_intervals"]) > 0:
                    final_audio_path = Path(refined["audio_path"])
                    final_speech_timestamps = refined["speech_timestamps_final"]
                    final_source_intervals = refined["refined_source_intervals"]
                    final_audio_duration = refined["duration"]
                    aligned_word_spans_rebuilt_audio = refined["aligned_word_spans_rebuilt_audio"]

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
                    print(f"[WARN] Flamingo original-audio failed for {sample_id}: {ex}")
                    tone_original_flamingo_cleaned = "unclear vocal tone"
                    flamingo_raw_original = ""

                # Qwen extraction is deferred until after Flamingo is fully offloaded.
                # During the Flamingo/audio-cleaning pass, keep placeholders and
                # use the cleaned Flamingo tone as a temporary fallback tone.
                qwen_extraction = {
                    "speech": "",
                    "tone": "",
                    "ok": False,
                    "reason": "deferred_until_after_flamingo_offload" if use_tone_extractor_llm else "disabled",
                    "qwen_raw": "",
                }
                extracted_speech_from_flamingo = ""
                extracted_tone_from_flamingo = ""
                tone_trimmed_llm_extracted = f"[tone]: {tone_trimmed_flamingo}"

                # Temporary first-pass tone. If Qwen extraction is enabled, this
                # is replaced in the second pass after Flamingo is offloaded.
                # The older acoustic-fused LLM path is intentionally bypassed.
                tone_llm_fused_with_acoustics = tone_trimmed_llm_extracted
                llm_fused_raw = ""
                final_tone = tone_trimmed_llm_extracted

                if False and is_wrong_tone_output(extracted_tone_from_flamingo):
                    stats["num_skipped_wrong_tone"] += 1
                    wrong_tone_debug = {
                        "reason": "qwen_extracted_wrong_tone",
                        "audio_path": str(final_audio_path),
                        "original_audio_path": str(source_wav_path),
                        "media_path": str(media_path),
                        "target_emotion": item["emotion"],
                        "utterance": item["utterance"],
                        "qwen_extraction": qwen_extraction,
                        "qwen_extracted_speech": extracted_speech_from_flamingo,
                        "qwen_extracted_tone": extracted_tone_from_flamingo,
                        "tone_trimmed_flamingo": tone_trimmed_flamingo,
                        "flamingo_raw_trimmed": flamingo_raw_trimmed,
                        "tone_original_flamingo_cleaned": tone_original_flamingo_cleaned,
                        "flamingo_raw_original": flamingo_raw_original,
                        "parselmouth_features": acoustic_features,
                        "parselmouth_acoustic_summary": acoustic_summary,
                        "cleaning_mode": cleaning_mode,
                        "cleaning_decision": cleaning_decision,
                        "speech_timestamps_final": final_speech_timestamps,
                    }
                    write_skipped(fskip, item, sample_id, "qwen_extracted_wrong_tone", wrong_tone_debug)
                    write_skipped(fwrong, item, sample_id, "qwen_extracted_wrong_tone", wrong_tone_debug)
                    continue

            else:
                tone_trimmed_flamingo = "not generated"
                flamingo_raw_trimmed = ""
                tone_original_flamingo_cleaned = "not generated"
                flamingo_raw_original = ""
                tone_trimmed_llm_extracted = "not generated"
                tone_llm_fused_with_acoustics = "not generated"
                llm_fused_raw = ""
                qwen_extraction = {
                    "speech": "",
                    "tone": "",
                    "ok": False,
                    "reason": "flamingo_disabled",
                    "qwen_raw": "",
                }
                extracted_speech_from_flamingo = ""
                extracted_tone_from_flamingo = ""
                final_tone = "not generated"

            # ------------------------------------------------------------
            # Minimal final training event.
            # Keep this small: everything not needed by the trainer goes to
            # debug_record below instead of the final JSONL.
            # ------------------------------------------------------------
            event = {
                "type": "speech_emotion",
                "speaker": "speaker1",
                "utterance": item["utterance"],
                "emotion": item["emotion"],
                "tone": final_tone,
                "start": 0.0,
                "end": round(final_audio_duration, 3),

                # Needed only to build alternative_original_timeline_target.
                # This target is written at record level, not inside events.
                "speech_start_original_audio": speech_start_original_audio,
                "speech_end_original_audio": speech_end_original_audio,
            }

            # Main target: always relative to record["audio_path"].
            target_text = build_cut_audio_target_text(event)

            # Alternative target in the original MELD clip timeline.
            # Meaningful only for continuous_crop because rebuild_chunks changes
            # the audio timeline discontinuously.
            if cleaning_mode == "continuous_crop":
                alternative_original_timeline_target = build_original_timeline_target_text(event)
            else:
                alternative_original_timeline_target = None

            record = {
                "id": sample_id,
                "dataset": "MELD",
                "split": item["split"],
                "audio_path": str(final_audio_path),
                "target_text": target_text,
                "alternative_original_timeline_target": alternative_original_timeline_target,
                "instruction": (
                    "Describe the timestamped speech, vocal tone, "
                    "and affective event in the audio."
                ),
                "qwen_extracted_speech": extracted_speech_from_flamingo,
                "qwen_extracted_tone": extracted_tone_from_flamingo,
            }

            # Heavy audit information is saved separately so the training JSONL
            # stays small and clean.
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
                "original_audio_path": str(source_wav_path),
                "media_path": str(media_path),
                "source_csv": item["source_csv"],

                "target_text": target_text,
                "alternative_original_timeline_target": alternative_original_timeline_target,

                "tone": final_tone,
                "tone_trimmed_flamingo": tone_trimmed_flamingo,
                "flamingo_raw_trimmed": flamingo_raw_trimmed,
                "tone_original_flamingo_cleaned": tone_original_flamingo_cleaned,
                "flamingo_raw_original": flamingo_raw_original,
                "tone_trimmed_llm_extracted": tone_trimmed_llm_extracted,
                "tone_llm_fused_with_acoustics": tone_llm_fused_with_acoustics,
                "llm_fused_raw": llm_fused_raw,
                "qwen_extracted_speech": extracted_speech_from_flamingo,
                "qwen_extracted_tone": extracted_tone_from_flamingo,
                "qwen_speech_tone_extraction": qwen_extraction,

                "parselmouth_features": acoustic_features,
                "parselmouth_acoustic_summary": acoustic_summary,

                "cleaning_mode": cleaning_mode,
                "cleaning_status": "hybrid_precision_pause_aware",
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

            if use_tone_extractor_llm and use_flamingo:
                pending_qwen_records.append({
                    "item": item,
                    "sample_id": sample_id,
                    "event": event,
                    "record": record,
                    "debug_record": debug_record,
                    "final_audio_path": str(final_audio_path),
                    "source_wav_path": str(source_wav_path),
                    "media_path": str(media_path),
                    "flamingo_raw_trimmed": flamingo_raw_trimmed,
                    "tone_trimmed_flamingo": tone_trimmed_flamingo,
                    "flamingo_raw_original": flamingo_raw_original,
                    "tone_original_flamingo_cleaned": tone_original_flamingo_cleaned,
                    "acoustic_features": acoustic_features,
                    "acoustic_summary": acoustic_summary,
                    "cleaning_mode": cleaning_mode,
                    "cleaning_decision": cleaning_decision,
                    "final_speech_timestamps": final_speech_timestamps,
                })
            else:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
                fdebug.write(json.dumps(debug_record, ensure_ascii=False) + "\n")
                stats["num_written"] += 1

                if stats["num_written"] % 25 == 0:
                    print(f"[OK] Written {stats['num_written']} MELD records")

        # ------------------------------------------------------------
        # Second pass: offload Flamingo, then load Qwen and finalize the
        # records. This avoids keeping Flamingo and Qwen in GPU memory at
        # the same time.
        # ------------------------------------------------------------
        if use_tone_extractor_llm and use_flamingo:
            print(f"Deferred Qwen extraction records: {len(pending_qwen_records)}")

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

            print("Loading tone extractor LLM after Flamingo offload...")
            model_llm, tokenizer_llm = load_tone_extractor_llm(
                model_id=tone_extractor_model_id,
            )

            for pending in pending_qwen_records:
                item = pending["item"]
                sample_id = pending["sample_id"]
                event = pending["event"]
                record = pending["record"]
                debug_record = pending["debug_record"]
                flamingo_raw_trimmed = pending["flamingo_raw_trimmed"]
                tone_trimmed_flamingo = pending["tone_trimmed_flamingo"]

                if flamingo_raw_trimmed.strip():
                    try:
                        qwen_extraction = extract_speech_tone_from_flamingo_raw_with_qwen(
                            flamingo_raw=flamingo_raw_trimmed,
                            emotion=item.get("emotion", ""),
                            model=model_llm,
                            tokenizer=tokenizer_llm,
                            max_new_tokens=4000,
                        )
                    except Exception as ex:
                        print(f"[WARN] Qwen speech/tone extractor failed for {sample_id}: {ex}")
                        qwen_extraction = {
                            "speech": "",
                            "tone": "",
                            "ok": False,
                            "reason": "exception",
                            "qwen_raw": "",
                        }
                else:
                    qwen_extraction = {
                        "speech": "",
                        "tone": "",
                        "ok": False,
                        "reason": "empty_flamingo_raw",
                        "qwen_raw": "",
                    }

                extracted_speech_from_flamingo = qwen_extraction.get("speech", "")
                extracted_tone_from_flamingo = qwen_extraction.get("tone", "")

                if qwen_extraction.get("ok") and extracted_tone_from_flamingo:
                    final_tone = f"[tone]: {extracted_tone_from_flamingo}"
                else:
                    final_tone = f"[tone]: {tone_trimmed_flamingo}"

                if is_wrong_tone_output(extracted_tone_from_flamingo):
                    stats["num_skipped_wrong_tone"] += 1
                    wrong_tone_debug = {
                        "reason": "qwen_extracted_wrong_tone",
                        "audio_path": pending["final_audio_path"],
                        "original_audio_path": pending["source_wav_path"],
                        "media_path": pending["media_path"],
                        "target_emotion": item.get("emotion"),
                        "utterance": item.get("utterance"),
                        "qwen_extraction": qwen_extraction,
                        "qwen_extracted_speech": extracted_speech_from_flamingo,
                        "qwen_extracted_tone": extracted_tone_from_flamingo,
                        "tone_trimmed_flamingo": tone_trimmed_flamingo,
                        "flamingo_raw_trimmed": flamingo_raw_trimmed,
                        "tone_original_flamingo_cleaned": pending["tone_original_flamingo_cleaned"],
                        "flamingo_raw_original": pending["flamingo_raw_original"],
                        "parselmouth_features": pending["acoustic_features"],
                        "parselmouth_acoustic_summary": pending["acoustic_summary"],
                        "cleaning_mode": pending["cleaning_mode"],
                        "cleaning_decision": pending["cleaning_decision"],
                        "speech_timestamps_final": pending["final_speech_timestamps"],
                    }
                    write_skipped(fskip, item, sample_id, "qwen_extracted_wrong_tone", wrong_tone_debug)
                    write_skipped(fwrong, item, sample_id, "qwen_extracted_wrong_tone", wrong_tone_debug)
                    continue

                # Rebuild the target now that the final tone is known.
                event["tone"] = final_tone
                target_text = build_cut_audio_target_text(event)
                if pending["cleaning_mode"] == "continuous_crop":
                    alternative_original_timeline_target = build_original_timeline_target_text(event)
                else:
                    alternative_original_timeline_target = None

                record["target_text"] = target_text
                record["alternative_original_timeline_target"] = alternative_original_timeline_target
                record["qwen_extracted_speech"] = extracted_speech_from_flamingo
                record["qwen_extracted_tone"] = extracted_tone_from_flamingo

                debug_record["target_text"] = target_text
                debug_record["alternative_original_timeline_target"] = alternative_original_timeline_target
                debug_record["tone"] = final_tone
                debug_record["tone_trimmed_llm_extracted"] = final_tone
                debug_record["tone_llm_fused_with_acoustics"] = final_tone
                debug_record["qwen_extracted_speech"] = extracted_speech_from_flamingo
                debug_record["qwen_extracted_tone"] = extracted_tone_from_flamingo
                debug_record["qwen_speech_tone_extraction"] = qwen_extraction

                f.write(json.dumps(record, ensure_ascii=False) + "\n")
                fdebug.write(json.dumps(debug_record, ensure_ascii=False) + "\n")
                stats["num_written"] += 1

                if stats["num_written"] % 25 == 0:
                    print(f"[OK] Written {stats['num_written']} MELD records")

            if model_llm is not None:
                del model_llm
                model_llm = None
            if tokenizer_llm is not None:
                del tokenizer_llm
                tokenizer_llm = None
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.ipc_collect()

    print(f"Saved JSONL: {output_jsonl}")
    print(f"Saved skipped JSONL: {skipped_jsonl}")
    print(f"Saved wrong-tone skipped JSONL: {wrong_tone_jsonl}")
    print(f"Saved debug JSONL: {debug_jsonl}")
    print(f"Saved utterance audio to: {output_utt_audio_dir}")
    print(f"Saved hybrid cleaned speech audio to: {output_clean_dir}")
    print(f"Saved refined speech audio to: {output_refined_dir}")
    print(f"Written: {stats['num_written']}")
    print(f"Continuous crop: {stats['num_continuous_crop']}")
    print(f"Rebuilt chunks: {stats['num_rebuild_chunks']}")
    print(f"Missing media: {stats['num_missing_media']}")
    print(f"Failed extraction/read: {stats['num_extract_failed']}")
    print(f"Skipped no speech: {stats['num_skipped_no_speech']}")
    print(f"Skipped no selected chunks: {stats['num_skipped_no_selected_chunks']}")
    print(f"Skipped low selected-text coverage: {stats['num_skipped_low_selection_coverage']}")
    print(f"Skipped fragmented selection: {stats['num_skipped_fragmented_selection']}")
    print(f"Skipped verification failed: {stats['num_skipped_verification_failed']}")
    print(f"Skipped low internal speech ratio: {stats['num_skipped_low_speech_ratio']}")
    print(f"Skipped total final audio < {min_total_speech_sec:.2f}s: {stats['num_skipped_low_final_speech']}")
    print(f"Skipped wrong tone: {stats['num_skipped_wrong_tone']}")


if __name__ == "__main__":
    build_meld_utterance_audio(
        meld_csv_root=Path("./MELD/MELD.Raw"),
        meld_media_root=Path("./MELD/MELD.Raw/train_splits"),
        output_root=Path("./meld_train4"),
        sr=16000,

        allowed_emotions=None,
        allowed_splits=("train",),
        max_samples=10,
        skip_bad_emotions=True,

        # VAD
        vad_threshold=0.25,
        min_speech_duration_ms=60,
        speech_pad_ms=20,

        # recall-aware chunk selection
        whisper_model_name="large-v3",
        min_chunk_sec=0.20,
        min_chunk_precision=0.55,
        min_chunk_recall=0.25,
        min_chunk_substring_similarity=0.70,

        # post-selection asymmetric padding and one-pass head/tail repair
        use_asymmetric_padding=True,
        selected_left_pad_sec=0.06,
        selected_right_pad_sec=0.02,
        enable_whisper_boundary_trim=True,
        enable_head_trim=True,
        enable_tail_trim=True,
        head_trim_sec=0.30,
        tail_trim_sec=0.30,
        trim_min_recall=0.50,
        trim_min_similarity=0.60,
        trim_recall_drop_tolerance=0.10,
        trim_similarity_drop_tolerance=0.10,
        trim_f1_drop_tolerance=0.15,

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
        chunk_merge_gap_sec=0.10,
        chunk_silence_between_segments_sec=0.10,

        # verify cleaned audio
        min_final_similarity=0.60,
        min_final_f1=0.45,
        min_final_recall=0.50,

        # Keep False if pauses matter.
        use_final_alignment_refinement=False,
        whisperx_model_name="large-v3",
        align_left_pad_sec=0.02,
        align_right_pad_sec=0.06,
        align_merge_gap_sec=0.08,
        align_silence_between_segments_sec=0.10,

        # filtering
        # For full MELD, consider 0.35 instead of 0.8 if you want to keep short utterances.
        min_total_speech_sec=0.40,
        min_speech_ratio=0.10,

        # models
        use_flamingo=True,
        flamingo_model_id="nvidia/audio-flamingo-next-think-hf",

        use_tone_extractor_llm=True,
        tone_extractor_model_id="Qwen/Qwen3-14B",

        overwrite_audio=False,
    )



