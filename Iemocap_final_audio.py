

from pathlib import Path
from collections import defaultdict
import json
import re
import subprocess
import math
import difflib
import tempfile
import copy

import numpy as np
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

EMOTION_LABEL_MAP = {
    "neu": "neutral",
    "fru": "frustration",
    "ang": "anger",
    "sad": "sadness",
    "hap": "happiness",
    "exc": "excitement",
    "sur": "surprise",
    "fea": "fear",
    "dis": "disgust",
}

VALID_EMOTION_LABELS = set(EMOTION_LABEL_MAP.values())


def normalize_emotion_label(label: str) -> str:
    if label is None:
        return ""

    x = str(label).strip().lower()

    # Optional cleanup if labels ever come prefixed.
    x = re.sub(r"^\[emotion\]\s*:?", "", x, flags=re.IGNORECASE).strip()
    x = re.sub(r"^emotion\s*:?", "", x, flags=re.IGNORECASE).strip()

    # Converts short IEMOCAP codes to full names.
    # If it is already normalized, it stays unchanged.
    return EMOTION_LABEL_MAP.get(x, x)


def token_overlap_stats(chunk_text: str, target_text: str):
    """
    Sequence-aware token overlap statistics.

    The older version used set intersection, which ignored repeated words.
    That can be misleading for utterances like "no no no" or for clips that
    repeat a word from the gold text plus inserted speech. This version uses
    difflib alignment and counts matched token occurrences instead of only
    unique token types.
    """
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

    sm = difflib.SequenceMatcher(None, target_tokens, chunk_tokens)
    matched = []

    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            matched.extend(chunk_tokens[j1:j2])

    precision = len(matched) / max(1, len(chunk_tokens))
    recall = len(matched) / max(1, len(target_tokens))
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

            raw_emotion = d["emotion"]
            emotion = normalize_emotion_label(raw_emotion)

            items.append({
                "utt_id": utt_id,
                "dialogue_id": dialogue_id,
                "speaker_code": speaker_code,
                "start": float(d["start"]),
                "end": float(d["end"]),

                # Keep both: normalized for downstream use, raw for debugging.
                "emotion": emotion,
                "emotion_raw": raw_emotion,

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

def load_silero_vad_model(use_onnx: bool = False):
    """
    Load Silero VAD from the installed `silero-vad` pip package.

    This avoids torch.hub / GitHub runtime loading and uses:
        pip install silero-vad

    Returned objects keep the same interface used by the rest of this script:
        model, get_speech_timestamps, read_audio
    """
    try:
        from silero_vad import (
            load_silero_vad as _load_silero_vad,
            read_audio,
            get_speech_timestamps,
        )
    except ImportError as ex:
        raise ImportError(
            "Could not import the `silero_vad` package. Install it with:\n"
            "    pip install silero-vad\n"
        ) from ex

    model = _load_silero_vad(onnx=use_onnx)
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
# rVAD + VAD debug chunks
# =========================

def load_rvad_debug_detector():
    """
    Load rVADfast.

    In this version, rVAD can be used as the pipeline VAD. Silero can still be
    computed and saved side-by-side for debugging/listening comparison.

    Install if needed:
        pip install rVADfast audiofile
    """
    try:
        from rVADfast import rVADfast
        return rVADfast()
    except Exception as ex:
        print(f"[WARN] Could not load rVADfast. rVAD timestamps/chunks will be skipped: {ex}")
        return None


def _merge_and_filter_vad_intervals(
    intervals,
    audio_duration,
    min_speech_sec: float = 0.06,
    merge_gap_sec: float = 0.08,
    pad_sec: float = 0.0,
):
    cleaned = []
    for seg in intervals:
        start = max(0.0, safe_float(seg.get("start"), 0.0) - pad_sec)
        end = min(audio_duration, safe_float(seg.get("end"), 0.0) + pad_sec)
        if end <= start:
            continue
        if end - start < min_speech_sec:
            continue
        cleaned.append({"start": round(start, 3), "end": round(end, 3)})
    return merge_intervals(cleaned, gap_sec=merge_gap_sec)


def get_speech_timestamps_rvad_debug(
    y_full: np.ndarray,
    sr: int,
    rvad_detector,
    min_speech_duration_ms: int = 60,
    merge_gap_ms: int = 80,
    speech_pad_ms: int = 0,
):
    """
    Return rVAD timestamps in the same format as Silero:
        [{"start": seconds, "end": seconds}, ...]
    """
    if rvad_detector is None:
        return []

    audio_duration = len(y_full) / sr
    if audio_duration <= 0:
        return []

    try:
        out = rvad_detector(y_full.astype(np.float32), sr)
    except TypeError:
        out = rvad_detector(y_full.astype(np.float32), sampling_rate=sr)
    except Exception as ex:
        print(f"[WARN] rVAD failed: {ex}")
        return []

    intervals = []

    if isinstance(out, tuple) and len(out) >= 2:
        labels, timestamps = out[0], out[1]

        # Case A: timestamps are already intervals.
        try:
            for t in timestamps:
                if isinstance(t, dict) and "start" in t and "end" in t:
                    intervals.append({"start": float(t["start"]), "end": float(t["end"])})
                elif isinstance(t, (list, tuple, np.ndarray)) and len(t) >= 2:
                    intervals.append({"start": float(t[0]), "end": float(t[1])})
        except Exception:
            intervals = []

        # Case B: labels are frame-level labels and timestamps are frame times.
        if not intervals:
            labels = np.asarray(labels).astype(int).reshape(-1)
            timestamps = np.asarray(timestamps).reshape(-1)
            if len(labels) == len(timestamps) and len(labels) > 0:
                in_speech = False
                start = None
                for lab, ts in zip(labels, timestamps):
                    ts = float(ts)
                    if lab == 1 and not in_speech:
                        start = ts
                        in_speech = True
                    elif lab == 0 and in_speech:
                        intervals.append({"start": float(start), "end": ts})
                        in_speech = False
                if in_speech and start is not None:
                    intervals.append({"start": float(start), "end": audio_duration})

    elif isinstance(out, (list, tuple)):
        for t in out:
            if isinstance(t, dict) and "start" in t and "end" in t:
                intervals.append({"start": float(t["start"]), "end": float(t["end"])})
            elif isinstance(t, (list, tuple, np.ndarray)) and len(t) >= 2:
                intervals.append({"start": float(t[0]), "end": float(t[1])})

    return _merge_and_filter_vad_intervals(
        intervals=intervals,
        audio_duration=audio_duration,
        min_speech_sec=min_speech_duration_ms / 1000.0,
        merge_gap_sec=merge_gap_ms / 1000.0,
        pad_sec=speech_pad_ms / 1000.0,
    )


def save_vad_debug_chunks(
    y_full: np.ndarray,
    sr: int,
    intervals,
    out_dir: Path,
    sample_id: str,
    vad_name: str,
):
    """
    Save all VAD chunks for listening/debugging.
    This does not by itself affect pipeline decisions.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    saved = []

    for i, seg in enumerate(intervals):
        start = safe_float(seg.get("start"), 0.0)
        end = safe_float(seg.get("end"), 0.0)
        s = max(0, int(round(start * sr)))
        e = min(len(y_full), int(round(end * sr)))
        if e <= s:
            continue

        chunk = y_full[s:e].astype(np.float32)
        path = out_dir / f"{sample_id}_{vad_name}_chunk{i:03d}_{start:.3f}_{end:.3f}.wav"
        write_wav(path, chunk, sr)
        saved.append({
            "chunk_idx": i,
            "vad_name": vad_name,
            "audio_path": str(path),
            "start": round(start, 3),
            "end": round(end, 3),
            "duration": round((e - s) / sr, 3),
        })

    return saved


def get_vad_quality_from_timestamps(wav_path: Path, speech_timestamps, sr: int, y_full=None):
    if y_full is None:
        y_full, loaded_sr = load_wav_mono(wav_path)
        if loaded_sr != sr:
            raise ValueError(f"Expected {sr} Hz but found {loaded_sr}")

    duration = len(y_full) / sr
    speech_duration = interval_duration(speech_timestamps)
    speech_ratio = speech_duration / max(duration, 1e-6)

    return {
        "duration": round(duration, 3),
        "speech_timestamps": speech_timestamps,
        "speech_duration": round(speech_duration, 3),
        "speech_ratio": round(speech_ratio, 3),
    }


def collect_vad_timestamps_and_debug(
    wav_path: Path,
    y_full: np.ndarray,
    sr: int,
    sample_id: str,
    output_vad_debug_dir: Path,
    main_vad: str,
    vad_model,
    get_speech_timestamps,
    read_audio,
    rvad_detector,
    vad_threshold: float,
    min_speech_duration_ms: int,
    speech_pad_ms: int,
    save_vad_debug_chunks_enabled: bool = True,
    save_silero_debug_chunks: bool = True,
    save_rvad_debug_chunks: bool = True,
    rvad_min_speech_duration_ms: int = 60,
    rvad_merge_gap_ms: int = 80,
    rvad_speech_pad_ms: int = 0,
    fallback_to_silero_if_rvad_empty: bool = True,
):
    """
    Compute both VADs for audit, choose one for the pipeline, and optionally
    save side-by-side chunks for listening.
    """
    main_vad = str(main_vad or "rvad").strip().lower()
    if main_vad not in {"rvad", "silero"}:
        raise ValueError(f"main_vad must be 'rvad' or 'silero', got: {main_vad}")

    silero_timestamps = []
    rvad_timestamps = []
    silero_debug_chunk_wavs = []
    rvad_debug_chunk_wavs = []

    if vad_model is not None:
        try:
            silero_timestamps = get_speech_timestamps_silero(
                wav_path=wav_path,
                model=vad_model,
                get_speech_timestamps=get_speech_timestamps,
                read_audio=read_audio,
                sr=sr,
                threshold=vad_threshold,
                min_speech_duration_ms=min_speech_duration_ms,
                speech_pad_ms=speech_pad_ms,
            )
        except Exception as ex:
            print(f"[WARN] Silero VAD failed for {sample_id}: {ex}")
            silero_timestamps = []

    if rvad_detector is not None:
        rvad_timestamps = get_speech_timestamps_rvad_debug(
            y_full=y_full,
            sr=sr,
            rvad_detector=rvad_detector,
            min_speech_duration_ms=rvad_min_speech_duration_ms,
            merge_gap_ms=rvad_merge_gap_ms,
            speech_pad_ms=rvad_speech_pad_ms,
        )

    if save_vad_debug_chunks_enabled:
        sample_debug_dir = output_vad_debug_dir / sample_id
        if save_silero_debug_chunks:
            silero_debug_chunk_wavs = save_vad_debug_chunks(
                y_full=y_full,
                sr=sr,
                intervals=silero_timestamps,
                out_dir=sample_debug_dir,
                sample_id=sample_id,
                vad_name="silero",
            )
        if save_rvad_debug_chunks:
            rvad_debug_chunk_wavs = save_vad_debug_chunks(
                y_full=y_full,
                sr=sr,
                intervals=rvad_timestamps,
                out_dir=sample_debug_dir,
                sample_id=sample_id,
                vad_name="rvad",
            )

    main_vad_used = main_vad
    main_timestamps = rvad_timestamps if main_vad == "rvad" else silero_timestamps
    fallback_used = False

    if (
        main_vad == "rvad"
        and len(main_timestamps) == 0
        and fallback_to_silero_if_rvad_empty
        and len(silero_timestamps) > 0
    ):
        main_vad_used = "silero_fallback_after_empty_rvad"
        main_timestamps = silero_timestamps
        fallback_used = True

    vad_quality = get_vad_quality_from_timestamps(
        wav_path=wav_path,
        speech_timestamps=main_timestamps,
        sr=sr,
        y_full=y_full,
    )

    return {
        "main_vad_requested": main_vad,
        "main_vad_used": main_vad_used,
        "fallback_to_silero_if_rvad_empty": bool(fallback_to_silero_if_rvad_empty),
        "fallback_used": bool(fallback_used),
        "speech_timestamps_pipeline": main_timestamps,
        "speech_timestamps_silero_debug": silero_timestamps,
        "speech_timestamps_rvad_debug": rvad_timestamps,
        "silero_debug_chunk_wavs": silero_debug_chunk_wavs,
        "rvad_debug_chunk_wavs": rvad_debug_chunk_wavs,
        "vad_quality": vad_quality,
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
        asr_result = asr_model.transcribe(audio, batch_size=1, language="en")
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


def token_edit_distance(a_tokens, b_tokens):
    """
    Levenshtein edit distance over token lists.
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

    This explicitly separates insertions from substitutions/deletions.
    Insertions are dangerous in this cleaning task because they usually mean
    the selected chunk contains extra non-target speech.
    """
    n = len(target_tokens)
    m = len(asr_tokens)

    # Each cell stores: (total_cost, substitutions, deletions, insertions)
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
    - avoid keeping long right-tail contamination caused by VAD padding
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
    This tracks inserted/extra tokens because they usually indicate unrelated speech.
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
    contamination_score = (
        len(extra_tokens)
        + 2 * edit_counts["insertions"]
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
    )


def boundary_trim_is_safe_and_better(
    original_score: dict,
    candidate_score: dict,
    trim_min_recall: float | None = None,
    trim_min_similarity: float | None = None,
    trim_recall_drop_tolerance: float = 0.0,
    trim_similarity_drop_tolerance: float = 0.0,
    trim_f1_drop_tolerance: float = 0.0,

    # Default keeps the older behavior. The final post-WhisperX grid pass can
    # relax this so a tiny metric-preserving tail cut is still allowed when the
    # second speaker is audible but Whisper does not transcribe it as an
    # inserted token.
    require_contamination_improvement: bool = True,
    allow_equal_contamination_if_shorter: bool = False,
    min_trim_sec_for_equal_contamination: float = 0.01,
):
    """
    Accept a head/tail trim by comparing it to the pre-trim interval.

    Default behavior:
    - candidate must reduce contamination
    - recall/similarity/F1 must not drop beyond tolerance

    Final post-WhisperX behavior can optionally allow a shorter candidate with
    equal contamination, because very short other-speaker tails are sometimes
    audible but not transcribed by Whisper. This relaxed path is intended only
    for the final post-WhisperX cleanup, not for early chunk selection.
    """
    if not candidate_score.get("valid_audio", False):
        return False

    original_contamination = safe_float(original_score.get("contamination_score", 0), 0)
    candidate_contamination = safe_float(candidate_score.get("contamination_score", 0), 0)

    original_duration = safe_float(original_score.get("duration", 0.0), 0.0)
    candidate_duration = safe_float(candidate_score.get("duration", 0.0), 0.0)
    duration_reduction = max(0.0, original_duration - candidate_duration)

    contamination_improved = candidate_contamination < original_contamination

    equal_or_better_contamination_and_shorter = (
        allow_equal_contamination_if_shorter
        and candidate_contamination <= original_contamination
        and duration_reduction >= safe_float(min_trim_sec_for_equal_contamination, 0.0)
    )

    contamination_condition = (
        contamination_improved
        if require_contamination_improvement
        else (contamination_improved or equal_or_better_contamination_and_shorter)
    )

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
        "require_contamination_improvement": bool(require_contamination_improvement),
        "allow_equal_contamination_if_shorter": bool(allow_equal_contamination_if_shorter),
        "min_trim_sec_for_equal_contamination": round(
            safe_float(min_trim_sec_for_equal_contamination, 0.0), 4
        ),
        "original_contamination_score": round(original_contamination, 4),
        "candidate_contamination_score": round(candidate_contamination, 4),
        "contamination_improved": bool(contamination_improved),
        "duration_reduction": round(duration_reduction, 4),
        "equal_or_better_contamination_and_shorter": bool(equal_or_better_contamination_and_shorter),
        "contamination_condition": bool(contamination_condition),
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

    return bool(contamination_condition and target_match_not_hurt_too_much)


def asr_metric_drop_guard_is_safe(
    original_score: dict,
    candidate_score: dict,
    guard_name: str = "main",
    max_metric_drop: float = 0.0,
    metrics=("precision", "recall", "f1", "similarity"),
):
    """
    Relative ASR metric guard.

    The candidate is accepted only if every selected metric is preserved
    relative to the original interval for the same ASR model.

    With max_metric_drop=0.0:
        candidate_metric >= original_metric

    This intentionally does NOT require zero insertions and does NOT require
    insertion/contamination improvement. Those are handled separately by the
    normal boundary-trim improvement logic. This guard only answers:
        "Did this crop make the ASR-vs-gold match worse for this model?"
    """
    guard_name = str(guard_name or "asr")

    if original_score is None or candidate_score is None:
        return False, {
            "enabled": True,
            "guard_name": guard_name,
            "passed": False,
            "reason": "missing_original_or_candidate_score",
        }

    if not original_score.get("valid_audio", True):
        return False, {
            "enabled": True,
            "guard_name": guard_name,
            "passed": False,
            "reason": "original_score_invalid_audio",
        }

    if not candidate_score.get("valid_audio", False):
        return False, {
            "enabled": True,
            "guard_name": guard_name,
            "passed": False,
            "reason": "candidate_score_invalid_audio",
        }

    max_metric_drop = max(0.0, safe_float(max_metric_drop, 0.0))
    metric_results = {}
    failed_metrics = []

    for metric in metrics:
        original_value = safe_float(original_score.get(metric), 0.0)
        candidate_value = safe_float(candidate_score.get(metric), 0.0)
        drop = original_value - candidate_value
        passed = drop <= max_metric_drop + 1e-9

        metric_results[metric] = {
            "original": round(original_value, 4),
            "candidate": round(candidate_value, 4),
            "drop": round(drop, 4),
            "max_allowed_drop": round(max_metric_drop, 4),
            "passed": bool(passed),
        }

        if not passed:
            failed_metrics.append(metric)

    passed = len(failed_metrics) == 0

    return bool(passed), {
        "enabled": True,
        "guard_name": guard_name,
        "passed": bool(passed),
        "reason": "passed" if passed else "metric_drop",
        "metrics_checked": list(metrics),
        "failed_metrics": failed_metrics,
        "metric_results": metric_results,
        "max_metric_drop": round(max_metric_drop, 4),
        "original_asr_text": original_score.get("asr_text", ""),
        "candidate_asr_text": candidate_score.get("asr_text", ""),
    }


def weak_boundary_guard_is_safe(
    original_weak_score: dict,
    candidate_weak_score: dict,
    max_metric_drop: float = 0.0,
    metrics=("precision", "recall", "f1", "similarity"),
    require_no_new_insertions: bool = False,
    require_no_contamination_increase: bool = False,
):
    """
    Backward-compatible wrapper for the tiny/base Whisper guard.

    Current intended behavior:
    - compare tiny/base original vs tiny/base candidate
    - reject if any selected metric drops
    - do not reject only because insertions remain
    - do not reject only because contamination remains

    The insertion/contamination arguments are kept only for compatibility with
    older call sites/debug configs. They are no longer part of the recommended
    strict boundary-phoneme guard.
    """
    passed, debug = asr_metric_drop_guard_is_safe(
        original_score=original_weak_score,
        candidate_score=candidate_weak_score,
        guard_name="weak_boundary_guard",
        max_metric_drop=max_metric_drop,
        metrics=metrics,
    )

    original_insertions = safe_float((original_weak_score or {}).get("token_insertions", 0), 0)
    candidate_insertions = safe_float((candidate_weak_score or {}).get("token_insertions", 0), 0)
    original_contamination = safe_float((original_weak_score or {}).get("contamination_score", 0), 0)
    candidate_contamination = safe_float((candidate_weak_score or {}).get("contamination_score", 0), 0)

    debug.update({
        "require_no_new_insertions": bool(require_no_new_insertions),
        "original_token_insertions": round(original_insertions, 4),
        "candidate_token_insertions": round(candidate_insertions, 4),
        "insertions_not_worse": bool(candidate_insertions <= original_insertions),
        "require_no_contamination_increase": bool(require_no_contamination_increase),
        "original_contamination_score": round(original_contamination, 4),
        "candidate_contamination_score": round(candidate_contamination, 4),
        "contamination_not_worse": bool(candidate_contamination <= original_contamination),
        "original_weak_asr_text": (original_weak_score or {}).get("asr_text", ""),
        "candidate_weak_asr_text": (candidate_weak_score or {}).get("asr_text", ""),
        "note": "recommended guard decision is metric-drop only; insertion/contamination fields are debug-only unless the caller explicitly re-enables them",
    })

    # Keep optional compatibility gates if someone explicitly turns them on.
    # In the defaults below, both are False.
    if passed and require_no_new_insertions and candidate_insertions > original_insertions:
        debug["passed"] = False
        debug["reason"] = "weak_insertions_worse"
        passed = False
    if passed and require_no_contamination_increase and candidate_contamination > original_contamination:
        debug["passed"] = False
        debug["reason"] = "weak_contamination_worse"
        passed = False

    return bool(passed), debug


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
    trim_recall_drop_tolerance: float = 0.0,
    trim_similarity_drop_tolerance: float = 0.0,
    trim_f1_drop_tolerance: float = 0.0,

    # Default keeps old behavior. The final post-WhisperX pass sets these so
    # it actually tests tail/head grid cuts even when Whisper misses a very
    # short extra speaker.
    force_attempt_trim: bool = False,
    require_contamination_improvement: bool = True,
    allow_equal_contamination_if_shorter: bool = False,
    min_trim_sec_for_equal_contamination: float = 0.01,

    # Allows a safe joint crop when both head and tail trims are needed.
    # The final accepted crop is never chosen directly from one raw grid value
    # anymore. Instead, best-quality tied candidates are averaged, and the
    # averaged crop is re-scored with both main and weak Whisper guards.
    allow_both_boundary_trims: bool = True,
    max_joint_candidates_per_side: int = 4,  # backward-compatible; not used by mean policy
    prefer_both_boundary_trim_when_safe: bool = False,
    min_best_quality_candidates_for_trim: int = 2,
    use_mean_trim_for_best_quality_ties: bool = True,

    # Main/large Whisper no-drop guard. This is separate from the normal
    # contamination-improvement logic: even if a trim improves contamination,
    # reject it if the main model's ASR-vs-gold metrics drop.
    main_boundary_guard_max_metric_drop: float = 0.0,
    main_boundary_guard_metrics=("precision", "recall", "f1", "similarity"),

    # Strict weak-Whisper guard. In the final grid pass this is intended to be
    # tiny Whisper. The weak guard decides whether the crop is safe; the final
    # safety gap below is applied only after a trim has already been accepted.
    enable_weak_boundary_guard: bool = False,
    weak_boundary_guard_model=None,
    weak_boundary_guard_name: str = "tiny",
    weak_boundary_guard_max_metric_drop: float = 0.0,
    weak_boundary_guard_metrics=("precision", "recall", "f1", "similarity"),
    weak_boundary_guard_require_no_new_insertions: bool = False,
    weak_boundary_guard_require_no_contamination_increase: bool = False,
):
    """
    Whisper-validated boundary repair.

    Current conservative selection policy:
    - Evaluate head and tail grid candidates.
    - Keep only candidates that pass:
        1) the normal main-Whisper boundary safety test,
        2) the main/large no-drop metric guard,
        3) the optional weak/tiny no-drop metric guard.
    - For each trim type, keep only the best-quality tied candidates.
    - If fewer than `min_best_quality_candidates_for_trim` tied candidates exist,
      reject that trim type. This avoids accepting a trim when only one grid value
      survives, which can indicate an unstable boundary or clipped phoneme.
    - If enough tied candidates exist, average their trim values, re-score the
      averaged crop, and accept it only if it passes all guards again.
    - If both head and tail are available, a combined mean crop is also re-scored.
      It is selected only if it is strictly better than the best single-side crop,
      unless `prefer_both_boundary_trim_when_safe=True` and quality is tied.
    """
    start_sec = safe_float(start_sec, 0.0)
    end_sec = safe_float(end_sec, 0.0)
    min_best_quality_candidates_for_trim = int(max(1, min_best_quality_candidates_for_trim))

    def _make_trim_grid_head(max_trim_sec: float):
        max_trim_sec = max(0.0, safe_float(max_trim_sec, 0.0))
        base = [0.15, 0.25, 0.3, 0.35, 0.45, 0.6, 0.75]
        grid = [x for x in base if x <= max_trim_sec + 1e-9]
        if max_trim_sec > 0 and all(abs(max_trim_sec - x) > 1e-6 for x in grid):
            grid.append(max_trim_sec)
        return sorted(set(round(x, 3) for x in grid if x > 0))
    def _make_trim_grid_tail(max_trim_sec: float):
        max_trim_sec = max(0.0, safe_float(max_trim_sec, 0.0))
        base = [0.05, 0.08, 0.15, 0.18, 0.18, 0.25, 0.55, 0.60]
        grid = [x for x in base if x <= max_trim_sec + 1e-9]
        if max_trim_sec > 0 and all(abs(max_trim_sec - x) > 1e-6 for x in grid):
            grid.append(max_trim_sec)
        return sorted(set(round(x, 3) for x in grid if x > 0))
    head_grid = _make_trim_grid_head(head_trim_sec)
    tail_grid = _make_trim_grid_tail(tail_trim_sec)

    debug = {
        "enabled": bool(enable_head_trim or enable_tail_trim),
        "input_start": round(start_sec, 3),
        "input_end": round(end_sec, 3),
        "head_trim_sec": round(safe_float(head_trim_sec, 0.0), 3),
        "tail_trim_sec": round(safe_float(tail_trim_sec, 0.0), 3),
        "head_trim_grid_sec": head_grid,
        "tail_trim_grid_sec": tail_grid,
        "force_attempt_trim": bool(force_attempt_trim),
        "require_contamination_improvement": bool(require_contamination_improvement),
        "allow_equal_contamination_if_shorter": bool(allow_equal_contamination_if_shorter),
        "min_trim_sec_for_equal_contamination": round(
            safe_float(min_trim_sec_for_equal_contamination, 0.0), 3
        ),
        "allow_both_boundary_trims": bool(allow_both_boundary_trims),
        "max_joint_candidates_per_side": int(max(1, max_joint_candidates_per_side)),
        "prefer_both_boundary_trim_when_safe": bool(prefer_both_boundary_trim_when_safe),
        "mean_trim_policy": "mean_of_best_quality_tied_candidates_after_dual_guard",
        "use_mean_trim_for_best_quality_ties": bool(use_mean_trim_for_best_quality_ties),
        "min_best_quality_candidates_for_trim": int(min_best_quality_candidates_for_trim),
        "main_boundary_guard_max_metric_drop": round(
            safe_float(main_boundary_guard_max_metric_drop, 0.0), 4
        ),
        "main_boundary_guard_metrics": list(main_boundary_guard_metrics),
        "main_boundary_guard_rejected_candidates": [],
        "enable_weak_boundary_guard": bool(enable_weak_boundary_guard),
        "weak_boundary_guard_name": str(weak_boundary_guard_name),
        "weak_boundary_guard_max_metric_drop": round(
            safe_float(weak_boundary_guard_max_metric_drop, 0.0), 4
        ),
        "weak_boundary_guard_metrics": list(weak_boundary_guard_metrics),
        "weak_boundary_guard_require_no_new_insertions": bool(
            weak_boundary_guard_require_no_new_insertions
        ),
        "weak_boundary_guard_require_no_contamination_increase": bool(
            weak_boundary_guard_require_no_contamination_increase
        ),
        "weak_boundary_guard_original_score": None,
        "weak_boundary_guard_rejected_candidates": [],
        "trim_attempted": False,
        "trim_accepted": False,
        "accepted_trim_type": None,
        "original_score": None,
        "head_candidate_scores": [],
        "tail_candidate_scores": [],
        "combined_candidate_scores": [],
        "mean_candidate_scores": [],
        "mean_trim_rejected_groups": [],
        # Backward-compatible slots used by older debug readers.
        "head_candidate_score": None,
        "tail_candidate_score": None,
        "combined_candidate_score": None,
        "reason": "not_checked",
    }

    if not (enable_head_trim or enable_tail_trim):
        debug["reason"] = "head_and_tail_trim_disabled"
        return start_sec, end_sec, debug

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

    use_weak_boundary_guard = bool(enable_weak_boundary_guard) and weak_boundary_guard_model is not None
    weak_original_score = None

    if bool(enable_weak_boundary_guard) and weak_boundary_guard_model is None:
        debug["weak_boundary_guard_disabled_reason"] = "missing_weak_boundary_guard_model"

    if use_weak_boundary_guard:
        weak_original_score = score_audio_interval_against_target(
            y_full=y_full,
            sr=sr,
            start_sec=start_sec,
            end_sec=end_sec,
            utterance_text=utterance_text,
            whisper_model=weak_boundary_guard_model,
            language=language,
        )
        debug["weak_boundary_guard_original_score"] = weak_original_score

    def _passes_weak_boundary_guard(candidate_score: dict, candidate_start: float, candidate_end: float, trim_type: str):
        if not use_weak_boundary_guard:
            candidate_score["weak_boundary_guard"] = {
                "enabled": False,
                "passed": True,
                "reason": "disabled",
            }
            return True

        candidate_weak_score = score_audio_interval_against_target(
            y_full=y_full,
            sr=sr,
            start_sec=candidate_start,
            end_sec=candidate_end,
            utterance_text=utterance_text,
            whisper_model=weak_boundary_guard_model,
            language=language,
        )

        guard_passed, guard_debug = weak_boundary_guard_is_safe(
            original_weak_score=weak_original_score,
            candidate_weak_score=candidate_weak_score,
            max_metric_drop=weak_boundary_guard_max_metric_drop,
            metrics=weak_boundary_guard_metrics,
            require_no_new_insertions=weak_boundary_guard_require_no_new_insertions,
            require_no_contamination_increase=weak_boundary_guard_require_no_contamination_increase,
        )

        candidate_score["weak_boundary_guard_score"] = candidate_weak_score
        candidate_score["weak_boundary_guard"] = guard_debug

        if not guard_passed:
            debug["weak_boundary_guard_rejected_candidates"].append({
                "trim_type": trim_type,
                "candidate_start": round(candidate_start, 3),
                "candidate_end": round(candidate_end, 3),
                "guard_debug": guard_debug,
            })

        return bool(guard_passed)

    def _passes_main_boundary_metric_guard(candidate_score: dict, candidate_start: float, candidate_end: float, trim_type: str):
        guard_passed, guard_debug = asr_metric_drop_guard_is_safe(
            original_score=original_score,
            candidate_score=candidate_score,
            guard_name="main_boundary_guard",
            max_metric_drop=main_boundary_guard_max_metric_drop,
            metrics=main_boundary_guard_metrics,
        )

        candidate_score["main_boundary_guard"] = guard_debug

        if not guard_passed:
            debug["main_boundary_guard_rejected_candidates"].append({
                "trim_type": trim_type,
                "candidate_start": round(candidate_start, 3),
                "candidate_end": round(candidate_end, 3),
                "guard_debug": guard_debug,
            })

        return bool(guard_passed)

    def _candidate_passes_all_guards(candidate_score: dict, candidate_start: float, candidate_end: float, trim_type: str):
        strong_guard_ok = boundary_trim_is_safe_and_better(
            original_score=original_score,
            candidate_score=candidate_score,
            trim_min_recall=trim_min_recall,
            trim_min_similarity=trim_min_similarity,
            trim_recall_drop_tolerance=trim_recall_drop_tolerance,
            trim_similarity_drop_tolerance=trim_similarity_drop_tolerance,
            trim_f1_drop_tolerance=trim_f1_drop_tolerance,
            require_contamination_improvement=require_contamination_improvement,
            allow_equal_contamination_if_shorter=allow_equal_contamination_if_shorter,
            min_trim_sec_for_equal_contamination=min_trim_sec_for_equal_contamination,
        )

        main_metric_guard_ok = _passes_main_boundary_metric_guard(
            candidate_score=candidate_score,
            candidate_start=candidate_start,
            candidate_end=candidate_end,
            trim_type=trim_type,
        ) if strong_guard_ok else False

        weak_guard_ok = _passes_weak_boundary_guard(
            candidate_score=candidate_score,
            candidate_start=candidate_start,
            candidate_end=candidate_end,
            trim_type=trim_type,
        ) if (strong_guard_ok and main_metric_guard_ok) else False

        candidate_score["dual_whisper_guard_summary"] = {
            "strong_guard_ok": bool(strong_guard_ok),
            "main_metric_guard_ok": bool(main_metric_guard_ok),
            "weak_guard_ok": bool(weak_guard_ok),
            "passed": bool(strong_guard_ok and main_metric_guard_ok and weak_guard_ok),
        }

        return bool(strong_guard_ok and main_metric_guard_ok and weak_guard_ok)

    original_needs_trim = score_needs_boundary_trim(original_score)
    debug["original_needs_trim_from_asr_insertions"] = bool(original_needs_trim)

    if not original_needs_trim and not force_attempt_trim:
        debug["reason"] = "no_extra_or_inserted_tokens"
        return start_sec, end_sec, debug

    debug["trim_attempted"] = True
    if not original_needs_trim and force_attempt_trim:
        debug["reason"] = "force_attempt_without_asr_insertions"
    else:
        debug["reason"] = "asr_detected_extra_or_inserted_tokens"

    raw_safe_candidates = []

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

            if _candidate_passes_all_guards(
                candidate_score=head_score,
                candidate_start=candidate_start,
                candidate_end=end_sec,
                trim_type="head",
            ):
                raw_safe_candidates.append({
                    "trim_type": "head",
                    "trim_sec": round(trim_sec, 3),
                    "total_trim_sec": round(trim_sec, 3),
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

            if _candidate_passes_all_guards(
                candidate_score=tail_score,
                candidate_start=start_sec,
                candidate_end=candidate_end,
                trim_type="tail",
            ):
                raw_safe_candidates.append({
                    "trim_type": "tail",
                    "trim_sec": round(trim_sec, 3),
                    "total_trim_sec": round(trim_sec, 3),
                    "start": start_sec,
                    "end": candidate_end,
                    "score": tail_score,
                })

    if not raw_safe_candidates:
        debug["reason"] = "no_safe_better_boundary_trim"
        return start_sec, end_sec, debug

    def _candidate_quality_key(c):
        score = c["score"]
        return (
            safe_float(score.get("contamination_score", 999), 999),
            safe_float(score.get("token_insertions", 999), 999),
            len(score.get("extra_tokens", [])),
            -safe_float(score.get("recall", 0.0), 0.0),
            -safe_float(score.get("similarity", 0.0), 0.0),
            -safe_float(score.get("f1", 0.0), 0.0),
        )

    def _trim_amount_for_selection(c):
        return safe_float(c.get("total_trim_sec", c.get("trim_sec", 0.0)), 0.0)

    def _best_quality_ties(cands):
        if not cands:
            return [], None
        cands = sorted(cands, key=_candidate_quality_key)
        best_quality_key = _candidate_quality_key(cands[0])
        tied = [c for c in cands if _candidate_quality_key(c) == best_quality_key]
        tied = sorted(tied, key=_trim_amount_for_selection)
        return tied, best_quality_key

    def _mean(values):
        values = [safe_float(v, 0.0) for v in values]
        return float(sum(values) / max(1, len(values)))

    def _score_and_validate_mean_single(trim_type: str, source_candidates):
        ties, best_quality_key = _best_quality_ties(source_candidates)
        debug_key = f"{trim_type}_best_quality_tied_candidates"
        debug[debug_key] = [
            {
                "trim_sec": c.get("trim_sec"),
                "total_trim_sec": c.get("total_trim_sec"),
                "start": round(safe_float(c.get("start"), 0.0), 3),
                "end": round(safe_float(c.get("end"), 0.0), 3),
                "quality_key": list(_candidate_quality_key(c)),
            }
            for c in ties
        ]

        if len(ties) < min_best_quality_candidates_for_trim:
            debug["mean_trim_rejected_groups"].append({
                "trim_type": trim_type,
                "reason": "fewer_than_min_best_quality_candidates",
                "num_best_quality_tied_candidates": len(ties),
                "min_required": min_best_quality_candidates_for_trim,
                "best_quality_key": list(best_quality_key) if best_quality_key is not None else None,
            })
            return None, ties, best_quality_key

        if trim_type == "head":
            mean_trim_sec = _mean([c.get("trim_sec", 0.0) for c in ties])
            candidate_start = min(end_sec - min_remaining_sec, start_sec + mean_trim_sec)
            candidate_end = end_sec
        elif trim_type == "tail":
            mean_trim_sec = _mean([c.get("trim_sec", 0.0) for c in ties])
            candidate_start = start_sec
            candidate_end = max(start_sec + min_remaining_sec, end_sec - mean_trim_sec)
        else:
            raise ValueError(f"Unsupported single trim_type: {trim_type}")

        if candidate_end - candidate_start < min_remaining_sec:
            debug["mean_trim_rejected_groups"].append({
                "trim_type": trim_type,
                "reason": "mean_trim_created_too_short_interval",
                "mean_trim_sec": round(mean_trim_sec, 4),
            })
            return None, ties, best_quality_key

        mean_score = score_audio_interval_against_target(
            y_full=y_full,
            sr=sr,
            start_sec=candidate_start,
            end_sec=candidate_end,
            utterance_text=utterance_text,
            whisper_model=whisper_model,
            language=language,
        )
        mean_score["candidate_trim_sec"] = round(mean_trim_sec, 4)
        mean_score["mean_trim_source_type"] = trim_type
        mean_score["mean_trim_num_source_candidates"] = len(ties)
        mean_score["mean_trim_source_values"] = [round(safe_float(c.get("trim_sec", 0.0), 0.0), 4) for c in ties]
        mean_score["mean_trim_source_best_quality_key"] = list(best_quality_key)

        debug["mean_candidate_scores"].append(mean_score)

        if not _candidate_passes_all_guards(
            candidate_score=mean_score,
            candidate_start=candidate_start,
            candidate_end=candidate_end,
            trim_type=f"{trim_type}_mean",
        ):
            debug["mean_trim_rejected_groups"].append({
                "trim_type": trim_type,
                "reason": "mean_candidate_failed_recheck",
                "mean_trim_sec": round(mean_trim_sec, 4),
                "num_source_candidates": len(ties),
                "best_quality_key": list(best_quality_key),
                "dual_whisper_guard_summary": mean_score.get("dual_whisper_guard_summary"),
            })
            return None, ties, best_quality_key

        mean_candidate = {
            "trim_type": trim_type,
            "trim_sec": round(mean_trim_sec, 4),
            "total_trim_sec": round(mean_trim_sec, 4),
            "start": candidate_start,
            "end": candidate_end,
            "score": mean_score,
            "mean_trim_source_candidates": [
                {
                    "trim_sec": c.get("trim_sec"),
                    "start": round(safe_float(c.get("start"), 0.0), 3),
                    "end": round(safe_float(c.get("end"), 0.0), 3),
                }
                for c in ties
            ],
        }
        return mean_candidate, ties, best_quality_key

    def _score_and_validate_mean_both(head_source_candidates, tail_source_candidates):
        head_ties, head_best_quality_key = _best_quality_ties(head_source_candidates)
        tail_ties, tail_best_quality_key = _best_quality_ties(tail_source_candidates)

        if len(head_ties) < min_best_quality_candidates_for_trim or len(tail_ties) < min_best_quality_candidates_for_trim:
            debug["mean_trim_rejected_groups"].append({
                "trim_type": "both",
                "reason": "fewer_than_min_best_quality_candidates_on_one_side",
                "num_head_best_quality_tied_candidates": len(head_ties),
                "num_tail_best_quality_tied_candidates": len(tail_ties),
                "min_required_per_side": min_best_quality_candidates_for_trim,
                "head_best_quality_key": list(head_best_quality_key) if head_best_quality_key is not None else None,
                "tail_best_quality_key": list(tail_best_quality_key) if tail_best_quality_key is not None else None,
            })
            return None, None

        mean_head_trim_sec = _mean([c.get("trim_sec", 0.0) for c in head_ties])
        mean_tail_trim_sec = _mean([c.get("trim_sec", 0.0) for c in tail_ties])

        candidate_start = min(end_sec - min_remaining_sec, start_sec + mean_head_trim_sec)
        candidate_end = max(start_sec + min_remaining_sec, end_sec - mean_tail_trim_sec)

        if candidate_end - candidate_start < min_remaining_sec:
            debug["mean_trim_rejected_groups"].append({
                "trim_type": "both",
                "reason": "mean_both_trim_created_too_short_interval",
                "mean_head_trim_sec": round(mean_head_trim_sec, 4),
                "mean_tail_trim_sec": round(mean_tail_trim_sec, 4),
            })
            return None, None

        both_score = score_audio_interval_against_target(
            y_full=y_full,
            sr=sr,
            start_sec=candidate_start,
            end_sec=candidate_end,
            utterance_text=utterance_text,
            whisper_model=whisper_model,
            language=language,
        )

        total_trim_sec = mean_head_trim_sec + mean_tail_trim_sec
        both_score["candidate_head_trim_sec"] = round(mean_head_trim_sec, 4)
        both_score["candidate_tail_trim_sec"] = round(mean_tail_trim_sec, 4)
        both_score["candidate_total_trim_sec"] = round(total_trim_sec, 4)
        both_score["mean_trim_source_type"] = "both"
        both_score["mean_head_trim_source_values"] = [round(safe_float(c.get("trim_sec", 0.0), 0.0), 4) for c in head_ties]
        both_score["mean_tail_trim_source_values"] = [round(safe_float(c.get("trim_sec", 0.0), 0.0), 4) for c in tail_ties]
        both_score["mean_trim_num_head_source_candidates"] = len(head_ties)
        both_score["mean_trim_num_tail_source_candidates"] = len(tail_ties)

        debug["combined_candidate_scores"].append(both_score)
        debug["mean_candidate_scores"].append(both_score)
        if debug["combined_candidate_score"] is None:
            debug["combined_candidate_score"] = both_score

        if not _candidate_passes_all_guards(
            candidate_score=both_score,
            candidate_start=candidate_start,
            candidate_end=candidate_end,
            trim_type="both_mean",
        ):
            debug["mean_trim_rejected_groups"].append({
                "trim_type": "both",
                "reason": "mean_both_candidate_failed_recheck",
                "mean_head_trim_sec": round(mean_head_trim_sec, 4),
                "mean_tail_trim_sec": round(mean_tail_trim_sec, 4),
                "dual_whisper_guard_summary": both_score.get("dual_whisper_guard_summary"),
            })
            return None, None

        both_candidate = {
            "trim_type": "both",
            "head_trim_sec": round(mean_head_trim_sec, 4),
            "tail_trim_sec": round(mean_tail_trim_sec, 4),
            "total_trim_sec": round(total_trim_sec, 4),
            "start": candidate_start,
            "end": candidate_end,
            "score": both_score,
            "head_mean_source_candidates": [
                {
                    "trim_sec": c.get("trim_sec"),
                    "start": round(safe_float(c.get("start"), 0.0), 3),
                    "end": round(safe_float(c.get("end"), 0.0), 3),
                }
                for c in head_ties
            ],
            "tail_mean_source_candidates": [
                {
                    "trim_sec": c.get("trim_sec"),
                    "start": round(safe_float(c.get("start"), 0.0), 3),
                    "end": round(safe_float(c.get("end"), 0.0), 3),
                }
                for c in tail_ties
            ],
        }
        both_best_reference_key = min(head_best_quality_key, tail_best_quality_key)
        return both_candidate, both_best_reference_key

    head_raw_candidates = [c for c in raw_safe_candidates if c["trim_type"] == "head"]
    tail_raw_candidates = [c for c in raw_safe_candidates if c["trim_type"] == "tail"]

    mean_single_candidates = []
    mean_head_candidate, head_ties, head_best_quality_key = _score_and_validate_mean_single("head", head_raw_candidates) if head_raw_candidates else (None, [], None)
    mean_tail_candidate, tail_ties, tail_best_quality_key = _score_and_validate_mean_single("tail", tail_raw_candidates) if tail_raw_candidates else (None, [], None)

    if mean_head_candidate is not None:
        mean_single_candidates.append(mean_head_candidate)
    if mean_tail_candidate is not None:
        mean_single_candidates.append(mean_tail_candidate)

    mean_combined_candidates = []
    if allow_both_boundary_trims and head_raw_candidates and tail_raw_candidates:
        mean_both_candidate, _ = _score_and_validate_mean_both(head_raw_candidates, tail_raw_candidates)
        if mean_both_candidate is not None:
            mean_combined_candidates.append(mean_both_candidate)

    debug["num_raw_safe_boundary_candidates"] = len(raw_safe_candidates)
    debug["num_raw_safe_head_candidates"] = len(head_raw_candidates)
    debug["num_raw_safe_tail_candidates"] = len(tail_raw_candidates)
    debug["num_safe_single_boundary_candidates"] = len(mean_single_candidates)
    debug["num_safe_combined_boundary_candidates"] = len(mean_combined_candidates)

    if not mean_single_candidates and not mean_combined_candidates:
        debug["reason"] = "no_mean_trim_candidate_survived_min_count_and_recheck"
        return start_sec, end_sec, debug

    def _select_best_mean_candidate(cands):
        cands = sorted(cands, key=lambda c: (_candidate_quality_key(c), _trim_amount_for_selection(c)))
        best_quality_key = _candidate_quality_key(cands[0])
        tied = [c for c in cands if _candidate_quality_key(c) == best_quality_key]
        tied = sorted(tied, key=_trim_amount_for_selection)
        return tied[0], tied, best_quality_key

    single_best = None
    single_ties = []
    single_best_quality_key = None
    if mean_single_candidates:
        single_best, single_ties, single_best_quality_key = _select_best_mean_candidate(mean_single_candidates)

    combined_best = None
    combined_ties = []
    combined_best_quality_key = None
    if mean_combined_candidates:
        combined_best, combined_ties, combined_best_quality_key = _select_best_mean_candidate(mean_combined_candidates)

    if combined_best is not None and single_best is not None:
        combined_strictly_better_than_single = combined_best_quality_key < single_best_quality_key
        combined_same_quality_as_single = combined_best_quality_key == single_best_quality_key

        use_combined = (
            combined_strictly_better_than_single
            or (
                bool(prefer_both_boundary_trim_when_safe)
                and combined_same_quality_as_single
            )
        )

        if use_combined:
            best = combined_best
            tied_candidates_by_trim = combined_ties
            best_quality_key = combined_best_quality_key
            debug["joint_trim_selection_reason"] = (
                "combined_strictly_better_than_single"
                if combined_strictly_better_than_single
                else "combined_same_quality_as_single_and_preferred"
            )
        else:
            best = single_best
            tied_candidates_by_trim = single_ties
            best_quality_key = single_best_quality_key
            debug["joint_trim_selection_reason"] = "single_candidate_better_or_equal_to_combined"
    elif combined_best is not None:
        best = combined_best
        tied_candidates_by_trim = combined_ties
        best_quality_key = combined_best_quality_key
        debug["joint_trim_selection_reason"] = "only_combined_mean_candidate_survived"
    else:
        best = single_best
        tied_candidates_by_trim = single_ties
        best_quality_key = single_best_quality_key
        debug["joint_trim_selection_reason"] = "only_single_mean_candidate_survived"

    debug["num_best_quality_tied_candidates"] = len(tied_candidates_by_trim)
    debug["tie_break_policy"] = "mean_of_best_quality_tied_candidates_rechecked_else_reject"
    debug["best_quality_key"] = list(best_quality_key)
    debug["tied_trim_values_asc"] = [
        _trim_amount_for_selection(c)
        for c in tied_candidates_by_trim
    ]

    debug["trim_accepted"] = True
    debug["accepted_trim_type"] = best["trim_type"]

    if best["trim_type"] == "both":
        debug["accepted_head_trim_sec"] = best.get("head_trim_sec")
        debug["accepted_tail_trim_sec"] = best.get("tail_trim_sec")
        debug["accepted_total_trim_sec"] = best.get("total_trim_sec")
        # Backward-compatible value: total trim when both sides are accepted.
        debug["accepted_trim_sec"] = best.get("total_trim_sec")
    else:
        debug["accepted_trim_sec"] = best.get("trim_sec")

    debug["output_start"] = round(best["start"], 3)
    debug["output_end"] = round(best["end"], 3)
    debug["trimmed_head_sec"] = round(best["start"] - start_sec, 3)
    debug["trimmed_tail_sec"] = round(end_sec - best["end"], 3)
    debug["accepted_score"] = best["score"]

    if best["trim_type"] == "both":
        debug["reason"] = "accepted_mean_rechecked_both_boundary_trim"
    else:
        debug["reason"] = "accepted_mean_rechecked_single_boundary_trim"

    return round(best["start"], 3), round(best["end"], 3), debug

def select_target_chunks(
    y_full: np.ndarray,
    sr: int,
    speech_timestamps_window_local,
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

    # deprecated: grid boundary repair was moved after WhisperX as a final step
    enable_whisper_boundary_trim: bool = False,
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
    """
    MELD-style chunk selection adapted to IEMOCAP local window timestamps.

    Key differences from the older IEMOCAP version:
    - chunk precision alone is not enough for normal-length utterances;
      recall is required too
    - weak substring matches require recall as well
    - very short utterances use stricter special handling
    - selected intervals receive asymmetric padding
    - grid-based boundary trimming is intentionally NOT done here anymore;
      it is applied later as the final post-WhisperX cleanup step
    - chunk debug records include final selected ASR/extra-token diagnostics
    """
    selected = []
    rejected = []
    chunk_debug = []
    audio_duration = len(y_full) / sr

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
                or (
                    substring["best_similarity"] >= min_chunk_substring_similarity
                    and overlap["recall"] >= min_chunk_recall
                )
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

        if keep:
            # Important: do NOT run grid boundary trimming here anymore.
            # The selected/padded chunks are first merged/rebuilt, then optional
            # WhisperX contiguous refinement runs, and only then the same grid
            # trim is applied on the final audio as a last cleanup pass.
            if enable_whisper_boundary_trim:
                boundary_trim_debug = {
                    "enabled": False,
                    "requested_here": True,
                    "reason": "moved_to_final_post_whisperx_step",
                }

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



def classify_pause_or_laughter_acoustically(
    y_full: np.ndarray,
    sr: int,
    start_sec: float,
    end_sec: float,

    silence_rms_db: float = -45.0,
    silence_peak_db: float = -35.0,

    breath_rms_db: float = -32.0,
    breath_peak_db: float = -22.0,
    breath_max_voiced_ratio: float = 0.25,

    active_rms_db: float = -30.0,
    active_peak_db: float = -18.0,
    active_frame_std_db: float = 5.0,
    active_frame_range_db: float = 14.0,
    active_voiced_ratio: float = 0.30,
):
    """
    Acoustic classifier for non-selected gaps between selected target chunks.

    Goal:
    - keep natural silence / breath / low activity gaps so the utterance does
      not sound artificially concatenated
    - remove active / bursty / voiced gaps that are more likely laughter,
      cross-talk, or non-target vocal activity

    This is intentionally conservative: uncertain low-activity gaps are kept,
    because removing natural pauses damages tone/emotion cues.
    """
    feats = extract_interval_acoustic_features(
        y_full=y_full,
        sr=sr,
        start_sec=start_sec,
        end_sec=end_sec,
    )

    rms_db = safe_float(feats.get("rms_db"), -120.0)
    peak_db = safe_float(feats.get("peak_db"), -120.0)
    frame_std = safe_float(feats.get("frame_rms_std_db"), 0.0)
    frame_range = safe_float(feats.get("frame_rms_range_db"), 0.0)
    voiced_ratio = safe_float(feats.get("voiced_ratio"), 0.0)
    duration = safe_float(feats.get("duration"), 0.0)

    if duration <= 0:
        label = "empty"
        keep = True
        reason = "empty_interval"

    elif rms_db <= silence_rms_db and peak_db <= silence_peak_db:
        label = "silence"
        keep = True
        reason = "very_low_energy"

    elif (
        rms_db <= breath_rms_db
        and peak_db <= breath_peak_db
        and voiced_ratio <= breath_max_voiced_ratio
    ):
        label = "breath_or_sigh_like"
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

    elif voiced_ratio >= active_voiced_ratio and rms_db > breath_rms_db:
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
        "keep_in_continuous_crop": bool(keep),
        "reason": reason,
        "features": feats,
    }


def merge_selected_intervals_across_acoustic_gaps(
    y_full: np.ndarray,
    sr: int,
    selected_intervals,
    enabled: bool = True,
    min_gap_sec: float = 0.03,
    max_gap_sec: float = 0.70,

    silence_rms_db: float = -45.0,
    silence_peak_db: float = -35.0,
    breath_rms_db: float = -32.0,
    breath_peak_db: float = -22.0,
    active_rms_db: float = -30.0,
    active_peak_db: float = -18.0,
):
    """
    Merge consecutive selected chunks only when the gap between them is
    acoustically safe to preserve.

    This fixes the common IEMOCAP/Silero issue:
        selected speech A | natural silence/breath | selected speech B

    Without this step, rebuild mode removes the natural gap and joins A+B with
    artificial silence. With this step, safe gaps become part of the source
    interval, so the final audio keeps the original timing/prosody.

    Active gaps are deliberately not merged, so laughter/cross-talk/non-target
    vocal activity can still be removed by rebuild mode.
    """
    debug = {
        "enabled": bool(enabled),
        "min_gap_sec": round(max(0.0, safe_float(min_gap_sec, 0.0)), 3),
        "max_gap_sec": round(max(0.0, safe_float(max_gap_sec, 0.0)), 3),
        "num_input_intervals": len(selected_intervals or []),
        "num_output_intervals": len(selected_intervals or []),
        "input_intervals": [
            {"start": round(safe_float(x.get("start")), 3), "end": round(safe_float(x.get("end")), 3)}
            for x in (selected_intervals or [])
        ],
        "gap_checks": [],
        "num_gaps_merged": 0,
        "num_gaps_kept_split": 0,
        "reason": "not_checked",
    }

    if not selected_intervals:
        debug["reason"] = "no_selected_intervals"
        debug["output_intervals"] = []
        return [], debug

    intervals = sorted(
        [
            {
                "start": round(safe_float(seg.get("start"), 0.0), 3),
                "end": round(safe_float(seg.get("end"), 0.0), 3),
            }
            for seg in selected_intervals
            if safe_float(seg.get("end"), 0.0) > safe_float(seg.get("start"), 0.0)
        ],
        key=lambda x: x["start"],
    )

    if len(intervals) <= 1:
        debug["reason"] = "zero_or_one_selected_interval"
        debug["output_intervals"] = intervals
        return intervals, debug

    if not enabled:
        debug["reason"] = "disabled"
        debug["output_intervals"] = intervals
        return intervals, debug

    min_gap_sec = max(0.0, safe_float(min_gap_sec, 0.0))
    max_gap_sec = max(0.0, safe_float(max_gap_sec, 0.0))

    merged = [dict(intervals[0])]

    for next_seg in intervals[1:]:
        prev = merged[-1]
        gap_start = safe_float(prev["end"], 0.0)
        gap_end = safe_float(next_seg["start"], 0.0)
        gap_sec = gap_end - gap_start

        gap_debug = {
            "prev_interval": {"start": round(prev["start"], 3), "end": round(prev["end"], 3)},
            "next_interval": {"start": round(next_seg["start"], 3), "end": round(next_seg["end"], 3)},
            "gap_start": round(gap_start, 3),
            "gap_end": round(gap_end, 3),
            "gap_sec": round(gap_sec, 3),
            "action": None,
            "classification": None,
        }

        # Overlap or tiny gap: merge without acoustic classification.
        if gap_sec <= min_gap_sec:
            prev["end"] = max(prev["end"], next_seg["end"])
            prev.setdefault("merged_from", []).append(dict(next_seg))
            gap_debug["action"] = "merged_tiny_or_overlapping_gap"
            debug["num_gaps_merged"] += 1
            debug["gap_checks"].append(gap_debug)
            continue

        if gap_sec <= max_gap_sec:
            cls = classify_pause_or_laughter_acoustically(
                y_full=y_full,
                sr=sr,
                start_sec=gap_start,
                end_sec=gap_end,
                silence_rms_db=silence_rms_db,
                silence_peak_db=silence_peak_db,
                breath_rms_db=breath_rms_db,
                breath_peak_db=breath_peak_db,
                active_rms_db=active_rms_db,
                active_peak_db=active_peak_db,
            )
            gap_debug["classification"] = cls

            if cls.get("keep_in_continuous_crop", False):
                prev["end"] = max(prev["end"], next_seg["end"])
                prev.setdefault("merged_from", []).append(dict(next_seg))
                prev.setdefault("merged_acoustic_gaps", []).append(cls)
                gap_debug["action"] = "merged_acoustic_safe_gap"
                debug["num_gaps_merged"] += 1
            else:
                merged.append(dict(next_seg))
                gap_debug["action"] = "kept_split_active_gap"
                debug["num_gaps_kept_split"] += 1

            debug["gap_checks"].append(gap_debug)
            continue

        merged.append(dict(next_seg))
        gap_debug["action"] = "kept_split_gap_too_long"
        debug["num_gaps_kept_split"] += 1
        debug["gap_checks"].append(gap_debug)

    merged = [
        {"start": round(safe_float(seg["start"]), 3), "end": round(safe_float(seg["end"]), 3)}
        for seg in merged
        if safe_float(seg["end"], 0.0) > safe_float(seg["start"], 0.0)
    ]

    debug["num_output_intervals"] = len(merged)
    debug["output_intervals"] = merged
    debug["reason"] = "checked_consecutive_selected_gaps"

    return merged, debug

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
    active_vad_gap_crosstalk = []

    vad_gaps = find_vad_gaps_inside_span(
        speech_timestamps=speech_timestamps_window_local,
        span_start=span_start,
        span_end=span_end,
        min_gap_sec=non_speech_min_gap_sec,
    )

    for gap in vad_gaps:
        gap_classification = classify_pause_or_laughter_acoustically(
            y_full=y_full,
            sr=sr,
            start_sec=gap["start"],
            end_sec=gap["end"],
        )
        gap_classification["interval_kind"] = "vad_gap"
        gap_classification["reason"] = (
            "vad_gap_acoustically_safe_to_preserve"
            if gap_classification.get("keep_in_continuous_crop", False)
            else "vad_gap_acoustically_active_rebuild_or_skip"
        )

        classified.append(gap_classification)

        if not gap_classification.get("keep_in_continuous_crop", False):
            active_vad_gap_crosstalk.append(gap_classification)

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
        or len(active_vad_gap_crosstalk) > 0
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
        "active_vad_gap_crosstalk_intervals": active_vad_gap_crosstalk,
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



def verification_has_any_insertion(verify: dict) -> bool:
    """
    Return True when final verification detected at least one inserted token.

    This is intentionally stricter than insertion_ok:
    - insertion_ok means insertions are within tolerance.
    - this function means any insertion exists at all.

    We use this to trigger WhisperX refinement even for small insertions that
    would otherwise pass the hard rejection threshold.
    """
    stats = (verify or {}).get("insertion_rejection_stats") or {}
    return int(stats.get("num_inserted_tokens", 0) or 0) > 0


def refined_verify_is_safe_and_better_than_original(
    original_verify: dict,
    refined_verify: dict,
    require_no_insertions_after_refine: bool = True,
    max_recall_drop: float = 0.08,
    max_similarity_drop: float = 0.08,
    max_f1_drop: float = 0.10,
):
    """
    Accept WhisperX refinement only when it improves insertion contamination
    without materially hurting the ASR-vs-gold match.

    The comparison is against the verification BEFORE WhisperX. This avoids
    accepting a refined audio that removes extra words but cuts real target
    speech.
    """
    if original_verify is None or refined_verify is None:
        return False

    if not refined_verify.get("base_ok", False):
        return False

    original_stats = original_verify.get("insertion_rejection_stats") or {}
    refined_stats = refined_verify.get("insertion_rejection_stats") or {}

    original_insertions = int(original_stats.get("num_inserted_tokens", 0) or 0)
    refined_insertions = int(refined_stats.get("num_inserted_tokens", 0) or 0)

    if original_insertions <= 0:
        return False

    if require_no_insertions_after_refine and refined_insertions > 0:
        return False

    if refined_insertions >= original_insertions:
        return False

    original_recall = safe_float(original_verify.get("cleaned_recall"), 0.0)
    refined_recall = safe_float(refined_verify.get("cleaned_recall"), 0.0)

    original_similarity = safe_float(original_verify.get("cleaned_similarity"), 0.0)
    refined_similarity = safe_float(refined_verify.get("cleaned_similarity"), 0.0)

    original_f1 = safe_float(original_verify.get("cleaned_f1"), 0.0)
    refined_f1 = safe_float(refined_verify.get("cleaned_f1"), 0.0)

    recall_drop = original_recall - refined_recall
    similarity_drop = original_similarity - refined_similarity
    f1_drop = original_f1 - refined_f1

    if recall_drop > max_recall_drop:
        return False
    if similarity_drop > max_similarity_drop:
        return False
    if f1_drop > max_f1_drop:
        return False

    # Keep the original hard verifier too. This usually means insertion_ok is
    # true as well, because verify_cleaned_audio_matches_utterance combines
    # base_ok and insertion_ok into ok.
    if not refined_verify.get("ok", False):
        return False

    return True

def reiterate_with_whisperx_alignment(
    rebuilt_wav_path: Path,
    source_build: dict | None,
    utterance_text: str,
    output_wav_path: Path,
    whisper_model,
    whisperx_module,
    whisperx_asr_model,
    whisperx_device,
    sr: int = 16000,

    align_left_pad_sec: float = 0.06,
    align_right_pad_sec: float = 0.10,
    align_merge_gap_sec: float = 0.04,  # kept for backward compatibility; unused in contiguous mode
    silence_between_segments_sec: float = 0.06,  # kept for backward compatibility; unused in contiguous mode

    min_final_similarity: float = 0.55,
    min_final_f1: float = 0.35,

    max_inserted_tokens: int = 2,
    max_insertion_ratio_target: float = 0.25,
    max_consecutive_insertions: int = 2,
    min_insertion_rejection_recall: float = 0.55,
):
    """
    WhisperX reiteration/refinement pass using CONTIGUOUS boundary refinement.

    Previous behavior:
        - force-align the known utterance
        - extract each word interval
        - rebuild the output from separate word-level chunks
        - insert silence between unmerged chunks

    That can make the voice sound broken/choppy because natural pauses,
    coarticulation, breath, release sounds, and emotional prosody between words
    are removed or replaced by artificial silence.

    New behavior:
        - force-align the known utterance
        - find the first and last aligned word boundaries
        - add small left/right padding
        - crop ONE continuous span from first word to last word

    This still repairs obvious head/tail insertion contamination, while
    preserving the natural rhythm inside the utterance. It intentionally does
    not remove middle cross-talk by cutting out interior spans, because doing so
    damages speech naturalness for tone/emotion training.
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

    raw_word_intervals = extract_word_intervals_from_alignment(aligned)
    if len(raw_word_intervals) == 0:
        return None, None

    valid_words = []
    for w in raw_word_intervals:
        start = safe_float(w.get("start"), None)
        end = safe_float(w.get("end"), None)
        if start is None or end is None:
            continue
        if end <= start:
            continue
        valid_words.append({
            "word": w.get("word", ""),
            "start": round(start, 3),
            "end": round(end, 3),
        })

    if len(valid_words) == 0:
        return None, None

    first_word_start = min(w["start"] for w in valid_words)
    last_word_end = max(w["end"] for w in valid_words)

    crop_start = max(0.0, first_word_start - safe_float(align_left_pad_sec, 0.0))
    crop_end = min(rebuilt_duration, last_word_end + safe_float(align_right_pad_sec, 0.0))

    if crop_end <= crop_start:
        return None, None

    refined_build = crop_final_audio_preserving_source_timeline(
        cleaned_build=source_build,
        input_wav_path=rebuilt_wav_path,
        output_wav_path=output_wav_path,
        crop_start_sec=crop_start,
        crop_end_sec=crop_end,
        sr=sr,
        trim_action_type="whisperx_reiteration_crop_preserving_source_timeline",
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

    refined_build["cleaning_mode"] = "continuous_crop_reiterated_alignment"
    refined_build["reiteration_refinement_mode"] = "contiguous_boundary_refinement"
    refined_build["aligned_word_intervals_reiteration"] = valid_words
    refined_build["reiteration_source_audio"] = str(rebuilt_wav_path)
    refined_build["reiteration_boundary_debug"] = {
        "mode": "contiguous_boundary_refinement",
        "first_word_start": round(first_word_start, 3),
        "last_word_end": round(last_word_end, 3),
        "crop_start": round(crop_start, 3),
        "crop_end": round(crop_end, 3),
        "left_pad_sec": round(safe_float(align_left_pad_sec, 0.0), 3),
        "right_pad_sec": round(safe_float(align_right_pad_sec, 0.0), 3),
        "align_merge_gap_sec_ignored": round(safe_float(align_merge_gap_sec, 0.0), 3),
        "silence_between_segments_sec_ignored": round(safe_float(silence_between_segments_sec, 0.0), 3),
        "num_aligned_words": len(valid_words),
        "does_not_cut_middle_regions": True,
    }

    return refined_build, refined_verify


def _remap_speech_timestamps_after_final_audio_crop(
    old_speech_timestamps,
    crop_start_sec: float,
    crop_end_sec: float,
):
    """
    Remap previous final-audio timestamps after cropping [crop_start, crop_end]
    from the already-built final WAV.

    The `source_start/source_end` fields are preserved by linear interpolation
    inside each old final segment. This keeps the debug timeline useful for both
    continuous crops and rebuilt chunks.
    """
    crop_start_sec = safe_float(crop_start_sec, 0.0)
    crop_end_sec = safe_float(crop_end_sec, 0.0)

    new_timestamps = []
    new_source_intervals = []

    for ts in old_speech_timestamps or []:
        old_start = safe_float(ts.get("start"), 0.0)
        old_end = safe_float(ts.get("end"), 0.0)
        if old_end <= old_start:
            continue

        inter_start = max(old_start, crop_start_sec)
        inter_end = min(old_end, crop_end_sec)
        if inter_end <= inter_start:
            continue

        old_source_start = safe_float(ts.get("source_start"), old_start)
        old_source_end = safe_float(ts.get("source_end"), old_end)

        denom = max(old_end - old_start, 1e-9)
        frac_start = (inter_start - old_start) / denom
        frac_end = (inter_end - old_start) / denom

        source_start = old_source_start + frac_start * (old_source_end - old_source_start)
        source_end = old_source_start + frac_end * (old_source_end - old_source_start)

        new_ts = {
            "start": round(inter_start - crop_start_sec, 3),
            "end": round(inter_end - crop_start_sec, 3),
            "source_start": round(source_start, 3),
            "source_end": round(source_end, 3),
        }
        new_timestamps.append(new_ts)
        new_source_intervals.append({
            "start": round(source_start, 3),
            "end": round(source_end, 3),
        })

    return new_timestamps, merge_intervals(new_source_intervals, gap_sec=0.01)


def crop_final_audio_preserving_source_timeline(
    cleaned_build: dict | None,
    input_wav_path: Path,
    output_wav_path: Path,
    crop_start_sec: float,
    crop_end_sec: float,
    sr: int = 16000,
    trim_action_type: str = "final_audio_crop_preserving_source_timeline",
):
    """
    Crop an already-built final/cleaned WAV while preserving its original
    window/source timeline metadata.

    This is the important timestamp fix for post-build crops such as
    WhisperX reiteration and final boundary trimming. At this point,
    crop_start_sec/crop_end_sec are in the current final-audio timeline, not in
    the original dialogue/window timeline. Therefore we must remap through
    cleaned_build["speech_timestamps_final"] instead of creating new
    source_start/source_end values from local final-audio seconds.
    """
    input_wav_path = Path(input_wav_path)
    output_wav_path = Path(output_wav_path)

    if cleaned_build is None:
        print(
            "[WARN] Missing cleaned_build while cropping final audio; "
            "cannot preserve source timeline."
        )
        return None

    old_speech_timestamps = cleaned_build.get("speech_timestamps_final", [])
    if not old_speech_timestamps:
        print(
            "[WARN] Missing speech_timestamps_final while cropping final audio; "
            "refusing to create local-only source timestamps."
        )
        return None

    try:
        y_current, loaded_sr = load_wav_mono(input_wav_path)
        if loaded_sr != sr:
            raise ValueError(f"Expected {sr} Hz but found {loaded_sr}")
    except Exception as ex:
        print(f"[WARN] Could not read final audio for timeline-preserving crop: {ex}")
        return None

    current_duration = len(y_current) / sr
    if current_duration <= 0:
        return None

    crop_start_sec = max(0.0, safe_float(crop_start_sec, 0.0))
    crop_end_sec = min(current_duration, safe_float(crop_end_sec, current_duration))

    if crop_end_sec <= crop_start_sec:
        return None

    s = max(0, int(round(crop_start_sec * sr)))
    e = min(len(y_current), int(round(crop_end_sec * sr)))
    if e <= s:
        return None

    y_crop = y_current[s:e].astype(np.float32)
    candidate_duration = len(y_crop) / sr

    new_speech_timestamps, new_source_intervals = _remap_speech_timestamps_after_final_audio_crop(
        old_speech_timestamps=old_speech_timestamps,
        crop_start_sec=crop_start_sec,
        crop_end_sec=crop_end_sec,
    )

    if not new_speech_timestamps or not new_source_intervals:
        print(
            "[WARN] Final-audio crop did not overlap any original source "
            "timestamp intervals; refusing to write misleading timestamps."
        )
        return None

    output_wav_path.parent.mkdir(parents=True, exist_ok=True)
    write_wav(output_wav_path, y_crop, sr)

    candidate_build = copy.deepcopy(cleaned_build)
    candidate_build["audio_path"] = str(output_wav_path)
    candidate_build["duration"] = round(candidate_duration, 3)

    # In the newly cropped final audio, the target occupies the whole output.
    candidate_build["target_start_final_audio"] = 0.0
    candidate_build["target_end_final_audio"] = round(candidate_duration, 3)

    # These remain in final-audio-local coordinates but preserve source_start /
    # source_end from the previous build by interpolation.
    candidate_build["speech_timestamps_final"] = new_speech_timestamps
    candidate_build["selected_merged_source_intervals"] = new_source_intervals

    # These are source/window-local coordinates, not final-audio-local seconds.
    candidate_build["span_start_window_audio"] = round(
        min(x["start"] for x in new_source_intervals), 3
    )
    candidate_build["span_end_window_audio"] = round(
        max(x["end"] for x in new_source_intervals), 3
    )

    old_actions = list(candidate_build.get("boundary_trim_actions", []))
    old_actions.append({
        "type": str(trim_action_type),
        "crop_start_final_audio": round(crop_start_sec, 3),
        "crop_end_final_audio": round(crop_end_sec, 3),
        "input_duration": round(current_duration, 3),
        "output_duration": round(candidate_duration, 3),
        "preserved_source_timeline": True,
    })
    candidate_build["boundary_trim_actions"] = old_actions

    return candidate_build


def final_grid_trim_verify_is_safe_and_better_than_original(
    original_verify: dict,
    candidate_verify: dict,
    require_no_insertions_after_final_trim: bool = False,
    max_precision_drop: float = 0.0,
    max_recall_drop: float = 0.08,
    max_similarity_drop: float = 0.08,
    max_f1_drop: float = 0.10,

    # Final-post-WhisperX relaxation. This lets us keep a very small boundary
    # crop when Whisper does not transcribe the short second-speaker tail, as
    # long as the ASR-vs-gold metrics are not hurt and insertions are not worse.
    allow_metric_preserving_trim_without_insertion_improvement: bool = False,
    candidate_is_shorter: bool = False,
    candidate_trimmed_sec: float = 0.0,
):
    """
    Accept the final grid boundary trim.

    Strict path:
    - final verification must reduce inserted-token contamination
    - target matching must not drop beyond tolerance

    Optional final-post-WhisperX relaxed path:
    - if the candidate is shorter and metrics are preserved, accept it even when
      Whisper reports zero insertions before/after. This handles audible but
      untranscribed short other-speaker tails.
    """
    if original_verify is None or candidate_verify is None:
        return False

    if not candidate_verify.get("base_ok", False):
        return False

    original_stats = original_verify.get("insertion_rejection_stats") or {}
    candidate_stats = candidate_verify.get("insertion_rejection_stats") or {}

    original_insertions = int(original_stats.get("num_inserted_tokens", 0) or 0)
    candidate_insertions = int(candidate_stats.get("num_inserted_tokens", 0) or 0)

    if require_no_insertions_after_final_trim and candidate_insertions > 0:
        return False

    original_precision = safe_float(original_verify.get("cleaned_precision"), 0.0)
    candidate_precision = safe_float(candidate_verify.get("cleaned_precision"), 0.0)

    original_recall = safe_float(original_verify.get("cleaned_recall"), 0.0)
    candidate_recall = safe_float(candidate_verify.get("cleaned_recall"), 0.0)

    original_similarity = safe_float(original_verify.get("cleaned_similarity"), 0.0)
    candidate_similarity = safe_float(candidate_verify.get("cleaned_similarity"), 0.0)

    original_f1 = safe_float(original_verify.get("cleaned_f1"), 0.0)
    candidate_f1 = safe_float(candidate_verify.get("cleaned_f1"), 0.0)

    if original_precision - candidate_precision > max_precision_drop:
        return False
    if original_recall - candidate_recall > max_recall_drop:
        return False
    if original_similarity - candidate_similarity > max_similarity_drop:
        return False
    if original_f1 - candidate_f1 > max_f1_drop:
        return False

    if not candidate_verify.get("ok", False):
        return False

    insertion_improved = candidate_insertions < original_insertions

    metric_preserving_shorter = (
        bool(allow_metric_preserving_trim_without_insertion_improvement)
        and bool(candidate_is_shorter)
        and safe_float(candidate_trimmed_sec, 0.0) > 0.0
        and candidate_insertions <= original_insertions
    )

    return bool(insertion_improved or metric_preserving_shorter)



def maybe_apply_final_grid_boundary_trim_after_whisperx(
    cleaned_build: dict,
    verify_before_final_grid_trim: dict,
    utterance_text: str,
    output_wav_path: Path,
    whisper_model,
    weak_boundary_guard_model=None,
    sr: int = 16000,

    enabled: bool = True,
    enable_head_trim: bool = True,
    enable_tail_trim: bool = True,
    head_trim_sec: float = 0.30,
    tail_trim_sec: float = 0.30,
    min_remaining_sec: float = 0.20,
    trim_recall_drop_tolerance: float = 0.0,
    trim_similarity_drop_tolerance: float = 0.0,
    trim_f1_drop_tolerance: float = 0.0,

    min_final_similarity: float = 0.55,
    min_final_f1: float = 0.35,
    use_insertion_rejection: bool = True,
    max_inserted_tokens: int = 2,
    max_insertion_ratio_target: float = 0.25,
    max_consecutive_insertions: int = 2,
    min_insertion_rejection_recall: float = 0.55,

    require_no_insertions_after_final_trim: bool = False,
    final_trim_max_precision_drop: float = 0.0,
    final_trim_max_recall_drop: float = 0.0,
    final_trim_max_similarity_drop: float = 0.0,
    final_trim_max_f1_drop: float = 0.0,

    # Conservative safety gap applied only after a final grid trim is accepted.
    # This does not affect candidate selection/scoring. It simply gives back a
    # small amount of audio at the accepted trimmed boundary to avoid clipped
    # first/last phonemes.
    final_trim_safety_gap_sec: float = 0.08,

    # These two are the important fix. The old final pass still behaved like
    # the pre-WhisperX chunk trim: it only attempted/accepted trimming when
    # Whisper reported insertions. Very short second-speaker tails are often
    # audible but not transcribed, so the final pass never really acted on the
    # WhisperX clip. We now force the grid to be evaluated on post-WhisperX
    # clips and allow a metric-preserving shorter candidate.
    force_final_grid_trim_attempt: bool = True,
    allow_metric_preserving_final_trim: bool = True,
    metric_preserving_final_trim_requires_whisperx: bool = True,
    allow_both_final_grid_boundary_trim: bool = True,
    max_joint_grid_trim_candidates_per_side: int = 4,
    prefer_both_final_grid_boundary_trim_when_safe: bool = False,
    min_best_quality_candidates_for_trim: int = 2,
    use_mean_trim_for_best_quality_ties: bool = True,

    main_boundary_guard_max_metric_drop: float = 0.0,
    main_boundary_guard_metrics=("precision", "recall", "f1", "similarity"),

    enable_weak_boundary_guard: bool = True,
    weak_boundary_guard_name: str = "tiny",
    weak_boundary_guard_max_metric_drop: float = 0.0,
    weak_boundary_guard_metrics=("precision", "recall", "f1", "similarity"),
    weak_boundary_guard_require_no_new_insertions: bool = False,
    weak_boundary_guard_require_no_contamination_increase: bool = False,
):
    """
    Final grid-based Whisper boundary trim, applied AFTER optional WhisperX.

    Important:
    - This function reads `cleaned_build["audio_path"]` at call time.
    - Since the caller updates `cleaned_build` after accepted WhisperX
      refinement, this function operates on the actual WhisperX-trimmed WAV.
    - It can force grid evaluation on post-WhisperX clips even when Whisper does
      not transcribe the short boundary contamination.
    """
    input_audio_path_for_debug = str(cleaned_build.get("audio_path", "")) if cleaned_build else ""
    cleaning_mode_for_debug = str((cleaned_build or {}).get("cleaning_mode", ""))

    input_was_whisperx_refined = bool(
        (cleaned_build or {}).get("reiteration_refinement_mode")
        or "reiterated" in cleaning_mode_for_debug
        or "whisperx" in cleaning_mode_for_debug.lower()
    )

    allow_metric_preserving_this_sample = bool(allow_metric_preserving_final_trim) and (
        bool(input_was_whisperx_refined)
        or not bool(metric_preserving_final_trim_requires_whisperx)
    )

    force_attempt_this_sample = bool(force_final_grid_trim_attempt) and (
        bool(input_was_whisperx_refined)
        or not bool(metric_preserving_final_trim_requires_whisperx)
    )

    debug = {
        "enabled": bool(enabled),
        "stage": "final_post_whisperx_grid_boundary_trim",
        "input_audio_path": input_audio_path_for_debug,
        "output_audio_path": str(output_wav_path),
        "input_cleaning_mode": cleaning_mode_for_debug,
        "input_was_whisperx_refined": bool(input_was_whisperx_refined),
        "force_final_grid_trim_attempt": bool(force_final_grid_trim_attempt),
        "force_attempt_this_sample": bool(force_attempt_this_sample),
        "allow_metric_preserving_final_trim": bool(allow_metric_preserving_final_trim),
        "allow_metric_preserving_this_sample": bool(allow_metric_preserving_this_sample),
        "metric_preserving_final_trim_requires_whisperx": bool(metric_preserving_final_trim_requires_whisperx),
        "allow_both_final_grid_boundary_trim": bool(allow_both_final_grid_boundary_trim),
        "max_joint_grid_trim_candidates_per_side": int(max(1, max_joint_grid_trim_candidates_per_side)),
        "prefer_both_final_grid_boundary_trim_when_safe": bool(prefer_both_final_grid_boundary_trim_when_safe),
        "min_best_quality_candidates_for_trim": int(max(1, min_best_quality_candidates_for_trim)),
        "use_mean_trim_for_best_quality_ties": bool(use_mean_trim_for_best_quality_ties),
        "main_boundary_guard_max_metric_drop": round(
            safe_float(main_boundary_guard_max_metric_drop, 0.0), 4
        ),
        "main_boundary_guard_metrics": list(main_boundary_guard_metrics),
        "final_trim_max_precision_drop": round(safe_float(final_trim_max_precision_drop, 0.0), 4),
        "final_trim_safety_gap_sec": round(max(0.0, safe_float(final_trim_safety_gap_sec, 0.0)), 4),
        "final_trim_safety_gap_mode": "tail_only",
        "raw_grid_output_start_before_safety_gap": None,
        "raw_grid_output_end_before_safety_gap": None,
        "output_start_after_safety_gap": None,
        "output_end_after_safety_gap": None,
        "safety_gap_applied_to_head": False,
        "safety_gap_applied_to_tail": False,
        "enable_weak_boundary_guard": bool(enable_weak_boundary_guard),
        "weak_boundary_guard_name": str(weak_boundary_guard_name),
        "weak_boundary_guard_model_available": weak_boundary_guard_model is not None,
        "weak_boundary_guard_max_metric_drop": round(
            safe_float(weak_boundary_guard_max_metric_drop, 0.0), 4
        ),
        "weak_boundary_guard_metrics": list(weak_boundary_guard_metrics),
        "weak_boundary_guard_require_no_new_insertions": bool(
            weak_boundary_guard_require_no_new_insertions
        ),
        "weak_boundary_guard_require_no_contamination_increase": bool(
            weak_boundary_guard_require_no_contamination_increase
        ),
        "trim_attempted": False,
        "trim_accepted": False,
        "accepted_and_kept": False,
        "reason": "disabled" if not enabled else "not_checked",
        "grid_trim_debug": None,
        "verification_before_final_grid_trim": verify_before_final_grid_trim,
        "verification_after_final_grid_trim": None,
    }

    if not enabled:
        return cleaned_build, verify_before_final_grid_trim, debug

    if cleaned_build is None or not cleaned_build.get("audio_path"):
        debug["reason"] = "missing_cleaned_build_or_audio_path"
        return cleaned_build, verify_before_final_grid_trim, debug

    input_audio_path = Path(cleaned_build["audio_path"])

    try:
        y_current, loaded_sr = load_wav_mono(input_audio_path)
        if loaded_sr != sr:
            raise ValueError(f"Expected {sr} Hz but found {loaded_sr}")
    except Exception as ex:
        debug["reason"] = f"could_not_read_final_audio: {ex}"
        return cleaned_build, verify_before_final_grid_trim, debug

    current_duration = len(y_current) / sr
    debug["input_duration"] = round(current_duration, 3)

    if current_duration <= min_remaining_sec:
        debug["reason"] = "final_audio_too_short_for_grid_trim"
        return cleaned_build, verify_before_final_grid_trim, debug

    new_start, new_end, grid_debug = maybe_trim_chunk_boundaries_with_whisper(
        y_full=y_current,
        sr=sr,
        start_sec=0.0,
        end_sec=current_duration,
        utterance_text=utterance_text,
        whisper_model=whisper_model,
        language="en",
        enable_head_trim=enable_head_trim,
        enable_tail_trim=enable_tail_trim,
        head_trim_sec=head_trim_sec,
        tail_trim_sec=tail_trim_sec,
        min_remaining_sec=min_remaining_sec,
        trim_min_recall=None,
        trim_min_similarity=None,
        trim_recall_drop_tolerance=trim_recall_drop_tolerance,
        trim_similarity_drop_tolerance=trim_similarity_drop_tolerance,
        trim_f1_drop_tolerance=trim_f1_drop_tolerance,
        force_attempt_trim=force_attempt_this_sample,
        require_contamination_improvement=not allow_metric_preserving_this_sample,
        allow_equal_contamination_if_shorter=allow_metric_preserving_this_sample,
        min_trim_sec_for_equal_contamination=0.01,
        allow_both_boundary_trims=allow_both_final_grid_boundary_trim,
        max_joint_candidates_per_side=max_joint_grid_trim_candidates_per_side,
        prefer_both_boundary_trim_when_safe=prefer_both_final_grid_boundary_trim_when_safe,
        min_best_quality_candidates_for_trim=min_best_quality_candidates_for_trim,
        use_mean_trim_for_best_quality_ties=use_mean_trim_for_best_quality_ties,
        main_boundary_guard_max_metric_drop=main_boundary_guard_max_metric_drop,
        main_boundary_guard_metrics=main_boundary_guard_metrics,
        enable_weak_boundary_guard=enable_weak_boundary_guard,
        weak_boundary_guard_model=weak_boundary_guard_model,
        weak_boundary_guard_name=weak_boundary_guard_name,
        weak_boundary_guard_max_metric_drop=weak_boundary_guard_max_metric_drop,
        weak_boundary_guard_metrics=weak_boundary_guard_metrics,
        weak_boundary_guard_require_no_new_insertions=weak_boundary_guard_require_no_new_insertions,
        weak_boundary_guard_require_no_contamination_increase=weak_boundary_guard_require_no_contamination_increase,
    )

    debug["grid_trim_debug"] = grid_debug
    debug["trim_attempted"] = bool(grid_debug.get("trim_attempted", False))
    debug["trim_accepted"] = bool(grid_debug.get("trim_accepted", False))

    if not grid_debug.get("trim_accepted", False):
        debug["reason"] = grid_debug.get("reason", "no_final_grid_trim_accepted")
        return cleaned_build, verify_before_final_grid_trim, debug

    # ------------------------------------------------------------
    # Final tail-only safety gap.
    # ------------------------------------------------------------
    # The grid/dual-Whisper logic chooses the boundary using ASR metrics. After
    # a tail trim is accepted, we give back a tiny amount of audio at the tail
    # boundary only. We intentionally do NOT add any safety gap to the head,
    # because that could reintroduce non-target speech before the utterance.
    raw_new_start = safe_float(new_start, 0.0)
    raw_new_end = safe_float(new_end, current_duration)
    safety_gap_sec = max(0.0, safe_float(final_trim_safety_gap_sec, 0.0))
    accepted_trim_type = str(grid_debug.get("accepted_trim_type", "")).strip().lower()

    apply_head_gap = False
    apply_tail_gap = safety_gap_sec > 0.0 and accepted_trim_type in {"tail", "both"}

    safe_new_start = raw_new_start
    safe_new_end = raw_new_end

    if apply_tail_gap:
        safe_new_end = min(current_duration, raw_new_end + safety_gap_sec)

    debug["raw_grid_output_start_before_safety_gap"] = round(raw_new_start, 3)
    debug["raw_grid_output_end_before_safety_gap"] = round(raw_new_end, 3)
    debug["output_start_after_safety_gap"] = round(safe_new_start, 3)
    debug["output_end_after_safety_gap"] = round(safe_new_end, 3)
    debug["safety_gap_applied_to_head"] = bool(apply_head_gap)
    debug["safety_gap_applied_to_tail"] = bool(apply_tail_gap)

    grid_debug["final_trim_safety_gap_sec"] = round(safety_gap_sec, 4)
    grid_debug["final_trim_safety_gap_mode"] = "tail_only"
    grid_debug["raw_output_start_before_safety_gap"] = round(raw_new_start, 3)
    grid_debug["raw_output_end_before_safety_gap"] = round(raw_new_end, 3)
    grid_debug["output_start_after_safety_gap"] = round(safe_new_start, 3)
    grid_debug["output_end_after_safety_gap"] = round(safe_new_end, 3)
    grid_debug["safety_gap_applied_to_head"] = bool(apply_head_gap)
    grid_debug["safety_gap_applied_to_tail"] = bool(apply_tail_gap)

    new_start = round(safe_new_start, 3)
    new_end = round(safe_new_end, 3)

    s = max(0, int(round(new_start * sr)))
    e = min(len(y_current), int(round(new_end * sr)))
    if e <= s:
        debug["reason"] = "accepted_grid_trim_created_empty_audio"
        return cleaned_build, verify_before_final_grid_trim, debug

    y_trimmed = y_current[s:e].astype(np.float32)
    candidate_duration = len(y_trimmed) / sr
    trimmed_total_sec = max(0.0, current_duration - candidate_duration)

    # Write candidate to a temporary path first. The old code wrote directly to
    # the final output path before safety validation, which could leave a
    # rejected *_final_grid_trim.wav on disk and make debugging confusing.
    candidate_tmp_path = output_wav_path.with_name(
        output_wav_path.stem + "_candidate_tmp" + output_wav_path.suffix
    )
    write_wav(candidate_tmp_path, y_trimmed, sr)

    candidate_verify = verify_cleaned_audio_matches_utterance(
        cleaned_wav_path=candidate_tmp_path,
        utterance_text=utterance_text,
        whisper_model=whisper_model,
        min_final_similarity=min_final_similarity,
        min_final_f1=min_final_f1,
        use_insertion_rejection=use_insertion_rejection,
        max_inserted_tokens=max_inserted_tokens,
        max_insertion_ratio_target=max_insertion_ratio_target,
        max_consecutive_insertions=max_consecutive_insertions,
        min_insertion_rejection_recall=min_insertion_rejection_recall,
    )
    debug["verification_after_final_grid_trim"] = candidate_verify
    debug["candidate_tmp_path"] = str(candidate_tmp_path)
    debug["candidate_trimmed_total_sec"] = round(trimmed_total_sec, 3)

    safe = final_grid_trim_verify_is_safe_and_better_than_original(
        original_verify=verify_before_final_grid_trim,
        candidate_verify=candidate_verify,
        require_no_insertions_after_final_trim=require_no_insertions_after_final_trim,
        max_precision_drop=final_trim_max_precision_drop,
        max_recall_drop=final_trim_max_recall_drop,
        max_similarity_drop=final_trim_max_similarity_drop,
        max_f1_drop=final_trim_max_f1_drop,
        allow_metric_preserving_trim_without_insertion_improvement=allow_metric_preserving_this_sample,
        candidate_is_shorter=trimmed_total_sec > 0.0,
        candidate_trimmed_sec=trimmed_total_sec,
    )

    if not safe:
        debug["reason"] = "accepted_grid_trim_failed_final_safety_check"
        try:
            candidate_tmp_path.unlink(missing_ok=True)
        except Exception:
            pass
        return cleaned_build, verify_before_final_grid_trim, debug

    output_wav_path.parent.mkdir(parents=True, exist_ok=True)
    candidate_tmp_path.replace(output_wav_path)

    new_speech_timestamps, new_source_intervals = _remap_speech_timestamps_after_final_audio_crop(
        old_speech_timestamps=cleaned_build.get("speech_timestamps_final", []),
        crop_start_sec=new_start,
        crop_end_sec=new_end,
    )

    if not new_speech_timestamps or not new_source_intervals:
        debug["reason"] = "accepted_grid_trim_failed_source_timestamp_remap"
        try:
            output_wav_path.unlink(missing_ok=True)
        except Exception:
            pass
        return cleaned_build, verify_before_final_grid_trim, debug

    candidate_build = copy.deepcopy(cleaned_build)

    candidate_build["audio_path"] = str(output_wav_path)
    candidate_build["duration"] = round(candidate_duration, 3)
    candidate_build["target_start_final_audio"] = 0.0
    candidate_build["target_end_final_audio"] = round(candidate_duration, 3)
    candidate_build["speech_timestamps_final"] = new_speech_timestamps
    candidate_build["selected_merged_source_intervals"] = new_source_intervals

    candidate_build["span_start_window_audio"] = round(min(x["start"] for x in new_source_intervals), 3)
    candidate_build["span_end_window_audio"] = round(max(x["end"] for x in new_source_intervals), 3)

    old_mode = str(candidate_build.get("cleaning_mode", "cleaned_audio"))
    candidate_build["cleaning_mode_before_final_grid_trim"] = old_mode
    candidate_build["cleaning_mode"] = f"{old_mode}_final_grid_trimmed"
    candidate_build["final_grid_boundary_trim_applied"] = True
    candidate_build["final_grid_source_audio"] = str(input_audio_path)
    candidate_build["final_grid_boundary_trim_debug"] = {
        "input_was_whisperx_refined": bool(input_was_whisperx_refined),
        "force_attempt_this_sample": bool(force_attempt_this_sample),
        "allow_metric_preserving_this_sample": bool(allow_metric_preserving_this_sample),
        "raw_crop_start_final_audio_before_safety_gap": round(raw_new_start, 3),
        "raw_crop_end_final_audio_before_safety_gap": round(raw_new_end, 3),
        "final_trim_safety_gap_sec": round(safety_gap_sec, 4),
        "final_trim_safety_gap_mode": "tail_only",
        "safety_gap_applied_to_head": bool(apply_head_gap),
        "safety_gap_applied_to_tail": bool(apply_tail_gap),
        "crop_start_final_audio_after_safety_gap": round(new_start, 3),
        "crop_end_final_audio_after_safety_gap": round(new_end, 3),
        "raw_trimmed_head_sec_before_safety_gap": round(raw_new_start, 3),
        "raw_trimmed_tail_sec_before_safety_gap": round(current_duration - raw_new_end, 3),
        "trimmed_head_sec": round(new_start, 3),
        "trimmed_tail_sec": round(current_duration - new_end, 3),
        "input_duration": round(current_duration, 3),
        "output_duration": round(candidate_duration, 3),
        "grid_trim_debug": grid_debug,
        "verification_before_final_grid_trim": verify_before_final_grid_trim,
        "verification_after_final_grid_trim": candidate_verify,
    }

    debug["accepted_and_kept"] = True
    debug["reason"] = "accepted_safe_final_post_whisperx_grid_trim"

    return candidate_build, candidate_verify, debug





# =========================
# Main IEMOCAP final-audio pipeline
# =========================

def build_iemocap_final_audio_files(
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
    main_vad: str = "silero",
    vad_threshold: float = 0.22,
    min_speech_duration_ms: int = 80,
    speech_pad_ms: int = 180,
    silero_use_onnx: bool = False,

    # VAD chunk export / debugging
    save_vad_debug_chunks_enabled: bool = True,
    save_silero_debug_chunks: bool = True,
    save_rvad_debug_chunks: bool = False,
    rvad_min_speech_duration_ms: int = 60,
    rvad_merge_gap_ms: int = 80,
    rvad_speech_pad_ms: int = 0,
    fallback_to_silero_if_rvad_empty: bool = True,

    # chunk select
    whisper_model_name: str = "medium",
    min_chunk_sec: float = 0.20,
    min_chunk_precision: float = 0.55,
    min_chunk_recall: float = 0.25,
    min_chunk_substring_similarity: float = 0.70,

    # post-selection interval shaping
    use_asymmetric_padding: bool = True,
    selected_left_pad_sec: float = 0.06,
    selected_right_pad_sec: float = 0.02,

    # Final grid boundary repair AFTER optional WhisperX refinement.
    # This is the replacement for the old pre-WhisperX chunk-level grid trim.
    enable_final_grid_boundary_trim: bool = True,
    enable_head_trim: bool = True,
    enable_tail_trim: bool = True,
    allow_both_final_grid_boundary_trim: bool = True,
    max_joint_grid_trim_candidates_per_side: int = 4,
    prefer_both_final_grid_boundary_trim_when_safe: bool = False,
    min_best_quality_candidates_for_trim: int = 2,
    use_mean_trim_for_best_quality_ties: bool = True,
    head_trim_sec: float = 0.30,
    tail_trim_sec: float = 0.30,
    trim_min_recall: float | None = None,  # deprecated/ignored: relative comparison only
    trim_min_similarity: float | None = None,  # deprecated/ignored: relative comparison only
    trim_recall_drop_tolerance: float = 0.0,
    trim_similarity_drop_tolerance: float = 0.0,
    trim_f1_drop_tolerance: float = 0.0,

    # hybrid cross-talk cleaning
    inner_crosstalk_sec_threshold: float = 0.50,
    annotation_overlap_sec_threshold: float = 0.20,
    non_speech_min_gap_sec: float = 0.08,
    middle_crosstalk_policy: str = "skip",  # "skip" or "rebuild_chunks"

    continuous_left_pad_sec: float = 0.05,
    continuous_right_pad_sec: float = 0.08,
    chunk_merge_gap_sec: float = 0.08,
    chunk_silence_between_segments_sec: float = 0.0,

    # Preserve natural silence/breath gaps between selected chunks before rebuild.
    # Active/bursty/voiced gaps are kept split so rebuild mode can remove them.
    acoustic_gap_merge_selected_chunks: bool = True,
    acoustic_gap_merge_min_ms: int = 30,
    acoustic_gap_merge_max_ms: int = 700,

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
    reiteration_left_pad_sec: float = 0.06,
    reiteration_right_pad_sec: float = 0.10,
    reiteration_merge_gap_sec: float = 0.04,  # kept for backward compatibility; ignored by contiguous refinement

    require_no_insertions_after_final_grid_trim: bool = False,
    final_grid_trim_max_precision_drop: float = 0.0,
    final_grid_trim_max_recall_drop: float = 0.0,
    final_grid_trim_max_similarity_drop: float = 0.0,
    final_grid_trim_max_f1_drop: float = 0.0,

    # Add back this much audio at any accepted final-grid boundary.
    # Example: for a tail trim, end = min(original_duration, chosen_end + 0.05).
    # For a head trim, start = max(0.0, chosen_start - 0.05).
    final_grid_trim_safety_gap_sec: float = 0.05,

    # Final-grid fix for very short post-WhisperX boundary contamination.
    force_final_grid_trim_attempt: bool = True,
    allow_metric_preserving_final_grid_trim: bool = True,
    metric_preserving_final_grid_trim_requires_whisperx: bool = True,

    # Main/large Whisper no-drop guard.
    main_boundary_guard_max_metric_drop: float = 0.0,
    main_boundary_guard_metrics=("precision", "recall", "f1", "similarity"),

    # Tiny-Whisper boundary guard: a trim is accepted only if tiny Whisper shows
    # no metric drop. The small final-grid safety gap is applied afterward.
    enable_weak_boundary_guard: bool = True,
    weak_boundary_guard_model_name: str = "tiny",
    weak_boundary_guard_max_metric_drop: float = 0.0,
    weak_boundary_guard_metrics=("precision", "recall", "f1", "similarity"),
    weak_boundary_guard_require_no_new_insertions: bool = False,
    weak_boundary_guard_require_no_contamination_increase: bool = False,

    # filtering
    min_total_audio_sec: float = 0.50,
    min_speech_ratio: float = 0.05,

    overwrite_audio: bool = False,
):
    """
    Script 1 responsibility only:
    - parse IEMOCAP
    - create/crop/rebuild/refine final audio
    - apply the final post-WhisperX grid boundary trim when useful
    - verify the final audio against the gold utterance
    - write an audio-ready JSONL that the tone-annotation script consumes

    This script intentionally does NOT load Flamingo or Qwen.
    """
    output_window_audio_dir = output_root / "window_audio"
    output_clean_dir = output_root / "hybrid_cleaned_speech"
    output_vad_debug_dir = output_root / "vad_debug_chunks"

    # This is the handoff file for script 2.
    output_audio_jsonl = output_root / f"iemocap_{split}_audio_ready_for_tone.jsonl"
    output_audio_debug_jsonl = output_root / f"iemocap_{split}_audio_cleaning_debug.jsonl"

    output_window_audio_dir.mkdir(parents=True, exist_ok=True)
    output_clean_dir.mkdir(parents=True, exist_ok=True)
    if save_vad_debug_chunks_enabled:
        output_vad_debug_dir.mkdir(parents=True, exist_ok=True)

    print("Collecting IEMOCAP items...")
    all_items = collect_iemocap_items(iemocap_root)
    dialogue_annotation_index = build_dialogue_annotation_index(all_items)

    items = all_items

    if skip_bad_emotions:
        items = [x for x in items if not is_bad_emotion_label(x.get("emotion"))]

    if allowed_emotions is not None:
        allowed_emotions = {
            normalize_emotion_label(x)
            for x in allowed_emotions
        }
        items = [
            x for x in items
            if normalize_emotion_label(x["emotion"]) in allowed_emotions
        ]

    items = sorted(items, key=lambda x: (x["session"], x["dialogue_id"], x["start"]))

    if max_samples is not None:
        items = items[:max_samples]

    print(f"Collected IEMOCAP utterances: {len(items)}")
    if len(items) == 0:
        print("[WARN] No IEMOCAP items found.")
        return

    print("Loading Silero VAD from the `silero-vad` package...")
    vad_model, get_speech_timestamps, read_audio = load_silero_vad_model(
        use_onnx=silero_use_onnx,
    )

    # rVAD is no longer loaded by default. It is kept only for optional
    # side-by-side debugging if explicitly requested.
    need_rvad = (
        str(main_vad).strip().lower() == "rvad"
        or bool(save_rvad_debug_chunks)
    )
    rvad_detector = load_rvad_debug_detector() if need_rvad else None
    if str(main_vad).strip().lower() == "rvad" and rvad_detector is None:
        print("[WARN] main_vad='rvad' requested but rVAD could not be loaded; Silero fallback will be used when available.")

    print("Loading Whisper...")
    whisper_model = load_whisper_asr(model_name=whisper_model_name)

    weak_boundary_guard_model = None
    if enable_final_grid_boundary_trim and enable_weak_boundary_guard:
        if str(weak_boundary_guard_model_name).strip() == str(whisper_model_name).strip():
            weak_boundary_guard_model = whisper_model
            print(f"Using main Whisper model as weak boundary guard: {weak_boundary_guard_model_name}")
        else:
            print(f"Loading weak boundary guard Whisper model: {weak_boundary_guard_model_name}")
            weak_boundary_guard_model = load_whisper_asr(model_name=weak_boundary_guard_model_name)

    if use_reiteration_on_insertion_failure:
        print("Loading WhisperX for any-insertion refinement...")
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
        "num_final_grid_trim_attempted": 0,
        "num_final_grid_trim_success": 0,
        "num_final_grid_trim_no_change": 0,
        "num_final_grid_trim_failed": 0,
        "num_skipped_insertion_rejection": 0,
        "num_written": 0,
    }

    with output_audio_jsonl.open("w", encoding="utf-8") as f, \
         output_audio_debug_jsonl.open("w", encoding="utf-8") as fdebug:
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
                    y_fast, fast_sr = load_wav_mono(fast_audio_path)
                    if fast_sr != sr:
                        raise ValueError(f"Expected {sr} Hz but found {fast_sr}")
                    vad_debug_info = collect_vad_timestamps_and_debug(
                        wav_path=fast_audio_path,
                        y_full=y_fast,
                        sr=sr,
                        sample_id=sample_id,
                        output_vad_debug_dir=output_vad_debug_dir,
                        main_vad=main_vad,
                        vad_model=vad_model,
                        get_speech_timestamps=get_speech_timestamps,
                        read_audio=read_audio,
                        rvad_detector=rvad_detector,
                        vad_threshold=vad_threshold,
                        min_speech_duration_ms=min_speech_duration_ms,
                        speech_pad_ms=speech_pad_ms,
                        save_vad_debug_chunks_enabled=save_vad_debug_chunks_enabled,
                        save_silero_debug_chunks=save_silero_debug_chunks,
                        save_rvad_debug_chunks=save_rvad_debug_chunks,
                        rvad_min_speech_duration_ms=rvad_min_speech_duration_ms,
                        rvad_merge_gap_ms=rvad_merge_gap_ms,
                        rvad_speech_pad_ms=rvad_speech_pad_ms,
                        fallback_to_silero_if_rvad_empty=fallback_to_silero_if_rvad_empty,
                    )
                    vad_quality = vad_debug_info["vad_quality"]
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
                    "vad_debug_info": vad_debug_info,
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

                verify = verify_cleaned_audio_matches_utterance(
                    cleaned_wav_path=final_audio_path,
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
                has_any_insertion = verification_has_any_insertion(verify)

                if use_reiteration_on_insertion_failure and has_any_insertion:
                    stats["num_reiteration_attempted"] += 1
                    reiteration_used = True

                    reiterated_wav_path = final_audio_path.with_name(
                        final_audio_path.stem + "_reiterated.wav"
                    )

                    refined_build, refined_verify = reiterate_with_whisperx_alignment(
                        rebuilt_wav_path=final_audio_path,
                        source_build=cleaned_build,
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

                    if (
                        refined_build is not None
                        and refined_verify is not None
                        and refined_verify_is_safe_and_better_than_original(
                            original_verify=reiteration_verify_before,
                            refined_verify=refined_verify,
                            require_no_insertions_after_refine=True,
                            max_recall_drop=0.08,
                            max_similarity_drop=0.08,
                            max_f1_drop=0.10,
                        )
                    ):
                        cleaned_build = refined_build
                        verify = refined_verify
                        cleaning_mode = cleaned_build.get("cleaning_mode", cleaning_mode)
                        stats["num_reiteration_success"] += 1

                        final_audio_path = Path(cleaned_build["audio_path"])
                        final_audio_duration = cleaned_build["duration"]
                        final_speech_timestamps = cleaned_build["speech_timestamps_final"]
                        final_source_intervals_window = cleaned_build["selected_merged_source_intervals"]
                        span_start_window_audio = cleaned_build["span_start_window_audio"]
                        span_end_window_audio = cleaned_build["span_end_window_audio"]
                    else:
                        reiteration_failed = True
                        stats["num_reiteration_failed"] += 1

                final_grid_boundary_trim_debug = None
                if enable_final_grid_boundary_trim:
                    final_grid_wav_path = Path(cleaned_build["audio_path"]).with_name(
                        Path(cleaned_build["audio_path"]).stem + "_final_grid_trim.wav"
                    )
                    cleaned_build, verify, final_grid_boundary_trim_debug = maybe_apply_final_grid_boundary_trim_after_whisperx(
                        cleaned_build=cleaned_build,
                        verify_before_final_grid_trim=verify,
                        utterance_text=item["utterance"],
                        output_wav_path=final_grid_wav_path,
                        whisper_model=whisper_model,
                        weak_boundary_guard_model=weak_boundary_guard_model,
                        sr=sr,
                        enabled=enable_final_grid_boundary_trim,
                        enable_head_trim=enable_head_trim,
                        enable_tail_trim=enable_tail_trim,
                        head_trim_sec=head_trim_sec,
                        tail_trim_sec=tail_trim_sec,
                        min_remaining_sec=min_chunk_sec,
                        trim_recall_drop_tolerance=trim_recall_drop_tolerance,
                        trim_similarity_drop_tolerance=trim_similarity_drop_tolerance,
                        trim_f1_drop_tolerance=trim_f1_drop_tolerance,
                        min_final_similarity=min_final_similarity,
                        min_final_f1=min_final_f1,
                        use_insertion_rejection=use_insertion_rejection,
                        max_inserted_tokens=max_inserted_tokens,
                        max_insertion_ratio_target=max_insertion_ratio_target,
                        max_consecutive_insertions=max_consecutive_insertions,
                        min_insertion_rejection_recall=min_insertion_rejection_recall,
                        require_no_insertions_after_final_trim=require_no_insertions_after_final_grid_trim,
                        final_trim_max_precision_drop=final_grid_trim_max_precision_drop,
                        final_trim_max_recall_drop=final_grid_trim_max_recall_drop,
                        final_trim_max_similarity_drop=final_grid_trim_max_similarity_drop,
                        final_trim_max_f1_drop=final_grid_trim_max_f1_drop,
                        final_trim_safety_gap_sec=final_grid_trim_safety_gap_sec,
                        force_final_grid_trim_attempt=force_final_grid_trim_attempt,
                        allow_metric_preserving_final_trim=allow_metric_preserving_final_grid_trim,
                        metric_preserving_final_trim_requires_whisperx=metric_preserving_final_grid_trim_requires_whisperx,
                        allow_both_final_grid_boundary_trim=allow_both_final_grid_boundary_trim,
                        max_joint_grid_trim_candidates_per_side=max_joint_grid_trim_candidates_per_side,
                        prefer_both_final_grid_boundary_trim_when_safe=prefer_both_final_grid_boundary_trim_when_safe,
                        min_best_quality_candidates_for_trim=min_best_quality_candidates_for_trim,
                        use_mean_trim_for_best_quality_ties=use_mean_trim_for_best_quality_ties,
                        main_boundary_guard_max_metric_drop=main_boundary_guard_max_metric_drop,
                        main_boundary_guard_metrics=main_boundary_guard_metrics,
                        enable_weak_boundary_guard=enable_weak_boundary_guard,
                        weak_boundary_guard_name=weak_boundary_guard_model_name,
                        weak_boundary_guard_max_metric_drop=weak_boundary_guard_max_metric_drop,
                        weak_boundary_guard_metrics=weak_boundary_guard_metrics,
                        weak_boundary_guard_require_no_new_insertions=weak_boundary_guard_require_no_new_insertions,
                        weak_boundary_guard_require_no_contamination_increase=weak_boundary_guard_require_no_contamination_increase,
                    )

                    if final_grid_boundary_trim_debug.get("trim_attempted", False):
                        stats["num_final_grid_trim_attempted"] += 1
                        if final_grid_boundary_trim_debug.get("accepted_and_kept", False):
                            stats["num_final_grid_trim_success"] += 1
                        elif final_grid_boundary_trim_debug.get("trim_accepted", False):
                            stats["num_final_grid_trim_failed"] += 1
                        else:
                            stats["num_final_grid_trim_no_change"] += 1

                    final_audio_path = Path(cleaned_build["audio_path"])
                    final_audio_duration = cleaned_build["duration"]
                    final_speech_timestamps = cleaned_build["speech_timestamps_final"]
                    final_source_intervals_window = cleaned_build["selected_merged_source_intervals"]
                    span_start_window_audio = cleaned_build["span_start_window_audio"]
                    span_end_window_audio = cleaned_build["span_end_window_audio"]
                    span_start_dialogue = round(window_start_in_dialogue + span_start_window_audio, 3)
                    span_end_dialogue = round(window_start_in_dialogue + span_end_window_audio, 3)
                    cleaning_mode = cleaned_build.get("cleaning_mode", cleaning_mode)

                if not verify["ok"]:
                    if not verify.get("insertion_ok", True):
                        print(f"[SKIP] Fast-path audio failed insertion rejection: {sample_id}")
                        stats["num_skipped_insertion_rejection"] += 1
                    else:
                        print(f"[SKIP] Fast-path audio does not match utterance well enough: {sample_id}")
                        stats["num_skipped_verification_failed"] += 1
                    continue

                cleaning_decision["reiteration_used"] = reiteration_used
                cleaning_decision["reiteration_failed"] = reiteration_failed
                cleaning_decision["verification_before_reiteration"] = reiteration_verify_before
                cleaning_decision["final_grid_boundary_trim_debug"] = final_grid_boundary_trim_debug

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

                vad_debug_info = collect_vad_timestamps_and_debug(
                    wav_path=source_wav_path,
                    y_full=y_full,
                    sr=sr,
                    sample_id=sample_id,
                    output_vad_debug_dir=output_vad_debug_dir,
                    main_vad=main_vad,
                    vad_model=vad_model,
                    get_speech_timestamps=get_speech_timestamps,
                    read_audio=read_audio,
                    rvad_detector=rvad_detector,
                    vad_threshold=vad_threshold,
                    min_speech_duration_ms=min_speech_duration_ms,
                    speech_pad_ms=speech_pad_ms,
                    save_vad_debug_chunks_enabled=save_vad_debug_chunks_enabled,
                    save_silero_debug_chunks=save_silero_debug_chunks,
                    save_rvad_debug_chunks=save_rvad_debug_chunks,
                    rvad_min_speech_duration_ms=rvad_min_speech_duration_ms,
                    rvad_merge_gap_ms=rvad_merge_gap_ms,
                    rvad_speech_pad_ms=rvad_speech_pad_ms,
                    fallback_to_silero_if_rvad_empty=fallback_to_silero_if_rvad_empty,
                )
                speech_timestamps_window_local = vad_debug_info["speech_timestamps_pipeline"]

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
                    min_chunk_recall=min_chunk_recall,
                    min_chunk_substring_similarity=min_chunk_substring_similarity,
                    use_asymmetric_padding=use_asymmetric_padding,
                    selected_left_pad_sec=selected_left_pad_sec,
                    selected_right_pad_sec=selected_right_pad_sec,
                    # Grid trimming is intentionally disabled here and moved
                    # to the final post-WhisperX cleanup step.
                    enable_whisper_boundary_trim=False,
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
                    continue

                selected_intervals_before_acoustic_gap_merge = [
                    {"start": round(safe_float(x["start"]), 3), "end": round(safe_float(x["end"]), 3)}
                    for x in selected_intervals
                ]

                selected_intervals, acoustic_gap_merge_debug = merge_selected_intervals_across_acoustic_gaps(
                    y_full=y_full,
                    sr=sr,
                    selected_intervals=selected_intervals,
                    enabled=acoustic_gap_merge_selected_chunks,
                    min_gap_sec=acoustic_gap_merge_min_ms / 1000.0,
                    max_gap_sec=acoustic_gap_merge_max_ms / 1000.0,
                )

                if len(selected_intervals) == 0:
                    print(f"[SKIP] No selected chunks after acoustic gap merge: {sample_id}")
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

                cleaning_decision["acoustic_gap_merge_debug"] = acoustic_gap_merge_debug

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
                has_any_insertion = verification_has_any_insertion(verify)

                if use_reiteration_on_insertion_failure and has_any_insertion:
                    stats["num_reiteration_attempted"] += 1
                    reiteration_used = True

                    reiterated_wav_path = cleaned_wav_path.with_name(
                        cleaned_wav_path.stem + "_reiterated.wav"
                    )

                    refined_build, refined_verify = reiterate_with_whisperx_alignment(
                        rebuilt_wav_path=Path(cleaned_build["audio_path"]),
                        source_build=cleaned_build,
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

                    if (
                        refined_build is not None
                        and refined_verify is not None
                        and refined_verify_is_safe_and_better_than_original(
                            original_verify=reiteration_verify_before,
                            refined_verify=refined_verify,
                            require_no_insertions_after_refine=True,
                            max_recall_drop=0.08,
                            max_similarity_drop=0.08,
                            max_f1_drop=0.10,
                        )
                    ):
                        cleaned_build = refined_build
                        verify = refined_verify
                        cleaning_mode = cleaned_build.get("cleaning_mode", cleaning_mode)
                        stats["num_reiteration_success"] += 1
                    else:
                        reiteration_failed = True
                        stats["num_reiteration_failed"] += 1

                final_grid_boundary_trim_debug = None
                if enable_final_grid_boundary_trim:
                    final_grid_wav_path = Path(cleaned_build["audio_path"]).with_name(
                        Path(cleaned_build["audio_path"]).stem + "_final_grid_trim.wav"
                    )
                    cleaned_build, verify, final_grid_boundary_trim_debug = maybe_apply_final_grid_boundary_trim_after_whisperx(
                        cleaned_build=cleaned_build,
                        verify_before_final_grid_trim=verify,
                        utterance_text=item["utterance"],
                        output_wav_path=final_grid_wav_path,
                        whisper_model=whisper_model,
                        weak_boundary_guard_model=weak_boundary_guard_model,
                        sr=sr,
                        enabled=enable_final_grid_boundary_trim,
                        enable_head_trim=enable_head_trim,
                        enable_tail_trim=enable_tail_trim,
                        head_trim_sec=head_trim_sec,
                        tail_trim_sec=tail_trim_sec,
                        min_remaining_sec=min_chunk_sec,
                        trim_recall_drop_tolerance=trim_recall_drop_tolerance,
                        trim_similarity_drop_tolerance=trim_similarity_drop_tolerance,
                        trim_f1_drop_tolerance=trim_f1_drop_tolerance,
                        min_final_similarity=min_final_similarity,
                        min_final_f1=min_final_f1,
                        use_insertion_rejection=use_insertion_rejection,
                        max_inserted_tokens=max_inserted_tokens,
                        max_insertion_ratio_target=max_insertion_ratio_target,
                        max_consecutive_insertions=max_consecutive_insertions,
                        min_insertion_rejection_recall=min_insertion_rejection_recall,
                        require_no_insertions_after_final_trim=require_no_insertions_after_final_grid_trim,
                        final_trim_max_precision_drop=final_grid_trim_max_precision_drop,
                        final_trim_max_recall_drop=final_grid_trim_max_recall_drop,
                        final_trim_max_similarity_drop=final_grid_trim_max_similarity_drop,
                        final_trim_max_f1_drop=final_grid_trim_max_f1_drop,
                        final_trim_safety_gap_sec=final_grid_trim_safety_gap_sec,
                        force_final_grid_trim_attempt=force_final_grid_trim_attempt,
                        allow_metric_preserving_final_trim=allow_metric_preserving_final_grid_trim,
                        metric_preserving_final_trim_requires_whisperx=metric_preserving_final_grid_trim_requires_whisperx,
                        allow_both_final_grid_boundary_trim=allow_both_final_grid_boundary_trim,
                        max_joint_grid_trim_candidates_per_side=max_joint_grid_trim_candidates_per_side,
                        prefer_both_final_grid_boundary_trim_when_safe=prefer_both_final_grid_boundary_trim_when_safe,
                        min_best_quality_candidates_for_trim=min_best_quality_candidates_for_trim,
                        use_mean_trim_for_best_quality_ties=use_mean_trim_for_best_quality_ties,
                        main_boundary_guard_max_metric_drop=main_boundary_guard_max_metric_drop,
                        main_boundary_guard_metrics=main_boundary_guard_metrics,
                        enable_weak_boundary_guard=enable_weak_boundary_guard,
                        weak_boundary_guard_name=weak_boundary_guard_model_name,
                        weak_boundary_guard_max_metric_drop=weak_boundary_guard_max_metric_drop,
                        weak_boundary_guard_metrics=weak_boundary_guard_metrics,
                        weak_boundary_guard_require_no_new_insertions=weak_boundary_guard_require_no_new_insertions,
                        weak_boundary_guard_require_no_contamination_increase=weak_boundary_guard_require_no_contamination_increase,
                    )

                    if final_grid_boundary_trim_debug.get("trim_attempted", False):
                        stats["num_final_grid_trim_attempted"] += 1
                        if final_grid_boundary_trim_debug.get("accepted_and_kept", False):
                            stats["num_final_grid_trim_success"] += 1
                        elif final_grid_boundary_trim_debug.get("trim_accepted", False):
                            stats["num_final_grid_trim_failed"] += 1
                        else:
                            stats["num_final_grid_trim_no_change"] += 1

                    cleaning_mode = cleaned_build.get("cleaning_mode", cleaning_mode)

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
                cleaning_decision["final_grid_boundary_trim_debug"] = final_grid_boundary_trim_debug

                final_audio_path = Path(cleaned_build["audio_path"])
                final_audio_duration = cleaned_build["duration"]
                final_speech_timestamps = cleaned_build["speech_timestamps_final"]
                final_source_intervals_window = cleaned_build["selected_merged_source_intervals"]

                span_start_window_audio = cleaned_build["span_start_window_audio"]
                span_end_window_audio = cleaned_build["span_end_window_audio"]

                span_start_dialogue = round(window_start_in_dialogue + span_start_window_audio, 3)
                span_end_dialogue = round(window_start_in_dialogue + span_end_window_audio, 3)

            # Always derive dialogue coordinates from the preserved source/window
            # timeline. This keeps fast-path, WhisperX reiteration, and final
            # grid trims consistent.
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

                # Tone is intentionally absent here. Script 2 fills it.
                "tone": "[tone]: pending tone annotation",
                "tone_annotation_status": "pending",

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

                # cleaning summary
                "used_annotation_fast_path": used_fast_path,
                "cleaning_mode": cleaning_mode,
                "cleaning_status": "audio_ready_pending_tone_annotation",
                "final_grid_boundary_trim_applied": bool(cleaned_build.get("final_grid_boundary_trim_applied", False)),

                "dialogue_wav": str(dialogue_wav),
                "window_audio_path": str(source_wav_path),
                "trimmed_wav": str(final_audio_path),
                "source_emoeval": item["source_emoeval"],
                "transcription_file": item["transcription_file"],
            }

            record = {
                "id": sample_id,
                "dataset": "IEMOCAP",
                "split": split,
                "audio_path": str(final_audio_path),
                "window_audio_path": str(source_wav_path),
                "dialogue_wav": str(dialogue_wav),
                "utterance": item["utterance"],
                "emotion": item["emotion"],
                "speaker": speaker,
                "speaker_code": item["speaker_code"],
                "target_text": None,
                "tone_annotation_status": "pending",
                "event": event,
            }

            debug_record = {
                "id": sample_id,
                "dataset": "IEMOCAP",
                "split": split,
                "num_segments": len(final_speech_timestamps),
                "audio_path": str(final_audio_path),
                "window_audio_path": str(source_wav_path),
                "dialogue_wav": str(dialogue_wav),
                "event": event,
                "target_text": None,
                "cleaning_mode": cleaning_mode,
                "cleaning_decision": cleaning_decision,
                "used_annotation_fast_path": used_fast_path,
                "annotation_overlap_records": annotation_overlap_records,
                "boundary_trim_actions": cleaned_build.get("boundary_trim_actions", []),
                "final_grid_boundary_trim_debug": final_grid_boundary_trim_debug,
                "main_vad_requested": vad_debug_info.get("main_vad_requested"),
                "main_vad_used": vad_debug_info.get("main_vad_used"),
                "vad_fallback_used": vad_debug_info.get("fallback_used"),
                "vad_debug_info": vad_debug_info,
                "speech_timestamps_window_local": speech_timestamps_window_local,
                "speech_timestamps_rvad_pipeline": vad_debug_info.get("speech_timestamps_pipeline", []),
                "speech_timestamps_silero_debug": vad_debug_info.get("speech_timestamps_silero_debug", []),
                "speech_timestamps_rvad_debug": vad_debug_info.get("speech_timestamps_rvad_debug", []),
                "silero_debug_chunk_wavs": vad_debug_info.get("silero_debug_chunk_wavs", []),
                "rvad_debug_chunk_wavs": vad_debug_info.get("rvad_debug_chunk_wavs", []),
                "selected_chunk_intervals_before_acoustic_gap_merge_window_local": (
                    selected_intervals_before_acoustic_gap_merge if not used_fast_path else selected_intervals
                ),
                "selected_chunk_intervals_window_local": selected_intervals,
                "acoustic_gap_merge_debug": (
                    acoustic_gap_merge_debug if not used_fast_path else None
                ),
                "rejected_chunk_intervals_window_local": rejected_intervals,
                "chunk_debug": chunk_debug,
                "selected_merged_source_intervals_window_local": final_source_intervals_window,
                "final_speech_timestamps": final_speech_timestamps,
                "span_start_window_audio": span_start_window_audio,
                "span_end_window_audio": span_end_window_audio,
                "span_start_dialogue": span_start_dialogue,
                "span_end_dialogue": span_end_dialogue,
                "window_start_in_dialogue": round(window_start_in_dialogue, 3),
                "window_end_in_dialogue": round(window_end_in_dialogue, 3),
                "dialogue_start": round(item["start"], 3),
                "dialogue_end": round(item["end"], 3),
                "verification": verify,
                "final_audio_duration": round(final_audio_duration, 3),
                "speech_duration_final": speech_content_duration,
                "speech_ratio_final": round(final_speech_ratio, 3),
                "source_emoeval": item["source_emoeval"],
                "transcription_file": item["transcription_file"],
                "cleaning_status": "audio_ready_pending_tone_annotation",
            }

            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            fdebug.write(json.dumps(debug_record, ensure_ascii=False) + "\n")
            stats["num_written"] += 1

            if stats["num_written"] % 25 == 0:
                print(f"[OK] Written {stats['num_written']} audio-ready IEMOCAP records")

    print(f"Saved audio-ready JSONL: {output_audio_jsonl}")
    print(f"Saved audio-cleaning debug JSONL: {output_audio_debug_jsonl}")
    print(f"Saved source/window audio to: {output_window_audio_dir}")
    print(f"Saved cleaned speech audio to: {output_clean_dir}")
    if save_vad_debug_chunks_enabled:
        print(f"Saved VAD debug chunks to: {output_vad_debug_dir}")
    print(f"Written audio-ready records: {stats['num_written']}")
    print(f"Annotation fast path: {stats['num_annotation_fast_path']}")
    print(f"Fast-path boundary trimmed: {stats['num_fast_path_boundary_trimmed']}")
    print(f"Continuous crop: {stats['num_continuous_crop']}")
    print(f"Rebuilt chunks: {stats['num_rebuild_chunks']}")
    print(f"Reiteration attempted: {stats['num_reiteration_attempted']}")
    print(f"Reiteration success: {stats['num_reiteration_success']}")
    print(f"Reiteration failed: {stats['num_reiteration_failed']}")
    print(f"Final grid trim attempted: {stats['num_final_grid_trim_attempted']}")
    print(f"Final grid trim success: {stats['num_final_grid_trim_success']}")
    print(f"Final grid trim no change: {stats['num_final_grid_trim_no_change']}")
    print(f"Final grid trim failed safety check: {stats['num_final_grid_trim_failed']}")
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
    import torch
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    build_iemocap_final_audio_files(
        iemocap_root=Path("./IEMOCAP/IEMOCAP_full_release"),
        output_root=Path("./iemocap_final_Gold"),
        split="train",
        sr=16000,

        allowed_emotions=None,
        max_samples=None,
        skip_bad_emotions=True,

        use_annotation_fast_path=True,
        annotation_fast_path_overlap_sec=0.05,
        fast_path_min_speech_sec=0.40,
        fast_path_min_speech_ratio=0.05,

        fast_path_left_pad_sec=0.05,
        fast_path_right_pad_sec=0.08,
        boundary_min_overlap_sec=0.02,
        boundary_guard_sec=0.02,

        window_pad_sec=0.45,

        main_vad="rvad",
        vad_threshold=0.22,
        min_speech_duration_ms=80,
        speech_pad_ms=60,
        silero_use_onnx=False,
        save_vad_debug_chunks_enabled=True,
        save_silero_debug_chunks=True,
        save_rvad_debug_chunks=False,
        rvad_min_speech_duration_ms=60,
        rvad_merge_gap_ms=80,
        rvad_speech_pad_ms=20,
        fallback_to_silero_if_rvad_empty=True,

        whisper_model_name="large-v3",
        min_chunk_sec=0.30,
        min_chunk_precision=0.65,
        min_chunk_recall=0.25,
        min_chunk_substring_similarity=0.60,
        use_asymmetric_padding=True,
        selected_left_pad_sec=0.06,
        selected_right_pad_sec=0.02,
        enable_final_grid_boundary_trim=True,
        enable_head_trim=True,
        enable_tail_trim=True,
        allow_both_final_grid_boundary_trim=True,
        max_joint_grid_trim_candidates_per_side=12,
        prefer_both_final_grid_boundary_trim_when_safe=False,
        min_best_quality_candidates_for_trim=3,
        use_mean_trim_for_best_quality_ties=True,
        head_trim_sec=1.0,
        tail_trim_sec=0.8,
        trim_min_recall=None,
        trim_min_similarity=None,
        trim_recall_drop_tolerance=0.0,
        trim_similarity_drop_tolerance=0.0,
        trim_f1_drop_tolerance=0.0,

        inner_crosstalk_sec_threshold=0.35,
        annotation_overlap_sec_threshold=0.12,
        non_speech_min_gap_sec=0.08,
        middle_crosstalk_policy="rebuild_chunks",

        continuous_left_pad_sec=0.05,
        continuous_right_pad_sec=0.08,
        chunk_merge_gap_sec=0.08,
        chunk_silence_between_segments_sec=0.0,

        acoustic_gap_merge_selected_chunks=True,
        acoustic_gap_merge_min_ms=30,
        acoustic_gap_merge_max_ms=700,

        min_final_similarity=0.55,
        min_final_f1=0.55,

        require_no_insertions_after_final_grid_trim=False,
        final_grid_trim_max_precision_drop=0.0,
        final_grid_trim_max_recall_drop=0.0,
        final_grid_trim_max_similarity_drop=0.0,
        final_grid_trim_max_f1_drop=0.0,
        final_grid_trim_safety_gap_sec=0.05,

        main_boundary_guard_max_metric_drop=0.0,
        main_boundary_guard_metrics=("precision", "recall", "f1", "similarity"),

        enable_weak_boundary_guard=True,
        weak_boundary_guard_model_name="tiny",
        weak_boundary_guard_max_metric_drop=0.0,
        weak_boundary_guard_metrics=("precision", "recall", "f1", "similarity"),
        weak_boundary_guard_require_no_new_insertions=False,
        weak_boundary_guard_require_no_contamination_increase=False,

        min_total_audio_sec=0.30,
        min_speech_ratio=0.05,

        overwrite_audio=False,
    )
