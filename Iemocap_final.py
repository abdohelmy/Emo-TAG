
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

    Instead of trying only one fixed head trim and one fixed tail trim, this
    tries a small grid of candidate head/tail cuts up to the requested trim
    amount. A candidate is accepted only if it reduces inserted/extra-token
    contamination while keeping recall, similarity, and F1 close to the
    pre-trim interval. No absolute recall/similarity floors are used.

    This is still intentionally conservative: it repairs obvious boundary
    contamination but does not try to solve middle cross-talk. Middle insertions
    are handled later by the WhisperX refinement pass.
    """
    start_sec = safe_float(start_sec, 0.0)
    end_sec = safe_float(end_sec, 0.0)

    def _make_trim_grid(max_trim_sec: float):
        max_trim_sec = max(0.0, safe_float(max_trim_sec, 0.0))
        base = [0.1, 0.15, 0.20, 0.25, 0.30, 0.3, 0.40, 0.4, 0.50]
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
        debug["reason"] = "no_extra_or_inserted_tokens"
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

    # one-pass Whisper-validated boundary repair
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
    """
    MELD-style chunk selection adapted to IEMOCAP local window timestamps.

    Key differences from the older IEMOCAP version:
    - chunk precision alone is not enough for normal-length utterances;
      recall is required too
    - weak substring matches require recall as well
    - very short utterances use stricter special handling
    - selected intervals receive asymmetric padding
    - selected intervals can be repaired by Whisper-validated head/tail trim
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

    It assumes the input audio contains mostly the target utterance but may include
    inserted other-speaker speech at the beginning, middle, or end. We force-align
    the known target utterance to the audio, then rebuild only the aligned
    target-word spans. This removes head/tail insertions and middle insertions
    with one shared refinement mechanism.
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



def extract_parselmouth_features_by_thirds(
    wav_path: Path,
    n_parts: int = 3,
    pitch_floor: float = 75.0,
    pitch_ceiling: float = 500.0,
):
    """
    Extract Parselmouth low-level acoustic features separately for each
    temporal third of the final cleaned audio.

    This intentionally does NOT use Flamingo or any audio-language model.
    The acoustic-tone LLM later sees only these low-level features and the
    compact temporal summary derived from them.
    """
    y, sr = load_wav_mono(wav_path)
    duration = len(y) / sr if sr > 0 else 0.0

    if duration <= 0 or len(y) == 0:
        return {
            "mode": "temporal_thirds",
            "num_parts": n_parts,
            "duration_sec": 0.0,
            "valid": False,
            "reason": "empty_audio",
            "parts": [],
        }, "acoustic features unavailable because the audio is empty"

    parts = []
    default_names = ["first_third", "middle_third", "final_third"]

    for i in range(n_parts):
        start_sample = int(round(i * len(y) / n_parts))
        end_sample = int(round((i + 1) * len(y) / n_parts))

        part_name = default_names[i] if n_parts == 3 and i < 3 else f"part_{i + 1}"
        part_start_sec = start_sample / sr
        part_end_sec = end_sample / sr

        if end_sample <= start_sample:
            parts.append({
                "part_index": i,
                "part_name": part_name,
                "relative_start_sec": round(part_start_sec, 3),
                "relative_end_sec": round(part_end_sec, 3),
                "duration_sec": 0.0,
                "features": {},
                "summary": "features unavailable because this part is empty",
                "valid": False,
            })
            continue

        part_y = y[start_sample:end_sample].astype(np.float32)
        tmp_path = None

        try:
            tmp_path = write_temp_wav(part_y, sr)
            feats, summary = extract_parselmouth_features(
                wav_path=tmp_path,
                pitch_floor=pitch_floor,
                pitch_ceiling=pitch_ceiling,
            )

            parts.append({
                "part_index": i,
                "part_name": part_name,
                "relative_start_sec": round(part_start_sec, 3),
                "relative_end_sec": round(part_end_sec, 3),
                "duration_sec": round(part_end_sec - part_start_sec, 3),
                "features": feats,
                "summary": summary,
                "valid": True,
            })

        except Exception as ex:
            parts.append({
                "part_index": i,
                "part_name": part_name,
                "relative_start_sec": round(part_start_sec, 3),
                "relative_end_sec": round(part_end_sec, 3),
                "duration_sec": round(part_end_sec - part_start_sec, 3),
                "features": {},
                "summary": "features unavailable",
                "valid": False,
                "error": str(ex),
            })

        finally:
            if tmp_path is not None and tmp_path.exists():
                tmp_path.unlink(missing_ok=True)

    acoustic_features = {
        "mode": "temporal_thirds",
        "num_parts": n_parts,
        "duration_sec": round(duration, 3),
        "valid": any(p.get("valid", False) for p in parts),
        "parts": parts,
    }

    acoustic_summary = build_temporal_acoustic_summary(acoustic_features)
    return acoustic_features, acoustic_summary


def _trend_word(delta: float, threshold: float, up_word: str, down_word: str, stable_word: str):
    if abs(delta) < threshold:
        return stable_word
    return up_word if delta > 0 else down_word


def _fmt_feature_value(feats: dict, key: str, unit: str = "", decimals: int = 2, missing: str = "NA"):
    value = feats.get(key, None)
    try:
        if value is None:
            return missing
        value = float(value)
        if math.isnan(value) or math.isinf(value):
            return missing
        if decimals == 0:
            text = f"{value:.0f}"
        else:
            text = f"{value:.{decimals}f}"
        return f"{text}{unit}"
    except Exception:
        return missing


def _format_part_feature_values(feats: dict):
    """
    Create a compact numeric feature string for one temporal third.
    This is the only acoustic evidence passed to Qwen for acoustic_tone.
    """
    if not isinstance(feats, dict) or not feats:
        return "numeric features unavailable"

    return (
        f"duration={_fmt_feature_value(feats, 'duration_sec', 's', 2)}, "
        f"pitch_mean={_fmt_feature_value(feats, 'pitch_mean_hz', ' Hz', 1)}, "
        f"pitch_std={_fmt_feature_value(feats, 'pitch_std_hz', ' Hz', 1)}, "
        f"pitch_min={_fmt_feature_value(feats, 'pitch_min_hz', ' Hz', 1)}, "
        f"pitch_max={_fmt_feature_value(feats, 'pitch_max_hz', ' Hz', 1)}, "
        f"pitch_range={_fmt_feature_value(feats, 'pitch_range_hz', ' Hz', 1)}, "
        f"intensity_mean={_fmt_feature_value(feats, 'intensity_mean_db', ' dB', 1)}, "
        f"intensity_std={_fmt_feature_value(feats, 'intensity_std_db', ' dB', 1)}, "
        f"intensity_min={_fmt_feature_value(feats, 'intensity_min_db', ' dB', 1)}, "
        f"intensity_max={_fmt_feature_value(feats, 'intensity_max_db', ' dB', 1)}, "
        f"intensity_range={_fmt_feature_value(feats, 'intensity_range_db', ' dB', 1)}, "
        f"jitter_local={_fmt_feature_value(feats, 'jitter_local', '', 5)}, "
        f"shimmer_local={_fmt_feature_value(feats, 'shimmer_local', '', 5)}, "
        f"hnr_mean={_fmt_feature_value(feats, 'hnr_mean_db', ' dB', 1)}"
    )


def _numeric_delta_line(first_name: str, first_feats: dict, last_name: str, last_feats: dict):
    """
    Add explicit numeric first-to-final deltas so Qwen can reason from the
    summary alone without receiving the raw acoustic_features JSON.
    """
    keys = [
        ("pitch_mean_hz", "pitch_mean", " Hz", 1),
        ("pitch_range_hz", "pitch_range", " Hz", 1),
        ("intensity_mean_db", "intensity_mean", " dB", 1),
        ("intensity_range_db", "intensity_range", " dB", 1),
        ("jitter_local", "jitter_local", "", 5),
        ("shimmer_local", "shimmer_local", "", 5),
        ("hnr_mean_db", "hnr_mean", " dB", 1),
    ]

    deltas = []
    for key, label, unit, decimals in keys:
        a = safe_float(first_feats.get(key), 0.0)
        b = safe_float(last_feats.get(key), 0.0)
        if a == 0.0 and b == 0.0:
            continue
        delta = b - a
        sign = "+" if delta >= 0 else ""
        deltas.append(f"{label}_delta={sign}{delta:.{decimals}f}{unit}")

    if not deltas:
        return "Numeric first-to-final deltas unavailable."

    return f"Numeric change from {first_name} to {last_name}: " + ", ".join(deltas)


def build_temporal_acoustic_summary(acoustic_features: dict):
    """
    Convert the per-third acoustic feature dictionary into a compact text
    summary for the LLM.

    Important: this summary now includes the numeric values from each third.
    Therefore Qwen no longer needs to receive the full acoustic_features JSON
    again when generating acoustic_tone.
    """
    parts = acoustic_features.get("parts", [])
    if not parts:
        return "acoustic features unavailable"

    lines = []
    valid_parts = []

    total_duration = safe_float(acoustic_features.get("duration_sec"), 0.0)
    n_parts = acoustic_features.get("num_parts", len(parts))
    lines.append(
        f"Temporal low-level acoustic features over {n_parts} parts; "
        f"total_duration={total_duration:.2f}s."
    )

    for p in parts:
        name = p.get("part_name", f"part_{p.get('part_index', 0) + 1}")
        start = safe_float(p.get("relative_start_sec"), 0.0)
        end = safe_float(p.get("relative_end_sec"), 0.0)
        summary = str(p.get("summary", "features unavailable"))
        feats = p.get("features", {})
        numeric_values = _format_part_feature_values(feats)

        lines.append(
            f"{name} ({start:.2f}-{end:.2f}s): "
            f"{numeric_values}. Interpretation: {summary}."
        )

        if isinstance(feats, dict) and feats:
            valid_parts.append((name, feats))

    if len(valid_parts) >= 2:
        first_name, first_feats = valid_parts[0]
        last_name, last_feats = valid_parts[-1]

        first_pitch = safe_float(first_feats.get("pitch_mean_hz"), 0.0)
        last_pitch = safe_float(last_feats.get("pitch_mean_hz"), 0.0)
        first_intensity = safe_float(first_feats.get("intensity_mean_db"), 0.0)
        last_intensity = safe_float(last_feats.get("intensity_mean_db"), 0.0)
        first_jitter = safe_float(first_feats.get("jitter_local"), 0.0)
        last_jitter = safe_float(last_feats.get("jitter_local"), 0.0)
        first_shimmer = safe_float(first_feats.get("shimmer_local"), 0.0)
        last_shimmer = safe_float(last_feats.get("shimmer_local"), 0.0)
        first_hnr = safe_float(first_feats.get("hnr_mean_db"), 0.0)
        last_hnr = safe_float(last_feats.get("hnr_mean_db"), 0.0)

        trends = []
        if first_pitch > 0 and last_pitch > 0:
            trends.append(_trend_word(
                last_pitch - first_pitch,
                20.0,
                "pitch rises toward the end",
                "pitch falls toward the end",
                "pitch stays relatively steady",
            ))

        if first_intensity > 0 and last_intensity > 0:
            trends.append(_trend_word(
                last_intensity - first_intensity,
                3.0,
                "loudness increases toward the end",
                "loudness decreases toward the end",
                "loudness stays relatively steady",
            ))

        if first_jitter > 0 and last_jitter > 0:
            trends.append(_trend_word(
                last_jitter - first_jitter,
                0.01,
                "pitch perturbation increases",
                "pitch perturbation decreases",
                "pitch perturbation stays relatively steady",
            ))

        if first_shimmer > 0 and last_shimmer > 0:
            trends.append(_trend_word(
                last_shimmer - first_shimmer,
                0.03,
                "amplitude instability increases",
                "amplitude instability decreases",
                "amplitude instability stays relatively steady",
            ))

        # if first_hnr > 0 and last_hnr > 0:
        #     trends.append(_trend_word(
        #         last_hnr - first_hnr,
        #         3.0,
        #         "voice becomes more harmonic/clearer",
        #         "voice becomes noisier or breathier",
        #         "harmonic clarity stays relatively steady",
        #     ))

        lines.append(_numeric_delta_line(first_name, first_feats, last_name, last_feats))

        if trends:
            lines.append(
                "Interpreted temporal trend from first valid third to final valid third: "
                + "; ".join(trends)
                + "."
            )

    return "\n".join(lines)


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
- Extract the tone from the full text.
- Be descriptive, but without unnecessary explaination or preamble, focus on the tone descreption. Mention all emotional/acoustic cues, including pitch, loudness, pace, pauses, tension, laughter, sighing, crying, shouting, whispering, breathiness, or uncertainty if present.
- Do not add details not supported by the text.
- The extracted tone should be consistent with the given emotion, but not necessarily identical.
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


@torch.inference_mode()
def extract_acoustic_tone_from_low_level_features(
    acoustic_summary: str,
    model_llm,
    tokenizer,
    max_new_tokens: int = 4000,
):
    """
    Generate the final acoustic tone using ONLY low-level acoustic features.

    Inputs intentionally excluded:
    - Flamingo raw output
    - Flamingo tone
    - emotion label
    - utterance text

    This prevents the tone description from being contaminated by semantic or
    emotion-label priors. The LLM is used only to verbalize the low-level
    temporal acoustic evidence.
    """
    prompt = f"""
You are an acoustic tone verbalizer.

Your task is to write the speaker's vocal tone using the low-level acoustic features descreption extracted from the cleaned audio.
The features are extracted separately for the first, middle, and final third of the audio.

Rules:
- Do not infer the emotion label.
- Focus on vocal delivery and prosody: pitch level/variation, loudness/energy, loudness variation, steadiness, perturbation, shimmer, jitter, harmonicity/noisiness, breathiness/noisy quality if supported, and temporal changes across thirds.
- Mention temporal changes only if supported by the thirds, such as rising/falling pitch, increasing/decreasing loudness, growing instability, or becoming noisier/clearer.
- Sumamrize the tone into one coherent sentence.
- The final output should follow this format: [tone] descreption

Temporal acoustic summary:
{acoustic_summary}

Output:
""".strip()
    # messages = [{"role": "user", "content": prompt}]

    # try:
    #     formatted_prompt = tokenizer.apply_chat_template(
    #         messages,
    #         tokenize=False,
    #         add_generation_prompt=True,
    #         enable_thinking=True,
    #     )
    # except TypeError:
    #     formatted_prompt = tokenizer.apply_chat_template(
    #         messages,
    #         tokenize=False,
    #         add_generation_prompt=True,
    #     )

    # inputs = tokenizer(
    #     formatted_prompt,
    #     return_tensors="pt",
    # ).to(model_llm.device)

    # output = model_llm.generate(
    #     **inputs,
    #     max_new_tokens=max_new_tokens,
    #     do_sample=False,
    # )

    # completion = output[:, inputs["input_ids"].shape[1]:]
    # decoded = tokenizer.decode(
    #     completion[0],
    #     skip_special_tokens=True,
    #     clean_up_tokenization_spaces=False,
    # ).strip()

    # tone = clean_tone_description(decoded)
    tone = acoustic_summary
    decoded = acoustic_summary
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
    # rVAD is the default pipeline VAD. Silero is still computed for
    # side-by-side debug chunks and can be selected as main_vad="silero".
    main_vad: str = "rvad",
    vad_threshold: float = 0.22,
    min_speech_duration_ms: int = 80,
    speech_pad_ms: int = 180,

    # VAD chunk export / debugging
    save_vad_debug_chunks_enabled: bool = True,
    save_silero_debug_chunks: bool = True,
    save_rvad_debug_chunks: bool = True,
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

    # MELD-style post-selection interval shaping / boundary repair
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
    use_reiteration_on_insertion_failure: bool = True,  # now means: refine when verification has any insertion
    whisperx_model_name: str = "large-v3",
    whisperx_compute_type: str | None = None,
    max_inserted_tokens: int = 2,
    max_insertion_ratio_target: float = 0.25,
    max_consecutive_insertions: int = 2,
    min_insertion_rejection_recall: float = 0.55,
    reiteration_left_pad_sec: float = 0.005,
    reiteration_right_pad_sec: float = 0.005,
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
    output_vad_debug_dir = output_root / "vad_debug_chunks"
    output_jsonl = output_root / f"iemocap_{split}_hybrid_pause_aware_audio_timeline.jsonl"
    output_debug_jsonl = output_root / f"iemocap_{split}_hybrid_pause_aware_debug.jsonl"
    output_wrong_tone_jsonl = output_root / f"iemocap_{split}_hybrid_pause_aware_wrong_tone_skipped.jsonl"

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
        allowed_emotions = {str(x).strip().lower() for x in allowed_emotions}
        items = [x for x in items if str(x["emotion"]).strip().lower() in allowed_emotions]

    items = sorted(items, key=lambda x: (x["session"], x["dialogue_id"], x["start"]))

    if max_samples is not None:
        items = items[:max_samples]

    print(f"Collected IEMOCAP utterances: {len(items)}")
    if len(items) == 0:
        print("[WARN] No IEMOCAP items found.")
        return

    print("Loading VAD models...")
    vad_model, get_speech_timestamps, read_audio = load_silero_vad()
    rvad_detector = load_rvad_debug_detector()
    if str(main_vad).strip().lower() == "rvad" and rvad_detector is None:
        print("[WARN] main_vad='rvad' requested but rVAD could not be loaded; Silero fallback will be used when available.")

    print("Loading Whisper...")
    whisper_model = load_whisper_asr(model_name=whisper_model_name)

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

    if use_flamingo:
        print("Loading Flamingo...")
        flamingo_model, flamingo_processor = load_flamingo_next(
            model_id=flamingo_model_id,
        )
    else:
        flamingo_model, flamingo_processor = None, None

    # Qwen is loaded only after the Flamingo first pass is done.
    # This avoids keeping Flamingo and Qwen in GPU memory at the same time.
    model_llm, tokenizer_llm = None, None
    pending_qwen_records = []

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
        "num_skipped_wrong_tone": 0,
        "num_written": 0,
    }

    with output_jsonl.open("w", encoding="utf-8") as f, \
         output_debug_jsonl.open("w", encoding="utf-8") as fdebug, \
         output_wrong_tone_jsonl.open("w", encoding="utf-8") as fwrong:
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

                # Also allow WhisperX refinement for annotation fast-path audio.
                # This catches same-speaker or residual head/tail insertions caused
                # by padding even when annotation overlap checks passed.
                has_any_insertion = verification_has_any_insertion(verify)

                if (
                    use_reiteration_on_insertion_failure
                    and has_any_insertion
                ):
                    stats["num_reiteration_attempted"] += 1
                    reiteration_used = True

                    reiterated_wav_path = final_audio_path.with_name(
                        final_audio_path.stem + "_reiterated.wav"
                    )

                    refined_build, refined_verify = reiterate_with_whisperx_alignment(
                        rebuilt_wav_path=final_audio_path,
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

                # WhisperX refinement is allowed for any cleaned audio path when
                # final verification detects any insertion. Because it force-aligns the gold
                # utterance and rebuilds only aligned target-word spans, it can
                # remove inserted speech at the beginning, middle, or end.
                has_any_insertion = verification_has_any_insertion(verify)

                if (
                    use_reiteration_on_insertion_failure
                    and has_any_insertion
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
                acoustic_features, acoustic_summary = extract_parselmouth_features_by_thirds(final_audio_path)
            except Exception as ex:
                print(f"[WARN] Temporal Parselmouth feature extraction failed for {sample_id}: {ex}")
                acoustic_features = {
                    "mode": "temporal_thirds",
                    "valid": False,
                    "reason": "exception",
                    "error": str(ex),
                    "parts": [],
                }
                acoustic_summary = "acoustic features unavailable"

            # ------------------------------------------------------------
            # Flamingo first pass.
            # Flamingo describes the cleaned audio. Qwen is loaded later, after
            # Flamingo is offloaded, to extract the target-text tone from this
            # Flamingo raw description. The acoustic tone is generated separately
            # from low-level features only and stored as a field.
            #
            # No MELD laughter-middle-activity logic is added here. IEMOCAP is
            # still handled with the existing opposite-speaker/overlap logic.
            # ------------------------------------------------------------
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
                    tone_trimmed_flamingo = "unclear vocal tone"
                    flamingo_raw_trimmed = ""

                # Optional audit only: source/window Flamingo output.
                # This is not used for the final target text.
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
                tone_trimmed_flamingo = "unclear vocal tone"
                flamingo_raw_trimmed = ""
                tone_original_flamingo_cleaned = "not generated"
                flamingo_raw_original = ""

            tone_original_llm_extracted = "not generated"
            tone_llm_fused_with_acoustics = "not used"
            llm_fused_raw = ""
            acoustic_tone = "[tone]: acoustic tone pending"
            acoustic_tone_raw = ""
            qwen_acoustic_tone_extraction = {
                "tone": "",
                "ok": False,
                "reason": "deferred_acoustic_tone" if use_tone_extractor_llm else "disabled",
                "qwen_raw": "",
            }
            qwen_extraction = {
                "speech": "",
                "tone": "",
                "ok": False,
                "reason": "deferred_flamingo_speech_tone_extraction" if use_tone_extractor_llm else "disabled",
                "qwen_raw": "",
            }
            extracted_speech_from_flamingo = ""
            extracted_tone_from_flamingo = ""
            final_tone = "[tone]: flamingo tone pending" if use_tone_extractor_llm else f"[tone]: {strip_tone_prefix(tone_trimmed_flamingo)}"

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
                "main_vad_requested": vad_debug_info.get("main_vad_requested"),
                "main_vad_used": vad_debug_info.get("main_vad_used"),
                "vad_fallback_used": vad_debug_info.get("fallback_used"),
                "speech_timestamps_window_local": speech_timestamps_window_local,
                "speech_timestamps_rvad_pipeline": vad_debug_info.get("speech_timestamps_pipeline", []),
                "speech_timestamps_silero_debug": vad_debug_info.get("speech_timestamps_silero_debug", []),
                "speech_timestamps_rvad_debug": vad_debug_info.get("speech_timestamps_rvad_debug", []),
                "silero_debug_chunk_wavs": vad_debug_info.get("silero_debug_chunk_wavs", []),
                "rvad_debug_chunk_wavs": vad_debug_info.get("rvad_debug_chunk_wavs", []),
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

            # Main training record is intentionally small. Heavy audit fields go
            # to debug_record. The final target_text tone is filled by Qwen in
            # the deferred second pass.
            record = {
                "id": sample_id,
                "dataset": "IEMOCAP",
                "split": split,
                "audio_path": str(final_audio_path),
                "target_text": event["text"],
                "alternative_original_timeline_target": event["alternative_text_original_clip_timestamps"],
                "qwen_extracted_speech": extracted_speech_from_flamingo,
                "qwen_extracted_tone": extracted_tone_from_flamingo,
                "acoustic_tone": strip_tone_prefix(acoustic_tone),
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
                "target_text": event["text"],
                "alternative_original_timeline_target": event["alternative_text_original_clip_timestamps"],
                "flamingo_raw_trimmed": flamingo_raw_trimmed,
                "tone_trimmed_flamingo": tone_trimmed_flamingo,
                "flamingo_raw_original": flamingo_raw_original,
                "tone_original_flamingo_cleaned": tone_original_flamingo_cleaned,
                "qwen_speech_tone_extraction": qwen_extraction,
                "qwen_acoustic_tone_extraction": qwen_acoustic_tone_extraction,
                "acoustic_features": acoustic_features,
                "acoustic_summary": acoustic_summary,
                "acoustic_tone_raw": acoustic_tone_raw,
                "cleaning_mode": cleaning_mode,
                "cleaning_decision": cleaning_decision,
                "used_annotation_fast_path": used_fast_path,
                "annotation_overlap_records": annotation_overlap_records,
                "boundary_trim_actions": cleaned_build.get("boundary_trim_actions", []),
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
                "selected_chunk_intervals_window_local": selected_intervals,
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
                "cleaning_status": "safe_fastpath_or_hybrid_overlap_speech_aware",
            }

            if use_tone_extractor_llm:
                pending_qwen_records.append({
                    "item": item,
                    "sample_id": sample_id,
                    "event": event,
                    "record": record,
                    "debug_record": debug_record,
                    "final_audio_path": str(final_audio_path),
                    "source_wav_path": str(source_wav_path),
                    "dialogue_wav": str(dialogue_wav),
                    "flamingo_raw_trimmed": flamingo_raw_trimmed,
                    "tone_trimmed_flamingo": tone_trimmed_flamingo,
                    "flamingo_raw_original": flamingo_raw_original,
                    "tone_original_flamingo_cleaned": tone_original_flamingo_cleaned,
                    "acoustic_features": acoustic_features,
                    "acoustic_summary": acoustic_summary,
                    "cleaning_mode": cleaning_mode,
                    "final_speech_timestamps": final_speech_timestamps,
                })
            else:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
                fdebug.write(json.dumps(debug_record, ensure_ascii=False) + "\n")
                stats["num_written"] += 1

                if stats["num_written"] % 25 == 0:
                    print(f"[OK] Written {stats['num_written']} IEMOCAP records")

        # ------------------------------------------------------------
        # Second pass: load Qwen and finalize records.
        # - target_text tone comes from Qwen extracting tone from Flamingo.
        # - acoustic_tone is generated separately from low-level features only.
        # ------------------------------------------------------------
        if use_tone_extractor_llm:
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

            print("Loading Qwen tone extractor LLM...")
            model_llm, tokenizer_llm = load_tone_extractor_llm(
                model_id=tone_extractor_model_id,
            )

            for pending in pending_qwen_records:
                item = pending["item"]
                sample_id = pending["sample_id"]
                event = pending["event"]
                record = pending["record"]
                debug_record = pending["debug_record"]

                try:
                    qwen_extraction = extract_speech_tone_from_flamingo_raw_with_qwen(
                        flamingo_raw=pending["flamingo_raw_trimmed"],
                        emotion=item.get("emotion", ""),
                        model=model_llm,
                        tokenizer=tokenizer_llm,
                        max_new_tokens=512,
                    )
                except Exception as ex:
                    print(f"[WARN] Qwen Flamingo speech/tone extraction failed for {sample_id}: {ex}")
                    qwen_extraction = {
                        "speech": "",
                        "tone": "",
                        "ok": False,
                        "reason": "exception",
                        "error": str(ex),
                        "qwen_raw": "",
                    }

                extracted_speech_from_flamingo = qwen_extraction.get("speech", "")
                extracted_tone_from_flamingo = qwen_extraction.get("tone", "")

                if is_wrong_tone_output(extracted_tone_from_flamingo):
                    stats["num_skipped_wrong_tone"] += 1
                    wrong_rec = {
                        "id": sample_id,
                        "dataset": "IEMOCAP",
                        "split": split,
                        "session": item.get("session"),
                        "dialogue_id": item.get("dialogue_id"),
                        "utterance_id": item.get("utt_id"),
                        "utterance": item.get("utterance"),
                        "emotion": item.get("emotion"),
                        "audio_path": str(pending["final_audio_path"]),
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
                event["text"] = build_target_text(event, timestamp_mode="final_audio")
                if pending.get("cleaning_mode") in {
                    "continuous_crop",
                    "annotation_fast_path_boundary_trimmed",
                }:
                    event["alternative_text_original_clip_timestamps"] = build_target_text(
                        event,
                        timestamp_mode="original_window_audio",
                    )
                else:
                    event["alternative_text_original_clip_timestamps"] = None

                try:
                    acoustic_tone, acoustic_tone_raw = extract_acoustic_tone_from_low_level_features(
                        acoustic_summary=pending["acoustic_summary"],
                        model_llm=model_llm,
                        tokenizer=tokenizer_llm,
                        max_new_tokens=512,
                    )
                    qwen_acoustic_tone_extraction = {
                        "tone": strip_tone_prefix(acoustic_tone),
                        "ok": True,
                        "reason": "low_level_acoustic_features_only",
                        "qwen_raw": acoustic_tone_raw,
                    }
                except Exception as ex:
                    print(f"[WARN] Low-level acoustic tone extractor failed for {sample_id}: {ex}")
                    acoustic_tone = "[tone]: unclear acoustic tone"
                    acoustic_tone_raw = ""
                    qwen_acoustic_tone_extraction = {
                        "tone": "unclear acoustic tone",
                        "ok": False,
                        "reason": "exception",
                        "error": str(ex),
                        "qwen_raw": "",
                    }

                record.update({
                    "target_text": event["text"],
                    "alternative_original_timeline_target": event["alternative_text_original_clip_timestamps"],
                    "qwen_extracted_speech": extracted_speech_from_flamingo,
                    "qwen_extracted_tone": strip_tone_prefix(extracted_tone_from_flamingo),
                    "acoustic_tone": strip_tone_prefix(acoustic_tone),
                })

                debug_record["event"] = event
                debug_record["target_text"] = event["text"]
                debug_record["alternative_original_timeline_target"] = event["alternative_text_original_clip_timestamps"]
                debug_record["qwen_speech_tone_extraction"] = qwen_extraction
                debug_record["qwen_acoustic_tone_extraction"] = qwen_acoustic_tone_extraction
                debug_record["acoustic_tone"] = strip_tone_prefix(acoustic_tone)
                debug_record["acoustic_tone_raw"] = acoustic_tone_raw

                f.write(json.dumps(record, ensure_ascii=False) + "\n")
                fdebug.write(json.dumps(debug_record, ensure_ascii=False) + "\n")
                stats["num_written"] += 1

                if stats["num_written"] % 25 == 0:
                    print(f"[OK] Written {stats['num_written']} IEMOCAP records")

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
    print(f"Saved debug JSONL: {output_debug_jsonl}")
    print(f"Saved wrong-tone skipped JSONL: {output_wrong_tone_jsonl}")
    print(f"Saved source/window audio to: {output_window_audio_dir}")
    print(f"Saved cleaned speech audio to: {output_clean_dir}")
    if save_vad_debug_chunks_enabled:
        print(f"Saved VAD debug chunks to: {output_vad_debug_dir}")
    print(f"Written: {stats['num_written']}")
    print(f"Annotation fast path: {stats['num_annotation_fast_path']}")
    print(f"Fast-path boundary trimmed: {stats['num_fast_path_boundary_trimmed']}")
    print(f"Continuous crop: {stats['num_continuous_crop']}")
    print(f"Rebuilt chunks: {stats['num_rebuild_chunks']}")
    print(f"Reiteration attempted: {stats['num_reiteration_attempted']}")
    print(f"Reiteration success: {stats['num_reiteration_success']}")
    print(f"Reiteration failed: {stats['num_reiteration_failed']}")
    print(f"Skipped insertion rejection: {stats['num_skipped_insertion_rejection']}")
    print(f"Skipped wrong tone: {stats['num_skipped_wrong_tone']}")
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
        output_root=Path("./iemocap_finalrsilero"),
        split="all",
        sr=16000,

        allowed_emotions=None,
        max_samples=15,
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
        main_vad="silero",
        vad_threshold=0.22,
        min_speech_duration_ms=80,
        speech_pad_ms=90,
        save_vad_debug_chunks_enabled=True,
        save_silero_debug_chunks=True,
        save_rvad_debug_chunks=True,
        rvad_min_speech_duration_ms=60,
        rvad_merge_gap_ms=80,
        rvad_speech_pad_ms=20,
        fallback_to_silero_if_rvad_empty=True,

        # Whisper chunk selection
        whisper_model_name="large-v3",
        min_chunk_sec=0.30,
        min_chunk_precision=0.65,
        min_chunk_recall=0.25,
        min_chunk_substring_similarity=0.60,
        use_asymmetric_padding=True,
        selected_left_pad_sec=0.06,
        selected_right_pad_sec=0.02,
        enable_whisper_boundary_trim=True,
        enable_head_trim=True,
        enable_tail_trim=True,
        head_trim_sec=0.5,
        tail_trim_sec=0.5,
        trim_min_recall=None,  # deprecated/ignored: boundary trim uses relative comparison only
        trim_min_similarity=None,  # deprecated/ignored: boundary trim uses relative comparison only
        trim_recall_drop_tolerance=0.1,
        trim_similarity_drop_tolerance=0.1,
        trim_f1_drop_tolerance=0.03,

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
        chunk_silence_between_segments_sec=0.05,

        # Verify non-fast-path cleaned audio
        min_final_similarity=0.55,
        min_final_f1=0.55,

        # Filtering
        min_total_audio_sec=0.50,
        min_speech_ratio=0.05,

        # Tone models
        use_flamingo=True,
        flamingo_model_id="nvidia/audio-flamingo-next-think-hf",

        use_tone_extractor_llm=True,
        tone_extractor_model_id="Qwen/Qwen3-14B",

        overwrite_audio=False,
    )


    