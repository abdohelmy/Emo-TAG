"""Detect speech, align transcripts, and check acoustic features at clip boundaries."""

import difflib
import re
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from .preprocessing import safe_float


def normalize_text(text: str) -> str:
    text = str(text).lower()
    text = re.sub(r"[^a-z0-9\s']", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def tokenize_text(text: str):
    text = normalize_text(text)
    return [] if not text else text.split()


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
            sub = " ".join(target_tokens[i : i + L])
            sim = sequence_similarity(" ".join(chunk_tokens), sub)
            if sim > best_sim:
                best_sim = sim
                best_sub = sub

    return {
        "best_similarity": round(best_sim, 4),
        "best_substring": best_sub,
    }


def token_edit_operation_counts(target_tokens, asr_tokens):
    """Count edits from the reference to the ASR transcript.

    Break ties by minimizing insertions first. Extra words can indicate
    that the clip includes part of another speaker’s turn.
    """
    n = len(target_tokens)
    m = len(asr_tokens)

    # Each cell holds (total cost, substitutions, deletions, insertions).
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


def load_silero_from_hub():
    """Load the Torch Hub variant used for MER and the test-audio cleaners."""
    model, utils = torch.hub.load(
        repo_or_dir="snakers4/silero-vad",
        model="silero_vad",
        trust_repo=True,
    )

    get_speech_timestamps, _, read_audio, _, _ = utils

    return model, get_speech_timestamps, read_audio


def load_silero_vad(use_onnx: bool = False):
    """Load the installed Silero package, optionally using its ONNX model."""
    from silero_vad import (
        get_speech_timestamps,
        read_audio,
    )
    from silero_vad import load_silero_vad as _load_silero_vad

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


def load_whisper_asr(
    model_name: str = "large-v3",
    device: str | None = None,
):
    import whisper

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    return whisper.load_model(model_name, device=device)


def load_whisperx_models(
    asr_model_name: str = "large-v3",
    device: str | None = None,
    compute_type: str | None = None,
):
    """Load WhisperX for optional word alignment and boundary refinement."""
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

            word_intervals.append(
                {
                    "word": word,
                    "start": round(float(start), 3),
                    "end": round(float(end), 3),
                }
            )

    return word_intervals


def amp_to_db(x, eps: float = 1e-10):
    return 20.0 * np.log10(max(float(x), eps))


def extract_interval_acoustic_features(
    y_full: np.ndarray,
    sr: int,
    start_sec: float,
    end_sec: float,
    frame_sec: float = 0.05,
    hop_sec: float = 0.025,
):
    import parselmouth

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
        frame = y[start : start + frame_len]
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
