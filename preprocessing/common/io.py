"""File names, WAV handling, and interval operations shared by corpus preparation scripts."""

import json
import math
import re
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf


def iter_records(path):
    """Stream JSONL logs, which can be much larger than the corresponding training file."""
    path = Path(path)
    with path.open(encoding="utf-8") as file:
        if path.suffix.lower() == ".json":
            data = json.load(file)
            if isinstance(data, dict):
                for key in ("data", "records", "samples"):
                    if isinstance(data.get(key), list):
                        data = data[key]
                        break
                else:
                    data = [data]
            if not isinstance(data, list) or not all(isinstance(row, dict) for row in data):
                raise ValueError(f"Expected JSON records in {path}")
            yield from data
            return
        for line_no, line in enumerate(file, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid record at {path}:{line_no}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"Expected an object at {path}:{line_no}")
            yield row


def make_safe_id(x: str) -> str:
    x = str(x)
    x = Path(x).stem
    x = re.sub(r"[^a-zA-Z0-9_\-]+", "_", x)
    return x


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


def trim_grid(max_trim_sec, steps):
    """Include the exact limit when it falls between two candidate cuts."""
    limit = max(0.0, safe_float(max_trim_sec))
    grid = [x for x in steps if x <= limit + 1e-9]
    if limit > 0 and all(abs(limit - x) > 1e-6 for x in grid):
        grid.append(limit)
    return sorted({round(x, 3) for x in grid if x > 0})


def merge_intervals(intervals, gap_sec=0.10):
    if len(intervals) == 0:
        return []

    intervals = sorted(intervals, key=lambda x: x["start"])
    merged = [dict(intervals[0])]

    for seg in intervals[1:]:
        prev = merged[-1]
        if seg["start"] - prev["end"] <= gap_sec:
            prev["end"] = max(prev["end"], seg["end"])
            prev.setdefault("merged_from", []).append(
                {
                    "start": seg["start"],
                    "end": seg["end"],
                }
            )
        else:
            merged.append(dict(seg))

    return merged


def apply_asymmetric_padding_to_interval(
    start_sec: float,
    end_sec: float,
    audio_duration: float,
    left_pad_sec: float = 0.06,
    right_pad_sec: float = 0.02,
):
    """Allow extra time for the word onset while limiting speech from the next turn."""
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


def find_vad_gaps_inside_span(
    speech_timestamps, span_start: float, span_end: float, min_gap_sec: float = 0.08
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
            gaps.append(
                {
                    "start": round(cursor, 3),
                    "end": round(seg["start"], 3),
                }
            )
        cursor = max(cursor, seg["end"])

    if span_end - cursor >= min_gap_sec:
        gaps.append(
            {
                "start": round(cursor, 3),
                "end": round(span_end, 3),
            }
        )

    return gaps
