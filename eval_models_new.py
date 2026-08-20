
from __future__ import annotations

import argparse
import gc
import json
import os
import re
import socket
import subprocess
from datetime import timedelta
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import librosa
import numpy as np
import torch
import transformers as transformers_lib
from torch.utils.data import Dataset

try:
    from transformers import (
        AutoModel,
        AutoModelForCausalLM,
        AutoModelForSeq2SeqLM,
        AutoProcessor,
        AutoTokenizer,
        BitsAndBytesConfig,
        Qwen2AudioForConditionalGeneration,
    )
except Exception:  # pragma: no cover
    AutoModel = None
    AutoModelForCausalLM = None
    AutoModelForSeq2SeqLM = None
    AutoProcessor = None
    AutoTokenizer = None
    BitsAndBytesConfig = None
    Qwen2AudioForConditionalGeneration = None

try:
    from transformers import MusicFlamingoForConditionalGeneration
except Exception:  # pragma: no cover
    MusicFlamingoForConditionalGeneration = None

try:
    from peft import PeftModel
except Exception:  # pragma: no cover
    PeftModel = None


# ============================================================
# Generic helpers
# ============================================================


def expand_path(value: Any) -> Any:
    if isinstance(value, str):
        return os.path.expanduser(os.path.expandvars(value))
    return value


def safe_name_for_file(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(name)).strip("_") or "item"


def env_bool(name: str, default: bool) -> bool:
    value = os.environ.get(name)
    if value is None:
        return default
    return str(value).strip().lower() in {"1", "true", "yes", "y", "on"}


def env_int(name: str, default: int) -> int:
    value = os.environ.get(name)
    if value is None or str(value).strip() == "":
        return default
    return int(value)


def env_float(name: str, default: float) -> float:
    value = os.environ.get(name)
    if value is None or str(value).strip() == "":
        return default
    return float(value)


def env_optional_int(name: str, default: Optional[int] = None) -> Optional[int]:
    value = os.environ.get(name)
    if value is None or str(value).strip().lower() in {"", "none", "null"}:
        return default
    return int(value)


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")


def write_jsonl(path: Path, records: Iterable[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


# ============================================================
# Emotion helpers
# ============================================================


EMOTION_MAP = {
    "neu": "neutral",
    "fru": "anger",
    "ang": "anger",
    "angry": "anger",
    "sad": "sadness",
    "hap": "happiness",
    "happy": "happiness",
    "joy": "happiness",
    "exc": "happiness",
    "excited": "happiness",
    "sur": "surprise",
    "surprised": "surprise",
    "fea": "fear",
    "fearful": "fear",
    "dis": "disgust",
    "disgusted": "disgust",
    "oth": "other",
    "xxx": "unknown",
    "1": "happiness",
    "2": "sadness",
    "3": "neutral",
    "4": "anger",
    "5": "surprise",
    "6": "disgust",
    "7": "fear",
    "neutral": "neutral",
    "frustration": "anger",
    "anger": "anger",
    "sadness": "sadness",
    "happiness": "happiness",
    "excitement": "happiness",
    "surprise": "surprise",
    "fear": "fear",
    "disgust": "disgust",
    "other": "other",
    "unknown": "unknown",
}

VALID_CANONICAL_EMOTIONS = {
    "neutral",
    "anger",
    "sadness",
    "happiness",
    "surprise",
    "fear",
    "disgust",
}


def normalize_emotion_label(label: Any) -> str:
    if label is None:
        return "unknown"
    key = str(label).strip().lower().strip(".。,:;!?)({}[]\"'")
    return EMOTION_MAP.get(key, key)


def extract_emotions_from_text(text: str) -> List[str]:
    """Return predicted/gold emotions in order.

    First uses the structured [emotion] marker. If a model ignores the requested
    format and only writes a label in free text, falls back to canonical emotion
    words in generated output.
    """
    if not text:
        return []

    matches = re.findall(r"\[emotion\]\s*([A-Za-z0-9_+-]+)", text, flags=re.IGNORECASE)
    emotions = [normalize_emotion_label(m) for m in matches]
    emotions = [e for e in emotions if e in VALID_CANONICAL_EMOTIONS]
    if emotions:
        return emotions

    lowered = text.lower()
    found: List[Tuple[int, str]] = []
    aliases = {
        "neutral": "neutral",
        "frustration": "anger",
        "frustrated": "anger",
        "anger": "anger",
        "angry": "anger",
        "sadness": "sadness",
        "sad": "sadness",
        "happiness": "happiness",
        "happy": "happiness",
        "joy": "happiness",
        "excitement": "happiness",
        "excited": "happiness",
        "surprise": "surprise",
        "surprised": "surprise",
        "fear": "fear",
        "fearful": "fear",
        "disgust": "disgust",
        "disgusted": "disgust",
    }
    for alias, canonical in aliases.items():
        m = re.search(rf"\b{re.escape(alias)}\b", lowered)
        if m:
            found.append((m.start(), canonical))
    found.sort(key=lambda x: x[0])
    # Deduplicate adjacent repeats from aliases such as happy/happiness.
    out: List[str] = []
    for _, em in found:
        if not out or out[-1] != em:
            out.append(em)
    return out


def extract_emotion_from_text(text: str) -> str:
    emotions = extract_emotions_from_text(text)
    return emotions[-1] if emotions else "unknown"


def normalize_emotions_in_text(text: str) -> str:
    if not text:
        return text

    def repl(m: re.Match[str]) -> str:
        return f"[emotion] {normalize_emotion_label(m.group(1))}"

    return re.sub(r"\[emotion\]\s*([A-Za-z0-9_+-]+)", repl, text, flags=re.IGNORECASE)


def get_target_text(record: Dict[str, Any]) -> str:
    for key in ["final_target_text", "target_text", "pseudo_target", "text"]:
        value = record.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()

    events = record.get("events", [])
    for e in events:
        if not isinstance(e, dict):
            continue
        for key in ["final_target_text", "target_text", "pseudo_target", "text"]:
            value = e.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()
    return ""


def get_gold_emotions(record: Dict[str, Any]) -> List[str]:
    target = get_target_text(record)
    emotions = extract_emotions_from_text(target)
    emotions = [e for e in emotions if e in VALID_CANONICAL_EMOTIONS]
    if emotions:
        return emotions

    source_emotions = record.get("source_emotions")
    if isinstance(source_emotions, list):
        emotions = [normalize_emotion_label(e) for e in source_emotions]
        emotions = [e for e in emotions if e in VALID_CANONICAL_EMOTIONS]
        if emotions:
            return emotions

    if record.get("emotion") is not None:
        em = normalize_emotion_label(record.get("emotion"))
        if em in VALID_CANONICAL_EMOTIONS:
            return [em]

    events = record.get("events", [])
    emotions = []
    for e in events:
        if isinstance(e, dict) and e.get("emotion") is not None:
            em = normalize_emotion_label(e.get("emotion"))
            if em in VALID_CANONICAL_EMOTIONS:
                emotions.append(em)
    return emotions


# ============================================================
# Timestamp helpers
# ============================================================


def make_timestamp_tokens(max_time: float = 30.0, step: float = 0.25) -> List[str]:
    return [f"<|{i * step:.2f}|>" for i in range(int(max_time / step) + 1)]


def parse_ts_token(token: str) -> Optional[float]:
    m = re.match(r"<\|(\d+(?:\.\d+)?)\|>", token)
    return float(m.group(1)) if m else None


def quantize_timestamps(text: str, max_time: float = 30.0, step: float = 0.25) -> str:
    if not text:
        return text

    def repl(m: re.Match[str]) -> str:
        t = float(m.group(1))
        t = max(0.0, min(t, max_time))
        q = round(t / step) * step
        q = max(0.0, min(q, max_time))
        return f"<|{q:.2f}|>"

    return re.sub(r"<\|(\d+(?:\.\d+)?)\|>", repl, text)


def extract_timestamp_spans(text: str) -> List[Tuple[float, float]]:
    """Extract timestamp spans.

    Preferred format:
        from <|0.00|>s to <|1.25|>s

    Fallback: pair consecutive timestamp tokens.
    """
    if not text:
        return []

    spans: List[Tuple[float, float]] = []
    pattern = re.compile(
        r"from\s*<\|(\d+(?:\.\d+)?)\|>\s*s?\s*to\s*<\|(\d+(?:\.\d+)?)\|>\s*s?",
        flags=re.IGNORECASE,
    )
    for m in pattern.finditer(text):
        spans.append((float(m.group(1)), float(m.group(2))))
    if spans:
        return spans

    tokens = re.findall(r"<\|\d+(?:\.\d+)?\|>", text)
    values = [parse_ts_token(t) for t in tokens]
    values = [v for v in values if v is not None]
    for i in range(0, len(values) - 1, 2):
        spans.append((float(values[i]), float(values[i + 1])))
    return spans


def get_gold_spans(record: Dict[str, Any]) -> List[Tuple[float, float]]:
    target = get_target_text(record)
    spans = extract_timestamp_spans(target)
    if spans:
        return spans

    spans = []
    for e in record.get("events", []):
        if not isinstance(e, dict):
            continue
        start = e.get("start", e.get("start_sec"))
        end = e.get("end", e.get("end_sec"))
        if start is None or end is None:
            continue
        try:
            spans.append((float(start), float(end)))
        except Exception:
            continue
    return spans


DURATION_FRAME_STEP = 0.25
SPAN_EVAL_TOLERANCES = (0.25, 0.50)
SPAN_TOLERANCE_MAX_FRACTION = 0.25
SPAN_TOLERANCE_MIN_SEC = 0.25


def precision_recall_f1_from_counts(tp: float, fp: float, fn: float) -> Tuple[float, float, float]:
    """Return precision, recall, and F1 from non-negative counts."""
    tp = float(tp)
    fp = float(fp)
    fn = float(fn)

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (
        2.0 * precision * recall / (precision + recall)
        if (precision + recall) > 0
        else 0.0
    )
    return precision, recall, f1


def clean_span(span: Any) -> Optional[Tuple[float, float]]:
    """Convert a parsed span to finite floats; return None if unusable."""
    if span is None or len(span) != 2:
        return None
    try:
        start = float(span[0])
        end = float(span[1])
    except Exception:
        return None
    if not np.isfinite(start) or not np.isfinite(end) or end <= start:
        return None
    return start, end


def build_gold_segments(
    emotions: Sequence[str],
    spans: Sequence[Tuple[float, float]],
) -> List[Dict[str, Any]]:
    """Pair ordered gold emotions and spans without silently dropping extras."""
    emotions = list(emotions or [])
    spans = list(spans or [])
    n = max(len(emotions), len(spans))

    segments: List[Dict[str, Any]] = []
    for i in range(n):
        emotion = normalize_emotion_label(emotions[i]) if i < len(emotions) else "unknown"
        if emotion not in VALID_CANONICAL_EMOTIONS:
            emotion = "unknown"
        span = clean_span(spans[i]) if i < len(spans) else None
        segments.append({"index": i, "emotion": emotion, "span": span})
    return segments


def build_pred_segments(
    extracted_segments: Sequence[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Preserve Qwen3's segment-level emotion/timestamp alignment."""
    segments: List[Dict[str, Any]] = []
    for i, segment in enumerate(extracted_segments or []):
        emotion = normalize_emotion_label(segment.get("emotion"))
        if emotion not in VALID_CANONICAL_EMOTIONS:
            emotion = "unknown"

        start = segment.get("start_sec")
        end = segment.get("end_sec")
        span = clean_span((start, end)) if start is not None and end is not None else None
        segments.append({"index": i, "emotion": emotion, "span": span})
    return segments


def span_overlap_and_iou(
    span_a: Tuple[float, float],
    span_b: Tuple[float, float],
) -> Tuple[float, float]:
    a_start, a_end = span_a
    b_start, b_end = span_b
    overlap = max(0.0, min(a_end, b_end) - max(a_start, b_start))
    union = max(a_end, b_end) - min(a_start, b_start)
    iou = overlap / union if union > 0 else 0.0
    return overlap, iou


def effective_span_tolerance(
    gold_span: Tuple[float, float],
    nominal_tolerance: float,
) -> float:
    """Use nominal tolerance, capped by 25% of segment duration.

    A minimum of 0.25 seconds is retained because timestamps are quantized at
    0.25-second resolution.
    """
    gold_start, gold_end = gold_span
    duration = max(0.0, float(gold_end) - float(gold_start))
    duration_based = SPAN_TOLERANCE_MAX_FRACTION * duration
    return min(
        float(nominal_tolerance),
        max(float(SPAN_TOLERANCE_MIN_SEC), duration_based),
    )


def match_segments_by_time(
    gold_segments: Sequence[Dict[str, Any]],
    pred_segments: Sequence[Dict[str, Any]],
) -> List[Tuple[int, int]]:
    """Monotonic one-to-one matching based only on timestamps.

    Candidate pairs must overlap or have both boundaries within the largest
    adaptive evaluation tolerance. Dynamic programming maximizes the number of
    matches first, then temporal quality. Emotion never affects matching.
    """
    gold_entries = [
        (segment["index"], segment["span"])
        for segment in gold_segments
        if segment.get("span") is not None
    ]
    pred_entries = [
        (segment["index"], segment["span"])
        for segment in pred_segments
        if segment.get("span") is not None
    ]

    gold_entries.sort(key=lambda item: (item[1][0], item[1][1], item[0]))
    pred_entries.sort(key=lambda item: (item[1][0], item[1][1], item[0]))

    memo: Dict[Tuple[int, int], Tuple[int, float, Tuple[Tuple[int, int], ...]]] = {}
    largest_nominal_tolerance = max(SPAN_EVAL_TOLERANCES)

    def better(
        a: Tuple[int, float, Tuple[Tuple[int, int], ...]],
        b: Tuple[int, float, Tuple[Tuple[int, int], ...]],
    ) -> Tuple[int, float, Tuple[Tuple[int, int], ...]]:
        if a[0] != b[0]:
            return a if a[0] > b[0] else b
        return a if a[1] >= b[1] else b

    def solve(gold_pos: int, pred_pos: int) -> Tuple[int, float, Tuple[Tuple[int, int], ...]]:
        key = (gold_pos, pred_pos)
        if key in memo:
            return memo[key]
        if gold_pos >= len(gold_entries) or pred_pos >= len(pred_entries):
            result = (0, 0.0, ())
            memo[key] = result
            return result

        best = solve(gold_pos + 1, pred_pos)
        best = better(best, solve(gold_pos, pred_pos + 1))

        gold_idx, gold_span = gold_entries[gold_pos]
        pred_idx, pred_span = pred_entries[pred_pos]
        overlap, iou = span_overlap_and_iou(gold_span, pred_span)
        start_error = abs(pred_span[0] - gold_span[0])
        end_error = abs(pred_span[1] - gold_span[1])
        max_tolerance = effective_span_tolerance(gold_span, largest_nominal_tolerance)

        candidate_allowed = (
            overlap > 0.0
            or (start_error <= max_tolerance and end_error <= max_tolerance)
        )
        if candidate_allowed:
            next_matches, next_score, next_pairs = solve(gold_pos + 1, pred_pos + 1)
            temporal_score = (
                2.0 * iou
                + (1.0 if overlap > 0.0 else 0.0)
                - 0.001 * (start_error + end_error)
            )
            matched = (
                next_matches + 1,
                next_score + temporal_score,
                ((gold_idx, pred_idx),) + next_pairs,
            )
            best = better(best, matched)

        memo[key] = best
        return best

    return list(solve(0, 0)[2])


def frame_label_sets(
    segments: Sequence[Dict[str, Any]],
    frame_step: float = DURATION_FRAME_STEP,
    max_time: float = 30.0,
    is_gold: bool = False,
) -> Dict[int, set]:
    """Map each 0.25-second frame to its set of active emotions."""
    frame_step = float(frame_step)
    max_time = float(max_time)
    max_frames = int(np.ceil(max_time / frame_step))
    frame_to_labels: Dict[int, set] = defaultdict(set)

    for segment in segments:
        span = segment.get("span")
        if span is None:
            continue
        start = max(0.0, min(float(span[0]), max_time))
        end = max(0.0, min(float(span[1]), max_time))
        if end <= start:
            continue

        emotion = normalize_emotion_label(segment.get("emotion"))
        if emotion not in VALID_CANONICAL_EMOTIONS:
            if is_gold:
                continue
            emotion = "__invalid_or_missing_emotion__"

        first_frame = max(0, int(np.floor(start / frame_step + 1e-9)))
        end_frame_exclusive = min(max_frames, int(np.ceil(end / frame_step - 1e-9)))
        for frame_idx in range(first_frame, end_frame_exclusive):
            frame_to_labels[frame_idx].add(emotion)

    return frame_to_labels


def framewise_duration_counts(
    gold_segments: Sequence[Dict[str, Any]],
    pred_segments: Sequence[Dict[str, Any]],
    frame_step: float = DURATION_FRAME_STEP,
    max_time: float = 30.0,
) -> Dict[str, int]:
    """Framewise emotion-duration TP/FP/FN using label sets per frame."""
    gold_frames = frame_label_sets(gold_segments, frame_step, max_time, is_gold=True)
    pred_frames = frame_label_sets(pred_segments, frame_step, max_time, is_gold=False)

    tp = fp = fn = 0
    for frame_idx in set(gold_frames) | set(pred_frames):
        gold_labels = gold_frames.get(frame_idx, set())
        pred_labels = pred_frames.get(frame_idx, set())
        tp += len(gold_labels & pred_labels)
        fp += len(pred_labels - gold_labels)
        fn += len(gold_labels - pred_labels)
    return {"tp": tp, "fp": fp, "fn": fn}


def span_detection_counts(
    gold_segments: Sequence[Dict[str, Any]],
    pred_segments: Sequence[Dict[str, Any]],
    matched_pairs: Sequence[Tuple[int, int]],
    nominal_tolerance: float,
) -> Dict[str, int]:
    """Count correct spans for precision/recall/F1 at one tolerance."""
    gold_by_index = {segment["index"]: segment for segment in gold_segments}
    pred_by_index = {segment["index"]: segment for segment in pred_segments}

    correct = 0
    for gold_idx, pred_idx in matched_pairs:
        gold_span = gold_by_index[gold_idx].get("span")
        pred_span = pred_by_index[pred_idx].get("span")
        if gold_span is None or pred_span is None:
            continue
        tolerance = effective_span_tolerance(gold_span, nominal_tolerance)
        start_ok = abs(pred_span[0] - gold_span[0]) <= tolerance
        end_ok = abs(pred_span[1] - gold_span[1]) <= tolerance
        correct += int(start_ok and end_ok)

    return {
        "correct": int(correct),
        "gold": sum(int(segment.get("span") is not None) for segment in gold_segments),
        "pred": sum(int(segment.get("span") is not None) for segment in pred_segments),
    }


def matched_timestamp_errors(
    gold_segments: Sequence[Dict[str, Any]],
    pred_segments: Sequence[Dict[str, Any]],
    matched_pairs: Sequence[Tuple[int, int]],
) -> Dict[str, List[float]]:
    """Boundary errors for one-to-one temporally matched spans."""
    gold_by_index = {segment["index"]: segment for segment in gold_segments}
    pred_by_index = {segment["index"]: segment for segment in pred_segments}
    start_errors: List[float] = []
    end_errors: List[float] = []
    span_errors: List[float] = []

    for gold_idx, pred_idx in matched_pairs:
        gold_span = gold_by_index[gold_idx].get("span")
        pred_span = pred_by_index[pred_idx].get("span")
        if gold_span is None or pred_span is None:
            continue
        start_error = abs(float(pred_span[0]) - float(gold_span[0]))
        end_error = abs(float(pred_span[1]) - float(gold_span[1]))
        start_errors.append(start_error)
        end_errors.append(end_error)
        span_errors.append((start_error + end_error) / 2.0)

    return {
        "start": start_errors,
        "end": end_errors,
        "span": span_errors,
    }


def mean_or_none(values: Sequence[float]) -> Optional[float]:
    return float(np.mean(values)) if values else None


def evaluation_metrics_for_sample(
    gold_emotions: Sequence[str],
    gold_spans: Sequence[Tuple[float, float]],
    extracted_segments: Sequence[Dict[str, Any]],
    max_time: float = 30.0,
) -> Dict[str, Any]:
    """Compute only the agreed single-span or multi-span metrics."""
    normalized_gold_emotions = [normalize_emotion_label(e) for e in (gold_emotions or [])]
    gold_segments = build_gold_segments(normalized_gold_emotions, gold_spans or [])
    pred_segments = build_pred_segments(extracted_segments or [])
    pred_emotions = [
        segment["emotion"]
        for segment in pred_segments
        if segment["emotion"] in VALID_CANONICAL_EMOTIONS
    ]
    pred_spans = [
        segment["span"]
        for segment in pred_segments
        if segment.get("span") is not None
    ]

    matched_pairs = match_segments_by_time(gold_segments, pred_segments)

    duration_counts = framewise_duration_counts(
        gold_segments,
        pred_segments,
        frame_step=DURATION_FRAME_STEP,
        max_time=max_time,
    )
    duration_precision, duration_recall, duration_f1 = precision_recall_f1_from_counts(
        duration_counts["tp"], duration_counts["fp"], duration_counts["fn"]
    )

    span_metrics: Dict[str, Dict[str, Any]] = {}
    for nominal_tolerance in SPAN_EVAL_TOLERANCES:
        counts = span_detection_counts(
            gold_segments,
            pred_segments,
            matched_pairs,
            nominal_tolerance,
        )
        precision, recall, f1 = precision_recall_f1_from_counts(
            counts["correct"],
            counts["pred"] - counts["correct"],
            counts["gold"] - counts["correct"],
        )
        key = f"{nominal_tolerance:.2f}"
        span_metrics[key] = {**counts, "precision": precision, "recall": recall, "f1": f1}

    timestamp_errors = matched_timestamp_errors(gold_segments, pred_segments, matched_pairs)
    is_single_span = len(gold_spans or []) == 1
    output: Dict[str, Any] = {
        "sample_type": "single_span" if is_single_span else "multi_span",
        "pred_emotions": pred_emotions,
        "pred_spans": pred_spans,
        "matched_segment_pairs": list(matched_pairs),
        "duration_tp": duration_counts["tp"],
        "duration_fp": duration_counts["fp"],
        "duration_fn": duration_counts["fn"],
        "duration_precision": duration_precision,
        "duration_recall": duration_recall,
        "duration_f1": duration_f1,
        "span_metrics": span_metrics,
        "timestamp_start_abs_errors": timestamp_errors["start"],
        "timestamp_end_abs_errors": timestamp_errors["end"],
        "timestamp_span_abs_errors": timestamp_errors["span"],
        "timestamp_start_mae_sec": mean_or_none(timestamp_errors["start"]),
        "timestamp_end_mae_sec": mean_or_none(timestamp_errors["end"]),
        "timestamp_span_mae_sec": mean_or_none(timestamp_errors["span"]),
    }

    if is_single_span:
        gold_emotion = normalized_gold_emotions[0] if normalized_gold_emotions else "unknown"
        primary_prediction = pred_emotions[0] if pred_emotions else "unknown"
        output.update({
            "emotion_correct": int(primary_prediction == gold_emotion),
            "emotion_hit_correct": int(gold_emotion in pred_emotions),
        })
    else:
        gold_by_index = {segment["index"]: segment for segment in gold_segments}
        pred_by_index = {segment["index"]: segment for segment in pred_segments}
        emotion_tp = 0
        for gold_idx, pred_idx in matched_pairs:
            gold_emotion = gold_by_index[gold_idx]["emotion"]
            pred_emotion = pred_by_index[pred_idx]["emotion"]
            emotion_tp += int(
                gold_emotion in VALID_CANONICAL_EMOTIONS
                and gold_emotion == pred_emotion
            )

        emotion_gold = len(gold_segments)
        emotion_pred = len(pred_segments)
        precision, recall, f1 = precision_recall_f1_from_counts(
            emotion_tp,
            emotion_pred - emotion_tp,
            emotion_gold - emotion_tp,
        )
        output.update({
            "emotion_tp": emotion_tp,
            "emotion_gold": emotion_gold,
            "emotion_pred": emotion_pred,
            "emotion_segment_precision": precision,
            "emotion_segment_recall": recall,
            "emotion_segment_f1": f1,
        })

    return output

def count_target_segments(text: str) -> int:
    if not text:
        return 1
    return max(
        1,
        len(re.findall(r"\[speech\]", text, flags=re.IGNORECASE)),
        len(re.findall(r"\[emotion\]", text, flags=re.IGNORECASE)),
        len(extract_timestamp_spans(text)),
    )


def scaled_max_new_tokens(args: argparse.Namespace, target_text: str) -> int:
    if not args.auto_scale_max_new_tokens_for_concat:
        return int(args.max_new_tokens)
    n_segments = count_target_segments(target_text)
    value = max(int(args.max_new_tokens), n_segments * int(args.gen_tokens_per_target_segment))
    return min(value, int(args.max_new_tokens_cap))


# ============================================================
# Audio and dataset helpers
# ============================================================


def extract_audio(video_path: Path, wav_path: Path, sr: int = 16000) -> Path:
    wav_path.parent.mkdir(parents=True, exist_ok=True)
    if wav_path.exists():
        return wav_path
    subprocess.run(
        ["ffmpeg", "-y", "-i", str(video_path), "-ac", "1", "-ar", str(sr), str(wav_path)],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    return wav_path


def load_audio(path: Path, sr: int = 16000, max_seconds: float = 30.0) -> np.ndarray:
    audio, _ = librosa.load(path, sr=sr, mono=True)
    audio = audio.astype(np.float32)
    max_len = int(sr * max_seconds)
    return audio[:max_len]


def resolve_media_path(record: Dict[str, Any], audio_root: Path, video_root: Path) -> Tuple[Optional[Path], Optional[str]]:
    audio_fields = [
        "audio_path_used_for_target",
        "audio_path",
        "trimmed_wav",
        "wide_whisper_audio_path",
        "original_audio_path",
        "source_wav",
    ]
    video_fields = ["video_path", "source_video", "media_path"]

    for key in audio_fields:
        if record.get(key):
            p = Path(str(record[key]))
            return (p if p.is_absolute() else audio_root / p), "audio"

    for key in video_fields:
        if record.get(key):
            p = Path(str(record[key]))
            return (p if p.is_absolute() else video_root / p), "video"

    for e in record.get("events", []):
        if not isinstance(e, dict):
            continue
        for key in audio_fields:
            if e.get(key):
                p = Path(str(e[key]))
                return (p if p.is_absolute() else audio_root / p), "audio"
        for key in video_fields:
            if e.get(key):
                p = Path(str(e[key]))
                return (p if p.is_absolute() else video_root / p), "video"

    return None, None


def keep_eval_sample(record: Dict[str, Any]) -> bool:
    gold_emotions = get_gold_emotions(record)
    if not gold_emotions:
        return False
    if len(get_gold_spans(record)) == 0:
        return False
    return True


class AudioJsonlEvalDataset(Dataset):
    def __init__(
        self,
        name: str,
        jsonl_path: str,
        audio_root: Optional[str],
        video_root: Optional[str],
        args: argparse.Namespace,
    ):
        self.name = name
        self.jsonl_path = Path(expand_path(jsonl_path))
        self.audio_root = Path(expand_path(audio_root)) if audio_root else self.jsonl_path.parent
        self.video_root = Path(expand_path(video_root)) if video_root else self.jsonl_path.parent
        self.args = args
        self.cache_dir = Path(args.cache_eval_audio_dir)
        self.samples: List[Dict[str, Any]] = []

        skipped = defaultdict(int)
        if not self.jsonl_path.exists():
            print(f"[WARN] [{self.name}] JSONL not found: {self.jsonl_path}")
            return

        with self.jsonl_path.open("r", encoding="utf-8") as f:
            for line_idx, line in enumerate(f, start=1):
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                    if not keep_eval_sample(record):
                        skipped["invalid_gold"] += 1
                        continue
                    media_path, media_type = resolve_media_path(record, self.audio_root, self.video_root)
                    if media_path is None or media_type is None:
                        skipped["missing_media_field"] += 1
                        continue
                    if not media_path.exists():
                        skipped["missing_media_file"] += 1
                        if skipped["missing_media_file"] <= 5:
                            print(f"[WARN] [{self.name}] Missing media: {media_path}")
                        continue

                    gold_text = get_target_text(record)
                    gold_text = normalize_emotions_in_text(gold_text)
                    gold_text = quantize_timestamps(gold_text, args.max_seconds, args.timestamp_step)
                    record_for_gold = dict(record)
                    record_for_gold["final_target_text"] = gold_text
                    self.samples.append(
                        {
                            "index": len(self.samples),
                            "id": record.get("id", media_path.stem),
                            "dataset": record.get("dataset", name),
                            "dataset_name": name,
                            "record": record_for_gold,
                            "media_path": str(media_path),
                            "media_type": media_type,
                            "gold_text": gold_text,
                            "gold_emotions": get_gold_emotions(record_for_gold),
                            "gold_spans": get_gold_spans(record_for_gold),
                        }
                    )
                    if args.max_samples_per_dataset is not None and len(self.samples) >= args.max_samples_per_dataset:
                        break
                except Exception as exc:
                    skipped["load_error"] += 1
                    if skipped["load_error"] <= 5:
                        print(f"[WARN] [{self.name}] line {line_idx} skipped: {repr(exc)}")
                    if not args.skip_bad_eval_samples:
                        raise

        print(f"[{self.name}] Loaded {len(self.samples)} eval samples.")
        if skipped:
            print(f"[{self.name}] Skipped: {dict(skipped)}")

    def __len__(self) -> int:
        return len(self.samples)

    def _get_audio_path(self, sample: Dict[str, Any]) -> Path:
        path = Path(sample["media_path"])
        if sample["media_type"] == "audio":
            return path
        safe_id = str(sample["id"]).replace("/", "_")
        wav_path = self.cache_dir / sample["dataset"] / f"{safe_id}.wav"
        return extract_audio(path, wav_path, sr=self.args.sr)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        sample = self.samples[idx]
        audio_path = self._get_audio_path(sample)
        audio = load_audio(audio_path, sr=self.args.sr, max_seconds=self.args.max_seconds)
        return {**sample, "audio": audio, "audio_path_for_inference": str(audio_path)}


def load_eval_datasets(args: argparse.Namespace) -> List[AudioJsonlEvalDataset]:
    cfg_path = Path(args.eval_config)
    if not cfg_path.exists():
        raise FileNotFoundError(f"eval_config not found: {cfg_path}")
    with cfg_path.open("r", encoding="utf-8") as f:
        dataset_configs = json.load(f)
    if not isinstance(dataset_configs, list):
        raise ValueError("eval_config must be a list of dataset objects")

    datasets: List[AudioJsonlEvalDataset] = []
    for cfg in dataset_configs:
        ds = AudioJsonlEvalDataset(
            name=cfg["name"],
            jsonl_path=cfg["jsonl_path"],
            audio_root=cfg.get("audio_root"),
            video_root=cfg.get("video_root"),
            args=args,
        )
        if len(ds) > 0:
            datasets.append(ds)
    if not datasets:
        raise RuntimeError("No eval datasets loaded with at least one valid sample.")
    return datasets


# ============================================================
# LUMI / Slurm / ROCm distributed helpers
# ============================================================


def is_rocm() -> bool:
    """Return True for a ROCm PyTorch build.

    PyTorch intentionally exposes AMD GPUs through the ``torch.cuda`` API, so
    LUMI devices still use ``cuda:<index>`` as the torch device string.
    """
    return getattr(torch.version, "hip", None) is not None


def _first_slurm_hostname() -> str:
    nodelist = os.environ.get("SLURM_JOB_NODELIST")
    if not nodelist:
        return socket.gethostname()
    try:
        result = subprocess.run(
            ["scontrol", "show", "hostnames", nodelist],
            check=True,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        )
        first = result.stdout.splitlines()[0].strip()
        return first or socket.gethostname()
    except Exception:
        return socket.gethostname()


def configure_slurm_distributed_environment() -> None:
    """Translate Slurm task variables to the env:// variables PyTorch expects.

    This lets the script run directly with one ``srun`` task per GPU, without a
    nested ``torchrun`` command. Existing torchrun variables always take
    precedence when they are already present.
    """
    if "SLURM_PROCID" not in os.environ:
        return

    os.environ.setdefault("RANK", os.environ["SLURM_PROCID"])
    os.environ.setdefault("WORLD_SIZE", os.environ.get("SLURM_NTASKS", "1"))
    os.environ.setdefault("LOCAL_RANK", os.environ.get("SLURM_LOCALID", "0"))
    os.environ.setdefault("LOCAL_WORLD_SIZE", os.environ.get("SLURM_NTASKS_PER_NODE", "1"))
    os.environ.setdefault("MASTER_ADDR", _first_slurm_hostname())

    # A deterministic job-specific port reduces collisions when multiple jobs
    # share a login/compute host. Users can still override MASTER_PORT.
    job_id = int(re.sub(r"\D", "", os.environ.get("SLURM_JOB_ID", "0")) or 0)
    os.environ.setdefault("MASTER_PORT", str(20000 + (job_id % 20000)))


def configure_lumi_runtime_defaults() -> None:
    """Set conservative runtime defaults that are safe on LUMI containers."""
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("TORCH_DISTRIBUTED_BACKEND", "nccl")
    os.environ.setdefault("NCCL_DEBUG", "WARN")
    os.environ.setdefault("TORCH_NCCL_ASYNC_ERROR_HANDLING", "1")
    os.environ.setdefault("NCCL_ASYNC_ERROR_HANDLING", "1")


def init_distributed_if_needed(timeout_minutes: int = 60) -> None:
    configure_slurm_distributed_environment()
    world_size = int(os.environ.get("WORLD_SIZE", "1"))

    if torch.cuda.is_available():
        device_count = torch.cuda.device_count()
        if device_count <= 0:
            raise RuntimeError("torch.cuda.is_available() is true but no GPU devices are visible.")
        torch.cuda.set_device(get_device_index())

    if world_size > 1:
        if not torch.distributed.is_available():
            raise RuntimeError("Distributed evaluation requested, but torch.distributed is unavailable.")
        if not torch.distributed.is_initialized():
            backend = os.environ.get(
                "TORCH_DISTRIBUTED_BACKEND",
                "nccl" if torch.cuda.is_available() else "gloo",
            )
            torch.distributed.init_process_group(
                backend=backend,
                init_method="env://",
                timeout=timedelta(minutes=max(1, int(timeout_minutes))),
            )


def is_distributed() -> bool:
    return torch.distributed.is_available() and torch.distributed.is_initialized()


def get_rank() -> int:
    if is_distributed():
        return torch.distributed.get_rank()
    return int(os.environ.get("RANK", os.environ.get("SLURM_PROCID", "0")))


def get_world_size() -> int:
    if is_distributed():
        return torch.distributed.get_world_size()
    return int(os.environ.get("WORLD_SIZE", os.environ.get("SLURM_NTASKS", "1")))


def get_local_rank() -> int:
    return int(os.environ.get("LOCAL_RANK", os.environ.get("SLURM_LOCALID", "0")))


def is_rank0() -> bool:
    return get_rank() == 0


def distributed_barrier() -> None:
    if is_distributed():
        torch.distributed.barrier()


def gather_object_from_all_ranks(obj: Any) -> List[Any]:
    if not is_distributed():
        return [obj]
    gathered = [None for _ in range(torch.distributed.get_world_size())]
    torch.distributed.all_gather_object(gathered, obj)
    return gathered


def get_device_index() -> int:
    """Return the process-local torch device index.

    With Slurm ``--gpus-per-task=1``, each process may see only one remapped GPU
    and must use index 0. If all allocated GPUs are visible, LOCAL_RANK selects
    the correct one.
    """
    if not torch.cuda.is_available():
        return 0
    device_count = torch.cuda.device_count()
    if device_count == 1:
        return 0
    local_rank = get_local_rank()
    if local_rank >= device_count:
        raise RuntimeError(
            f"LOCAL_RANK={local_rank}, but only {device_count} GPU(s) are visible."
        )
    return local_rank


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device(f"cuda:{get_device_index()}")
    return torch.device("cpu")


def accelerator_summary() -> Dict[str, Any]:
    summary: Dict[str, Any] = {
        "torch_version": torch.__version__,
        "transformers_version": getattr(transformers_lib, "__version__", None),
        "transformers_path": getattr(transformers_lib, "__file__", None),
        "musicflamingo_class_available": MusicFlamingoForConditionalGeneration is not None,
        "rocm_version": getattr(torch.version, "hip", None),
        "cuda_runtime_version": getattr(torch.version, "cuda", None),
        "gpu_available": torch.cuda.is_available(),
        "visible_gpu_count": torch.cuda.device_count() if torch.cuda.is_available() else 0,
        "rank": get_rank(),
        "local_rank": get_local_rank(),
        "world_size": get_world_size(),
        "hostname": socket.gethostname(),
    }
    if torch.cuda.is_available():
        summary["device"] = str(get_device())
        summary["device_name"] = torch.cuda.get_device_name(get_device_index())
    else:
        summary["device"] = "cpu"
    return summary


def clear_gpu_cache() -> None:
    gc.collect()
    if torch.cuda.is_available():
        try:
            torch.cuda.synchronize(get_device())
        except Exception:
            pass
        torch.cuda.empty_cache()
        try:
            torch.cuda.ipc_collect()
        except Exception:
            pass


def is_fatal_eval_exception(exc: Exception) -> bool:
    msg = str(exc).lower()
    return any(
        term in msg
        for term in [
            "out of memory",
            "cuda out of memory",
            "hip out of memory",
            "rocm",
            "nccl",
            "rccl",
            "collective",
            "distributed",
        ]
    )


def resolve_attention_implementation(value: Optional[str], disable_on_rocm: bool) -> Optional[str]:
    """Use SDPA instead of FlashAttention when the ROCm container lacks it."""
    if not value:
        return value
    if is_rocm() and disable_on_rocm and str(value).lower() in {
        "flash_attention_2",
        "flash_attention",
        "flash-attention-2",
    }:
        if is_rank0():
            print("[LUMI] Replacing FlashAttention with SDPA for ROCm compatibility.")
        return "sdpa"
    return value


# ============================================================
# Prompt builders and model backends
# ============================================================


DEFAULT_SYSTEM_PROMPT = (
    "You are an audio emotion recognition assistant. "
    "Base your answer only on the audio."
)

DEFAULT_USER_PROMPT = (
    "Listen to the audio and identify each spoken utterance.\n\n"
    "For each utterance, provide:\n"
    "- the spoken words\n"
    "- the start and end time in seconds\n"
    "- the speaker's emotion\n\n"
    "Emotion labels: neutral, happiness, sadness, anger, surprise, fear, disgust, frustration, excitement."
)

QWEN3_EXTRACTOR_SYSTEM_PROMPT = (
    "You are a strict information extraction system. You convert a model's free-form audio-emotion answer "
    "into JSON for evaluation. Extract only information stated or clearly implied by the model answer. "
    "Do not use outside knowledge and do not guess missing fields."
)

QWEN3_EXTRACTOR_USER_PROMPT = """
Extract structured fields from the model answer below.

Allowed emotion labels:
neutral, frustration, anger, sadness, happiness, excitement, surprise, fear, disgust

Return ONLY valid JSON with this schema:
{
  "segments": [
    {
      "speech": "transcribed speech or null",
      "emotion": "one allowed emotion label or null",
      "start_sec": 0.0,
      "end_sec": 1.25
    }
  ]
}

Rules:
- If there is no explicit or clearly implied emotion, use null for emotion.
- If there is no timestamp or time range, use null for start_sec and end_sec.
- If there are multiple utterances/spans, return multiple segments in order.
- Convert timestamp tokens like <|0.50|> to seconds as numbers.
- Do not invent timestamps, emotions, or speech.
- Do not include markdown fences, comments, or explanations.

Model answer:
{model_output}
""".strip()


@dataclass
class PredictionResult:
    prediction_text: str
    raw_output: Any = None


class PromptBuilder:
    def __init__(self, cfg: Dict[str, Any], args: argparse.Namespace):
        self.system_prompt = cfg.get("system_prompt", getattr(args, "default_system_prompt", DEFAULT_SYSTEM_PROMPT))
        self.user_prompt = cfg.get(
            "user_prompt",
            cfg.get("prompt", getattr(args, "default_user_prompt", DEFAULT_USER_PROMPT)),
        )
        self.include_system_prompt = bool(
            cfg.get("include_system_prompt", getattr(args, "default_include_system_prompt", True))
        )

    def qwen_messages(self) -> List[Dict[str, Any]]:
        messages = []
        if self.include_system_prompt:
            messages.append({"role": "system", "content": [{"type": "text", "text": self.system_prompt}]})
        messages.append({"role": "user", "content": [{"type": "audio"}, {"type": "text", "text": self.user_prompt}]})
        return messages

    def generic_messages(self, audio_path: Optional[str] = None) -> List[Dict[str, Any]]:
        messages = []
        if self.include_system_prompt:
            messages.append({"role": "system", "content": self.system_prompt})
        # Most HF audio chat processors accept a placeholder in the rendered template
        # and the actual audio array through processor(..., audio=[...]). Some custom
        # remote-code models prefer the audio path in the content. We keep both modes
        # configurable below through chat_content_style.
        messages.append({"role": "user", "content": self.user_prompt})
        return messages

    def generic_audio_content_messages(self, audio_path: Optional[str] = None) -> List[Dict[str, Any]]:
        audio_obj: Dict[str, Any] = {"type": "audio"}
        if audio_path:
            audio_obj["path"] = audio_path
        messages = []
        if self.include_system_prompt:
            messages.append({"role": "system", "content": [{"type": "text", "text": self.system_prompt}]})
        messages.append({"role": "user", "content": [audio_obj, {"type": "text", "text": self.user_prompt}]})
        return messages


class BaseBackend:
    def __init__(self, model_cfg: Dict[str, Any], args: argparse.Namespace):
        self.cfg = model_cfg
        self.args = args
        self.name = model_cfg["name"]
        self.backend = model_cfg["backend"]
        self.device = get_device()
        self.prompt_builder = PromptBuilder(model_cfg, args)
        self.model: Optional[torch.nn.Module] = None
        self.processor: Any = None

    def load(self) -> None:
        raise NotImplementedError

    def unload(self) -> None:
        if hasattr(self, "model"):
            self.model = None
        if hasattr(self, "processor"):
            self.processor = None
        clear_gpu_cache()

    def predict(self, sample: Dict[str, Any], max_new_tokens: int) -> PredictionResult:
        return self.predict_batch([sample], max_new_tokens=max_new_tokens)[0]

    def predict_batch(self, samples: Sequence[Dict[str, Any]], max_new_tokens: int) -> List[PredictionResult]:
        """Generate predictions for a batch of samples.

        Backend subclasses override this for real batched inference. The default
        fallback keeps unusual remote-code models working, but it is slower.
        """
        return [self.predict_one_fallback(sample, max_new_tokens=max_new_tokens) for sample in samples]

    def predict_one_fallback(self, sample: Dict[str, Any], max_new_tokens: int) -> PredictionResult:
        raise NotImplementedError

    @property
    def dtype(self) -> torch.dtype:
        if bool(self.cfg.get("bf16", self.args.bf16)):
            return torch.bfloat16
        return torch.float16

    def quantization_config(self) -> Any:
        use_4bit = bool(self.cfg.get("use_4bit", self.args.use_4bit))
        if not use_4bit:
            return None
        allow_4bit_on_rocm = bool(
            self.cfg.get("allow_4bit_on_rocm", self.args.allow_4bit_on_rocm)
        )
        if is_rocm() and not allow_4bit_on_rocm:
            raise RuntimeError(
                "4-bit bitsandbytes loading is disabled on ROCm/LUMI by default. "
                "Use bf16, or explicitly set allow_4bit_on_rocm=true only with a "
                "container that has a verified ROCm-compatible bitsandbytes build."
            )
        if BitsAndBytesConfig is None:
            raise RuntimeError("use_4bit=true requires bitsandbytes + transformers BitsAndBytesConfig.")
        return BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=self.dtype,
            bnb_4bit_use_double_quant=True,
        )

    def move_model_to_device(self) -> None:
        if self.model is None:
            return
        if self.cfg.get("device_map") is not None:
            return
        self.model.to(self.device)


    def tensor_to_device(self, value: Any) -> Any:
        """Move processor outputs to this rank's device with safe dtypes.

        Text tensors such as input_ids/attention_mask must keep integer/bool
        dtypes. Floating audio/features must match the model dtype; otherwise
        bf16/fp16 audio models such as Audio Flamingo can fail with errors like:
        `Input type (float) and bias type (c10::BFloat16) should be the same`.
        """
        if not hasattr(value, "to"):
            return value
        if torch.is_tensor(value) and torch.is_floating_point(value):
            if bool(self.cfg.get("cast_float_inputs_to_model_dtype", True)):
                return value.to(device=self.device, dtype=self.dtype)
            return value.to(device=self.device)
        return value.to(device=self.device)

    def inputs_to_device(self, inputs: Dict[str, Any]) -> Dict[str, Any]:
        return {k: self.tensor_to_device(v) for k, v in inputs.items()}

    def decode_new_tokens(self, output_ids: torch.Tensor, input_len: int) -> str:
        new_ids = output_ids[:, input_len:]
        text = self.processor.batch_decode(new_ids, skip_special_tokens=False)[0]
        return text.strip()

    def decode_new_tokens_batch(self, output_ids: torch.Tensor, input_len: int) -> List[str]:
        """Decode only newly generated tokens for every row in a generated batch."""
        new_ids = output_ids[:, input_len:]
        texts = self.processor.batch_decode(
            new_ids,
            skip_special_tokens=bool(self.cfg.get("skip_special_tokens", False)),
            clean_up_tokenization_spaces=bool(self.cfg.get("clean_up_tokenization_spaces", False)),
        )
        return [text.strip() for text in texts]


class Qwen2AudioBackend(BaseBackend):
    def load(self) -> None:
        if AutoProcessor is None or Qwen2AudioForConditionalGeneration is None:
            raise RuntimeError("qwen2_audio backend requires transformers with Qwen2-Audio support.")
        self.model_id = self.cfg.get("model_id", self.args.default_qwen_model_id)
        self.checkpoint = str(expand_path(self.cfg.get("checkpoint", "base")))

        self.processor = self._load_processor()
        self.model = self._load_model()
        self.move_model_to_device()
        self.model.eval()

    def _load_processor(self) -> Any:
        candidates = []
        ckpt_path = Path(self.checkpoint)
        if ckpt_path.exists():
            candidates.append(str(ckpt_path))
        candidates.append(self.model_id)

        last_error = None
        for candidate in candidates:
            try:
                processor = AutoProcessor.from_pretrained(candidate, trust_remote_code=bool(self.cfg.get("trust_remote_code", True)))
                timestamp_tokens = make_timestamp_tokens(self.args.max_seconds, self.args.timestamp_step)
                vocab = processor.tokenizer.get_vocab()
                missing = [t for t in timestamp_tokens if t not in vocab]
                if missing:
                    processor.tokenizer.add_special_tokens({"additional_special_tokens": timestamp_tokens})
                if processor.tokenizer.pad_token is None:
                    processor.tokenizer.pad_token = processor.tokenizer.eos_token
                if is_rank0():
                    print(f"[{self.name}] processor loaded from {candidate}")
                return processor
            except Exception as exc:
                last_error = exc
        raise RuntimeError(f"[{self.name}] could not load processor. Last error: {last_error}")

    def _base_load_kwargs(self) -> Dict[str, Any]:
        kwargs: Dict[str, Any] = {
            "torch_dtype": self.dtype,
            "low_cpu_mem_usage": True,
            "trust_remote_code": bool(self.cfg.get("trust_remote_code", True)),
        }
        qconf = self.quantization_config()
        if qconf is not None:
            kwargs["quantization_config"] = qconf
            kwargs["device_map"] = self.cfg.get("device_map", {"": self.device.index or 0})
        return kwargs

    def _load_base(self) -> torch.nn.Module:
        model = Qwen2AudioForConditionalGeneration.from_pretrained(self.model_id, **self._base_load_kwargs())
        model.resize_token_embeddings(len(self.processor.tokenizer))
        model.config.use_cache = True
        return model

    def _load_model(self) -> torch.nn.Module:
        checkpoint_lower = self.checkpoint.lower().strip()
        checkpoint_path = Path(self.checkpoint)
        if checkpoint_lower in {"base", "none", "model_id"}:
            model = self._load_base()
        elif checkpoint_path.exists() and (checkpoint_path / "adapter_config.json").exists():
            if PeftModel is None:
                raise RuntimeError("PEFT adapter checkpoint found, but peft is not installed.")
            base = self._load_base()
            model = PeftModel.from_pretrained(base, str(checkpoint_path), is_trainable=False)
            model.config.use_cache = True
        elif checkpoint_path.exists():
            model = Qwen2AudioForConditionalGeneration.from_pretrained(str(checkpoint_path), **self._base_load_kwargs())
            if model.get_input_embeddings().weight.shape[0] != len(self.processor.tokenizer):
                model.resize_token_embeddings(len(self.processor.tokenizer))
            model.config.use_cache = True
        else:
            raise FileNotFoundError(f"[{self.name}] checkpoint not found: {self.checkpoint}")
        return model

    @torch.no_grad()
    def predict_batch(self, samples: Sequence[Dict[str, Any]], max_new_tokens: int) -> List[PredictionResult]:
        assert self.model is not None and self.processor is not None
        if not samples:
            return []
        text = self.processor.apply_chat_template(
            self.prompt_builder.qwen_messages(),
            add_generation_prompt=True,
            tokenize=False,
        )
        inputs = self.processor(
            text=[text] * len(samples),
            audio=[sample["audio"] for sample in samples],
            sampling_rate=self.args.sr,
            return_tensors="pt",
            padding=True,
        )
        inputs = self.inputs_to_device(inputs)
        input_len = inputs["input_ids"].shape[1]
        gen_kwargs = {
            "max_new_tokens": max_new_tokens,
            "do_sample": bool(self.cfg.get("do_sample", False)),
        }
        if gen_kwargs["do_sample"] and self.cfg.get("temperature") is not None:
            gen_kwargs["temperature"] = float(self.cfg.get("temperature"))
        output_ids = self.model.generate(**inputs, **gen_kwargs)
        preds = self.decode_new_tokens_batch(output_ids, input_len)
        return [PredictionResult(prediction_text=pred) for pred in preds]

    @torch.no_grad()
    def predict_one_fallback(self, sample: Dict[str, Any], max_new_tokens: int) -> PredictionResult:
        return self.predict_batch([sample], max_new_tokens=max_new_tokens)[0]


class HFAudioGenerationBackend(BaseBackend):
    """Flexible HF backend for audio-text generation models.

    This intentionally does not contain repo-specific wrappers. The model must be
    loadable through Hugging Face `AutoProcessor` and either `AutoModel` or
    `AutoModelForCausalLM`, and must expose `.generate(...)`.
    """

    def load(self) -> None:
        if AutoProcessor is None or AutoModel is None:
            raise RuntimeError("hf_audio_generation backend requires transformers installed.")
        self.model_id = self.cfg["model_id"]
        trust_remote_code = bool(self.cfg.get("trust_remote_code", True))
        revision = self.cfg.get("revision")

        pretrained_kwargs: Dict[str, Any] = {
            "trust_remote_code": trust_remote_code,
        }
        if revision:
            pretrained_kwargs["revision"] = str(revision)

        self.processor = AutoProcessor.from_pretrained(
            self.model_id,
            **pretrained_kwargs,
        )

        loader = self.cfg.get("model_loader", "auto_model")
        load_kwargs: Dict[str, Any] = {
            "torch_dtype": self.dtype,
            "low_cpu_mem_usage": True,
            "trust_remote_code": trust_remote_code,
        }
        if revision:
            load_kwargs["revision"] = str(revision)
        attn_implementation = resolve_attention_implementation(
            self.cfg.get("attn_implementation"),
            bool(self.cfg.get(
                "disable_flash_attention_on_rocm",
                self.args.disable_flash_attention_on_rocm,
            )),
        )
        if attn_implementation:
            load_kwargs["attn_implementation"] = attn_implementation
        if self.cfg.get("device_map") is not None:
            load_kwargs["device_map"] = self.cfg.get("device_map")
        qconf = self.quantization_config()
        if qconf is not None:
            load_kwargs["quantization_config"] = qconf
            load_kwargs.setdefault("device_map", {"": self.device.index or 0})

        if loader == "auto_model_for_causal_lm":
            if AutoModelForCausalLM is None:
                raise RuntimeError("AutoModelForCausalLM unavailable.")
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_id,
                **load_kwargs,
            )
        elif loader == "music_flamingo":
            if MusicFlamingoForConditionalGeneration is None:
                raise RuntimeError(
                    "The running Python process cannot import "
                    "MusicFlamingoForConditionalGeneration. "
                    f"transformers={getattr(transformers_lib, '__version__', 'unknown')}, "
                    f"path={getattr(transformers_lib, '__file__', 'unknown')}. "
                    "This diagnostic refers to the package actually imported inside "
                    "the Slurm job."
                )
            self.model = MusicFlamingoForConditionalGeneration.from_pretrained(
                self.model_id,
                **load_kwargs,
            )
        elif loader == "auto_model_for_seq2seq_lm":
            if AutoModelForSeq2SeqLM is None:
                raise RuntimeError("AutoModelForSeq2SeqLM unavailable.")
            self.model = AutoModelForSeq2SeqLM.from_pretrained(
                self.model_id,
                **load_kwargs,
            )
        elif loader == "auto_model":
            self.model = AutoModel.from_pretrained(
                self.model_id,
                **load_kwargs,
            )
        else:
            raise ValueError(
                f"Unsupported model_loader={loader!r}; use auto_model, "
                "music_flamingo, auto_model_for_seq2seq_lm, or "
                "auto_model_for_causal_lm"
            )

        if not hasattr(self.model, "generate"):
            raise RuntimeError(f"[{self.name}] loaded model does not expose generate(...).")
        self.move_model_to_device()
        self.model.eval()
        if is_rank0():
            print(f"[{self.name}] loaded {self.model_id} with {loader}")

    def _render_prompt(self, sample: Dict[str, Any]) -> str:
        assert self.processor is not None
        style = self.cfg.get("chat_content_style", "audio_content")
        if hasattr(self.processor, "apply_chat_template"):
            if style == "plain_text":
                messages = self.prompt_builder.generic_messages(sample.get("audio_path_for_inference"))
            else:
                messages = self.prompt_builder.generic_audio_content_messages(sample.get("audio_path_for_inference"))
            return self.processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
        # Very old processors without chat templates.
        if self.prompt_builder.include_system_prompt:
            return self.prompt_builder.system_prompt + "\n\n" + self.prompt_builder.user_prompt
        return self.prompt_builder.user_prompt

    def _afnext_messages_for_sample(self, sample: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Build the nested conversation format expected by Audio Flamingo Next.

        The official AF-Next HF example uses processor.apply_chat_template(...,
        tokenize=True, return_dict=True) with a conversation shaped like:
            [[{"role": "user", "content": [{"type": "text", ...}, {"type": "audio", "path": ...}]}]]
        rather than separately passing text=... and audio=... to the processor.
        """
        content: List[Dict[str, Any]] = [
            {"type": "text", "text": self.prompt_builder.user_prompt},
            {"type": "audio", "path": sample.get("audio_path_for_inference") or sample.get("media_path")},
        ]
        messages: List[Dict[str, Any]] = []
        if self.prompt_builder.include_system_prompt:
            messages.append({
                "role": "system",
                "content": [{"type": "text", "text": self.prompt_builder.system_prompt}],
            })
        messages.append({"role": "user", "content": content})
        return messages

    def _processor_batch_inputs(self, texts: Sequence[str], samples: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
        assert self.processor is not None

        processor_mode = self.cfg.get("processor_mode", "separate_text_audio")
        if processor_mode in {"apply_chat_template_tokenize", "afnext_apply_chat_template"}:
            conversations = [self._afnext_messages_for_sample(sample) for sample in samples]
            try:
                return self.processor.apply_chat_template(
                    conversations,
                    tokenize=True,
                    add_generation_prompt=True,
                    return_dict=True,
                )
            except TypeError:
                # Some processors expect the same arguments but do not accept
                # every keyword in older Transformers builds.
                return self.processor.apply_chat_template(
                    conversations,
                    tokenize=True,
                    add_generation_prompt=True,
                )

        audio_key = self.cfg.get("audio_processor_key", "audio")
        kwargs = {
            "text": list(texts),
            "sampling_rate": self.args.sr,
            "return_tensors": "pt",
            "padding": True,
        }
        # Most modern HF audio processors use audio= or audios=. This is config
        # editable because custom remote-code models are inconsistent.
        try:
            return self.processor(**kwargs, **{audio_key: [sample["audio"] for sample in samples]})
        except TypeError:
            fallback_key = "audios" if audio_key == "audio" else "audio"
            return self.processor(**kwargs, **{fallback_key: [sample["audio"] for sample in samples]})

    @torch.no_grad()
    def predict_batch(self, samples: Sequence[Dict[str, Any]], max_new_tokens: int) -> List[PredictionResult]:
        assert self.model is not None and self.processor is not None
        if not samples:
            return []
        processor_mode = self.cfg.get("processor_mode", "separate_text_audio")
        if processor_mode in {"apply_chat_template_tokenize", "afnext_apply_chat_template"}:
            texts = [""] * len(samples)
        else:
            texts = [self._render_prompt(sample) for sample in samples]
        inputs = self._processor_batch_inputs(texts, samples)
        inputs = self.inputs_to_device(inputs)
        input_len = inputs["input_ids"].shape[1] if "input_ids" in inputs else 0
        gen_kwargs = {
            "max_new_tokens": max_new_tokens,
            "do_sample": bool(self.cfg.get("do_sample", False)),
        }
        if self.cfg.get("temperature") is not None:
            gen_kwargs["temperature"] = float(self.cfg.get("temperature"))
        if self.cfg.get("repetition_penalty") is not None:
            gen_kwargs["repetition_penalty"] = float(self.cfg.get("repetition_penalty"))
        output_ids = self.model.generate(**inputs, **gen_kwargs)
        if input_len > 0:
            preds = self.decode_new_tokens_batch(output_ids, input_len)
        else:
            preds = self.processor.batch_decode(output_ids, skip_special_tokens=False)
            preds = [p.strip() for p in preds]
        return [PredictionResult(prediction_text=pred) for pred in preds]

    @torch.no_grad()
    def predict_one_fallback(self, sample: Dict[str, Any], max_new_tokens: int) -> PredictionResult:
        # Keep a single-sample path for remote-code processors that cannot batch.
        return self.predict_batch([sample], max_new_tokens=max_new_tokens)[0]


BACKENDS = {
    "qwen2_audio": Qwen2AudioBackend,
    "hf_audio_generation": HFAudioGenerationBackend,
}


def make_backend(model_cfg: Dict[str, Any], args: argparse.Namespace) -> BaseBackend:
    backend_name = model_cfg.get("backend")
    if backend_name not in BACKENDS:
        raise ValueError(f"Unsupported backend {backend_name!r}. Available: {sorted(BACKENDS)}")
    return BACKENDS[backend_name](model_cfg, args)


# ============================================================
# Qwen3 output extractor
# ============================================================


def extract_json_object(text: str) -> Dict[str, Any]:
    """Parse the first JSON object found in a model response."""
    if not text:
        raise ValueError("empty extractor output")

    cleaned = text.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.IGNORECASE | re.DOTALL)
    if fence:
        cleaned = fence.group(1).strip()

    try:
        return json.loads(cleaned)
    except Exception:
        pass

    start = cleaned.find("{")
    if start < 0:
        raise ValueError(f"no JSON object found in extractor output: {cleaned[:200]!r}")

    depth = 0
    in_string = False
    escape = False
    for pos in range(start, len(cleaned)):
        ch = cleaned[pos]
        if in_string:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return json.loads(cleaned[start:pos + 1])

    raise ValueError(f"unterminated JSON object in extractor output: {cleaned[:200]!r}")


def coerce_float_or_none(value: Any) -> Optional[float]:
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value).strip()
    if not text or text.lower() in {"none", "null", "unknown", "n/a", "na"}:
        return None
    m = re.search(r"<\|(\d+(?:\.\d+)?)\|>|(\d+(?:\.\d+)?)", text)
    if not m:
        return None
    return float(m.group(1) or m.group(2))


def normalize_extracted_segments(obj: Dict[str, Any]) -> List[Dict[str, Any]]:
    raw_segments = obj.get("segments", [])
    if isinstance(raw_segments, dict):
        raw_segments = [raw_segments]
    if not isinstance(raw_segments, list):
        return []

    out: List[Dict[str, Any]] = []
    for seg in raw_segments:
        if not isinstance(seg, dict):
            continue
        emotion = normalize_emotion_label(seg.get("emotion"))
        if emotion not in VALID_CANONICAL_EMOTIONS:
            emotion = None
        start = coerce_float_or_none(seg.get("start_sec", seg.get("start", seg.get("begin"))))
        end = coerce_float_or_none(seg.get("end_sec", seg.get("end", seg.get("finish"))))
        # Invalid/reversed ranges should not create a correct timestamp by accident.
        if start is not None and end is not None and end < start:
            start, end = None, None
        speaker = seg.get("speaker")
        speech = seg.get("speech", seg.get("transcript"))
        tone = seg.get("tone", seg.get("delivery"))
        out.append({
            "speaker": str(speaker).strip() if speaker not in {None, ""} else None,
            "speech": str(speech).strip() if speech not in {None, ""} else None,
            "tone": str(tone).strip() if tone not in {None, ""} else None,
            "emotion": emotion,
            "start_sec": start,
            "end_sec": end,
        })
    return out


def structured_text_from_segments(segments: Sequence[Dict[str, Any]], timestamp_step: float, max_seconds: float) -> str:
    parts: List[str] = []
    for idx, seg in enumerate(segments, start=1):
        speaker = seg.get("speaker") or f"speaker{idx}"
        speech = seg.get("speech") or ""
        tone = seg.get("tone") or ""
        emotion = seg.get("emotion") or "unknown"
        start = seg.get("start_sec")
        end = seg.get("end_sec")
        span_text = ""
        if start is not None and end is not None:
            start = max(0.0, min(float(start), max_seconds))
            end = max(0.0, min(float(end), max_seconds))
            q_start = round(start / timestamp_step) * timestamp_step
            q_end = round(end / timestamp_step) * timestamp_step
            span_text = f" from <|{q_start:.2f}|>s to <|{q_end:.2f}|>s"
        parts.append(
            f"[speech] <{speaker}>: \"{speech}\"{span_text}, [tone] {tone}, [emotion] {emotion}"
        )
    return "; ".join(parts)


def extracted_emotions_and_spans(segments: Sequence[Dict[str, Any]]) -> Tuple[List[str], List[Tuple[float, float]]]:
    emotions: List[str] = []
    spans: List[Tuple[float, float]] = []
    for seg in segments:
        emotion = seg.get("emotion")
        if emotion in VALID_CANONICAL_EMOTIONS:
            emotions.append(str(emotion))
        start = seg.get("start_sec")
        end = seg.get("end_sec")
        if start is not None and end is not None:
            spans.append((float(start), float(end)))
    return emotions, spans


class Qwen3Extractor:
    """Text-only Qwen3 extractor used after each audio model is unloaded."""

    def __init__(self, cfg: Dict[str, Any], args: argparse.Namespace):
        self.cfg = cfg or {}
        self.args = args
        self.enabled = bool(self.cfg.get("enabled", True))
        self.model_id = self.cfg.get("model_id", "Qwen/Qwen3-14B")
        self.device = get_device()
        self.model: Any = None
        self.tokenizer: Any = None

    @property
    def dtype(self) -> torch.dtype:
        if bool(self.cfg.get("bf16", self.args.bf16)):
            return torch.bfloat16
        return torch.float16

    def quantization_config(self) -> Any:
        use_4bit = bool(self.cfg.get("use_4bit", self.args.use_4bit))
        if not use_4bit:
            return None
        allow_4bit_on_rocm = bool(
            self.cfg.get("allow_4bit_on_rocm", self.args.allow_4bit_on_rocm)
        )
        if is_rocm() and not allow_4bit_on_rocm:
            raise RuntimeError(
                "Qwen3 4-bit bitsandbytes loading is disabled on ROCm/LUMI by default. "
                "Use bf16 or explicitly opt in with a verified ROCm build."
            )
        if BitsAndBytesConfig is None:
            raise RuntimeError("Qwen3 use_4bit=true requires bitsandbytes + BitsAndBytesConfig.")
        return BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=self.dtype,
            bnb_4bit_use_double_quant=True,
        )

    def load(self) -> None:
        if not self.enabled:
            return
        if AutoTokenizer is None or AutoModelForCausalLM is None:
            raise RuntimeError("Qwen3 extractor requires transformers AutoTokenizer and AutoModelForCausalLM.")
        trust_remote_code = bool(self.cfg.get("trust_remote_code", True))
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_id, trust_remote_code=trust_remote_code)
        load_kwargs: Dict[str, Any] = {
            "torch_dtype": self.dtype,
            "low_cpu_mem_usage": True,
            "trust_remote_code": trust_remote_code,
        }
        attn_implementation = resolve_attention_implementation(
            self.cfg.get("attn_implementation"),
            bool(self.cfg.get(
                "disable_flash_attention_on_rocm",
                self.args.disable_flash_attention_on_rocm,
            )),
        )
        if attn_implementation:
            load_kwargs["attn_implementation"] = attn_implementation
        if self.cfg.get("device_map") is not None:
            load_kwargs["device_map"] = self.cfg.get("device_map")
        qconf = self.quantization_config()
        if qconf is not None:
            load_kwargs["quantization_config"] = qconf
            load_kwargs.setdefault("device_map", {"": self.device.index or 0})
        self.model = AutoModelForCausalLM.from_pretrained(self.model_id, **load_kwargs)
        if self.cfg.get("device_map") is None and qconf is None:
            self.model.to(self.device)
        self.model.eval()
        if is_rank0():
            print(f"[qwen3_extractor] loaded {self.model_id}")

    def unload(self) -> None:
        self.model = None
        self.tokenizer = None
        clear_gpu_cache()

    def build_prompt(self, model_output: str) -> List[Dict[str, str]]:
        system_prompt = self.cfg.get("system_prompt", QWEN3_EXTRACTOR_SYSTEM_PROMPT)
        user_template = self.cfg.get("user_prompt", QWEN3_EXTRACTOR_USER_PROMPT)
        # Use string replacement instead of .format(...), because the extractor
        # prompt intentionally contains JSON braces in the schema example.
        if "{model_output}" in user_template:
            user_prompt = user_template.replace("{model_output}", model_output)
        else:
            user_prompt = user_template + "\n\nModel answer:\n" + model_output
        return [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]

    def _regex_fallback_extract(self, model_output: str) -> Tuple[List[Dict[str, Any]], str, Optional[str]]:
        segments: List[Dict[str, Any]] = []
        fallback_emotions = extract_emotions_from_text(model_output)
        fallback_spans = extract_timestamp_spans(model_output)
        n = max(len(fallback_emotions), len(fallback_spans))
        for i in range(n):
            start, end = (None, None)
            if i < len(fallback_spans):
                start, end = fallback_spans[i]
            segments.append({
                "speaker": None,
                "speech": None,
                "tone": None,
                "emotion": fallback_emotions[i] if i < len(fallback_emotions) else None,
                "start_sec": start,
                "end_sec": end,
            })
        return segments, "", "qwen3_extractor_disabled_regex_fallback"

    @torch.no_grad()
    def extract_batch(self, model_outputs: Sequence[str]) -> List[Tuple[List[Dict[str, Any]], str, Optional[str]]]:
        if not model_outputs:
            return []
        if not self.enabled:
            return [self._regex_fallback_extract(model_output) for model_output in model_outputs]

        assert self.model is not None and self.tokenizer is not None
        texts: List[str] = []
        for model_output in model_outputs:
            messages = self.build_prompt(model_output)
            try:
                text = self.tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=bool(self.cfg.get("enable_thinking", False)),
                )
            except TypeError:
                text = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            texts.append(text)

        inputs = self.tokenizer(texts, return_tensors="pt", padding=True)
        inputs = {k: v.to(self.device) if hasattr(v, "to") else v for k, v in inputs.items()}
        input_len = inputs["input_ids"].shape[1]
        gen_kwargs = {
            "max_new_tokens": int(self.cfg.get("max_new_tokens", 512)),
            "do_sample": bool(self.cfg.get("do_sample", False)),
        }
        if gen_kwargs["do_sample"] and self.cfg.get("temperature") is not None:
            gen_kwargs["temperature"] = float(self.cfg.get("temperature"))
        output_ids = self.model.generate(**inputs, **gen_kwargs)
        raw_texts = self.tokenizer.batch_decode(output_ids[:, input_len:], skip_special_tokens=True)

        results: List[Tuple[List[Dict[str, Any]], str, Optional[str]]] = []
        for raw_text in raw_texts:
            raw_text = raw_text.strip()
            try:
                obj = extract_json_object(raw_text)
                segments = normalize_extracted_segments(obj)
                results.append((segments, raw_text, None))
            except Exception as exc:
                results.append(([], raw_text, repr(exc)))
        return results

    @torch.no_grad()
    def extract(self, model_output: str) -> Tuple[List[Dict[str, Any]], str, Optional[str]]:
        return self.extract_batch([model_output])[0]


# ============================================================
# Evaluation
# ============================================================


def iter_chunks(items: Sequence[Any], batch_size: int) -> Iterable[Sequence[Any]]:
    batch_size = max(1, int(batch_size))
    for start in range(0, len(items), batch_size):
        yield items[start:start + batch_size]


def get_generation_batch_size(backend: BaseBackend, args: argparse.Namespace) -> int:
    return max(1, int(backend.cfg.get("generation_batch_size", backend.cfg.get("batch_size", args.generation_batch_size))))


def get_qwen3_extraction_batch_size(args: argparse.Namespace) -> int:
    value = args.qwen3_extractor.get("batch_size", args.qwen3_extraction_batch_size)
    return max(1, int(value))


def generate_raw_dataset_local_shard(
    backend: BaseBackend,
    dataset: AudioJsonlEvalDataset,
    args: argparse.Namespace,
    rank: int,
    world_size: int,
) -> List[Dict[str, Any]]:
    """Run the evaluated audio model in batches and keep raw free-form outputs.

    Each distributed rank evaluates a shard of the full dataset. Within that
    shard, samples are grouped into generation batches controlled by
    generation_batch_size or per-model batch_size/generation_batch_size.
    """
    records: List[Dict[str, Any]] = []
    local_indices = list(range(rank, len(dataset), world_size))
    batch_size = get_generation_batch_size(backend, args)

    for index_batch in iter_chunks(local_indices, batch_size):
        samples: List[Dict[str, Any]] = []
        for i in index_batch:
            try:
                samples.append(dataset[i])
            except Exception as exc:
                if is_fatal_eval_exception(exc):
                    raise
                metadata = dataset.samples[i] if 0 <= i < len(dataset.samples) else {}
                records.append({
                    "index": i,
                    "rank": rank,
                    "id": metadata.get("id"),
                    "dataset": metadata.get("dataset"),
                    "dataset_name": dataset.name,
                    "model_name": backend.name,
                    "backend": backend.backend,
                    "media_path": metadata.get("media_path"),
                    "gold_text": metadata.get("gold_text"),
                    "gold_emotions": metadata.get("gold_emotions", []),
                    "gold_spans": metadata.get("gold_spans", []),
                    "raw_prediction": "",
                    "eval_error": repr(exc),
                    "eval_stage": "load_sample",
                })
                print(f"[WARN] rank {rank} [{backend.name}/{dataset.name}] load index {i} skipped: {repr(exc)}")

        if not samples:
            continue

        max_new_tokens = max(scaled_max_new_tokens(args, sample.get("gold_text", "")) for sample in samples)
        try:
            results = backend.predict_batch(samples, max_new_tokens=max_new_tokens)
        except Exception as batch_exc:
            if is_fatal_eval_exception(batch_exc):
                raise
            print(
                f"[WARN] rank {rank} [{backend.name}/{dataset.name}] batch generation failed "
                f"for {len(samples)} samples; falling back to sample-by-sample: {repr(batch_exc)}"
            )
            results = []
            for sample in samples:
                try:
                    sample_max_new_tokens = scaled_max_new_tokens(args, sample.get("gold_text", ""))
                    results.append(backend.predict(sample, max_new_tokens=sample_max_new_tokens))
                except Exception as exc:
                    if is_fatal_eval_exception(exc):
                        raise
                    results.append(PredictionResult(prediction_text="", raw_output={"eval_error": repr(exc)}))

        if args.empty_cache_during_eval:
            clear_gpu_cache()

        for sample, result in zip(samples, results):
            eval_error = None
            if isinstance(result.raw_output, dict) and result.raw_output.get("eval_error"):
                eval_error = result.raw_output["eval_error"]
            rec = {
                "index": sample.get("index"),
                "rank": rank,
                "id": sample.get("id"),
                "dataset": sample.get("dataset"),
                "dataset_name": dataset.name,
                "model_name": backend.name,
                "backend": backend.backend,
                "media_path": sample.get("media_path"),
                "audio_path_for_inference": sample.get("audio_path_for_inference"),
                "gold_text": sample.get("gold_text"),
                "gold_emotions": sample.get("gold_emotions", []),
                "gold_spans": sample.get("gold_spans", []),
                "raw_prediction": result.prediction_text,
            }
            if eval_error is not None:
                rec.update({"eval_error": eval_error, "eval_stage": "generation"})
            records.append(rec)

    return records


def score_one_raw_record(
    r: Dict[str, Any],
    extracted_segments: Sequence[Dict[str, Any]],
    extractor_raw_output: str,
    extractor_error: Optional[str],
    args: argparse.Namespace,
) -> Dict[str, Any]:
    structured_prediction = structured_text_from_segments(
        extracted_segments,
        timestamp_step=args.timestamp_step,
        max_seconds=args.max_seconds,
    )
    gold_emotions = r.get("gold_emotions", [])
    gold_spans = r.get("gold_spans", [])
    metrics = evaluation_metrics_for_sample(
        gold_emotions=gold_emotions,
        gold_spans=gold_spans,
        extracted_segments=extracted_segments,
        max_time=args.max_seconds,
    )

    result: Dict[str, Any] = {
        **r,
        "prediction": structured_prediction,
        "qwen3_extracted_segments": list(extracted_segments),
        "qwen3_raw_output": extractor_raw_output,
        "qwen3_parse_error": extractor_error,
        "sample_type": metrics["sample_type"],
        "pred_emotions": metrics["pred_emotions"],
        "pred_spans": metrics["pred_spans"],
        "matched_segment_pairs": metrics["matched_segment_pairs"],
        "duration_precision": metrics["duration_precision"],
        "duration_recall": metrics["duration_recall"],
        "duration_f1": metrics["duration_f1"],
        "span_metrics": metrics["span_metrics"],
        "timestamp_start_mae_sec": metrics["timestamp_start_mae_sec"],
        "timestamp_end_mae_sec": metrics["timestamp_end_mae_sec"],
        "timestamp_span_mae_sec": metrics["timestamp_span_mae_sec"],
    }

    if metrics["sample_type"] == "single_span":
        result["emotion_accuracy"] = bool(metrics["emotion_correct"])
        result["emotion_hit_accuracy"] = bool(metrics["emotion_hit_correct"])
    else:
        result["emotion_segment_precision"] = metrics["emotion_segment_precision"]
        result["emotion_segment_recall"] = metrics["emotion_segment_recall"]
        result["emotion_segment_f1"] = metrics["emotion_segment_f1"]

    return result

def score_raw_records_local_shard(
    extractor: Qwen3Extractor,
    raw_records: List[Dict[str, Any]],
    args: argparse.Namespace,
) -> List[Dict[str, Any]]:
    """Use Qwen3 in batches to extract structured fields, then compute metrics."""
    scored: List[Dict[str, Any]] = []
    valid_records: List[Dict[str, Any]] = []

    for r in raw_records:
        if "eval_error" in r:
            scored.append(
                score_one_raw_record(
                    r=r,
                    extracted_segments=[],
                    extractor_raw_output="",
                    extractor_error=None,
                    args=args,
                )
            )
        else:
            valid_records.append(r)

    batch_size = get_qwen3_extraction_batch_size(args)
    for batch in iter_chunks(valid_records, batch_size):
        model_outputs = [str(r.get("raw_prediction", "")) for r in batch]
        try:
            extracted_batch = extractor.extract_batch(model_outputs)
        except Exception as batch_exc:
            if is_fatal_eval_exception(batch_exc):
                raise
            print(
                f"[WARN] rank {get_rank()} Qwen3 batch extraction failed for "
                f"{len(batch)} samples; falling back to sample-by-sample: {repr(batch_exc)}"
            )
            extracted_batch = []
            for r in batch:
                try:
                    extracted_batch.append(extractor.extract(str(r.get("raw_prediction", ""))))
                except Exception as exc:
                    if is_fatal_eval_exception(exc):
                        raise
                    print(
                        f"[WARN] rank {get_rank()} [{r.get('model_name')}/{r.get('dataset_name')}] "
                        f"Qwen3 extraction failed for index {r.get('index')}: {repr(exc)}"
                    )
                    extracted_batch.append(([], "", repr(exc)))

        for r, (segments, extractor_raw_output, extractor_error) in zip(batch, extracted_batch):
            scored.append(score_one_raw_record(r, segments, extractor_raw_output, extractor_error, args))

        if args.empty_cache_during_eval:
            clear_gpu_cache()

    scored.sort(key=lambda r: int(r.get("index", 10**12)))
    return scored


def flatten_gathered(gathered: List[Any]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for part in gathered:
        if isinstance(part, list):
            out.extend(part)
    out.sort(key=lambda r: int(r.get("index", 10**12)))
    return out


def summarize_records(
    model_name: str,
    backend_name: str,
    dataset_name: str,
    records: List[Dict[str, Any]],
    pred_path: Path,
    max_time: float,
) -> Dict[str, Any]:
    single = {
        "samples": 0,
        "emotion_correct": 0,
        "emotion_hit_correct": 0,
        "duration_tp": 0,
        "duration_fp": 0,
        "duration_fn": 0,
        "span": {
            f"{tol:.2f}": {"correct": 0, "gold": 0, "pred": 0}
            for tol in SPAN_EVAL_TOLERANCES
        },
        "start_errors": [],
        "end_errors": [],
        "span_errors": [],
    }
    multi = {
        "samples": 0,
        "emotion_tp": 0,
        "emotion_gold": 0,
        "emotion_pred": 0,
        "duration_tp": 0,
        "duration_fp": 0,
        "duration_fn": 0,
        "span": {
            f"{tol:.2f}": {"correct": 0, "gold": 0, "pred": 0}
            for tol in SPAN_EVAL_TOLERANCES
        },
        "start_errors": [],
        "end_errors": [],
        "span_errors": [],
    }

    for record in records:
        metrics = evaluation_metrics_for_sample(
            gold_emotions=record.get("gold_emotions", []),
            gold_spans=record.get("gold_spans", []),
            extracted_segments=record.get("qwen3_extracted_segments", []),
            max_time=max_time,
        )
        target = single if metrics["sample_type"] == "single_span" else multi
        target["samples"] += 1
        target["duration_tp"] += metrics["duration_tp"]
        target["duration_fp"] += metrics["duration_fp"]
        target["duration_fn"] += metrics["duration_fn"]
        target["start_errors"].extend(metrics["timestamp_start_abs_errors"])
        target["end_errors"].extend(metrics["timestamp_end_abs_errors"])
        target["span_errors"].extend(metrics["timestamp_span_abs_errors"])

        for tolerance_key, counts in metrics["span_metrics"].items():
            target["span"][tolerance_key]["correct"] += counts["correct"]
            target["span"][tolerance_key]["gold"] += counts["gold"]
            target["span"][tolerance_key]["pred"] += counts["pred"]

        if metrics["sample_type"] == "single_span":
            single["emotion_correct"] += metrics["emotion_correct"]
            single["emotion_hit_correct"] += metrics["emotion_hit_correct"]
        else:
            multi["emotion_tp"] += metrics["emotion_tp"]
            multi["emotion_gold"] += metrics["emotion_gold"]
            multi["emotion_pred"] += metrics["emotion_pred"]

    summary: Dict[str, Any] = {
        "model_name": model_name,
        "backend": backend_name,
        "dataset_name": dataset_name,
        "predictions_path": str(pred_path),
        "num_samples": len(records),
        "num_eval_errors": sum(int(bool(r.get("eval_error"))) for r in records),
        "num_qwen3_parse_errors": sum(int(bool(r.get("qwen3_parse_error"))) for r in records),
        "single_span_num_samples": single["samples"],
        "multi_span_num_samples": multi["samples"],
    }

    if single["samples"] > 0:
        summary["single_span_emotion_accuracy"] = single["emotion_correct"] / single["samples"]
        summary["single_span_emotion_hit_accuracy"] = single["emotion_hit_correct"] / single["samples"]

        precision, recall, f1 = precision_recall_f1_from_counts(
            single["duration_tp"], single["duration_fp"], single["duration_fn"]
        )
        summary["single_span_duration_precision"] = precision
        summary["single_span_duration_recall"] = recall
        summary["single_span_duration_f1"] = f1

        for tolerance_key, counts in single["span"].items():
            precision, recall, f1 = precision_recall_f1_from_counts(
                counts["correct"],
                counts["pred"] - counts["correct"],
                counts["gold"] - counts["correct"],
            )
            summary[f"single_span_span_precision_at_{tolerance_key}"] = precision
            summary[f"single_span_span_recall_at_{tolerance_key}"] = recall
            summary[f"single_span_span_f1_at_{tolerance_key}"] = f1

        summary["single_span_timestamp_start_mae_sec"] = mean_or_none(single["start_errors"])
        summary["single_span_timestamp_end_mae_sec"] = mean_or_none(single["end_errors"])
        summary["single_span_timestamp_span_mae_sec"] = mean_or_none(single["span_errors"])

    if multi["samples"] > 0:
        precision, recall, f1 = precision_recall_f1_from_counts(
            multi["emotion_tp"],
            multi["emotion_pred"] - multi["emotion_tp"],
            multi["emotion_gold"] - multi["emotion_tp"],
        )
        summary["multi_span_emotion_segment_precision"] = precision
        summary["multi_span_emotion_segment_recall"] = recall
        summary["multi_span_emotion_segment_f1"] = f1

        precision, recall, f1 = precision_recall_f1_from_counts(
            multi["duration_tp"], multi["duration_fp"], multi["duration_fn"]
        )
        summary["multi_span_duration_precision"] = precision
        summary["multi_span_duration_recall"] = recall
        summary["multi_span_duration_f1"] = f1

        for tolerance_key, counts in multi["span"].items():
            precision, recall, f1 = precision_recall_f1_from_counts(
                counts["correct"],
                counts["pred"] - counts["correct"],
                counts["gold"] - counts["correct"],
            )
            summary[f"multi_span_span_precision_at_{tolerance_key}"] = precision
            summary[f"multi_span_span_recall_at_{tolerance_key}"] = recall
            summary[f"multi_span_span_f1_at_{tolerance_key}"] = f1

        summary["multi_span_timestamp_start_mae_sec"] = mean_or_none(multi["start_errors"])
        summary["multi_span_timestamp_end_mae_sec"] = mean_or_none(multi["end_errors"])
        summary["multi_span_timestamp_span_mae_sec"] = mean_or_none(multi["span_errors"])

    return summary

def wandb_init_for_model(args: argparse.Namespace, model_cfg: Dict[str, Any]) -> Any:
    if not args.wandb or not is_rank0():
        return None
    try:
        import wandb  # type: ignore
    except Exception as exc:
        print(f"[WARN] wandb requested but unavailable: {repr(exc)}")
        return None
    run_name = f"{args.wandb_run_name}_{safe_name_for_file(model_cfg['name'])}"
    return wandb.init(
        project=args.wandb_project,
        entity=args.wandb_entity,
        group=args.wandb_group,
        name=run_name,
        config={"eval_args": vars(args), "model": model_cfg},
        reinit=True,
    )


def wandb_log_summary(run: Any, summary: Dict[str, Any]) -> None:
    if run is None:
        return
    prefix = f"{safe_name_for_file(summary['dataset_name'])}/"
    payload = {}
    for k, v in summary.items():
        if isinstance(v, (int, float)) and v is not None:
            payload[prefix + k] = v
    run.log(payload)


def evaluate_one_model(model_cfg: Dict[str, Any], datasets: List[AudioJsonlEvalDataset], args: argparse.Namespace) -> List[Dict[str, Any]]:
    rank = get_rank()
    world_size = get_world_size()
    backend = make_backend(model_cfg, args)
    model_summaries: List[Dict[str, Any]] = []
    run = None
    raw_local_by_dataset: Dict[str, List[Dict[str, Any]]] = {}

    try:
        if is_rank0():
            print("\n" + "=" * 80)
            print(f"Generating free-form outputs with {backend.name} ({backend.backend})")
            print("=" * 80)

        # Phase 1: load evaluated audio model, generate raw free-form predictions, save raw outputs.
        backend.load()
        distributed_barrier()
        run = wandb_init_for_model(args, model_cfg)

        for dataset in datasets:
            local_raw = generate_raw_dataset_local_shard(backend, dataset, args, rank, world_size)
            raw_local_by_dataset[dataset.name] = local_raw
            gathered_raw = gather_object_from_all_ranks(local_raw)
            raw_records = flatten_gathered(gathered_raw)
            if is_rank0():
                model_dir = Path(args.output_dir) / safe_name_for_file(backend.name) / safe_name_for_file(dataset.name)
                raw_path = model_dir / "raw_model_outputs.jsonl"
                write_jsonl(raw_path, raw_records)
                print(f"[{backend.name}/{dataset.name}] saved raw free-form outputs to {raw_path}")
            distributed_barrier()

        # Critical memory boundary requested by the user.
        if is_rank0():
            print(f"[{backend.name}] unloading evaluated audio model before loading Qwen3 extractor")
        backend.unload()
        distributed_barrier()

        # Phase 2: load Qwen3, extract structured fields, score metrics, then unload Qwen3.
        extractor = Qwen3Extractor(args.qwen3_extractor, args)
        try:
            extractor.load()
            distributed_barrier()

            for dataset in datasets:
                local_scored = score_raw_records_local_shard(
                    extractor=extractor,
                    raw_records=raw_local_by_dataset.get(dataset.name, []),
                    args=args,
                )
                gathered_scored = gather_object_from_all_ranks(local_scored)
                records = flatten_gathered(gathered_scored)
                if is_rank0():
                    model_dir = Path(args.output_dir) / safe_name_for_file(backend.name) / safe_name_for_file(dataset.name)
                    pred_path = model_dir / "predictions_qwen3_extracted.jsonl"
                    summary_path = model_dir / "summary.json"
                    write_jsonl(pred_path, records)
                    summary = summarize_records(
                        backend.name,
                        backend.backend,
                        dataset.name,
                        records,
                        pred_path,
                        max_time=args.max_seconds,
                    )
                    summary["raw_predictions_path"] = str(model_dir / "raw_model_outputs.jsonl")
                    summary["qwen3_extractor_model_id"] = extractor.model_id
                    summary["qwen3_extractor_enabled"] = extractor.enabled
                    write_json(summary_path, summary)
                    model_summaries.append(summary)
                    wandb_log_summary(run, summary)

                    shown = []
                    if summary.get("single_span_num_samples", 0) > 0:
                        shown.append(f"single_emotion={summary['single_span_emotion_accuracy']:.4f}")
                        shown.append(f"single_hit={summary['single_span_emotion_hit_accuracy']:.4f}")
                        shown.append(f"single_duration_f1={summary['single_span_duration_f1']:.4f}")
                    if summary.get("multi_span_num_samples", 0) > 0:
                        shown.append(f"multi_emotion_f1={summary['multi_span_emotion_segment_f1']:.4f}")
                        shown.append(f"multi_duration_f1={summary['multi_span_duration_f1']:.4f}")
                    print(f"[{backend.name}/{dataset.name}] " + " ".join(shown))
                distributed_barrier()
        finally:
            if is_rank0():
                print(f"[{backend.name}] unloading Qwen3 extractor before next evaluated model")
            extractor.unload()
            distributed_barrier()

    finally:
        # Safety cleanup: either object may already be unloaded.
        backend.unload()
        if run is not None:
            run.finish()
        distributed_barrier()
    return model_summaries


# ============================================================
# Config
# ============================================================


CONFIG_KEYS = {
    "models",
    "default_qwen_model_id",
    "default_include_system_prompt",
    "default_system_prompt",
    "default_user_prompt",
    "qwen3_extractor",
    "eval_config",
    "output_dir",
    "cache_eval_audio_dir",
    "sr",
    "max_seconds",
    "timestamp_step",
    "max_samples_per_dataset",
    "skip_bad_eval_samples",
    "generation_batch_size",
    "qwen3_extraction_batch_size",
    "max_new_tokens",
    "max_new_tokens_cap",
    "auto_scale_max_new_tokens_for_concat",
    "gen_tokens_per_target_segment",
    "empty_cache_during_eval",
    "bf16",
    "use_4bit",
    "wandb",
    "wandb_project",
    "wandb_entity",
    "wandb_group",
    "wandb_run_name",
    "continue_on_model_error",
    "allow_4bit_on_rocm",
    "disable_flash_attention_on_rocm",
    "distributed_timeout_minutes",
}


def default_work_root() -> Path:
    """Prefer LUMI scratch storage, then WORK, then the current directory."""
    value = os.environ.get("SCRATCH") or os.environ.get("WORK") or "."
    return Path(expand_path(value))


def default_config() -> Dict[str, Any]:
    work = default_work_root()
    return {
        "models": [],
        "default_qwen_model_id": os.environ.get("MODEL_ID", "Qwen/Qwen2-Audio-7B-Instruct"),
        "default_include_system_prompt": env_bool("DEFAULT_INCLUDE_SYSTEM_PROMPT", True),
        "default_system_prompt": os.environ.get("DEFAULT_SYSTEM_PROMPT", DEFAULT_SYSTEM_PROMPT),
        "default_user_prompt": os.environ.get("DEFAULT_USER_PROMPT", DEFAULT_USER_PROMPT),
        "qwen3_extractor": {
            "enabled": env_bool("QWEN3_EXTRACTOR_ENABLED", True),
            "model_id": os.environ.get("QWEN3_EXTRACTOR_MODEL_ID", "Qwen/Qwen3-14B"),
            "trust_remote_code": True,
            "bf16": env_bool("QWEN3_EXTRACTOR_BF16", True),
            "use_4bit": env_bool("QWEN3_EXTRACTOR_USE_4BIT", False),
            "max_new_tokens": env_int("QWEN3_EXTRACTOR_MAX_NEW_TOKENS", 512),
            "batch_size": env_int("QWEN3_EXTRACTION_BATCH_SIZE", 6),
            "enable_thinking": env_bool("QWEN3_EXTRACTOR_ENABLE_THINKING", False),
            "do_sample": False,
        },
        "eval_config": os.environ.get("EVAL_CONFIG", str(work / "code" / "emote" / "eval_datasets.json")),
        "output_dir": os.environ.get("EVAL_OUTPUT_DIR", str(work / "hf_audio_eval_outputs")),
        "cache_eval_audio_dir": os.environ.get("CACHE_EVAL_AUDIO_DIR", str(work / "cached_eval_audio")),
        "sr": env_int("SR", 16000),
        "max_seconds": env_float("MAX_SECONDS", 30.0),
        "timestamp_step": env_float("TIMESTAMP_STEP", 0.25),
        "max_samples_per_dataset": env_optional_int("EVAL_MAX_SAMPLES_PER_DATASET", None),
        "skip_bad_eval_samples": env_bool("SKIP_BAD_EVAL_SAMPLES", True),
        "generation_batch_size": env_int("GENERATION_BATCH_SIZE", 6),
        "qwen3_extraction_batch_size": env_int("QWEN3_EXTRACTION_BATCH_SIZE", 6),
        "max_new_tokens": env_int("EVAL_MAX_NEW_TOKENS", 120),
        "max_new_tokens_cap": env_int("EVAL_MAX_NEW_TOKENS_CAP", 512),
        "auto_scale_max_new_tokens_for_concat": env_bool("AUTO_SCALE_MAX_NEW_TOKENS_FOR_CONCAT", True),
        "gen_tokens_per_target_segment": env_int("GEN_TOKENS_PER_TARGET_SEGMENT", 90),
        "empty_cache_during_eval": env_bool("EMPTY_CACHE_DURING_EVAL", True),
        "bf16": env_bool("BF16", True),
        "use_4bit": env_bool("USE_4BIT", False),
        "wandb": env_bool("WANDB", True),
        "wandb_project": os.environ.get("WANDB_PROJECT", "hf_audio_emotion_eval"),
        "wandb_entity": os.environ.get("WANDB_ENTITY"),
        "wandb_group": os.environ.get("WANDB_GROUP", "hf_audio_models"),
        "wandb_run_name": os.environ.get("WANDB_RUN_NAME", "hf_audio_eval"),
        "continue_on_model_error": env_bool("CONTINUE_ON_MODEL_ERROR", True),
        "allow_4bit_on_rocm": env_bool("ALLOW_4BIT_ON_ROCM", False),
        "disable_flash_attention_on_rocm": env_bool("DISABLE_FLASH_ATTENTION_ON_ROCM", True),
        "distributed_timeout_minutes": env_int("DISTRIBUTED_TIMEOUT_MINUTES", 60),
    }


def example_config() -> Dict[str, Any]:
    work = "$SCRATCH"
    return {
        "eval_config": f"{work}/code/emote/eval_datasets.json",
        "output_dir": f"{work}/hf_audio_eval_outputs",
        "cache_eval_audio_dir": f"{work}/cached_eval_audio",
        "default_include_system_prompt": True,
        "default_system_prompt": DEFAULT_SYSTEM_PROMPT,
        "default_user_prompt": DEFAULT_USER_PROMPT,
        "qwen3_extractor": {
            "enabled": True,
            "model_id": "Qwen/Qwen3-14B",
            "trust_remote_code": True,
            "bf16": True,
            "use_4bit": False,
            "max_new_tokens": 512,
            "batch_size": 6,
            "enable_thinking": False,
            "do_sample": False,
            "system_prompt": QWEN3_EXTRACTOR_SYSTEM_PROMPT,
            "user_prompt": QWEN3_EXTRACTOR_USER_PROMPT,
        },
        "sr": 16000,
        "max_seconds": 30.0,
        "timestamp_step": 0.25,
        "max_samples_per_dataset": None,
        "skip_bad_eval_samples": True,
        "generation_batch_size": 6,
        "qwen3_extraction_batch_size": 6,
        "max_new_tokens": 120,
        "max_new_tokens_cap": 512,
        "auto_scale_max_new_tokens_for_concat": True,
        "gen_tokens_per_target_segment": 90,
        "empty_cache_during_eval": True,
        "bf16": True,
        "use_4bit": False,
        "wandb": True,
        "wandb_project": "hf_audio_emotion_eval",
        "wandb_entity": None,
        "wandb_group": "hf_audio_models",
        "wandb_run_name": "hf_audio_eval",
        "continue_on_model_error": True,
        "allow_4bit_on_rocm": False,
        "disable_flash_attention_on_rocm": True,
        "distributed_timeout_minutes": 60,
        "models": [
            {
                "name": "qwen2_audio_7b_instruct",
                "backend": "qwen2_audio",
                "model_id": "Qwen/Qwen2-Audio-7B-Instruct",
                "checkpoint": "base",
                "trust_remote_code": True,
                "generation_batch_size": 6,
                "enabled": True,
            },
            {
                "name": "audio_flamingo_next_think_hf",
                "backend": "hf_audio_generation",
                "model_id": "nvidia/audio-flamingo-next-think-hf",
                "model_loader": "auto_model",
                "trust_remote_code": True,
                "chat_content_style": "audio_content",
                "audio_processor_key": "audio",
                "generation_batch_size": 6,
                "enabled": True,
            },
            {
                "name": "erv_7b",
                "backend": "hf_audio_generation",
                "model_id": "Rhatanii/ERV-7B",
                "model_loader": "auto_model",
                "trust_remote_code": True,
                "chat_content_style": "audio_content",
                "audio_processor_key": "audio",
                "generation_batch_size": 6,
                "enabled": True,
            },
            {
                "name": "salmonn_7b",
                "backend": "hf_audio_generation",
                "model_id": "tsinghua-ee/SALMONN-7B",
                "model_loader": "auto_model",
                "trust_remote_code": True,
                "chat_content_style": "audio_content",
                "audio_processor_key": "audio",
                "generation_batch_size": 6,
                "enabled": True,
            },
        ],
    }


def load_config_file(path: Optional[str]) -> Dict[str, Any]:
    if not path:
        return {}
    p = Path(expand_path(path))
    if not p.exists():
        return {}
    with p.open("r", encoding="utf-8") as f:
        if p.suffix.lower() in {".yaml", ".yml"}:
            import yaml  # type: ignore
            return yaml.safe_load(f) or {}
        return json.load(f)


def write_default_config(path: str) -> None:
    write_json(Path(expand_path(path)), example_config())
    print(f"Wrote example config to: {path}")


def apply_batch_environment_overrides(raw: Dict[str, Any]) -> Dict[str, Any]:
    """Apply the runtime controls exported by the user's LUMI batch file.

    The JSON file defines models and prompts. Explicit Slurm/batch environment
    variables take precedence for paths, precision, batch sizes, generation
    limits, error handling, and Weights & Biases metadata.

    ``OUTPUT_DIR`` is intentionally not consumed because the supplied batch file
    uses it for training checkpoints. Use ``EVAL_OUTPUT_DIR`` to override the
    evaluation output directory.
    """
    cfg = dict(raw or {})

    string_overrides = {
        "EVAL_CONFIG": "eval_config",
        "EVAL_OUTPUT_DIR": "output_dir",
        "CACHE_EVAL_AUDIO_DIR": "cache_eval_audio_dir",
        "WANDB_PROJECT": "wandb_project",
        "WANDB_ENTITY": "wandb_entity",
        "WANDB_GROUP": "wandb_group",
        "WANDB_RUN_NAME": "wandb_run_name",
    }
    for env_name, config_key in string_overrides.items():
        value = os.environ.get(env_name)
        if value is not None and value.strip() != "":
            cfg[config_key] = value

    int_overrides = {
        "SR": "sr",
        "GENERATION_BATCH_SIZE": "generation_batch_size",
        "QWEN3_EXTRACTION_BATCH_SIZE": "qwen3_extraction_batch_size",
        "EVAL_MAX_NEW_TOKENS": "max_new_tokens",
        "EVAL_MAX_NEW_TOKENS_CAP": "max_new_tokens_cap",
        "GEN_TOKENS_PER_TARGET_SEGMENT": "gen_tokens_per_target_segment",
        "DISTRIBUTED_TIMEOUT_MINUTES": "distributed_timeout_minutes",
    }
    for env_name, config_key in int_overrides.items():
        value = os.environ.get(env_name)
        if value is not None and value.strip() != "":
            cfg[config_key] = int(value)

    float_overrides = {
        "MAX_SECONDS": "max_seconds",
        "TIMESTAMP_STEP": "timestamp_step",
    }
    for env_name, config_key in float_overrides.items():
        value = os.environ.get(env_name)
        if value is not None and value.strip() != "":
            cfg[config_key] = float(value)

    bool_overrides = {
        "SKIP_BAD_EVAL_SAMPLES": "skip_bad_eval_samples",
        "AUTO_SCALE_MAX_NEW_TOKENS_FOR_CONCAT": "auto_scale_max_new_tokens_for_concat",
        "EMPTY_CACHE_DURING_EVAL": "empty_cache_during_eval",
        "BF16": "bf16",
        "USE_4BIT": "use_4bit",
        "WANDB": "wandb",
        "CONTINUE_ON_MODEL_ERROR": "continue_on_model_error",
        "ALLOW_4BIT_ON_ROCM": "allow_4bit_on_rocm",
        "DISABLE_FLASH_ATTENTION_ON_ROCM": "disable_flash_attention_on_rocm",
    }
    for env_name, config_key in bool_overrides.items():
        if env_name in os.environ:
            cfg[config_key] = env_bool(env_name, bool(cfg.get(config_key, False)))

    if "EVAL_MAX_SAMPLES_PER_DATASET" in os.environ:
        cfg["max_samples_per_dataset"] = env_optional_int(
            "EVAL_MAX_SAMPLES_PER_DATASET", None
        )

    # Optional extractor-specific overrides for future batch-file tuning.
    qwen3_cfg = dict(cfg.get("qwen3_extractor") or {})
    qwen3_env = {
        "QWEN3_EXTRACTOR_MODEL_ID": ("model_id", str),
        "QWEN3_EXTRACTOR_MAX_NEW_TOKENS": ("max_new_tokens", int),
        "QWEN3_EXTRACTION_BATCH_SIZE": ("batch_size", int),
    }
    for env_name, (key, converter) in qwen3_env.items():
        value = os.environ.get(env_name)
        if value is not None and value.strip() != "":
            qwen3_cfg[key] = converter(value)
    for env_name, key in {
        "QWEN3_EXTRACTOR_ENABLED": "enabled",
        "QWEN3_EXTRACTOR_BF16": "bf16",
        "QWEN3_EXTRACTOR_USE_4BIT": "use_4bit",
        "QWEN3_EXTRACTOR_ENABLE_THINKING": "enable_thinking",
    }.items():
        if env_name in os.environ:
            qwen3_cfg[key] = env_bool(env_name, bool(qwen3_cfg.get(key, False)))
    cfg["qwen3_extractor"] = qwen3_cfg

    return cfg


def resolve_runtime_paths(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Resolve paths according to the supplied LUMI batch layout.

    Dataset/config paths are relative to ``CODE_DIR``. Large generated outputs
    and caches are relative to ``WORK``. Absolute paths and environment-variable
    paths remain unchanged.
    """
    cfg = dict(cfg)
    code_dir = Path(expand_path(os.environ.get("CODE_DIR", os.getcwd())))
    work_dir = Path(
        expand_path(os.environ.get("WORK", os.environ.get("SCRATCH", str(code_dir))))
    )

    path_bases = {
        "eval_config": code_dir,
        "output_dir": work_dir,
        "cache_eval_audio_dir": work_dir,
    }
    for key, base in path_bases.items():
        value = cfg.get(key)
        if value is None:
            continue

        # Some older LUMI configs use $SCRATCH even when the batch exports only
        # WORK. Treat both as the same project scratch root in that case.
        value_text = str(value)
        if "SCRATCH" not in os.environ and "WORK" in os.environ:
            value_text = value_text.replace("${SCRATCH}", os.environ["WORK"])
            value_text = value_text.replace("$SCRATCH", os.environ["WORK"])

        path = Path(expand_path(value_text))
        if not path.is_absolute():
            path = base / path
        cfg[key] = str(path.resolve(strict=False))
    return cfg


def normalize_config(raw: Dict[str, Any]) -> argparse.Namespace:
    raw = resolve_runtime_paths(apply_batch_environment_overrides(raw))
    cfg = default_config()
    unknown = sorted(set(raw.keys()) - CONFIG_KEYS)
    if unknown:
        print(f"[WARN] Unknown config keys ignored: {unknown}")
    for k in CONFIG_KEYS:
        if k in raw:
            cfg[k] = raw[k]

    for key in ["eval_config", "output_dir", "cache_eval_audio_dir"]:
        cfg[key] = expand_path(cfg[key])

    for key in [
        "sr",
        "generation_batch_size",
        "qwen3_extraction_batch_size",
        "max_new_tokens",
        "max_new_tokens_cap",
        "gen_tokens_per_target_segment",
        "distributed_timeout_minutes",
    ]:
        cfg[key] = int(cfg[key])
    for key in ["max_seconds", "timestamp_step"]:
        cfg[key] = float(cfg[key])
    if cfg.get("max_samples_per_dataset") in {None, "", "none", "None", "null"}:
        cfg["max_samples_per_dataset"] = None
    else:
        cfg["max_samples_per_dataset"] = int(cfg["max_samples_per_dataset"])

    for key in [
        "skip_bad_eval_samples",
        "default_include_system_prompt",
        "auto_scale_max_new_tokens_for_concat",
        "empty_cache_during_eval",
            "bf16",
        "use_4bit",
        "wandb",
        "continue_on_model_error",
        "allow_4bit_on_rocm",
        "disable_flash_attention_on_rocm",
    ]:
        if isinstance(cfg[key], str):
            cfg[key] = cfg[key].strip().lower() in {"1", "true", "yes", "y", "on"}
        else:
            cfg[key] = bool(cfg[key])

    qwen3_cfg = cfg.get("qwen3_extractor") or {}
    if not isinstance(qwen3_cfg, dict):
        raise ValueError("Config key 'qwen3_extractor' must be an object/dict.")
    normalized_qwen3 = dict(default_config()["qwen3_extractor"])
    normalized_qwen3.update(qwen3_cfg)
    for k, v in list(normalized_qwen3.items()):
        if isinstance(v, str) and k not in {"system_prompt", "user_prompt"}:
            normalized_qwen3[k] = expand_path(v)
    for key in ["enabled", "trust_remote_code", "bf16", "use_4bit", "enable_thinking", "do_sample"]:
        if key in normalized_qwen3:
            if isinstance(normalized_qwen3[key], str):
                normalized_qwen3[key] = normalized_qwen3[key].strip().lower() in {"1", "true", "yes", "y", "on"}
            else:
                normalized_qwen3[key] = bool(normalized_qwen3[key])
    if "max_new_tokens" in normalized_qwen3:
        normalized_qwen3["max_new_tokens"] = int(normalized_qwen3["max_new_tokens"])
    if "batch_size" in normalized_qwen3:
        normalized_qwen3["batch_size"] = int(normalized_qwen3["batch_size"])
    cfg["qwen3_extractor"] = normalized_qwen3

    models = cfg.get("models") or []
    if not isinstance(models, list):
        raise ValueError("Config key 'models' must be a list.")
    normalized_models = []
    for idx, model_cfg in enumerate(models):
        if not isinstance(model_cfg, dict):
            raise ValueError(f"models[{idx}] must be an object")
        if not model_cfg.get("enabled", True):
            continue
        model_cfg = dict(model_cfg)
        if "name" not in model_cfg:
            model_cfg["name"] = safe_name_for_file(model_cfg.get("model_id", f"model_{idx}"))
        if "backend" not in model_cfg:
            raise ValueError(f"models[{idx}] is missing required key 'backend'")
        if model_cfg["backend"] not in BACKENDS:
            raise ValueError(f"models[{idx}] backend={model_cfg['backend']!r} is not supported. Use one of {sorted(BACKENDS)}")
        for k, v in list(model_cfg.items()):
            # Do not expand prompt text as paths; prompts may legitimately contain $ or ~.
            if isinstance(v, str) and k not in {"prompt", "user_prompt", "system_prompt"}:
                model_cfg[k] = expand_path(v)
        normalized_models.append(model_cfg)
    if not normalized_models:
        raise SystemExit("No enabled models in config.")
    cfg["models"] = normalized_models
    return argparse.Namespace(**cfg)


def discover_run_config() -> str:
    """Find the model/prompt evaluation config without changing the batch file.

    ``EVAL_CONFIG`` is deliberately excluded because, in the supplied batch
    file, it points to the dataset-list JSON rather than this run configuration.
    """
    explicit = os.environ.get("EVAL_RUN_CONFIG") or os.environ.get("MODEL_EVAL_CONFIG")
    if explicit:
        return str(Path(expand_path(explicit)))

    code_dir = Path(expand_path(os.environ.get("CODE_DIR", os.getcwd())))
    candidates = [
        code_dir / "eval_models_config.json",
        code_dir / "hf_audio_eval_lumi_config.json",
        code_dir / "eval_audio_models_config.json",
        Path.cwd() / "eval_models_config.json",
        Path.cwd() / "hf_audio_eval_lumi_config.json",
        Path.cwd() / "eval_audio_models_config.json",
    ]
    seen = set()
    for candidate in candidates:
        candidate = candidate.resolve(strict=False)
        if candidate in seen:
            continue
        seen.add(candidate)
        if candidate.exists():
            return str(candidate)
    return str((code_dir / "eval_models_config.json").resolve(strict=False))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate Hugging Face audio emotion models on one LUMI/ROCm GPU. "
            "The code also remains compatible with CUDA and optional multi-rank launches."
        )
    )
    parser.add_argument("--config", default=discover_run_config())
    parser.add_argument("--write_default_config", default=None)
    return parser


def main() -> None:
    cli = build_parser().parse_args()

    # Writing a config does not need to initialize the accelerator runtime.
    if cli.write_default_config:
        if int(os.environ.get("SLURM_PROCID", "0")) == 0:
            write_default_config(cli.write_default_config)
        return

    raw = load_config_file(cli.config)
    if not raw:
        raise FileNotFoundError(
            f"Model evaluation config not found or empty: {cli.config}. "
            "Save the model/prompt config as $CODE_DIR/eval_models_config.json, "
            "or export EVAL_RUN_CONFIG=/absolute/path/to/config.json. "
            "Do not point EVAL_RUN_CONFIG at eval_datasets.json."
        )
    args = normalize_config(raw)

    configure_lumi_runtime_defaults()
    init_distributed_if_needed(timeout_minutes=args.distributed_timeout_minutes)

    if is_rank0():
        Path(args.output_dir).mkdir(parents=True, exist_ok=True)
        print(json.dumps(accelerator_summary(), indent=2))
        if is_rocm():
            print("[LUMI] ROCm detected. torch device names remain cuda:<rank> by design.")
        print(f"Run config: {Path(cli.config).resolve(strict=False)}")
        print(f"Dataset config: {args.eval_config}")
        print(f"Output dir: {args.output_dir}")
        print(f"Eval audio cache: {args.cache_eval_audio_dir}")
        if get_world_size() == 1:
            print("[LUMI] Single-process evaluation: no distributed process group created.")
    distributed_barrier()
    datasets = load_eval_datasets(args)
    all_summaries: List[Dict[str, Any]] = []

    for model_cfg in args.models:
        try:
            summaries = evaluate_one_model(model_cfg, datasets, args)
            if is_rank0():
                all_summaries.extend(summaries)
        except Exception as exc:
            if is_rank0():
                model_dir = Path(args.output_dir) / safe_name_for_file(model_cfg.get("name", model_cfg.get("model_id", "model")))
                failure = {
                    "model": model_cfg,
                    "error": repr(exc),
                    "note": "Model failed to load or evaluate. Other models continue because continue_on_model_error=true.",
                }
                write_json(model_dir / "model_failure.json", failure)
                print(f"[ERROR] Model failed: {model_cfg.get('name')}: {repr(exc)}")
            clear_gpu_cache()
            if not args.continue_on_model_error:
                raise
            # Do not force a barrier here because a model load failure may happen
            # before all ranks enter the same phase. Continue to the next model.
            continue

    if is_rank0():
        aggregate_path = Path(args.output_dir) / "all_model_summaries.json"
        write_json(aggregate_path, all_summaries)
        print(f"\nSaved aggregate summaries to: {aggregate_path}")

    distributed_barrier()
    if is_distributed():
        torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
