# # # # #!/usr/bin/env python3
# # # # """Standalone generation evaluation for Qwen2-Audio checkpoints.

# # # # What this does:
# # # # - Loads one or more checkpoints/adapters.
# # # # - Runs the same JSONL audio eval logic used in the training callback.
# # # # - Logs all checkpoint metrics to one shared W&B run.
# # # # - Saves predictions and summaries to disk.

# # # # Typical usage:
# # # #   python evaluate_checkpoints.py \
# # # #     --model_id Qwen/Qwen2-Audio-7B-Instruct \
# # # #     --checkpoints /path/checkpoint-1000 /path/checkpoint-2000 /path/best_checkpoint \
# # # #     --eval_config /path/eval_datasets.json \
# # # #     --output_dir /path/offline_eval \
# # # #     --wandb_project qwen2_audio_sft_lumi \
# # # #     --wandb_group sft_eval_sweep

# # # # You can also use env vars:
# # # #   CHECKPOINTS=/path/checkpoint-1000,/path/checkpoint-2000 \
# # # #   EVAL_CONFIG=/path/eval_datasets.json \
# # # #   python evaluate_checkpoints.py
# # # # """

# # # # import argparse
# # # # import json
# # # # import os
# # # # import re
# # # # import subprocess
# # # # from collections import defaultdict
# # # # from pathlib import Path
# # # # from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

# # # # import librosa
# # # # import numpy as np
# # # # import torch
# # # # from torch.utils.data import Dataset
# # # # from transformers import AutoProcessor, BitsAndBytesConfig, Qwen2AudioForConditionalGeneration

# # # # try:
# # # #     from peft import PeftModel
# # # # except Exception:  # pragma: no cover - handled at runtime with a clearer error
# # # #     PeftModel = None


# # # # # ============================================================
# # # # # Small config helpers
# # # # # ============================================================


# # # # def env_bool(name: str, default: bool) -> bool:
# # # #     value = os.environ.get(name)
# # # #     if value is None:
# # # #         return default
# # # #     return str(value).strip().lower() in {"1", "true", "yes", "y", "on"}


# # # # def env_int(name: str, default: int) -> int:
# # # #     value = os.environ.get(name)
# # # #     if value is None or str(value).strip() == "":
# # # #         return default
# # # #     return int(value)


# # # # def env_float(name: str, default: float) -> float:
# # # #     value = os.environ.get(name)
# # # #     if value is None or str(value).strip() == "":
# # # #         return default
# # # #     return float(value)


# # # # def env_optional_int(name: str, default: Optional[int] = None) -> Optional[int]:
# # # #     value = os.environ.get(name)
# # # #     if value is None or str(value).strip().lower() in {"", "none", "null"}:
# # # #         return default
# # # #     return int(value)


# # # # # ============================================================
# # # # # Evaluation metric configuration
# # # # # ============================================================

# # # # DURATION_FRAME_STEP = env_float("DURATION_FRAME_STEP", 0.25)
# # # # SPAN_TOLERANCE_025 = env_float("SPAN_TOLERANCE_025", 0.25)
# # # # SPAN_TOLERANCE_050 = env_float("SPAN_TOLERANCE_050", 0.50)
# # # # SPAN_TOLERANCE_MAX_FRACTION = env_float("SPAN_TOLERANCE_MAX_FRACTION", 0.25)
# # # # SPAN_TOLERANCE_MIN_SEC = env_float("SPAN_TOLERANCE_MIN_SEC", 0.25)
# # # # SPAN_EVAL_TOLERANCES = (SPAN_TOLERANCE_025, SPAN_TOLERANCE_050)


# # # # # ============================================================
# # # # # Emotion helpers
# # # # # ============================================================


# # # # EMOTION_MAP = {
# # # #     "neu": "neutral",
# # # #     "fru": "frustration",
# # # #     "ang": "anger",
# # # #     "sad": "sadness",
# # # #     "hap": "happiness",
# # # #     "exc": "excitement",
# # # #     "sur": "surprise",
# # # #     "fea": "fear",
# # # #     "dis": "disgust",
# # # #     "oth": "other",
# # # #     "xxx": "unknown",
# # # #     "1": "happiness",
# # # #     "2": "sadness",
# # # #     "3": "neutral",
# # # #     "4": "anger",
# # # #     "5": "surprise",
# # # #     "6": "disgust",
# # # #     "7": "fear",
# # # #     "neutral": "neutral",
# # # #     "frustration": "anger",
# # # #     "anger": "anger",
# # # #     "angry": "anger",
# # # #     "sadness": "sadness",
# # # #     "sad": "sadness",
# # # #     "happiness": "happiness",
# # # #     "happy": "happiness",
# # # #     "joy": "happiness",
# # # #     "excitement": "happiness",
# # # #     "surprise": "surprise",
# # # #     "fear": "fear",
# # # #     "disgust": "disgust",
# # # #     "other": "other",
# # # #     "unknown": "unknown",
# # # # }


# # # # def normalize_emotion_label(label: Any) -> str:
# # # #     if label is None:
# # # #         return "unknown"
# # # #     key = str(label).strip().lower().strip(".")
# # # #     return EMOTION_MAP.get(key, key)


# # # # def extract_emotions_from_text(text: str) -> List[str]:
# # # #     if not text:
# # # #         return []
# # # #     matches = re.findall(r"\[emotion\]\s*([A-Za-z0-9_+-]+)", text, flags=re.IGNORECASE)
# # # #     return [normalize_emotion_label(m) for m in matches]


# # # # def extract_emotion_from_text(text: str) -> str:
# # # #     emotions = extract_emotions_from_text(text)
# # # #     return emotions[-1] if emotions else "unknown"


# # # # def normalize_emotions_in_text(text: str) -> str:
# # # #     if not text:
# # # #         return text

# # # #     def repl(match: re.Match) -> str:
# # # #         return f"[emotion] {normalize_emotion_label(match.group(1))}"

# # # #     return re.sub(r"\[emotion\]\s*([A-Za-z0-9_+-]+)", repl, text, flags=re.IGNORECASE)


# # # # def precision_recall_f1_from_counts(tp: float, fp: float, fn: float) -> Tuple[float, float, float]:
# # # #     tp = float(tp)
# # # #     fp = float(fp)
# # # #     fn = float(fn)
# # # #     precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
# # # #     recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
# # # #     f1 = (
# # # #         2.0 * precision * recall / (precision + recall)
# # # #         if (precision + recall) > 0
# # # #         else 0.0
# # # #     )
# # # #     return precision, recall, f1


# # # # # ============================================================
# # # # # Timestamp helpers
# # # # # ============================================================


# # # # def make_timestamp_tokens(max_time: float = 30.0, step: float = 0.25) -> List[str]:
# # # #     return [f"<|{i * step:.2f}|>" for i in range(int(max_time / step) + 1)]


# # # # def quantize_timestamps(text: str, max_time: float = 30.0, step: float = 0.25) -> str:
# # # #     if not text:
# # # #         return text

# # # #     def repl(match: re.Match) -> str:
# # # #         t = float(match.group(1))
# # # #         t = max(0.0, min(t, max_time))
# # # #         q = round(t / step) * step
# # # #         q = max(0.0, min(q, max_time))
# # # #         return f"<|{q:.2f}|>"

# # # #     return re.sub(r"<\|(\d+(?:\.\d+)?)\|>", repl, text)


# # # # def parse_ts_token(token: str) -> Optional[float]:
# # # #     match = re.match(r"<\|(\d+(?:\.\d+)?)\|>", token)
# # # #     if not match:
# # # #         return None
# # # #     return float(match.group(1))


# # # # def extract_timestamp_spans(text: str) -> List[Tuple[float, float]]:
# # # #     """Extract spans from generated/gold text.

# # # #     Primary expected format:
# # # #       from <|0.00|>s to <|1.25|>s

# # # #     Fallback:
# # # #       Pair consecutive timestamp tokens in order.
# # # #     """
# # # #     if not text:
# # # #         return []

# # # #     spans: List[Tuple[float, float]] = []
# # # #     pattern = re.compile(
# # # #         r"from\s*<\|(\d+(?:\.\d+)?)\|>\s*s?\s*to\s*<\|(\d+(?:\.\d+)?)\|>\s*s?",
# # # #         flags=re.IGNORECASE,
# # # #     )
# # # #     for match in pattern.finditer(text):
# # # #         spans.append((float(match.group(1)), float(match.group(2))))

# # # #     if spans:
# # # #         return spans

# # # #     tokens = re.findall(r"<\|\d+(?:\.\d+)?\|>", text)
# # # #     values = [parse_ts_token(token) for token in tokens]
# # # #     values = [v for v in values if v is not None]
# # # #     if len(values) < 2:
# # # #         return []

# # # #     return [(values[i], values[i + 1]) for i in range(0, len(values) - 1, 2)]


# # # # def clean_span(span: Any) -> Optional[Tuple[float, float]]:
# # # #     if span is None or len(span) != 2:
# # # #         return None
# # # #     try:
# # # #         start = float(span[0])
# # # #         end = float(span[1])
# # # #     except Exception:
# # # #         return None
# # # #     if not np.isfinite(start) or not np.isfinite(end) or end <= start:
# # # #         return None
# # # #     return start, end


# # # # def build_segments(
# # # #     emotions: Sequence[str],
# # # #     spans: Sequence[Tuple[float, float]],
# # # # ) -> List[Dict[str, Any]]:
# # # #     """Pair ordered emotion labels and spans without silently dropping extras."""
# # # #     emotions = list(emotions or [])
# # # #     spans = list(spans or [])
# # # #     n = max(len(emotions), len(spans))
# # # #     segments: List[Dict[str, Any]] = []
# # # #     for index in range(n):
# # # #         emotion = (
# # # #             normalize_emotion_label(emotions[index])
# # # #             if index < len(emotions)
# # # #             else "unknown"
# # # #         )
# # # #         span = clean_span(spans[index]) if index < len(spans) else None
# # # #         segments.append({"index": index, "emotion": emotion, "span": span})
# # # #     return segments


# # # # def span_overlap_and_iou(
# # # #     first: Tuple[float, float],
# # # #     second: Tuple[float, float],
# # # # ) -> Tuple[float, float]:
# # # #     overlap = max(0.0, min(first[1], second[1]) - max(first[0], second[0]))
# # # #     union = max(first[1], second[1]) - min(first[0], second[0])
# # # #     return overlap, overlap / union if union > 0 else 0.0


# # # # def effective_span_tolerance(
# # # #     gold_span: Tuple[float, float],
# # # #     nominal_tolerance: float,
# # # # ) -> float:
# # # #     duration = max(0.0, gold_span[1] - gold_span[0])
# # # #     return min(
# # # #         float(nominal_tolerance),
# # # #         max(
# # # #             float(SPAN_TOLERANCE_MIN_SEC),
# # # #             float(SPAN_TOLERANCE_MAX_FRACTION) * duration,
# # # #         ),
# # # #     )


# # # # def match_segments_by_time(
# # # #     gold_segments: Sequence[Dict[str, Any]],
# # # #     pred_segments: Sequence[Dict[str, Any]],
# # # # ) -> List[Tuple[int, int]]:
# # # #     """Monotonic one-to-one temporal matching; emotion does not affect matching."""
# # # #     gold_entries = sorted(
# # # #         [
# # # #             (segment["index"], segment["span"])
# # # #             for segment in gold_segments
# # # #             if segment.get("span") is not None
# # # #         ],
# # # #         key=lambda item: (item[1][0], item[1][1], item[0]),
# # # #     )
# # # #     pred_entries = sorted(
# # # #         [
# # # #             (segment["index"], segment["span"])
# # # #             for segment in pred_segments
# # # #             if segment.get("span") is not None
# # # #         ],
# # # #         key=lambda item: (item[1][0], item[1][1], item[0]),
# # # #     )

# # # #     memo: Dict[Tuple[int, int], Tuple[int, float, Tuple[Tuple[int, int], ...]]] = {}
# # # #     largest_tolerance = max(SPAN_EVAL_TOLERANCES)

# # # #     def better(first, second):
# # # #         if first[0] != second[0]:
# # # #             return first if first[0] > second[0] else second
# # # #         return first if first[1] >= second[1] else second

# # # #     def solve(gold_position: int, pred_position: int):
# # # #         key = (gold_position, pred_position)
# # # #         if key in memo:
# # # #             return memo[key]
# # # #         if gold_position >= len(gold_entries) or pred_position >= len(pred_entries):
# # # #             memo[key] = (0, 0.0, ())
# # # #             return memo[key]

# # # #         best = better(
# # # #             solve(gold_position + 1, pred_position),
# # # #             solve(gold_position, pred_position + 1),
# # # #         )

# # # #         gold_index, gold_span = gold_entries[gold_position]
# # # #         pred_index, pred_span = pred_entries[pred_position]
# # # #         overlap, iou = span_overlap_and_iou(gold_span, pred_span)
# # # #         start_error = abs(pred_span[0] - gold_span[0])
# # # #         end_error = abs(pred_span[1] - gold_span[1])
# # # #         allowed_tolerance = effective_span_tolerance(gold_span, largest_tolerance)

# # # #         if overlap > 0.0 or (
# # # #             start_error <= allowed_tolerance and end_error <= allowed_tolerance
# # # #         ):
# # # #             next_count, next_score, next_pairs = solve(
# # # #                 gold_position + 1,
# # # #                 pred_position + 1,
# # # #             )
# # # #             temporal_score = (
# # # #                 2.0 * iou
# # # #                 + (1.0 if overlap > 0.0 else 0.0)
# # # #                 - 0.001 * (start_error + end_error)
# # # #             )
# # # #             candidate = (
# # # #                 next_count + 1,
# # # #                 next_score + temporal_score,
# # # #                 ((gold_index, pred_index),) + next_pairs,
# # # #             )
# # # #             best = better(best, candidate)

# # # #         memo[key] = best
# # # #         return best

# # # #     return list(solve(0, 0)[2])


# # # # def frame_label_sets(
# # # #     segments: Sequence[Dict[str, Any]],
# # # #     frame_step: float,
# # # #     max_time: float,
# # # #     is_gold: bool,
# # # # ) -> Dict[int, set]:
# # # #     frame_to_labels: Dict[int, set] = defaultdict(set)
# # # #     maximum_frames = int(np.ceil(max_time / frame_step))

# # # #     for segment in segments:
# # # #         span = segment.get("span")
# # # #         if span is None:
# # # #             continue
# # # #         start = max(0.0, min(float(span[0]), max_time))
# # # #         end = max(0.0, min(float(span[1]), max_time))
# # # #         if end <= start:
# # # #             continue

# # # #         emotion = normalize_emotion_label(segment.get("emotion"))
# # # #         if emotion == "unknown":
# # # #             if is_gold:
# # # #                 continue
# # # #             emotion = "__invalid_or_missing_emotion__"

# # # #         first_frame = max(0, int(np.floor(start / frame_step + 1e-9)))
# # # #         end_frame_exclusive = min(
# # # #             maximum_frames,
# # # #             int(np.ceil(end / frame_step - 1e-9)),
# # # #         )
# # # #         for frame_index in range(first_frame, end_frame_exclusive):
# # # #             frame_to_labels[frame_index].add(emotion)

# # # #     return frame_to_labels


# # # # def framewise_duration_counts(
# # # #     gold_segments: Sequence[Dict[str, Any]],
# # # #     pred_segments: Sequence[Dict[str, Any]],
# # # #     frame_step: float,
# # # #     max_time: float,
# # # # ) -> Dict[str, int]:
# # # #     gold_frames = frame_label_sets(gold_segments, frame_step, max_time, is_gold=True)
# # # #     pred_frames = frame_label_sets(pred_segments, frame_step, max_time, is_gold=False)

# # # #     tp = fp = fn = 0
# # # #     for frame_index in set(gold_frames) | set(pred_frames):
# # # #         gold_labels = gold_frames.get(frame_index, set())
# # # #         pred_labels = pred_frames.get(frame_index, set())
# # # #         tp += len(gold_labels & pred_labels)
# # # #         fp += len(pred_labels - gold_labels)
# # # #         fn += len(gold_labels - pred_labels)
# # # #     return {"tp": tp, "fp": fp, "fn": fn}


# # # # def span_detection_counts(
# # # #     gold_segments: Sequence[Dict[str, Any]],
# # # #     pred_segments: Sequence[Dict[str, Any]],
# # # #     matched_pairs: Sequence[Tuple[int, int]],
# # # #     nominal_tolerance: float,
# # # #     raw_gold_span_count: int,
# # # #     raw_pred_span_count: int,
# # # # ) -> Dict[str, int]:
# # # #     gold_by_index = {segment["index"]: segment for segment in gold_segments}
# # # #     pred_by_index = {segment["index"]: segment for segment in pred_segments}

# # # #     correct = 0
# # # #     for gold_index, pred_index in matched_pairs:
# # # #         gold_span = gold_by_index[gold_index].get("span")
# # # #         pred_span = pred_by_index[pred_index].get("span")
# # # #         if gold_span is None or pred_span is None:
# # # #             continue
# # # #         tolerance = effective_span_tolerance(gold_span, nominal_tolerance)
# # # #         correct += int(
# # # #             abs(pred_span[0] - gold_span[0]) <= tolerance
# # # #             and abs(pred_span[1] - gold_span[1]) <= tolerance
# # # #         )

# # # #     return {
# # # #         "correct": int(correct),
# # # #         "gold": int(raw_gold_span_count),
# # # #         "pred": int(raw_pred_span_count),
# # # #     }


# # # # def matched_timestamp_errors(
# # # #     gold_segments: Sequence[Dict[str, Any]],
# # # #     pred_segments: Sequence[Dict[str, Any]],
# # # #     matched_pairs: Sequence[Tuple[int, int]],
# # # # ) -> Dict[str, List[float]]:
# # # #     gold_by_index = {segment["index"]: segment for segment in gold_segments}
# # # #     pred_by_index = {segment["index"]: segment for segment in pred_segments}
# # # #     start_errors: List[float] = []
# # # #     end_errors: List[float] = []
# # # #     span_errors: List[float] = []

# # # #     for gold_index, pred_index in matched_pairs:
# # # #         gold_span = gold_by_index[gold_index].get("span")
# # # #         pred_span = pred_by_index[pred_index].get("span")
# # # #         if gold_span is None or pred_span is None:
# # # #             continue
# # # #         start_error = abs(pred_span[0] - gold_span[0])
# # # #         end_error = abs(pred_span[1] - gold_span[1])
# # # #         start_errors.append(start_error)
# # # #         end_errors.append(end_error)
# # # #         span_errors.append((start_error + end_error) / 2.0)

# # # #     return {"start": start_errors, "end": end_errors, "span": span_errors}


# # # # def mean_or_none(values: Sequence[float]) -> Optional[float]:
# # # #     return float(np.mean(values)) if values else None


# # # # def evaluation_metrics_for_sample(
# # # #     gold_emotions: Sequence[str],
# # # #     gold_spans: Sequence[Tuple[float, float]],
# # # #     pred_emotions: Sequence[str],
# # # #     pred_spans: Sequence[Tuple[float, float]],
# # # #     frame_step: float,
# # # #     max_time: float,
# # # # ) -> Dict[str, Any]:
# # # #     gold_emotions = [normalize_emotion_label(value) for value in (gold_emotions or [])]
# # # #     pred_emotions = [normalize_emotion_label(value) for value in (pred_emotions or [])]
# # # #     gold_spans = list(gold_spans or [])
# # # #     pred_spans = list(pred_spans or [])

# # # #     gold_segments = build_segments(gold_emotions, gold_spans)
# # # #     pred_segments = build_segments(pred_emotions, pred_spans)
# # # #     matched_pairs = match_segments_by_time(gold_segments, pred_segments)

# # # #     duration_counts = framewise_duration_counts(
# # # #         gold_segments,
# # # #         pred_segments,
# # # #         frame_step=frame_step,
# # # #         max_time=max_time,
# # # #     )
# # # #     duration_precision, duration_recall, duration_f1 = precision_recall_f1_from_counts(
# # # #         duration_counts["tp"],
# # # #         duration_counts["fp"],
# # # #         duration_counts["fn"],
# # # #     )

# # # #     span_metrics: Dict[str, Dict[str, Any]] = {}
# # # #     for nominal_tolerance in SPAN_EVAL_TOLERANCES:
# # # #         counts = span_detection_counts(
# # # #             gold_segments=gold_segments,
# # # #             pred_segments=pred_segments,
# # # #             matched_pairs=matched_pairs,
# # # #             nominal_tolerance=nominal_tolerance,
# # # #             raw_gold_span_count=len(gold_spans),
# # # #             raw_pred_span_count=len(pred_spans),
# # # #         )
# # # #         precision, recall, f1 = precision_recall_f1_from_counts(
# # # #             counts["correct"],
# # # #             counts["pred"] - counts["correct"],
# # # #             counts["gold"] - counts["correct"],
# # # #         )
# # # #         span_metrics[f"{nominal_tolerance:.2f}"] = {
# # # #             **counts,
# # # #             "precision": precision,
# # # #             "recall": recall,
# # # #             "f1": f1,
# # # #         }

# # # #     errors = matched_timestamp_errors(gold_segments, pred_segments, matched_pairs)
# # # #     sample_type = "single_span" if len(gold_spans) == 1 else "multi_span"

# # # #     metrics: Dict[str, Any] = {
# # # #         "sample_type": sample_type,
# # # #         "matched_segment_pairs": [list(pair) for pair in matched_pairs],
# # # #         "duration_tp": duration_counts["tp"],
# # # #         "duration_fp": duration_counts["fp"],
# # # #         "duration_fn": duration_counts["fn"],
# # # #         "duration_precision": duration_precision,
# # # #         "duration_recall": duration_recall,
# # # #         "duration_f1": duration_f1,
# # # #         "span_metrics": span_metrics,
# # # #         "timestamp_start_abs_errors": errors["start"],
# # # #         "timestamp_end_abs_errors": errors["end"],
# # # #         "timestamp_span_abs_errors": errors["span"],
# # # #         "timestamp_start_mae_sec": mean_or_none(errors["start"]),
# # # #         "timestamp_end_mae_sec": mean_or_none(errors["end"]),
# # # #         "timestamp_span_mae_sec": mean_or_none(errors["span"]),
# # # #     }

# # # #     if sample_type == "single_span":
# # # #         gold_emotion = gold_emotions[0] if gold_emotions else "unknown"
# # # #         primary_prediction = pred_emotions[0] if pred_emotions else "unknown"
# # # #         metrics["emotion_correct"] = int(primary_prediction == gold_emotion)
# # # #         metrics["emotion_hit_correct"] = int(gold_emotion in pred_emotions)
# # # #     else:
# # # #         gold_by_index = {segment["index"]: segment for segment in gold_segments}
# # # #         pred_by_index = {segment["index"]: segment for segment in pred_segments}
# # # #         emotion_tp = 0
# # # #         for gold_index, pred_index in matched_pairs:
# # # #             gold_emotion = gold_by_index[gold_index]["emotion"]
# # # #             pred_emotion = pred_by_index[pred_index]["emotion"]
# # # #             emotion_tp += int(
# # # #                 gold_emotion != "unknown"
# # # #                 and pred_emotion == gold_emotion
# # # #             )

# # # #         emotion_gold = len(gold_segments)
# # # #         emotion_pred = len(pred_segments)
# # # #         precision, recall, f1 = precision_recall_f1_from_counts(
# # # #             emotion_tp,
# # # #             emotion_pred - emotion_tp,
# # # #             emotion_gold - emotion_tp,
# # # #         )
# # # #         metrics.update({
# # # #             "emotion_tp": emotion_tp,
# # # #             "emotion_gold": emotion_gold,
# # # #             "emotion_pred": emotion_pred,
# # # #             "emotion_segment_precision": precision,
# # # #             "emotion_segment_recall": recall,
# # # #             "emotion_segment_f1": f1,
# # # #         })

# # # #     return metrics


# # # # # ============================================================
# # # # # Record parsing
# # # # # ============================================================


# # # # def get_target_text(record: Dict[str, Any]) -> str:
# # # #     for key in ["final_target_text", "target_text", "pseudo_target", "text"]:
# # # #         value = record.get(key)
# # # #         if isinstance(value, str) and value.strip():
# # # #             return value.strip()

# # # #     for event in record.get("events", []):
# # # #         if not isinstance(event, dict):
# # # #             continue
# # # #         for key in ["final_target_text", "target_text", "pseudo_target", "text"]:
# # # #             value = event.get(key)
# # # #             if isinstance(value, str) and value.strip():
# # # #                 return value.strip()

# # # #     return ""


# # # # def get_gold_spans(record: Dict[str, Any]) -> List[Tuple[float, float]]:
# # # #     target = get_target_text(record)
# # # #     spans = extract_timestamp_spans(target)
# # # #     if spans:
# # # #         return spans

# # # #     spans = []
# # # #     for event in record.get("events", []):
# # # #         if not isinstance(event, dict):
# # # #             continue
# # # #         start = event.get("start", event.get("start_sec"))
# # # #         end = event.get("end", event.get("end_sec"))
# # # #         if start is None or end is None:
# # # #             continue
# # # #         try:
# # # #             spans.append((float(start), float(end)))
# # # #         except Exception:
# # # #             continue
# # # #     return spans


# # # # def get_gold_emotions(record: Dict[str, Any]) -> List[str]:
# # # #     target = get_target_text(record)
# # # #     emotions = [e for e in extract_emotions_from_text(target) if e != "unknown"]
# # # #     if emotions:
# # # #         return emotions

# # # #     source_emotions = record.get("source_emotions")
# # # #     if isinstance(source_emotions, list):
# # # #         emotions = [normalize_emotion_label(e) for e in source_emotions]
# # # #         emotions = [e for e in emotions if e != "unknown"]
# # # #         if emotions:
# # # #             return emotions

# # # #     if record.get("emotion") is not None:
# # # #         emotion = normalize_emotion_label(record.get("emotion"))
# # # #         if emotion != "unknown":
# # # #             return [emotion]

# # # #     emotions = []
# # # #     for event in record.get("events", []):
# # # #         if isinstance(event, dict) and event.get("emotion") is not None:
# # # #             emotion = normalize_emotion_label(event.get("emotion"))
# # # #             if emotion != "unknown":
# # # #                 emotions.append(emotion)
# # # #     return emotions


# # # # def keep_eval_sample(record: Dict[str, Any]) -> bool:
# # # #     bad_emotions = {"unknown", "xxx", "oth", "other", None}
# # # #     gold_emotions = get_gold_emotions(record)
# # # #     if not gold_emotions or all(em in bad_emotions for em in gold_emotions):
# # # #         return False
# # # #     return len(get_gold_spans(record)) > 0


# # # # # ============================================================
# # # # # Audio helpers and dataset
# # # # # ============================================================


# # # # def extract_audio(video_path: Path, wav_path: Path, sr: int = 16000) -> Path:
# # # #     video_path = Path(video_path)
# # # #     wav_path = Path(wav_path)
# # # #     wav_path.parent.mkdir(parents=True, exist_ok=True)
# # # #     if wav_path.exists():
# # # #         return wav_path
# # # #     subprocess.run(
# # # #         ["ffmpeg", "-y", "-i", str(video_path), "-ac", "1", "-ar", str(sr), str(wav_path)],
# # # #         check=True,
# # # #     )
# # # #     return wav_path


# # # # def load_audio(path: Path, sr: int = 16000, max_seconds: float = 30.0) -> np.ndarray:
# # # #     audio, _ = librosa.load(path, sr=sr, mono=True)
# # # #     audio = audio.astype(np.float32)
# # # #     max_len = int(sr * max_seconds)
# # # #     return audio[:max_len]


# # # # def resolve_media_path(record: Dict[str, Any], audio_root: Path, video_root: Path) -> Tuple[Optional[Path], Optional[str]]:
# # # #     audio_root = Path(audio_root)
# # # #     video_root = Path(video_root)

# # # #     audio_fields = [
# # # #         "audio_path_used_for_target",
# # # #         "audio_path",
# # # #         "trimmed_wav",
# # # #         "wide_whisper_audio_path",
# # # #         "original_audio_path",
# # # #         "source_wav",
# # # #     ]
# # # #     video_fields = ["video_path", "source_video", "media_path"]

# # # #     for key in audio_fields:
# # # #         if record.get(key):
# # # #             path = Path(record[key])
# # # #             return (path if path.is_absolute() else audio_root / path), "audio"

# # # #     for key in video_fields:
# # # #         if record.get(key):
# # # #             path = Path(record[key])
# # # #             return (path if path.is_absolute() else video_root / path), "video"

# # # #     for event in record.get("events", []):
# # # #         if not isinstance(event, dict):
# # # #             continue
# # # #         for key in audio_fields:
# # # #             if event.get(key):
# # # #                 path = Path(event[key])
# # # #                 return (path if path.is_absolute() else audio_root / path), "audio"
# # # #         for key in video_fields:
# # # #             if event.get(key):
# # # #                 path = Path(event[key])
# # # #                 return (path if path.is_absolute() else video_root / path), "video"

# # # #     return None, None


# # # # class AudioJsonlEvalDataset(Dataset):
# # # #     def __init__(
# # # #         self,
# # # #         name: str,
# # # #         jsonl_path: str,
# # # #         audio_root: Optional[str] = None,
# # # #         video_root: Optional[str] = None,
# # # #         sr: int = 16000,
# # # #         max_seconds: float = 30.0,
# # # #         timestamp_step: float = 0.25,
# # # #         cache_dir: str = "./cached_eval_audio",
# # # #         max_samples: Optional[int] = None,
# # # #         skip_bad_samples: bool = True,
# # # #     ):
# # # #         self.name = name
# # # #         self.jsonl_path = Path(jsonl_path)
# # # #         self.audio_root = Path(audio_root) if audio_root else self.jsonl_path.parent
# # # #         self.video_root = Path(video_root) if video_root else self.jsonl_path.parent
# # # #         self.sr = sr
# # # #         self.max_seconds = max_seconds
# # # #         self.timestamp_step = timestamp_step
# # # #         self.cache_dir = Path(cache_dir)
# # # #         self.samples: List[Dict[str, Any]] = []
# # # #         self.skip_bad_samples = skip_bad_samples

# # # #         skipped = defaultdict(int)
# # # #         warned_missing_media = 0

# # # #         if not self.jsonl_path.exists():
# # # #             print(f"[WARN] [{self.name}] Eval JSONL does not exist: {self.jsonl_path}")
# # # #             return

# # # #         with self.jsonl_path.open("r", encoding="utf-8") as f:
# # # #             for line_idx, line in enumerate(f, start=1):
# # # #                 if not line.strip():
# # # #                     continue
# # # #                 try:
# # # #                     record = json.loads(line)
# # # #                 except Exception as exc:
# # # #                     skipped["bad_json"] += 1
# # # #                     print(f"[WARN] [{self.name}] Bad JSON at line {line_idx}: {exc}")
# # # #                     if not skip_bad_samples:
# # # #                         raise
# # # #                     continue

# # # #                 try:
# # # #                     if not keep_eval_sample(record):
# # # #                         skipped["invalid_gold"] += 1
# # # #                         continue

# # # #                     media_path, media_type = resolve_media_path(record, self.audio_root, self.video_root)
# # # #                     if media_path is None:
# # # #                         skipped["missing_media_field"] += 1
# # # #                         continue

# # # #                     media_path = Path(media_path)
# # # #                     if not media_path.exists():
# # # #                         skipped["missing_media_file"] += 1
# # # #                         if warned_missing_media < 10:
# # # #                             print(f"[WARN] [{self.name}] Missing eval media file: {media_path}")
# # # #                             warned_missing_media += 1
# # # #                         continue

# # # #                     gold_text = get_target_text(record)
# # # #                     if not gold_text:
# # # #                         skipped["empty_gold_text"] += 1
# # # #                         continue

# # # #                     gold_text = normalize_emotions_in_text(gold_text)
# # # #                     gold_text = quantize_timestamps(gold_text, max_time=max_seconds, step=timestamp_step)

# # # #                     record_for_gold = dict(record)
# # # #                     record_for_gold["final_target_text"] = gold_text
# # # #                     gold_spans = get_gold_spans(record_for_gold)
# # # #                     gold_emotions = get_gold_emotions(record_for_gold)

# # # #                     self.samples.append(
# # # #                         {
# # # #                             "id": record.get("id", media_path.stem),
# # # #                             "dataset": record.get("dataset", name),
# # # #                             "dataset_name": name,
# # # #                             "record": record_for_gold,
# # # #                             "media_path": str(media_path),
# # # #                             "media_type": media_type,
# # # #                             "gold_text": gold_text,
# # # #                             "gold_emotions": gold_emotions,
# # # #                             "gold_emotion": gold_emotions[-1] if gold_emotions else "unknown",
# # # #                             "gold_spans": gold_spans,
# # # #                             "num_gold_spans": len(gold_spans),
# # # #                         }
# # # #                     )

# # # #                     if max_samples is not None and len(self.samples) >= max_samples:
# # # #                         break
# # # #                 except Exception as exc:
# # # #                     skipped["other_load_error"] += 1
# # # #                     print(f"[WARN] [{self.name}] Skipping eval line {line_idx} due to error: {repr(exc)}")
# # # #                     if not skip_bad_samples:
# # # #                         raise
# # # #                     continue

# # # #         print(f"[{self.name}] Loaded {len(self.samples)} eval samples.")
# # # #         if skipped:
# # # #             print(f"[{self.name}] Skipped eval samples: {dict(skipped)}")

# # # #     def __len__(self) -> int:
# # # #         return len(self.samples)

# # # #     def _get_audio_path(self, sample: Dict[str, Any]) -> Path:
# # # #         path = Path(sample["media_path"])
# # # #         if sample["media_type"] == "audio":
# # # #             return path
# # # #         safe_id = str(sample["id"]).replace("/", "_")
# # # #         wav_path = self.cache_dir / sample["dataset"] / f"{safe_id}.wav"
# # # #         return extract_audio(path, wav_path, sr=self.sr)

# # # #     def __getitem__(self, idx: int) -> Dict[str, Any]:
# # # #         sample = self.samples[idx]
# # # #         audio_path = self._get_audio_path(sample)
# # # #         audio = load_audio(audio_path, sr=self.sr, max_seconds=self.max_seconds)
# # # #         return {**sample, "audio": audio}


# # # # def load_eval_datasets(
# # # #     config_path: str,
# # # #     sr: int,
# # # #     max_seconds: float,
# # # #     timestamp_step: float,
# # # #     cache_dir: str,
# # # #     max_samples_per_dataset: Optional[int],
# # # #     skip_bad_samples: bool,
# # # # ) -> List[AudioJsonlEvalDataset]:
# # # #     path = Path(config_path)
# # # #     if not path.exists():
# # # #         raise FileNotFoundError(f"Eval config does not exist: {path}")
# # # #     with path.open("r", encoding="utf-8") as f:
# # # #         dataset_configs = json.load(f)
# # # #     if not isinstance(dataset_configs, list):
# # # #         raise ValueError(f"Eval config must be a list, got {type(dataset_configs).__name__}")

# # # #     datasets: List[AudioJsonlEvalDataset] = []
# # # #     for cfg_idx, cfg in enumerate(dataset_configs):
# # # #         if not isinstance(cfg, dict) or "name" not in cfg or "jsonl_path" not in cfg:
# # # #             print(f"[WARN] Bad eval config item {cfg_idx}; expected name/jsonl_path. Skipping: {cfg}")
# # # #             continue
# # # #         dataset = AudioJsonlEvalDataset(
# # # #             name=cfg["name"],
# # # #             jsonl_path=cfg["jsonl_path"],
# # # #             audio_root=cfg.get("audio_root"),
# # # #             video_root=cfg.get("video_root"),
# # # #             sr=sr,
# # # #             max_seconds=max_seconds,
# # # #             timestamp_step=timestamp_step,
# # # #             cache_dir=cache_dir,
# # # #             max_samples=max_samples_per_dataset,
# # # #             skip_bad_samples=skip_bad_samples,
# # # #         )
# # # #         if len(dataset) == 0:
# # # #             print(f"[WARN] Eval dataset {cfg['name']!r} loaded 0 valid samples; skipping.")
# # # #             continue
# # # #         datasets.append(dataset)
# # # #     return datasets


# # # # # ============================================================
# # # # # Prompt/generation helpers
# # # # # ============================================================


# # # # class QwenAudioPromptBuilder:
# # # #     """Prompt builder copied from the training collator, without labels/training fields."""

# # # #     def __init__(self, processor: AutoProcessor):
# # # #         self.processor = processor
# # # #         self.system_prompt = (
# # # #             "You are an affective audio expert in emotion recognition.\n\n"
# # # #             "Guidelines:\n"
# # # #             "- Focus only on the audio.\n"
# # # #             "- Infer tone and speech before emotion.\n"
# # # #             "- Describe tone using audible cues such as pitch, loudness, speaking rate, "
# # # #             "pauses, hesitation, tension, shakiness, breathiness, emphasis, sighing, "
# # # #             "confidence, uncertainty, or sarcasm when clearly supported.\n"
# # # #             "- Use the acoustic evidence to support the emotion label.\n"
# # # #             "- Do not invent details that are not supported by the audio.\n"
# # # #             "- Use timestamp tokens exactly as provided.\n"
# # # #             "- Follow the requested output format exactly."
# # # #         )
# # # #         self.user_prompt = (
# # # #             "Analyze the input audio and generate one structured annotation for emotion recognition.\n\n"
# # # #             "First determine the speaker’s vocal tone and delivery from the audio, "
# # # #             "then output the final emotion label.\n\n"
# # # #             "Output exactly in this format:\n"
# # # #             "[speech] <speakerX>: \"transcript\" from <|0.00|>s to <|0.25|>s, "
# # # #             "[tone] tone description, [emotion] emotion label.\n\n"
# # # #             "Requirements:\n"
# # # #             "- Use valid timestamp tokens such as <|0.00|>, <|0.25|>, <|0.50|>, and so on.\n"
# # # #             "- The emotion label must be the final affective interpretation of the audio."
# # # #         )

# # # #     def build_prompt_only(self) -> List[Dict[str, Any]]:
# # # #         return [
# # # #             {"role": "system", "content": [{"type": "text", "text": self.system_prompt}]},
# # # #             {
# # # #                 "role": "user",
# # # #                 "content": [{"type": "audio"}, {"type": "text", "text": self.user_prompt}],
# # # #             },
# # # #         ]


# # # # @torch.no_grad()
# # # # def generate_prediction(
# # # #     model: torch.nn.Module,
# # # #     processor: AutoProcessor,
# # # #     prompt_builder: QwenAudioPromptBuilder,
# # # #     audio: np.ndarray,
# # # #     sr: int,
# # # #     max_new_tokens: int,
# # # # ) -> str:
# # # #     text = processor.apply_chat_template(
# # # #         prompt_builder.build_prompt_only(),
# # # #         add_generation_prompt=True,
# # # #         tokenize=False,
# # # #     )
# # # #     inputs = processor(text=text, audio=[audio], sampling_rate=sr, return_tensors="pt", padding=True)
# # # #     device = get_model_device(model)
# # # #     inputs = {k: v.to(device) if hasattr(v, "to") else v for k, v in inputs.items()}
# # # #     input_len = inputs["input_ids"].shape[1]

# # # #     output_ids = model.generate(
# # # #         **inputs,
# # # #         max_new_tokens=max_new_tokens,
# # # #         do_sample=False,
# # # #     )
# # # #     gen_ids = output_ids[:, input_len:]
# # # #     pred = processor.batch_decode(gen_ids, skip_special_tokens=False)[0]
# # # #     return pred.strip()


# # # # def count_target_segments(text: str) -> int:
# # # #     if not text:
# # # #         return 1
# # # #     return max(
# # # #         1,
# # # #         len(re.findall(r"\[speech\]", text, flags=re.IGNORECASE)),
# # # #         len(re.findall(r"\[emotion\]", text, flags=re.IGNORECASE)),
# # # #         len(extract_timestamp_spans(text)),
# # # #     )


# # # # def scaled_max_new_tokens_for_target(
# # # #     base_max_new_tokens: int,
# # # #     target_text: str,
# # # #     cap: Optional[int],
# # # #     auto_scale: bool,
# # # #     tokens_per_segment: int,
# # # # ) -> int:
# # # #     if not auto_scale:
# # # #         return int(base_max_new_tokens)
# # # #     n_segments = count_target_segments(target_text)
# # # #     scaled = max(int(base_max_new_tokens), n_segments * int(tokens_per_segment))
# # # #     if cap is not None:
# # # #         scaled = min(scaled, int(cap))
# # # #     return int(scaled)


# # # # # ============================================================
# # # # # Distributed helpers
# # # # # ============================================================


# # # # def init_distributed_if_needed() -> None:
# # # #     world_size = int(os.environ.get("WORLD_SIZE", "1"))
# # # #     if world_size <= 1:
# # # #         return
# # # #     if torch.distributed.is_available() and not torch.distributed.is_initialized():
# # # #         backend = os.environ.get("TORCH_DISTRIBUTED_BACKEND", "nccl")
# # # #         torch.distributed.init_process_group(backend=backend)
# # # #     if torch.cuda.is_available():
# # # #         local_rank = int(os.environ.get("LOCAL_RANK", "0"))
# # # #         torch.cuda.set_device(local_rank)


# # # # def is_distributed() -> bool:
# # # #     return torch.distributed.is_available() and torch.distributed.is_initialized()


# # # # def distributed_barrier() -> None:
# # # #     if is_distributed():
# # # #         torch.distributed.barrier()


# # # # def get_rank() -> int:
# # # #     if is_distributed():
# # # #         return torch.distributed.get_rank()
# # # #     return int(os.environ.get("RANK", "0"))


# # # # def get_world_size() -> int:
# # # #     if is_distributed():
# # # #         return torch.distributed.get_world_size()
# # # #     return int(os.environ.get("WORLD_SIZE", "1"))


# # # # def get_local_rank() -> int:
# # # #     return int(os.environ.get("LOCAL_RANK", "0"))


# # # # def gather_object_from_all_ranks(obj: Any) -> List[Any]:
# # # #     if not is_distributed():
# # # #         return [obj]
# # # #     gathered = [None for _ in range(torch.distributed.get_world_size())]
# # # #     torch.distributed.all_gather_object(gathered, obj)
# # # #     return gathered


# # # # def get_model_device(model: torch.nn.Module) -> torch.device:
# # # #     try:
# # # #         return next(model.parameters()).device
# # # #     except StopIteration:
# # # #         return torch.device("cuda" if torch.cuda.is_available() else "cpu")


# # # # def clear_gpu_cache() -> None:
# # # #     if torch.cuda.is_available():
# # # #         try:
# # # #             torch.cuda.empty_cache()
# # # #         except Exception as exc:
# # # #             print(f"[WARN] torch.cuda.empty_cache failed: {repr(exc)}")


# # # # def is_fatal_eval_exception(exc: Exception) -> bool:
# # # #     msg = str(exc).lower()
# # # #     fatal_terms = ["out of memory", "hip out of memory", "cuda out of memory", "nccl", "rccl", "collective", "distributed"]
# # # #     return any(term in msg for term in fatal_terms)


# # # # # ============================================================
# # # # # Model/checkpoint loading
# # # # # ============================================================


# # # # def safe_name_for_file(name: str) -> str:
# # # #     return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(name)).strip("_") or "item"


# # # # def parse_checkpoint_step(checkpoint: str) -> Optional[int]:
# # # #     text = str(checkpoint)
# # # #     patterns = [r"checkpoint[-_](\d+)", r"step[-_](\d+)"]
# # # #     for pattern in patterns:
# # # #         matches = re.findall(pattern, text, flags=re.IGNORECASE)
# # # #         if matches:
# # # #             return int(matches[-1])

# # # #     checkpoint_path = Path(checkpoint)
# # # #     metadata_path = checkpoint_path / "best_checkpoint_metrics.json"
# # # #     if metadata_path.exists():
# # # #         try:
# # # #             with metadata_path.open("r", encoding="utf-8") as f:
# # # #                 metadata = json.load(f)
# # # #             step = metadata.get("step")
# # # #             if step is not None:
# # # #                 return int(step)
# # # #         except Exception as exc:
# # # #             print(
# # # #                 f"[WARN] Could not read checkpoint step from {metadata_path}: "
# # # #                 f"{repr(exc)}"
# # # #             )

# # # #     return None


# # # # def checkpoint_display_name(checkpoint: str, index: int) -> str:
# # # #     lower = str(checkpoint).strip().lower()
# # # #     if lower in {"base", "none", "model_id"}:
# # # #         return "base_model"
# # # #     path = Path(checkpoint)
# # # #     if path.exists():
# # # #         parent = path.parent.name
# # # #         name = path.name
# # # #         if name.startswith("checkpoint-") and parent:
# # # #             return safe_name_for_file(f"{parent}_{name}")
# # # #         return safe_name_for_file(name)
# # # #     return safe_name_for_file(f"checkpoint_{index}_{checkpoint}")


# # # # def prepare_processor(source: str, model_id: str, max_seconds: float, timestamp_step: float) -> AutoProcessor:
# # # #     """Load processor from checkpoint when possible, else from base model.

# # # #     Checkpoint-* directories created by Trainer often do not contain processor
# # # #     files, so falling back to MODEL_ID and re-adding timestamp tokens is expected.
# # # #     """
# # # #     source_path = Path(source)
# # # #     candidates: List[str] = []
# # # #     if source_path.exists():
# # # #         candidates.append(str(source_path))
# # # #     candidates.append(model_id)

# # # #     last_error: Optional[Exception] = None
# # # #     processor = None
# # # #     for candidate in candidates:
# # # #         try:
# # # #             processor = AutoProcessor.from_pretrained(candidate)
# # # #             print(f"Loaded processor from: {candidate}")
# # # #             break
# # # #         except Exception as exc:
# # # #             last_error = exc
# # # #             continue
# # # #     if processor is None:
# # # #         raise RuntimeError(f"Could not load processor from checkpoint or model_id. Last error: {last_error}")

# # # #     timestamp_tokens = make_timestamp_tokens(max_time=max_seconds, step=timestamp_step)
# # # #     existing_vocab = processor.tokenizer.get_vocab()
# # # #     missing_tokens = [token for token in timestamp_tokens if token not in existing_vocab]
# # # #     if missing_tokens:
# # # #         processor.tokenizer.add_special_tokens({"additional_special_tokens": timestamp_tokens})
# # # #     if processor.tokenizer.pad_token is None:
# # # #         processor.tokenizer.pad_token = processor.tokenizer.eos_token
# # # #     return processor


# # # # def load_model_for_checkpoint(
# # # #     checkpoint: str,
# # # #     model_id: str,
# # # #     processor: AutoProcessor,
# # # #     use_4bit: bool,
# # # #     bf16: bool,
# # # # ) -> torch.nn.Module:
# # # #     checkpoint_lower = str(checkpoint).strip().lower()
# # # #     checkpoint_path = Path(checkpoint)

# # # #     dtype = torch.bfloat16 if bf16 else torch.float16
# # # #     quant_config = None
# # # #     if use_4bit:
# # # #         quant_config = BitsAndBytesConfig(
# # # #             load_in_4bit=True,
# # # #             bnb_4bit_quant_type="nf4",
# # # #             bnb_4bit_compute_dtype=dtype,
# # # #             bnb_4bit_use_double_quant=True,
# # # #         )

# # # #     device = torch.device(f"cuda:{get_local_rank()}" if torch.cuda.is_available() else "cpu")

# # # #     def load_base() -> torch.nn.Module:
# # # #         model = Qwen2AudioForConditionalGeneration.from_pretrained(
# # # #             model_id,
# # # #             torch_dtype=dtype,
# # # #             quantization_config=quant_config,
# # # #             low_cpu_mem_usage=True,
# # # #         )
# # # #         model.resize_token_embeddings(len(processor.tokenizer))
# # # #         model.config.use_cache = True
# # # #         return model

# # # #     if checkpoint_lower in {"base", "none", "model_id"}:
# # # #         model = load_base()
# # # #     elif checkpoint_path.exists() and (checkpoint_path / "adapter_config.json").exists():
# # # #         if PeftModel is None:
# # # #             raise RuntimeError("This looks like a PEFT adapter checkpoint, but `peft.PeftModel` could not be imported.")
# # # #         base_model = load_base()
# # # #         model = PeftModel.from_pretrained(base_model, str(checkpoint_path), is_trainable=False)
# # # #         model.config.use_cache = True
# # # #     elif checkpoint_path.exists():
# # # #         # Full HF model directory.
# # # #         model = Qwen2AudioForConditionalGeneration.from_pretrained(
# # # #             str(checkpoint_path),
# # # #             torch_dtype=dtype,
# # # #             quantization_config=quant_config,
# # # #             low_cpu_mem_usage=True,
# # # #         )
# # # #         if model.get_input_embeddings().weight.shape[0] != len(processor.tokenizer):
# # # #             model.resize_token_embeddings(len(processor.tokenizer))
# # # #         model.config.use_cache = True
# # # #     else:
# # # #         # Treat non-existing string as a HF model id.
# # # #         model = Qwen2AudioForConditionalGeneration.from_pretrained(
# # # #             str(checkpoint),
# # # #             torch_dtype=dtype,
# # # #             quantization_config=quant_config,
# # # #             low_cpu_mem_usage=True,
# # # #         )
# # # #         if model.get_input_embeddings().weight.shape[0] != len(processor.tokenizer):
# # # #             model.resize_token_embeddings(len(processor.tokenizer))
# # # #         model.config.use_cache = True

# # # #     if not use_4bit:
# # # #         model.to(device)
# # # #     model.eval()
# # # #     return model


# # # # # ============================================================
# # # # # Evaluation
# # # # # ============================================================


# # # # def eval_metadata_without_audio(
# # # #     dataset: AudioJsonlEvalDataset,
# # # #     index: int,
# # # # ) -> Dict[str, Any]:
# # # #     try:
# # # #         sample = dataset.samples[index]
# # # #         return {
# # # #             "id": sample.get("id", str(index)),
# # # #             "dataset": sample.get("dataset", dataset.name),
# # # #             "gold_text": sample.get("gold_text", ""),
# # # #             "gold_emotions": sample.get("gold_emotions") or [],
# # # #             "gold_spans": sample.get("gold_spans") or [],
# # # #         }
# # # #     except Exception:
# # # #         return {
# # # #             "id": str(index),
# # # #             "dataset": dataset.name,
# # # #             "gold_text": "",
# # # #             "gold_emotions": [],
# # # #             "gold_spans": [],
# # # #         }


# # # # def evaluate_one_dataset_local_shard(
# # # #     model: torch.nn.Module,
# # # #     processor: AutoProcessor,
# # # #     prompt_builder: QwenAudioPromptBuilder,
# # # #     dataset: AudioJsonlEvalDataset,
# # # #     args: argparse.Namespace,
# # # #     rank: int,
# # # #     world_size: int,
# # # # ) -> List[Dict[str, Any]]:
# # # #     records: List[Dict[str, Any]] = []
# # # #     n = len(dataset)

# # # #     for i in range(rank, n, world_size):
# # # #         metadata = eval_metadata_without_audio(dataset, i)
# # # #         pred_text = ""
# # # #         eval_error = None

# # # #         try:
# # # #             ex = dataset[i]
# # # #             metadata = {
# # # #                 "id": ex["id"],
# # # #                 "dataset": ex["dataset"],
# # # #                 "gold_text": ex["gold_text"],
# # # #                 "gold_emotions": ex.get("gold_emotions") or [],
# # # #                 "gold_spans": ex.get("gold_spans") or [],
# # # #             }
# # # #             sample_max_new_tokens = scaled_max_new_tokens_for_target(
# # # #                 base_max_new_tokens=args.max_new_tokens,
# # # #                 target_text=metadata["gold_text"],
# # # #                 cap=args.max_new_tokens_cap,
# # # #                 auto_scale=args.auto_scale_max_new_tokens_for_concat,
# # # #                 tokens_per_segment=args.gen_tokens_per_target_segment,
# # # #             )
# # # #             pred_text = generate_prediction(
# # # #                 model=model,
# # # #                 processor=processor,
# # # #                 prompt_builder=prompt_builder,
# # # #                 audio=ex["audio"],
# # # #                 sr=args.sr,
# # # #                 max_new_tokens=sample_max_new_tokens,
# # # #             )
# # # #         except Exception as exc:
# # # #             if is_fatal_eval_exception(exc):
# # # #                 raise
# # # #             eval_error = repr(exc)
# # # #             print(
# # # #                 f"[WARN] rank {rank} [{dataset.name}] eval index {i} failed "
# # # #                 f"and will count as an empty prediction: {eval_error}"
# # # #             )

# # # #         if args.empty_cache_during_eval:
# # # #             clear_gpu_cache()

# # # #         gold_emotions = metadata.get("gold_emotions") or []
# # # #         gold_spans = metadata.get("gold_spans") or []
# # # #         pred_emotions = extract_emotions_from_text(pred_text)
# # # #         pred_spans = extract_timestamp_spans(pred_text)

# # # #         sample_metrics = evaluation_metrics_for_sample(
# # # #             gold_emotions=gold_emotions,
# # # #             gold_spans=gold_spans,
# # # #             pred_emotions=pred_emotions,
# # # #             pred_spans=pred_spans,
# # # #             frame_step=args.duration_frame_step,
# # # #             max_time=args.max_seconds,
# # # #         )

# # # #         record: Dict[str, Any] = {
# # # #             "index": i,
# # # #             "rank": rank,
# # # #             "id": metadata.get("id", str(i)),
# # # #             "dataset": metadata.get("dataset", dataset.name),
# # # #             "dataset_name": dataset.name,
# # # #             "sample_type": sample_metrics["sample_type"],
# # # #             "gold_emotions": gold_emotions,
# # # #             "pred_emotions": pred_emotions,
# # # #             "gold_spans": gold_spans,
# # # #             "pred_spans": pred_spans,
# # # #             "matched_segment_pairs": sample_metrics["matched_segment_pairs"],
# # # #             "duration_precision": sample_metrics["duration_precision"],
# # # #             "duration_recall": sample_metrics["duration_recall"],
# # # #             "duration_f1": sample_metrics["duration_f1"],
# # # #             "span_metrics": sample_metrics["span_metrics"],
# # # #             "timestamp_start_abs_errors": sample_metrics["timestamp_start_abs_errors"],
# # # #             "timestamp_end_abs_errors": sample_metrics["timestamp_end_abs_errors"],
# # # #             "timestamp_span_abs_errors": sample_metrics["timestamp_span_abs_errors"],
# # # #             "timestamp_start_mae_sec": sample_metrics["timestamp_start_mae_sec"],
# # # #             "timestamp_end_mae_sec": sample_metrics["timestamp_end_mae_sec"],
# # # #             "timestamp_span_mae_sec": sample_metrics["timestamp_span_mae_sec"],
# # # #             "prediction": pred_text,
# # # #             "gold_text": metadata.get("gold_text", ""),
# # # #         }

# # # #         if sample_metrics["sample_type"] == "single_span":
# # # #             record["emotion_accuracy"] = bool(sample_metrics["emotion_correct"])
# # # #             record["emotion_hit_accuracy"] = bool(sample_metrics["emotion_hit_correct"])
# # # #         else:
# # # #             record["emotion_segment_precision"] = sample_metrics["emotion_segment_precision"]
# # # #             record["emotion_segment_recall"] = sample_metrics["emotion_segment_recall"]
# # # #             record["emotion_segment_f1"] = sample_metrics["emotion_segment_f1"]

# # # #         if eval_error is not None:
# # # #             record["eval_error"] = eval_error

# # # #         records.append(record)

# # # #     return records


# # # # def summarize_records(
# # # #     dataset_name: str,
# # # #     checkpoint_name: str,
# # # #     checkpoint_path: str,
# # # #     checkpoint_step: Optional[int],
# # # #     records: List[Dict[str, Any]],
# # # #     pred_path: Path,
# # # #     duration_frame_step: float,
# # # #     max_time: float,
# # # # ) -> Dict[str, Any]:
# # # #     single = {
# # # #         "samples": 0,
# # # #         "emotion_correct": 0,
# # # #         "emotion_hit_correct": 0,
# # # #         "duration_tp": 0,
# # # #         "duration_fp": 0,
# # # #         "duration_fn": 0,
# # # #         "span": {
# # # #             f"{tolerance:.2f}": {"correct": 0, "gold": 0, "pred": 0}
# # # #             for tolerance in SPAN_EVAL_TOLERANCES
# # # #         },
# # # #         "start_errors": [],
# # # #         "end_errors": [],
# # # #         "span_errors": [],
# # # #     }
# # # #     multi = {
# # # #         "samples": 0,
# # # #         "emotion_tp": 0,
# # # #         "emotion_gold": 0,
# # # #         "emotion_pred": 0,
# # # #         "duration_tp": 0,
# # # #         "duration_fp": 0,
# # # #         "duration_fn": 0,
# # # #         "span": {
# # # #             f"{tolerance:.2f}": {"correct": 0, "gold": 0, "pred": 0}
# # # #             for tolerance in SPAN_EVAL_TOLERANCES
# # # #         },
# # # #         "start_errors": [],
# # # #         "end_errors": [],
# # # #         "span_errors": [],
# # # #     }

# # # #     eval_errors = 0

# # # #     for item in records:
# # # #         if item.get("eval_error"):
# # # #             eval_errors += 1

# # # #         sample_metrics = evaluation_metrics_for_sample(
# # # #             gold_emotions=item.get("gold_emotions") or [],
# # # #             gold_spans=item.get("gold_spans") or [],
# # # #             pred_emotions=item.get("pred_emotions") or [],
# # # #             pred_spans=item.get("pred_spans") or [],
# # # #             frame_step=duration_frame_step,
# # # #             max_time=max_time,
# # # #         )

# # # #         target = single if sample_metrics["sample_type"] == "single_span" else multi
# # # #         target["samples"] += 1
# # # #         target["duration_tp"] += sample_metrics["duration_tp"]
# # # #         target["duration_fp"] += sample_metrics["duration_fp"]
# # # #         target["duration_fn"] += sample_metrics["duration_fn"]
# # # #         target["start_errors"].extend(sample_metrics["timestamp_start_abs_errors"])
# # # #         target["end_errors"].extend(sample_metrics["timestamp_end_abs_errors"])
# # # #         target["span_errors"].extend(sample_metrics["timestamp_span_abs_errors"])

# # # #         for tolerance_key, counts in sample_metrics["span_metrics"].items():
# # # #             target["span"][tolerance_key]["correct"] += counts["correct"]
# # # #             target["span"][tolerance_key]["gold"] += counts["gold"]
# # # #             target["span"][tolerance_key]["pred"] += counts["pred"]

# # # #         if sample_metrics["sample_type"] == "single_span":
# # # #             single["emotion_correct"] += sample_metrics["emotion_correct"]
# # # #             single["emotion_hit_correct"] += sample_metrics["emotion_hit_correct"]
# # # #         else:
# # # #             multi["emotion_tp"] += sample_metrics["emotion_tp"]
# # # #             multi["emotion_gold"] += sample_metrics["emotion_gold"]
# # # #             multi["emotion_pred"] += sample_metrics["emotion_pred"]

# # # #     summary: Dict[str, Any] = {
# # # #         "checkpoint": checkpoint_name,
# # # #         "checkpoint_path": checkpoint_path,
# # # #         "checkpoint_step": checkpoint_step,
# # # #         "dataset": dataset_name,
# # # #         "num_samples": len(records),
# # # #         "num_successful_generations": len(records) - eval_errors,
# # # #         "eval_errors": eval_errors,
# # # #         "single_span_num_samples": single["samples"],
# # # #         "multi_span_num_samples": multi["samples"],
# # # #         "predictions_path": str(pred_path),
# # # #     }

# # # #     if single["samples"] > 0:
# # # #         summary["single_span_emotion_accuracy"] = (
# # # #             single["emotion_correct"] / single["samples"]
# # # #         )
# # # #         summary["single_span_emotion_hit_accuracy"] = (
# # # #             single["emotion_hit_correct"] / single["samples"]
# # # #         )
# # # #         precision, recall, f1 = precision_recall_f1_from_counts(
# # # #             single["duration_tp"],
# # # #             single["duration_fp"],
# # # #             single["duration_fn"],
# # # #         )
# # # #         summary["single_span_duration_precision"] = precision
# # # #         summary["single_span_duration_recall"] = recall
# # # #         summary["single_span_duration_f1"] = f1

# # # #         for tolerance_key, counts in single["span"].items():
# # # #             precision, recall, f1 = precision_recall_f1_from_counts(
# # # #                 counts["correct"],
# # # #                 counts["pred"] - counts["correct"],
# # # #                 counts["gold"] - counts["correct"],
# # # #             )
# # # #             summary[f"single_span_span_precision_at_{tolerance_key}"] = precision
# # # #             summary[f"single_span_span_recall_at_{tolerance_key}"] = recall
# # # #             summary[f"single_span_span_f1_at_{tolerance_key}"] = f1

# # # #         summary["single_span_timestamp_start_mae_sec"] = mean_or_none(single["start_errors"])
# # # #         summary["single_span_timestamp_end_mae_sec"] = mean_or_none(single["end_errors"])
# # # #         summary["single_span_timestamp_span_mae_sec"] = mean_or_none(single["span_errors"])

# # # #     if multi["samples"] > 0:
# # # #         precision, recall, f1 = precision_recall_f1_from_counts(
# # # #             multi["emotion_tp"],
# # # #             multi["emotion_pred"] - multi["emotion_tp"],
# # # #             multi["emotion_gold"] - multi["emotion_tp"],
# # # #         )
# # # #         summary["multi_span_emotion_segment_precision"] = precision
# # # #         summary["multi_span_emotion_segment_recall"] = recall
# # # #         summary["multi_span_emotion_segment_f1"] = f1

# # # #         precision, recall, f1 = precision_recall_f1_from_counts(
# # # #             multi["duration_tp"],
# # # #             multi["duration_fp"],
# # # #             multi["duration_fn"],
# # # #         )
# # # #         summary["multi_span_duration_precision"] = precision
# # # #         summary["multi_span_duration_recall"] = recall
# # # #         summary["multi_span_duration_f1"] = f1

# # # #         for tolerance_key, counts in multi["span"].items():
# # # #             precision, recall, f1 = precision_recall_f1_from_counts(
# # # #                 counts["correct"],
# # # #                 counts["pred"] - counts["correct"],
# # # #                 counts["gold"] - counts["correct"],
# # # #             )
# # # #             summary[f"multi_span_span_precision_at_{tolerance_key}"] = precision
# # # #             summary[f"multi_span_span_recall_at_{tolerance_key}"] = recall
# # # #             summary[f"multi_span_span_f1_at_{tolerance_key}"] = f1

# # # #         summary["multi_span_timestamp_start_mae_sec"] = mean_or_none(multi["start_errors"])
# # # #         summary["multi_span_timestamp_end_mae_sec"] = mean_or_none(multi["end_errors"])
# # # #         summary["multi_span_timestamp_span_mae_sec"] = mean_or_none(multi["span_errors"])

# # # #     return summary


# # # # def evaluate_checkpoint(
# # # #     checkpoint: str,
# # # #     checkpoint_index: int,
# # # #     datasets: List[AudioJsonlEvalDataset],
# # # #     args: argparse.Namespace,
# # # # ) -> List[Dict[str, Any]]:
# # # #     rank = get_rank()
# # # #     world_size = get_world_size()
# # # #     ckpt_name = checkpoint_display_name(checkpoint, checkpoint_index)
# # # #     ckpt_step = parse_checkpoint_step(checkpoint)

# # # #     if rank == 0:
# # # #         print("\n" + "=" * 100)
# # # #         print(f"Evaluating checkpoint {checkpoint_index + 1}: {checkpoint}")
# # # #         print(f"checkpoint_name={ckpt_name}; checkpoint_step={ckpt_step}; world_size={world_size}")
# # # #         print("=" * 100)

# # # #     processor = prepare_processor(checkpoint, args.model_id, args.max_seconds, args.timestamp_step)
# # # #     model = load_model_for_checkpoint(
# # # #         checkpoint=checkpoint,
# # # #         model_id=args.model_id,
# # # #         processor=processor,
# # # #         use_4bit=args.use_4bit,
# # # #         bf16=args.bf16,
# # # #     )
# # # #     prompt_builder = QwenAudioPromptBuilder(processor)

# # # #     ckpt_out_dir = Path(args.output_dir) / ckpt_name
# # # #     pred_dir = ckpt_out_dir / "predictions"
# # # #     summary_dir = ckpt_out_dir / "summaries"
# # # #     if rank == 0:
# # # #         pred_dir.mkdir(parents=True, exist_ok=True)
# # # #         summary_dir.mkdir(parents=True, exist_ok=True)

# # # #     distributed_barrier()

# # # #     all_summaries: List[Dict[str, Any]] = []

# # # #     for dataset in datasets:
# # # #         if rank == 0:
# # # #             print("\n" + "#" * 80)
# # # #             print(f"Evaluating dataset: {dataset.name} ({len(dataset)} loaded samples)")
# # # #             print("#" * 80)

# # # #         local_records = evaluate_one_dataset_local_shard(
# # # #             model=model,
# # # #             processor=processor,
# # # #             prompt_builder=prompt_builder,
# # # #             dataset=dataset,
# # # #             args=args,
# # # #             rank=rank,
# # # #             world_size=world_size,
# # # #         )
# # # #         gathered = gather_object_from_all_ranks(local_records)

# # # #         if rank != 0:
# # # #             continue

# # # #         records: List[Dict[str, Any]] = []
# # # #         for shard in gathered:
# # # #             if shard:
# # # #                 records.extend(shard)
# # # #         records.sort(key=lambda item: item.get("index", -1))

# # # #         safe_dataset = safe_name_for_file(dataset.name)
# # # #         pred_path = pred_dir / f"{safe_dataset}.jsonl"
# # # #         with pred_path.open("w", encoding="utf-8") as f:
# # # #             for item in records:
# # # #                 f.write(json.dumps(item, ensure_ascii=False) + "\n")

# # # #         for item in records[: args.print_first]:
# # # #             if item.get("eval_error"):
# # # #                 print(f"[{dataset.name}] sample {item.get('index')}: ERROR {item.get('eval_error')}")
# # # #                 continue
# # # #             print("\n" + "-" * 80)
# # # #             print(f"[{dataset.name}] sample {item['index']}: {item['id']} (rank {item['rank']})")
# # # #             print("GOLD EMOTIONS:", item.get("gold_emotions"))
# # # #             print("PRED EMOTIONS:", item.get("pred_emotions"))
# # # #             print("GOLD SPANS:", item.get("gold_spans"))
# # # #             print("PRED SPANS:", item.get("pred_spans"))
# # # #             print("SAMPLE TYPE:", item.get("sample_type"))
# # # #             print("DURATION F1:", item.get("duration_f1"))
# # # #             print("SPAN METRICS:", item.get("span_metrics"))
# # # #             print("TIMESTAMP SPAN MAE:", item.get("timestamp_span_mae_sec"))
# # # #             print("PRED TEXT:", item.get("prediction"))
# # # #             print("GOLD TEXT:", item.get("gold_text"))

# # # #         summary = summarize_records(
# # # #             dataset_name=dataset.name,
# # # #             checkpoint_name=ckpt_name,
# # # #             checkpoint_path=str(checkpoint),
# # # #             checkpoint_step=ckpt_step,
# # # #             records=records,
# # # #             pred_path=pred_path,
# # # #             duration_frame_step=args.duration_frame_step,
# # # #             max_time=args.max_seconds,
# # # #         )
# # # #         summary_path = summary_dir / f"{safe_dataset}_summary.json"
# # # #         with summary_path.open("w", encoding="utf-8") as f:
# # # #             json.dump(summary, f, indent=2, ensure_ascii=False)

# # # #         print("\nSUMMARY")
# # # #         print(json.dumps(summary, indent=2, ensure_ascii=False))
# # # #         all_summaries.append(summary)

# # # #     if rank == 0:
# # # #         all_path = summary_dir / "all_datasets_summary.json"
# # # #         with all_path.open("w", encoding="utf-8") as f:
# # # #             json.dump(all_summaries, f, indent=2, ensure_ascii=False)

# # # #     del model
# # # #     clear_gpu_cache()
# # # #     distributed_barrier()
# # # #     return all_summaries


# # # # # ============================================================
# # # # # W&B logging
# # # # # ============================================================


# # # # def init_wandb_run(args: argparse.Namespace):
# # # #     """Create one shared W&B run for the entire checkpoint sweep."""
# # # #     if get_rank() != 0 or not args.wandb:
# # # #         return None
# # # #     try:
# # # #         import wandb
# # # #     except Exception as exc:
# # # #         print(f"[WARN] wandb import failed; continuing without W&B: {repr(exc)}")
# # # #         return None

# # # #     run = wandb.init(
# # # #         project=args.wandb_project,
# # # #         entity=args.wandb_entity,
# # # #         group=args.wandb_group,
# # # #         name=args.wandb_run_name,
# # # #         job_type="checkpoint_eval_sweep",
# # # #         config={
# # # #             "model_id": args.model_id,
# # # #             "eval_config": args.eval_config,
# # # #             "max_samples_per_dataset": args.max_samples_per_dataset,
# # # #             "max_new_tokens": args.max_new_tokens,
# # # #             "max_new_tokens_cap": args.max_new_tokens_cap,
# # # #             "duration_frame_step": args.duration_frame_step,
# # # #             "span_tolerance_025": SPAN_TOLERANCE_025,
# # # #             "span_tolerance_050": SPAN_TOLERANCE_050,
# # # #             "span_tolerance_max_fraction": SPAN_TOLERANCE_MAX_FRACTION,
# # # #             "span_tolerance_min_sec": SPAN_TOLERANCE_MIN_SEC,
# # # #             "sr": args.sr,
# # # #             "max_seconds": args.max_seconds,
# # # #             "timestamp_step": args.timestamp_step,
# # # #             "bf16": args.bf16,
# # # #             "use_4bit": args.use_4bit,
# # # #         },
# # # #     )

# # # #     # Keep W&B's internal _step monotonic while exposing the actual training
# # # #     # checkpoint step as the x-axis for every dataset metric.
# # # #     run.define_metric("checkpoint/train_step")
# # # #     run.define_metric("*", step_metric="checkpoint/train_step")
# # # #     return run


# # # # def log_summaries_to_wandb(
# # # #     wandb_run: Any,
# # # #     summaries: List[Dict[str, Any]],
# # # #     checkpoint: str,
# # # #     checkpoint_index: int,
# # # # ) -> None:
# # # #     if get_rank() != 0 or wandb_run is None:
# # # #         return

# # # #     checkpoint_step = parse_checkpoint_step(checkpoint)
# # # #     train_step = checkpoint_step if checkpoint_step is not None else checkpoint_index

# # # #     log_data: Dict[str, Any] = {
# # # #         "checkpoint/index": checkpoint_index,
# # # #         "checkpoint/train_step": train_step,
# # # #     }

# # # #     metric_keys = [
# # # #         "num_samples",
# # # #         "num_successful_generations",
# # # #         "eval_errors",
# # # #         "single_span_num_samples",
# # # #         "multi_span_num_samples",
# # # #         "single_span_emotion_accuracy",
# # # #         "single_span_emotion_hit_accuracy",
# # # #         "single_span_duration_precision",
# # # #         "single_span_duration_recall",
# # # #         "single_span_duration_f1",
# # # #         "single_span_span_precision_at_0.25",
# # # #         "single_span_span_recall_at_0.25",
# # # #         "single_span_span_f1_at_0.25",
# # # #         "single_span_span_precision_at_0.50",
# # # #         "single_span_span_recall_at_0.50",
# # # #         "single_span_span_f1_at_0.50",
# # # #         "single_span_timestamp_start_mae_sec",
# # # #         "single_span_timestamp_end_mae_sec",
# # # #         "single_span_timestamp_span_mae_sec",
# # # #         "multi_span_emotion_segment_precision",
# # # #         "multi_span_emotion_segment_recall",
# # # #         "multi_span_emotion_segment_f1",
# # # #         "multi_span_duration_precision",
# # # #         "multi_span_duration_recall",
# # # #         "multi_span_duration_f1",
# # # #         "multi_span_span_precision_at_0.25",
# # # #         "multi_span_span_recall_at_0.25",
# # # #         "multi_span_span_f1_at_0.25",
# # # #         "multi_span_span_precision_at_0.50",
# # # #         "multi_span_span_recall_at_0.50",
# # # #         "multi_span_span_f1_at_0.50",
# # # #         "multi_span_timestamp_start_mae_sec",
# # # #         "multi_span_timestamp_end_mae_sec",
# # # #         "multi_span_timestamp_span_mae_sec",
# # # #     ]

# # # #     for summary in summaries:
# # # #         prefix = summary["dataset"]
# # # #         for key in metric_keys:
# # # #             value = summary.get(key)
# # # #             if value is not None:
# # # #                 log_data[f"{prefix}/{key}"] = value

# # # #     if log_data:
# # # #         wandb_run.log(log_data)


# # # # # ============================================================
# # # # # CLI
# # # # # ============================================================


# # # # def parse_checkpoint_list(values: Optional[List[str]]) -> List[str]:
# # # #     if values:
# # # #         out: List[str] = []
# # # #         for value in values:
# # # #             out.extend([part.strip() for part in value.split(",") if part.strip()])
# # # #         return out
# # # #     env_value = os.environ.get("CHECKPOINTS", "")
# # # #     return [part.strip() for part in env_value.split(",") if part.strip()]


# # # # def build_arg_parser() -> argparse.ArgumentParser:
# # # #     work = Path(os.environ.get("WORK", ".")).expanduser()
# # # #     parser = argparse.ArgumentParser(description="Standalone Qwen2-Audio JSONL checkpoint evaluation.")
# # # #     parser.add_argument("--model_id", default=os.environ.get("MODEL_ID", "Qwen/Qwen2-Audio-7B-Instruct"))
# # # #     parser.add_argument("--checkpoints", nargs="*", default=None, help="Checkpoint/adapter dirs, HF model ids, or 'base'. Can also use CHECKPOINTS env comma-list.")
# # # #     parser.add_argument("--eval_config", default=os.environ.get("EVAL_CONFIG", str(work / "code" / "emote" / "eval_datasets.json")))
# # # #     parser.add_argument("--output_dir", default=os.environ.get("EVAL_OUTPUT_DIR", str(work / "checkpoint_eval_outputs")))
# # # #     parser.add_argument("--cache_eval_audio_dir", default=os.environ.get("CACHE_EVAL_AUDIO_DIR", str(work / "cached_eval_audio")))

# # # #     parser.add_argument("--sr", type=int, default=env_int("SR", 16000))
# # # #     parser.add_argument("--max_seconds", type=float, default=env_float("MAX_SECONDS", 30.0))
# # # #     parser.add_argument("--timestamp_step", type=float, default=env_float("TIMESTAMP_STEP", 0.25))
# # # #     parser.add_argument("--duration_frame_step", type=float, default=env_float("DURATION_FRAME_STEP", 0.25))
# # # #     parser.add_argument("--max_samples_per_dataset", type=int, default=env_optional_int("EVAL_MAX_SAMPLES_PER_DATASET", None))
# # # #     # max_samples_per_dataset = None
# # # #     parser.add_argument("--skip_bad_eval_samples", action=argparse.BooleanOptionalAction, default=env_bool("SKIP_BAD_EVAL_SAMPLES", True))

# # # #     parser.add_argument("--max_new_tokens", type=int, default=env_int("EVAL_MAX_NEW_TOKENS", 120))
# # # #     parser.add_argument("--max_new_tokens_cap", type=int, default=env_int("EVAL_MAX_NEW_TOKENS_CAP", 512))
# # # #     parser.add_argument("--auto_scale_max_new_tokens_for_concat", action=argparse.BooleanOptionalAction, default=env_bool("AUTO_SCALE_MAX_NEW_TOKENS_FOR_CONCAT", True))
# # # #     parser.add_argument("--gen_tokens_per_target_segment", type=int, default=env_int("GEN_TOKENS_PER_TARGET_SEGMENT", 90))
# # # #     parser.add_argument("--print_first", type=int, default=env_int("EVAL_PRINT_FIRST", 3))
# # # #     parser.add_argument("--empty_cache_during_eval", action=argparse.BooleanOptionalAction, default=env_bool("EMPTY_CACHE_DURING_EVAL", True))


# # # #     parser.add_argument("--bf16", action=argparse.BooleanOptionalAction, default=env_bool("BF16", True))
# # # #     parser.add_argument("--use_4bit", action=argparse.BooleanOptionalAction, default=env_bool("USE_4BIT", False))

# # # #     parser.add_argument("--wandb", action=argparse.BooleanOptionalAction, default=env_bool("WANDB", True))
# # # #     parser.add_argument("--wandb_project", default=os.environ.get("WANDB_PROJECT", "qwen2_audio_sft_lumi"))
# # # #     parser.add_argument("--wandb_entity", default=os.environ.get("WANDB_ENTITY"))
# # # #     parser.add_argument("--wandb_group", default=os.environ.get("WANDB_GROUP", "checkpoint_eval"))
# # # #     parser.add_argument("--wandb_run_name", default=os.environ.get("WANDB_RUN_NAME", "checkpoint_eval"))
# # # #     return parser


# # # # def main() -> None:
# # # #     init_distributed_if_needed()
# # # #     parser = build_arg_parser()
# # # #     args = parser.parse_args()
# # # #     checkpoints = [
# # # #         "/scratch/project_465002706/abdelram/checkpoints/timestamp_emotion_vanilla_/checkpoint-22000",
# # # # "/scratch/project_465002706/abdelram/checkpoints/timestamp_emotion_vanilla_/best_checkpoint",
# # # # "/scratch/project_465002706/abdelram/checkpoints/timestamp_emotion_vanilla_triple/checkpoint-18000",
# # # # "/scratch/project_465002706/abdelram/checkpoints/timestamp_emotion_vanilla_triple/best_checkpoint",
# # # # "/scratch/project_465002706/abdelram/checkpoints/lora-multiple-triple-final/checkpoint-11000",
# # # # "/scratch/project_465002706/abdelram/checkpoints/lora-multiple-triple-final/best_checkpoint",
# # # # "/scratch/project_465002706/abdelram/checkpoints/lora-projector-multiple-triple-new-final/checkpoint-11000",
# # # # "/scratch/project_465002706/abdelram/checkpoints/lora-projector-multiple-triple-new-final/best_checkpoint",
# # # #   ]
# # # #     if not checkpoints:
# # # #         raise SystemExit("No checkpoints provided. Pass --checkpoints ... or set CHECKPOINTS=/path/ckpt1,/path/ckpt2")

# # # #     rank = get_rank()
# # # #     if rank == 0:
# # # #         Path(args.output_dir).mkdir(parents=True, exist_ok=True)
# # # #         Path(args.cache_eval_audio_dir).mkdir(parents=True, exist_ok=True)
# # # #         print("=" * 100)
# # # #         print("Standalone checkpoint evaluation")
# # # #         print("=" * 100)
# # # #         print(f"MODEL_ID: {args.model_id}")
# # # #         print(f"CHECKPOINTS: {checkpoints}")
# # # #         print(f"EVAL_CONFIG: {args.eval_config}")
# # # #         print(f"OUTPUT_DIR: {args.output_dir}")
# # # #         print(f"CACHE_EVAL_AUDIO_DIR: {args.cache_eval_audio_dir}")
# # # #         print(f"MAX_SAMPLES_PER_DATASET: {args.max_samples_per_dataset}")
# # # #         print(f"WANDB: {args.wandb}; project={args.wandb_project}; group={args.wandb_group}")
# # # #         print(f"torch.cuda.is_available(): {torch.cuda.is_available()}")
# # # #         print(f"torch.cuda.device_count(): {torch.cuda.device_count()}")
# # # #         print(f"rank/world_size: {rank}/{get_world_size()}")
# # # #         print("=" * 100)

# # # #     datasets = load_eval_datasets(
# # # #         config_path=args.eval_config,
# # # #         sr=args.sr,
# # # #         max_seconds=args.max_seconds,
# # # #         timestamp_step=args.timestamp_step,
# # # #         cache_dir=args.cache_eval_audio_dir,
# # # #         max_samples_per_dataset=args.max_samples_per_dataset,
# # # #         skip_bad_samples=args.skip_bad_eval_samples,
# # # #     )
# # # #     if not datasets:
# # # #         raise SystemExit("No valid eval datasets were loaded.")

# # # #     all_checkpoint_summaries: Dict[str, List[Dict[str, Any]]] = {}
# # # #     wandb_run = init_wandb_run(args)

# # # #     for checkpoint_index, checkpoint in enumerate(checkpoints):
# # # #         summaries = evaluate_checkpoint(checkpoint, checkpoint_index, datasets, args)
# # # #         if rank == 0:
# # # #             log_summaries_to_wandb(
# # # #                 wandb_run,
# # # #                 summaries,
# # # #                 checkpoint,
# # # #                 checkpoint_index,
# # # #             )
# # # #             all_checkpoint_summaries[
# # # #                 checkpoint_display_name(checkpoint, checkpoint_index)
# # # #             ] = summaries

# # # #     if rank == 0 and wandb_run is not None:
# # # #         wandb_run.finish()

# # # #     if rank == 0:
# # # #         aggregate_path = Path(args.output_dir) / "all_checkpoint_summaries.json"
# # # #         with aggregate_path.open("w", encoding="utf-8") as f:
# # # #             json.dump(all_checkpoint_summaries, f, indent=2, ensure_ascii=False)
# # # #         print(f"\nSaved aggregate checkpoint summaries to: {aggregate_path}")

# # # #     distributed_barrier()


# # # # if __name__ == "__main__":
# # # #     main()


# # # #!/usr/bin/env python3
# # # """Standalone generation evaluation for Qwen2-Audio checkpoints.

# # # What this does:
# # # - Loads one or more checkpoints/adapters.
# # # - Runs the same JSONL audio eval logic used in the training callback.
# # # - Logs all checkpoint metrics to one shared W&B run.
# # # - Saves predictions and summaries to disk.

# # # Typical usage:
# # #   python evaluate_checkpoints.py \
# # #     --model_id Qwen/Qwen2-Audio-7B-Instruct \
# # #     --checkpoints /path/checkpoint-1000 /path/checkpoint-2000 /path/best_checkpoint \
# # #     --eval_config /path/eval_datasets.json \
# # #     --output_dir /path/offline_eval \
# # #     --wandb_project qwen2_audio_sft_lumi \
# # #     --wandb_group sft_eval_sweep

# # # You can also use env vars:
# # #   CHECKPOINTS=/path/checkpoint-1000,/path/checkpoint-2000 \
# # #   EVAL_CONFIG=/path/eval_datasets.json \
# # #   python evaluate_checkpoints.py
# # # """

# # # import argparse
# # # import json
# # # import os
# # # import re
# # # import subprocess
# # # from collections import defaultdict
# # # from pathlib import Path
# # # from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

# # # import librosa
# # # import numpy as np
# # # import torch
# # # from torch.utils.data import Dataset
# # # from transformers import AutoProcessor, BitsAndBytesConfig, Qwen2AudioForConditionalGeneration

# # # try:
# # #     from peft import PeftModel
# # # except Exception:  # pragma: no cover - handled at runtime with a clearer error
# # #     PeftModel = None


# # # # ============================================================
# # # # Small config helpers
# # # # ============================================================


# # # def env_bool(name: str, default: bool) -> bool:
# # #     value = os.environ.get(name)
# # #     if value is None:
# # #         return default
# # #     return str(value).strip().lower() in {"1", "true", "yes", "y", "on"}


# # # def env_int(name: str, default: int) -> int:
# # #     value = os.environ.get(name)
# # #     if value is None or str(value).strip() == "":
# # #         return default
# # #     return int(value)


# # # def env_float(name: str, default: float) -> float:
# # #     value = os.environ.get(name)
# # #     if value is None or str(value).strip() == "":
# # #         return default
# # #     return float(value)


# # # def env_optional_int(name: str, default: Optional[int] = None) -> Optional[int]:
# # #     value = os.environ.get(name)
# # #     if value is None or str(value).strip().lower() in {"", "none", "null"}:
# # #         return default
# # #     return int(value)


# # # # ============================================================
# # # # Evaluation metric configuration
# # # # ============================================================

# # # DURATION_FRAME_STEP = env_float("DURATION_FRAME_STEP", 0.25)
# # # SPAN_TOLERANCE_025 = env_float("SPAN_TOLERANCE_025", 0.25)
# # # SPAN_TOLERANCE_050 = env_float("SPAN_TOLERANCE_050", 0.50)
# # # SPAN_TOLERANCE_MAX_FRACTION = env_float("SPAN_TOLERANCE_MAX_FRACTION", 0.25)
# # # SPAN_TOLERANCE_MIN_SEC = env_float("SPAN_TOLERANCE_MIN_SEC", 0.25)
# # # SPAN_EVAL_TOLERANCES = (SPAN_TOLERANCE_025, SPAN_TOLERANCE_050)


# # # # ============================================================
# # # # Emotion helpers
# # # # ============================================================


# # # EMOTION_MAP = {
# # #     "neu": "neutral",
# # #     "fru": "frustration",
# # #     "ang": "anger",
# # #     "sad": "sadness",
# # #     "hap": "happiness",
# # #     "exc": "excitement",
# # #     "sur": "surprise",
# # #     "fea": "fear",
# # #     "dis": "disgust",
# # #     "oth": "other",
# # #     "xxx": "unknown",
# # #     "1": "happiness",
# # #     "2": "sadness",
# # #     "3": "neutral",
# # #     "4": "anger",
# # #     "5": "surprise",
# # #     "6": "disgust",
# # #     "7": "fear",
# # #     "neutral": "neutral",
# # #     "frustration": "anger",
# # #     "anger": "anger",
# # #     "angry": "anger",
# # #     "sadness": "sadness",
# # #     "sad": "sadness",
# # #     "happiness": "happiness",
# # #     "happy": "happiness",
# # #     "joy": "happiness",
# # #     "excitement": "happiness",
# # #     "surprise": "surprise",
# # #     "fear": "fear",
# # #     "disgust": "disgust",
# # #     "other": "other",
# # #     "unknown": "unknown",
# # # }


# # # def normalize_emotion_label(label: Any) -> str:
# # #     if label is None:
# # #         return "unknown"
# # #     key = str(label).strip().lower().strip(".")
# # #     return EMOTION_MAP.get(key, key)


# # # def extract_emotions_from_text(text: str) -> List[str]:
# # #     if not text:
# # #         return []
# # #     matches = re.findall(r"\[emotion\]\s*([A-Za-z0-9_+-]+)", text, flags=re.IGNORECASE)
# # #     return [normalize_emotion_label(m) for m in matches]


# # # def extract_emotion_from_text(text: str) -> str:
# # #     emotions = extract_emotions_from_text(text)
# # #     return emotions[-1] if emotions else "unknown"


# # # def normalize_emotions_in_text(text: str) -> str:
# # #     if not text:
# # #         return text

# # #     def repl(match: re.Match) -> str:
# # #         return f"[emotion] {normalize_emotion_label(match.group(1))}"

# # #     return re.sub(r"\[emotion\]\s*([A-Za-z0-9_+-]+)", repl, text, flags=re.IGNORECASE)


# # # def precision_recall_f1_from_counts(tp: float, fp: float, fn: float) -> Tuple[float, float, float]:
# # #     tp = float(tp)
# # #     fp = float(fp)
# # #     fn = float(fn)
# # #     precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
# # #     recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
# # #     f1 = (
# # #         2.0 * precision * recall / (precision + recall)
# # #         if (precision + recall) > 0
# # #         else 0.0
# # #     )
# # #     return precision, recall, f1


# # # # ============================================================
# # # # Timestamp helpers
# # # # ============================================================


# # # def make_timestamp_tokens(max_time: float = 30.0, step: float = 0.25) -> List[str]:
# # #     return [f"<|{i * step:.2f}|>" for i in range(int(max_time / step) + 1)]


# # # def quantize_timestamps(text: str, max_time: float = 30.0, step: float = 0.25) -> str:
# # #     if not text:
# # #         return text

# # #     def repl(match: re.Match) -> str:
# # #         t = float(match.group(1))
# # #         t = max(0.0, min(t, max_time))
# # #         q = round(t / step) * step
# # #         q = max(0.0, min(q, max_time))
# # #         return f"<|{q:.2f}|>"

# # #     return re.sub(r"<\|(\d+(?:\.\d+)?)\|>", repl, text)


# # # def parse_ts_token(token: str) -> Optional[float]:
# # #     match = re.match(r"<\|(\d+(?:\.\d+)?)\|>", token)
# # #     if not match:
# # #         return None
# # #     return float(match.group(1))


# # # def extract_timestamp_spans(text: str) -> List[Tuple[float, float]]:
# # #     """Extract spans from generated/gold text.

# # #     Primary expected format:
# # #       from <|0.00|>s to <|1.25|>s

# # #     Fallback:
# # #       Pair consecutive timestamp tokens in order.
# # #     """
# # #     if not text:
# # #         return []

# # #     spans: List[Tuple[float, float]] = []
# # #     pattern = re.compile(
# # #         r"from\s*<\|(\d+(?:\.\d+)?)\|>\s*s?\s*to\s*<\|(\d+(?:\.\d+)?)\|>\s*s?",
# # #         flags=re.IGNORECASE,
# # #     )
# # #     for match in pattern.finditer(text):
# # #         spans.append((float(match.group(1)), float(match.group(2))))

# # #     if spans:
# # #         return spans

# # #     tokens = re.findall(r"<\|\d+(?:\.\d+)?\|>", text)
# # #     values = [parse_ts_token(token) for token in tokens]
# # #     values = [v for v in values if v is not None]
# # #     if len(values) < 2:
# # #         return []

# # #     return [(values[i], values[i + 1]) for i in range(0, len(values) - 1, 2)]


# # # def clean_span(span: Any) -> Optional[Tuple[float, float]]:
# # #     if span is None or len(span) != 2:
# # #         return None
# # #     try:
# # #         start = float(span[0])
# # #         end = float(span[1])
# # #     except Exception:
# # #         return None
# # #     if not np.isfinite(start) or not np.isfinite(end) or end <= start:
# # #         return None
# # #     return start, end


# # # def build_segments(
# # #     emotions: Sequence[str],
# # #     spans: Sequence[Tuple[float, float]],
# # # ) -> List[Dict[str, Any]]:
# # #     """Pair ordered emotion labels and spans without silently dropping extras."""
# # #     emotions = list(emotions or [])
# # #     spans = list(spans or [])
# # #     n = max(len(emotions), len(spans))
# # #     segments: List[Dict[str, Any]] = []
# # #     for index in range(n):
# # #         emotion = (
# # #             normalize_emotion_label(emotions[index])
# # #             if index < len(emotions)
# # #             else "unknown"
# # #         )
# # #         span = clean_span(spans[index]) if index < len(spans) else None
# # #         segments.append({"index": index, "emotion": emotion, "span": span})
# # #     return segments


# # # def span_overlap_and_iou(
# # #     first: Tuple[float, float],
# # #     second: Tuple[float, float],
# # # ) -> Tuple[float, float]:
# # #     overlap = max(0.0, min(first[1], second[1]) - max(first[0], second[0]))
# # #     union = max(first[1], second[1]) - min(first[0], second[0])
# # #     return overlap, overlap / union if union > 0 else 0.0


# # # def effective_span_tolerance(
# # #     gold_span: Tuple[float, float],
# # #     nominal_tolerance: float,
# # # ) -> float:
# # #     duration = max(0.0, gold_span[1] - gold_span[0])
# # #     return min(
# # #         float(nominal_tolerance),
# # #         max(
# # #             float(SPAN_TOLERANCE_MIN_SEC),
# # #             float(SPAN_TOLERANCE_MAX_FRACTION) * duration,
# # #         ),
# # #     )


# # # def match_segments_by_time(
# # #     gold_segments: Sequence[Dict[str, Any]],
# # #     pred_segments: Sequence[Dict[str, Any]],
# # # ) -> List[Tuple[int, int]]:
# # #     """Monotonic one-to-one temporal matching; emotion does not affect matching."""
# # #     gold_entries = sorted(
# # #         [
# # #             (segment["index"], segment["span"])
# # #             for segment in gold_segments
# # #             if segment.get("span") is not None
# # #         ],
# # #         key=lambda item: (item[1][0], item[1][1], item[0]),
# # #     )
# # #     pred_entries = sorted(
# # #         [
# # #             (segment["index"], segment["span"])
# # #             for segment in pred_segments
# # #             if segment.get("span") is not None
# # #         ],
# # #         key=lambda item: (item[1][0], item[1][1], item[0]),
# # #     )

# # #     memo: Dict[Tuple[int, int], Tuple[int, float, Tuple[Tuple[int, int], ...]]] = {}
# # #     largest_tolerance = max(SPAN_EVAL_TOLERANCES)

# # #     def better(first, second):
# # #         if first[0] != second[0]:
# # #             return first if first[0] > second[0] else second
# # #         return first if first[1] >= second[1] else second

# # #     def solve(gold_position: int, pred_position: int):
# # #         key = (gold_position, pred_position)
# # #         if key in memo:
# # #             return memo[key]
# # #         if gold_position >= len(gold_entries) or pred_position >= len(pred_entries):
# # #             memo[key] = (0, 0.0, ())
# # #             return memo[key]

# # #         best = better(
# # #             solve(gold_position + 1, pred_position),
# # #             solve(gold_position, pred_position + 1),
# # #         )

# # #         gold_index, gold_span = gold_entries[gold_position]
# # #         pred_index, pred_span = pred_entries[pred_position]
# # #         overlap, iou = span_overlap_and_iou(gold_span, pred_span)
# # #         start_error = abs(pred_span[0] - gold_span[0])
# # #         end_error = abs(pred_span[1] - gold_span[1])
# # #         allowed_tolerance = effective_span_tolerance(gold_span, largest_tolerance)

# # #         if overlap > 0.0 or (
# # #             start_error <= allowed_tolerance and end_error <= allowed_tolerance
# # #         ):
# # #             next_count, next_score, next_pairs = solve(
# # #                 gold_position + 1,
# # #                 pred_position + 1,
# # #             )
# # #             temporal_score = (
# # #                 2.0 * iou
# # #                 + (1.0 if overlap > 0.0 else 0.0)
# # #                 - 0.001 * (start_error + end_error)
# # #             )
# # #             candidate = (
# # #                 next_count + 1,
# # #                 next_score + temporal_score,
# # #                 ((gold_index, pred_index),) + next_pairs,
# # #             )
# # #             best = better(best, candidate)

# # #         memo[key] = best
# # #         return best

# # #     return list(solve(0, 0)[2])


# # # def frame_label_sets(
# # #     segments: Sequence[Dict[str, Any]],
# # #     frame_step: float,
# # #     max_time: float,
# # #     is_gold: bool,
# # # ) -> Dict[int, set]:
# # #     frame_to_labels: Dict[int, set] = defaultdict(set)
# # #     maximum_frames = int(np.ceil(max_time / frame_step))

# # #     for segment in segments:
# # #         span = segment.get("span")
# # #         if span is None:
# # #             continue
# # #         start = max(0.0, min(float(span[0]), max_time))
# # #         end = max(0.0, min(float(span[1]), max_time))
# # #         if end <= start:
# # #             continue

# # #         emotion = normalize_emotion_label(segment.get("emotion"))
# # #         if emotion == "unknown":
# # #             if is_gold:
# # #                 continue
# # #             emotion = "__invalid_or_missing_emotion__"

# # #         first_frame = max(0, int(np.floor(start / frame_step + 1e-9)))
# # #         end_frame_exclusive = min(
# # #             maximum_frames,
# # #             int(np.ceil(end / frame_step - 1e-9)),
# # #         )
# # #         for frame_index in range(first_frame, end_frame_exclusive):
# # #             frame_to_labels[frame_index].add(emotion)

# # #     return frame_to_labels


# # # def framewise_duration_counts(
# # #     gold_segments: Sequence[Dict[str, Any]],
# # #     pred_segments: Sequence[Dict[str, Any]],
# # #     frame_step: float,
# # #     max_time: float,
# # # ) -> Dict[str, int]:
# # #     gold_frames = frame_label_sets(gold_segments, frame_step, max_time, is_gold=True)
# # #     pred_frames = frame_label_sets(pred_segments, frame_step, max_time, is_gold=False)

# # #     tp = fp = fn = 0
# # #     for frame_index in set(gold_frames) | set(pred_frames):
# # #         gold_labels = gold_frames.get(frame_index, set())
# # #         pred_labels = pred_frames.get(frame_index, set())
# # #         tp += len(gold_labels & pred_labels)
# # #         fp += len(pred_labels - gold_labels)
# # #         fn += len(gold_labels - pred_labels)
# # #     return {"tp": tp, "fp": fp, "fn": fn}


# # # def span_detection_counts(
# # #     gold_segments: Sequence[Dict[str, Any]],
# # #     pred_segments: Sequence[Dict[str, Any]],
# # #     matched_pairs: Sequence[Tuple[int, int]],
# # #     nominal_tolerance: float,
# # #     raw_gold_span_count: int,
# # #     raw_pred_span_count: int,
# # # ) -> Dict[str, int]:
# # #     gold_by_index = {segment["index"]: segment for segment in gold_segments}
# # #     pred_by_index = {segment["index"]: segment for segment in pred_segments}

# # #     correct = 0
# # #     for gold_index, pred_index in matched_pairs:
# # #         gold_span = gold_by_index[gold_index].get("span")
# # #         pred_span = pred_by_index[pred_index].get("span")
# # #         if gold_span is None or pred_span is None:
# # #             continue
# # #         tolerance = effective_span_tolerance(gold_span, nominal_tolerance)
# # #         correct += int(
# # #             abs(pred_span[0] - gold_span[0]) <= tolerance
# # #             and abs(pred_span[1] - gold_span[1]) <= tolerance
# # #         )

# # #     return {
# # #         "correct": int(correct),
# # #         "gold": int(raw_gold_span_count),
# # #         "pred": int(raw_pred_span_count),
# # #     }


# # # def matched_timestamp_errors(
# # #     gold_segments: Sequence[Dict[str, Any]],
# # #     pred_segments: Sequence[Dict[str, Any]],
# # #     matched_pairs: Sequence[Tuple[int, int]],
# # # ) -> Dict[str, List[float]]:
# # #     gold_by_index = {segment["index"]: segment for segment in gold_segments}
# # #     pred_by_index = {segment["index"]: segment for segment in pred_segments}
# # #     start_errors: List[float] = []
# # #     end_errors: List[float] = []
# # #     span_errors: List[float] = []

# # #     for gold_index, pred_index in matched_pairs:
# # #         gold_span = gold_by_index[gold_index].get("span")
# # #         pred_span = pred_by_index[pred_index].get("span")
# # #         if gold_span is None or pred_span is None:
# # #             continue
# # #         start_error = abs(pred_span[0] - gold_span[0])
# # #         end_error = abs(pred_span[1] - gold_span[1])
# # #         start_errors.append(start_error)
# # #         end_errors.append(end_error)
# # #         span_errors.append((start_error + end_error) / 2.0)

# # #     return {"start": start_errors, "end": end_errors, "span": span_errors}


# # # def mean_or_none(values: Sequence[float]) -> Optional[float]:
# # #     return float(np.mean(values)) if values else None


# # # def evaluation_metrics_for_sample(
# # #     gold_emotions: Sequence[str],
# # #     gold_spans: Sequence[Tuple[float, float]],
# # #     pred_emotions: Sequence[str],
# # #     pred_spans: Sequence[Tuple[float, float]],
# # #     frame_step: float,
# # #     max_time: float,
# # # ) -> Dict[str, Any]:
# # #     gold_emotions = [normalize_emotion_label(value) for value in (gold_emotions or [])]
# # #     pred_emotions = [normalize_emotion_label(value) for value in (pred_emotions or [])]
# # #     gold_spans = list(gold_spans or [])
# # #     pred_spans = list(pred_spans or [])

# # #     gold_segments = build_segments(gold_emotions, gold_spans)
# # #     pred_segments = build_segments(pred_emotions, pred_spans)
# # #     matched_pairs = match_segments_by_time(gold_segments, pred_segments)

# # #     duration_counts = framewise_duration_counts(
# # #         gold_segments,
# # #         pred_segments,
# # #         frame_step=frame_step,
# # #         max_time=max_time,
# # #     )
# # #     duration_precision, duration_recall, duration_f1 = precision_recall_f1_from_counts(
# # #         duration_counts["tp"],
# # #         duration_counts["fp"],
# # #         duration_counts["fn"],
# # #     )

# # #     span_metrics: Dict[str, Dict[str, Any]] = {}
# # #     for nominal_tolerance in SPAN_EVAL_TOLERANCES:
# # #         counts = span_detection_counts(
# # #             gold_segments=gold_segments,
# # #             pred_segments=pred_segments,
# # #             matched_pairs=matched_pairs,
# # #             nominal_tolerance=nominal_tolerance,
# # #             raw_gold_span_count=len(gold_spans),
# # #             raw_pred_span_count=len(pred_spans),
# # #         )
# # #         precision, recall, f1 = precision_recall_f1_from_counts(
# # #             counts["correct"],
# # #             counts["pred"] - counts["correct"],
# # #             counts["gold"] - counts["correct"],
# # #         )
# # #         span_metrics[f"{nominal_tolerance:.2f}"] = {
# # #             **counts,
# # #             "precision": precision,
# # #             "recall": recall,
# # #             "f1": f1,
# # #         }

# # #     errors = matched_timestamp_errors(gold_segments, pred_segments, matched_pairs)
# # #     sample_type = "single_span" if len(gold_spans) == 1 else "multi_span"

# # #     metrics: Dict[str, Any] = {
# # #         "sample_type": sample_type,
# # #         "matched_segment_pairs": [list(pair) for pair in matched_pairs],
# # #         "duration_tp": duration_counts["tp"],
# # #         "duration_fp": duration_counts["fp"],
# # #         "duration_fn": duration_counts["fn"],
# # #         "duration_precision": duration_precision,
# # #         "duration_recall": duration_recall,
# # #         "duration_f1": duration_f1,
# # #         "span_metrics": span_metrics,
# # #         "timestamp_start_abs_errors": errors["start"],
# # #         "timestamp_end_abs_errors": errors["end"],
# # #         "timestamp_span_abs_errors": errors["span"],
# # #         "timestamp_start_mae_sec": mean_or_none(errors["start"]),
# # #         "timestamp_end_mae_sec": mean_or_none(errors["end"]),
# # #         "timestamp_span_mae_sec": mean_or_none(errors["span"]),
# # #     }

# # #     if sample_type == "single_span":
# # #         gold_emotion = gold_emotions[0] if gold_emotions else "unknown"
# # #         primary_prediction = pred_emotions[0] if pred_emotions else "unknown"
# # #         metrics["emotion_correct"] = int(primary_prediction == gold_emotion)
# # #         metrics["emotion_hit_correct"] = int(gold_emotion in pred_emotions)
# # #     else:
# # #         gold_by_index = {segment["index"]: segment for segment in gold_segments}
# # #         pred_by_index = {segment["index"]: segment for segment in pred_segments}
# # #         emotion_tp = 0
# # #         for gold_index, pred_index in matched_pairs:
# # #             gold_emotion = gold_by_index[gold_index]["emotion"]
# # #             pred_emotion = pred_by_index[pred_index]["emotion"]
# # #             emotion_tp += int(
# # #                 gold_emotion != "unknown"
# # #                 and pred_emotion == gold_emotion
# # #             )

# # #         emotion_gold = len(gold_segments)
# # #         emotion_pred = len(pred_segments)
# # #         precision, recall, f1 = precision_recall_f1_from_counts(
# # #             emotion_tp,
# # #             emotion_pred - emotion_tp,
# # #             emotion_gold - emotion_tp,
# # #         )
# # #         metrics.update({
# # #             "emotion_tp": emotion_tp,
# # #             "emotion_gold": emotion_gold,
# # #             "emotion_pred": emotion_pred,
# # #             "emotion_segment_precision": precision,
# # #             "emotion_segment_recall": recall,
# # #             "emotion_segment_f1": f1,
# # #         })

# # #     return metrics


# # # # ============================================================
# # # # Record parsing
# # # # ============================================================


# # # def get_target_text(record: Dict[str, Any]) -> str:
# # #     for key in ["final_target_text", "target_text", "pseudo_target", "text"]:
# # #         value = record.get(key)
# # #         if isinstance(value, str) and value.strip():
# # #             return value.strip()

# # #     for event in record.get("events", []):
# # #         if not isinstance(event, dict):
# # #             continue
# # #         for key in ["final_target_text", "target_text", "pseudo_target", "text"]:
# # #             value = event.get(key)
# # #             if isinstance(value, str) and value.strip():
# # #                 return value.strip()

# # #     return ""


# # # def get_gold_spans(record: Dict[str, Any]) -> List[Tuple[float, float]]:
# # #     target = get_target_text(record)
# # #     spans = extract_timestamp_spans(target)
# # #     if spans:
# # #         return spans

# # #     spans = []
# # #     for event in record.get("events", []):
# # #         if not isinstance(event, dict):
# # #             continue
# # #         start = event.get("start", event.get("start_sec"))
# # #         end = event.get("end", event.get("end_sec"))
# # #         if start is None or end is None:
# # #             continue
# # #         try:
# # #             spans.append((float(start), float(end)))
# # #         except Exception:
# # #             continue
# # #     return spans


# # # def get_gold_emotions(record: Dict[str, Any]) -> List[str]:
# # #     target = get_target_text(record)
# # #     emotions = [e for e in extract_emotions_from_text(target) if e != "unknown"]
# # #     if emotions:
# # #         return emotions

# # #     source_emotions = record.get("source_emotions")
# # #     if isinstance(source_emotions, list):
# # #         emotions = [normalize_emotion_label(e) for e in source_emotions]
# # #         emotions = [e for e in emotions if e != "unknown"]
# # #         if emotions:
# # #             return emotions

# # #     if record.get("emotion") is not None:
# # #         emotion = normalize_emotion_label(record.get("emotion"))
# # #         if emotion != "unknown":
# # #             return [emotion]

# # #     emotions = []
# # #     for event in record.get("events", []):
# # #         if isinstance(event, dict) and event.get("emotion") is not None:
# # #             emotion = normalize_emotion_label(event.get("emotion"))
# # #             if emotion != "unknown":
# # #                 emotions.append(emotion)
# # #     return emotions


# # # def keep_eval_sample(record: Dict[str, Any]) -> bool:
# # #     bad_emotions = {"unknown", "xxx", "oth", "other", None}
# # #     gold_emotions = get_gold_emotions(record)
# # #     if not gold_emotions or all(em in bad_emotions for em in gold_emotions):
# # #         return False
# # #     return len(get_gold_spans(record)) > 0


# # # # ============================================================
# # # # Audio helpers and dataset
# # # # ============================================================


# # # def extract_audio(video_path: Path, wav_path: Path, sr: int = 16000) -> Path:
# # #     video_path = Path(video_path)
# # #     wav_path = Path(wav_path)
# # #     wav_path.parent.mkdir(parents=True, exist_ok=True)
# # #     if wav_path.exists():
# # #         return wav_path
# # #     subprocess.run(
# # #         ["ffmpeg", "-y", "-i", str(video_path), "-ac", "1", "-ar", str(sr), str(wav_path)],
# # #         check=True,
# # #     )
# # #     return wav_path


# # # def load_audio(path: Path, sr: int = 16000, max_seconds: float = 30.0) -> np.ndarray:
# # #     audio, _ = librosa.load(path, sr=sr, mono=True)
# # #     audio = audio.astype(np.float32)
# # #     max_len = int(sr * max_seconds)
# # #     return audio[:max_len]


# # # def resolve_media_path(record: Dict[str, Any], audio_root: Path, video_root: Path) -> Tuple[Optional[Path], Optional[str]]:
# # #     audio_root = Path(audio_root)
# # #     video_root = Path(video_root)

# # #     audio_fields = [
# # #         "audio_path_used_for_target",
# # #         "audio_path",
# # #         "trimmed_wav",
# # #         "wide_whisper_audio_path",
# # #         "original_audio_path",
# # #         "source_wav",
# # #     ]
# # #     video_fields = ["video_path", "source_video", "media_path"]

# # #     for key in audio_fields:
# # #         if record.get(key):
# # #             path = Path(record[key])
# # #             return (path if path.is_absolute() else audio_root / path), "audio"

# # #     for key in video_fields:
# # #         if record.get(key):
# # #             path = Path(record[key])
# # #             return (path if path.is_absolute() else video_root / path), "video"

# # #     for event in record.get("events", []):
# # #         if not isinstance(event, dict):
# # #             continue
# # #         for key in audio_fields:
# # #             if event.get(key):
# # #                 path = Path(event[key])
# # #                 return (path if path.is_absolute() else audio_root / path), "audio"
# # #         for key in video_fields:
# # #             if event.get(key):
# # #                 path = Path(event[key])
# # #                 return (path if path.is_absolute() else video_root / path), "video"

# # #     return None, None


# # # class AudioJsonlEvalDataset(Dataset):
# # #     def __init__(
# # #         self,
# # #         name: str,
# # #         jsonl_path: str,
# # #         audio_root: Optional[str] = None,
# # #         video_root: Optional[str] = None,
# # #         sr: int = 16000,
# # #         max_seconds: float = 30.0,
# # #         timestamp_step: float = 0.25,
# # #         cache_dir: str = "./cached_eval_audio",
# # #         max_samples: Optional[int] = None,
# # #         skip_bad_samples: bool = True,
# # #     ):
# # #         self.name = name
# # #         self.jsonl_path = Path(jsonl_path)
# # #         self.audio_root = Path(audio_root) if audio_root else self.jsonl_path.parent
# # #         self.video_root = Path(video_root) if video_root else self.jsonl_path.parent
# # #         self.sr = sr
# # #         self.max_seconds = max_seconds
# # #         self.timestamp_step = timestamp_step
# # #         self.cache_dir = Path(cache_dir)
# # #         self.samples: List[Dict[str, Any]] = []
# # #         self.skip_bad_samples = skip_bad_samples

# # #         skipped = defaultdict(int)
# # #         warned_missing_media = 0

# # #         if not self.jsonl_path.exists():
# # #             print(f"[WARN] [{self.name}] Eval JSONL does not exist: {self.jsonl_path}")
# # #             return

# # #         with self.jsonl_path.open("r", encoding="utf-8") as f:
# # #             for line_idx, line in enumerate(f, start=1):
# # #                 if not line.strip():
# # #                     continue
# # #                 try:
# # #                     record = json.loads(line)
# # #                 except Exception as exc:
# # #                     skipped["bad_json"] += 1
# # #                     print(f"[WARN] [{self.name}] Bad JSON at line {line_idx}: {exc}")
# # #                     if not skip_bad_samples:
# # #                         raise
# # #                     continue

# # #                 try:
# # #                     if not keep_eval_sample(record):
# # #                         skipped["invalid_gold"] += 1
# # #                         continue

# # #                     media_path, media_type = resolve_media_path(record, self.audio_root, self.video_root)
# # #                     if media_path is None:
# # #                         skipped["missing_media_field"] += 1
# # #                         continue

# # #                     media_path = Path(media_path)
# # #                     if not media_path.exists():
# # #                         skipped["missing_media_file"] += 1
# # #                         if warned_missing_media < 10:
# # #                             print(f"[WARN] [{self.name}] Missing eval media file: {media_path}")
# # #                             warned_missing_media += 1
# # #                         continue

# # #                     gold_text = get_target_text(record)
# # #                     if not gold_text:
# # #                         skipped["empty_gold_text"] += 1
# # #                         continue

# # #                     gold_text = normalize_emotions_in_text(gold_text)
# # #                     gold_text = quantize_timestamps(gold_text, max_time=max_seconds, step=timestamp_step)

# # #                     record_for_gold = dict(record)
# # #                     record_for_gold["final_target_text"] = gold_text
# # #                     gold_spans = get_gold_spans(record_for_gold)
# # #                     gold_emotions = get_gold_emotions(record_for_gold)

# # #                     self.samples.append(
# # #                         {
# # #                             "id": record.get("id", media_path.stem),
# # #                             "dataset": record.get("dataset", name),
# # #                             "dataset_name": name,
# # #                             "record": record_for_gold,
# # #                             "media_path": str(media_path),
# # #                             "media_type": media_type,
# # #                             "gold_text": gold_text,
# # #                             "gold_emotions": gold_emotions,
# # #                             "gold_emotion": gold_emotions[-1] if gold_emotions else "unknown",
# # #                             "gold_spans": gold_spans,
# # #                             "num_gold_spans": len(gold_spans),
# # #                         }
# # #                     )

# # #                     if max_samples is not None and len(self.samples) >= max_samples:
# # #                         break
# # #                 except Exception as exc:
# # #                     skipped["other_load_error"] += 1
# # #                     print(f"[WARN] [{self.name}] Skipping eval line {line_idx} due to error: {repr(exc)}")
# # #                     if not skip_bad_samples:
# # #                         raise
# # #                     continue

# # #         print(f"[{self.name}] Loaded {len(self.samples)} eval samples.")
# # #         if skipped:
# # #             print(f"[{self.name}] Skipped eval samples: {dict(skipped)}")

# # #     def __len__(self) -> int:
# # #         return len(self.samples)

# # #     def _get_audio_path(self, sample: Dict[str, Any]) -> Path:
# # #         path = Path(sample["media_path"])
# # #         if sample["media_type"] == "audio":
# # #             return path
# # #         safe_id = str(sample["id"]).replace("/", "_")
# # #         wav_path = self.cache_dir / sample["dataset"] / f"{safe_id}.wav"
# # #         return extract_audio(path, wav_path, sr=self.sr)

# # #     def __getitem__(self, idx: int) -> Dict[str, Any]:
# # #         sample = self.samples[idx]
# # #         audio_path = self._get_audio_path(sample)
# # #         audio = load_audio(audio_path, sr=self.sr, max_seconds=self.max_seconds)
# # #         return {**sample, "audio": audio}


# # # def load_eval_datasets(
# # #     config_path: str,
# # #     sr: int,
# # #     max_seconds: float,
# # #     timestamp_step: float,
# # #     cache_dir: str,
# # #     max_samples_per_dataset: Optional[int],
# # #     skip_bad_samples: bool,
# # # ) -> List[AudioJsonlEvalDataset]:
# # #     path = Path(config_path)
# # #     if not path.exists():
# # #         raise FileNotFoundError(f"Eval config does not exist: {path}")
# # #     with path.open("r", encoding="utf-8") as f:
# # #         dataset_configs = json.load(f)
# # #     if not isinstance(dataset_configs, list):
# # #         raise ValueError(f"Eval config must be a list, got {type(dataset_configs).__name__}")

# # #     datasets: List[AudioJsonlEvalDataset] = []
# # #     for cfg_idx, cfg in enumerate(dataset_configs):
# # #         if not isinstance(cfg, dict) or "name" not in cfg or "jsonl_path" not in cfg:
# # #             print(f"[WARN] Bad eval config item {cfg_idx}; expected name/jsonl_path. Skipping: {cfg}")
# # #             continue
# # #         dataset = AudioJsonlEvalDataset(
# # #             name=cfg["name"],
# # #             jsonl_path=cfg["jsonl_path"],
# # #             audio_root=cfg.get("audio_root"),
# # #             video_root=cfg.get("video_root"),
# # #             sr=sr,
# # #             max_seconds=max_seconds,
# # #             timestamp_step=timestamp_step,
# # #             cache_dir=cache_dir,
# # #             max_samples=max_samples_per_dataset,
# # #             skip_bad_samples=skip_bad_samples,
# # #         )
# # #         if len(dataset) == 0:
# # #             print(f"[WARN] Eval dataset {cfg['name']!r} loaded 0 valid samples; skipping.")
# # #             continue
# # #         datasets.append(dataset)
# # #     return datasets


# # # # ============================================================
# # # # Prompt/generation helpers
# # # # ============================================================


# # # DEFAULT_NON_VANILLA_SYSTEM_PROMPT = (
# # #     "You are an affective audio expert in emotion recognition.\n\n"
# # #     "Guidelines:\n"
# # #     "- Focus only on the audio.\n"
# # #     "- Infer tone and speech before emotion.\n"
# # #     "- Describe tone using audible cues such as pitch, loudness, speaking rate, "
# # #     "pauses, hesitation, tension, shakiness, breathiness, emphasis, sighing, "
# # #     "confidence, uncertainty, or sarcasm when clearly supported.\n"
# # #     "- Use the acoustic evidence to support the emotion label.\n"
# # #     "- Do not invent details that are not supported by the audio.\n"
# # #     "- Use timestamp tokens exactly as provided.\n"
# # #     "- Follow the requested output format exactly."
# # # )

# # # DEFAULT_NON_VANILLA_USER_PROMPT = (
# # #     "Analyze the input audio and generate structured annotation(s) for emotion recognition.\n\n"
# # #     "First determine each speaker segment's vocal tone and delivery from the audio, "
# # #     "then output the final emotion label for that segment.\n\n"
# # #     "For every detected segment, output exactly in this format:\n"
# # #     "[speech] <speakerX>: \"transcript\" from <|0.00|>s to <|0.25|>s, "
# # #     "[tone] tone description, [emotion] emotion label.\n\n"
# # #     "Requirements:\n"
# # #     "- Use valid timestamp tokens such as <|0.00|>, <|0.25|>, <|0.50|>, and so on.\n"
# # #     "- Preserve the temporal order when there is more than one segment.\n"
# # #     "- The emotion label must be the final affective interpretation of the audio."
# # # )

# # # DEFAULT_VANILLA_SYSTEM_PROMPT = (
# # #     "You are an affective audio expert in emotion recognition. "
# # #     "Use only audible evidence and follow the requested output format exactly."
# # # )

# # # DEFAULT_VANILLA_USER_PROMPT = (
# # #     "Identify the emotion and speech time span for each audible segment.\n\n"
# # #     "Output only one line per segment in temporal order, using exactly this format:\n"
# # #     "from <|0.00|>s to <|0.25|>s, [emotion] emotion label.\n\n"
# # #     "Do not output a transcript, tone description, explanation, or any extra text. "
# # #     "Use valid timestamp tokens such as <|0.00|>, <|0.25|>, <|0.50|>, and so on."
# # # )


# # # class QwenAudioPromptBuilder:
# # #     """Build the evaluation prompt selected for the current checkpoint."""

# # #     def __init__(
# # #         self,
# # #         processor: AutoProcessor,
# # #         system_prompt: str,
# # #         user_prompt: str,
# # #         prompt_variant: str,
# # #     ):
# # #         self.processor = processor
# # #         self.system_prompt = system_prompt
# # #         self.user_prompt = user_prompt
# # #         self.prompt_variant = prompt_variant

# # #     def build_prompt_only(self) -> List[Dict[str, Any]]:
# # #         return [
# # #             {"role": "system", "content": [{"type": "text", "text": self.system_prompt}]},
# # #             {
# # #                 "role": "user",
# # #                 "content": [{"type": "audio"}, {"type": "text", "text": self.user_prompt}],
# # #             },
# # #         ]


# # # def select_checkpoint_prompts(
# # #     checkpoint: str,
# # #     args: argparse.Namespace,
# # # ) -> Tuple[str, str, str]:
# # #     """Select prompts from the checkpoint name/path.

# # #     Any checkpoint whose full path contains ``args.vanilla_keyword``
# # #     (case-insensitive) uses the vanilla prompt. All other checkpoints use the
# # #     non-vanilla prompt.
# # #     """
# # #     keyword = str(args.vanilla_keyword).strip().lower()
# # #     is_vanilla = bool(keyword) and keyword in str(checkpoint).lower()

# # #     if is_vanilla:
# # #         return "vanilla", args.vanilla_system_prompt, args.vanilla_user_prompt
# # #     return "non_vanilla", args.non_vanilla_system_prompt, args.non_vanilla_user_prompt


# # # @torch.no_grad()
# # # def generate_prediction(
# # #     model: torch.nn.Module,
# # #     processor: AutoProcessor,
# # #     prompt_builder: QwenAudioPromptBuilder,
# # #     audio: np.ndarray,
# # #     sr: int,
# # #     max_new_tokens: int,
# # # ) -> str:
# # #     text = processor.apply_chat_template(
# # #         prompt_builder.build_prompt_only(),
# # #         add_generation_prompt=True,
# # #         tokenize=False,
# # #     )
# # #     inputs = processor(text=text, audio=[audio], sampling_rate=sr, return_tensors="pt", padding=True)
# # #     device = get_model_device(model)
# # #     inputs = {k: v.to(device) if hasattr(v, "to") else v for k, v in inputs.items()}
# # #     input_len = inputs["input_ids"].shape[1]

# # #     output_ids = model.generate(
# # #         **inputs,
# # #         max_new_tokens=max_new_tokens,
# # #         do_sample=False,
# # #     )
# # #     gen_ids = output_ids[:, input_len:]
# # #     pred = processor.batch_decode(gen_ids, skip_special_tokens=False)[0]
# # #     return pred.strip()


# # # def count_target_segments(text: str) -> int:
# # #     if not text:
# # #         return 1
# # #     return max(
# # #         1,
# # #         len(re.findall(r"\[speech\]", text, flags=re.IGNORECASE)),
# # #         len(re.findall(r"\[emotion\]", text, flags=re.IGNORECASE)),
# # #         len(extract_timestamp_spans(text)),
# # #     )


# # # def scaled_max_new_tokens_for_target(
# # #     base_max_new_tokens: int,
# # #     target_text: str,
# # #     cap: Optional[int],
# # #     auto_scale: bool,
# # #     tokens_per_segment: int,
# # # ) -> int:
# # #     if not auto_scale:
# # #         return int(base_max_new_tokens)
# # #     n_segments = count_target_segments(target_text)
# # #     scaled = max(int(base_max_new_tokens), n_segments * int(tokens_per_segment))
# # #     if cap is not None:
# # #         scaled = min(scaled, int(cap))
# # #     return int(scaled)


# # # # ============================================================
# # # # Single-GPU helpers
# # # # ============================================================


# # # def setup_single_gpu(gpu_id: int) -> None:
# # #     """Configure one process on one CUDA device.

# # #     Launch this script with plain ``python``. Using torchrun or a multi-process
# # #     Accelerate launch is rejected to prevent duplicate checkpoint evaluation.
# # #     """
# # #     world_size = int(os.environ.get("WORLD_SIZE", "1"))
# # #     if world_size > 1:
# # #         raise RuntimeError(
# # #             "This evaluator is single-GPU only. Run it with `python script.py`, "
# # #             "not `torchrun` or `accelerate launch --num_processes > 1`."
# # #         )

# # #     if torch.cuda.is_available():
# # #         if gpu_id < 0 or gpu_id >= torch.cuda.device_count():
# # #             raise ValueError(
# # #                 f"Invalid --gpu_id={gpu_id}; visible CUDA device count is "
# # #                 f"{torch.cuda.device_count()}."
# # #             )
# # #         torch.cuda.set_device(gpu_id)
# # #         print(f"Using single GPU: cuda:{gpu_id} ({torch.cuda.get_device_name(gpu_id)})")
# # #     else:
# # #         print("[WARN] CUDA is unavailable; evaluation will fall back to CPU.")


# # # def is_distributed() -> bool:
# # #     return False


# # # def distributed_barrier() -> None:
# # #     return None


# # # def get_rank() -> int:
# # #     return 0


# # # def get_world_size() -> int:
# # #     return 1


# # # def get_local_rank() -> int:
# # #     return 0


# # # def gather_object_from_all_ranks(obj: Any) -> List[Any]:
# # #     return [obj]


# # # def get_model_device(model: torch.nn.Module) -> torch.device:
# # #     try:
# # #         return next(model.parameters()).device
# # #     except StopIteration:
# # #         return torch.device("cuda" if torch.cuda.is_available() else "cpu")


# # # def clear_gpu_cache() -> None:
# # #     if torch.cuda.is_available():
# # #         try:
# # #             torch.cuda.empty_cache()
# # #         except Exception as exc:
# # #             print(f"[WARN] torch.cuda.empty_cache failed: {repr(exc)}")


# # # def is_fatal_eval_exception(exc: Exception) -> bool:
# # #     msg = str(exc).lower()
# # #     fatal_terms = ["out of memory", "hip out of memory", "cuda out of memory"]
# # #     return any(term in msg for term in fatal_terms)


# # # # ============================================================
# # # # Model/checkpoint loading
# # # # ============================================================


# # # def safe_name_for_file(name: str) -> str:
# # #     return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(name)).strip("_") or "item"


# # # def parse_checkpoint_step(checkpoint: str) -> Optional[int]:
# # #     text = str(checkpoint)
# # #     patterns = [r"checkpoint[-_](\d+)", r"step[-_](\d+)"]
# # #     for pattern in patterns:
# # #         matches = re.findall(pattern, text, flags=re.IGNORECASE)
# # #         if matches:
# # #             return int(matches[-1])

# # #     checkpoint_path = Path(checkpoint)
# # #     metadata_path = checkpoint_path / "best_checkpoint_metrics.json"
# # #     if metadata_path.exists():
# # #         try:
# # #             with metadata_path.open("r", encoding="utf-8") as f:
# # #                 metadata = json.load(f)
# # #             step = metadata.get("step")
# # #             if step is not None:
# # #                 return int(step)
# # #         except Exception as exc:
# # #             print(
# # #                 f"[WARN] Could not read checkpoint step from {metadata_path}: "
# # #                 f"{repr(exc)}"
# # #             )

# # #     return None


# # # def checkpoint_display_name(checkpoint: str, index: int) -> str:
# # #     lower = str(checkpoint).strip().lower()
# # #     if lower in {"base", "none", "model_id"}:
# # #         return "base_model"
# # #     path = Path(checkpoint)
# # #     if path.exists():
# # #         parent = path.parent.name
# # #         name = path.name
# # #         if name.startswith("checkpoint-") and parent:
# # #             return safe_name_for_file(f"{parent}_{name}")
# # #         return safe_name_for_file(name)
# # #     return safe_name_for_file(f"checkpoint_{index}_{checkpoint}")


# # # def prepare_processor(source: str, model_id: str, max_seconds: float, timestamp_step: float) -> AutoProcessor:
# # #     """Load processor from checkpoint when possible, else from base model.

# # #     Checkpoint-* directories created by Trainer often do not contain processor
# # #     files, so falling back to MODEL_ID and re-adding timestamp tokens is expected.
# # #     """
# # #     source_path = Path(source)
# # #     candidates: List[str] = []
# # #     if source_path.exists():
# # #         candidates.append(str(source_path))
# # #     candidates.append(model_id)

# # #     last_error: Optional[Exception] = None
# # #     processor = None
# # #     for candidate in candidates:
# # #         try:
# # #             processor = AutoProcessor.from_pretrained(candidate)
# # #             print(f"Loaded processor from: {candidate}")
# # #             break
# # #         except Exception as exc:
# # #             last_error = exc
# # #             continue
# # #     if processor is None:
# # #         raise RuntimeError(f"Could not load processor from checkpoint or model_id. Last error: {last_error}")

# # #     timestamp_tokens = make_timestamp_tokens(max_time=max_seconds, step=timestamp_step)
# # #     existing_vocab = processor.tokenizer.get_vocab()
# # #     missing_tokens = [token for token in timestamp_tokens if token not in existing_vocab]
# # #     if missing_tokens:
# # #         processor.tokenizer.add_special_tokens({"additional_special_tokens": timestamp_tokens})
# # #     if processor.tokenizer.pad_token is None:
# # #         processor.tokenizer.pad_token = processor.tokenizer.eos_token
# # #     return processor


# # # def load_model_for_checkpoint(
# # #     checkpoint: str,
# # #     model_id: str,
# # #     processor: AutoProcessor,
# # #     use_4bit: bool,
# # #     bf16: bool,
# # #     gpu_id: int,
# # # ) -> torch.nn.Module:
# # #     checkpoint_lower = str(checkpoint).strip().lower()
# # #     checkpoint_path = Path(checkpoint)

# # #     dtype = torch.bfloat16 if bf16 else torch.float16
# # #     quant_config = None
# # #     if use_4bit:
# # #         quant_config = BitsAndBytesConfig(
# # #             load_in_4bit=True,
# # #             bnb_4bit_quant_type="nf4",
# # #             bnb_4bit_compute_dtype=dtype,
# # #             bnb_4bit_use_double_quant=True,
# # #         )

# # #     device = torch.device(f"cuda:{gpu_id}" if torch.cuda.is_available() else "cpu")

# # #     def load_base() -> torch.nn.Module:
# # #         model = Qwen2AudioForConditionalGeneration.from_pretrained(
# # #             model_id,
# # #             torch_dtype=dtype,
# # #             quantization_config=quant_config,
# # #             device_map={"": gpu_id} if use_4bit and torch.cuda.is_available() else None,
# # #             low_cpu_mem_usage=True,
# # #         )
# # #         model.resize_token_embeddings(len(processor.tokenizer))
# # #         model.config.use_cache = True
# # #         return model

# # #     if checkpoint_lower in {"base", "none", "model_id"}:
# # #         model = load_base()
# # #     elif checkpoint_path.exists() and (checkpoint_path / "adapter_config.json").exists():
# # #         if PeftModel is None:
# # #             raise RuntimeError("This looks like a PEFT adapter checkpoint, but `peft.PeftModel` could not be imported.")
# # #         base_model = load_base()
# # #         model = PeftModel.from_pretrained(base_model, str(checkpoint_path), is_trainable=False)
# # #         model.config.use_cache = True
# # #     elif checkpoint_path.exists():
# # #         # Full HF model directory.
# # #         model = Qwen2AudioForConditionalGeneration.from_pretrained(
# # #             str(checkpoint_path),
# # #             torch_dtype=dtype,
# # #             quantization_config=quant_config,
# # #             device_map={"": gpu_id} if use_4bit and torch.cuda.is_available() else None,
# # #             low_cpu_mem_usage=True,
# # #         )
# # #         if model.get_input_embeddings().weight.shape[0] != len(processor.tokenizer):
# # #             model.resize_token_embeddings(len(processor.tokenizer))
# # #         model.config.use_cache = True
# # #     else:
# # #         # Treat non-existing string as a HF model id.
# # #         model = Qwen2AudioForConditionalGeneration.from_pretrained(
# # #             str(checkpoint),
# # #             torch_dtype=dtype,
# # #             quantization_config=quant_config,
# # #             device_map={"": gpu_id} if use_4bit and torch.cuda.is_available() else None,
# # #             low_cpu_mem_usage=True,
# # #         )
# # #         if model.get_input_embeddings().weight.shape[0] != len(processor.tokenizer):
# # #             model.resize_token_embeddings(len(processor.tokenizer))
# # #         model.config.use_cache = True

# # #     if not use_4bit:
# # #         model.to(device)
# # #     model.eval()
# # #     return model


# # # # ============================================================
# # # # Evaluation
# # # # ============================================================


# # # def eval_metadata_without_audio(
# # #     dataset: AudioJsonlEvalDataset,
# # #     index: int,
# # # ) -> Dict[str, Any]:
# # #     try:
# # #         sample = dataset.samples[index]
# # #         return {
# # #             "id": sample.get("id", str(index)),
# # #             "dataset": sample.get("dataset", dataset.name),
# # #             "gold_text": sample.get("gold_text", ""),
# # #             "gold_emotions": sample.get("gold_emotions") or [],
# # #             "gold_spans": sample.get("gold_spans") or [],
# # #         }
# # #     except Exception:
# # #         return {
# # #             "id": str(index),
# # #             "dataset": dataset.name,
# # #             "gold_text": "",
# # #             "gold_emotions": [],
# # #             "gold_spans": [],
# # #         }


# # # def evaluate_one_dataset_local_shard(
# # #     model: torch.nn.Module,
# # #     processor: AutoProcessor,
# # #     prompt_builder: QwenAudioPromptBuilder,
# # #     dataset: AudioJsonlEvalDataset,
# # #     args: argparse.Namespace,
# # #     rank: int,
# # #     world_size: int,
# # # ) -> List[Dict[str, Any]]:
# # #     records: List[Dict[str, Any]] = []
# # #     n = len(dataset)

# # #     for i in range(rank, n, world_size):
# # #         metadata = eval_metadata_without_audio(dataset, i)
# # #         pred_text = ""
# # #         eval_error = None

# # #         try:
# # #             ex = dataset[i]
# # #             metadata = {
# # #                 "id": ex["id"],
# # #                 "dataset": ex["dataset"],
# # #                 "gold_text": ex["gold_text"],
# # #                 "gold_emotions": ex.get("gold_emotions") or [],
# # #                 "gold_spans": ex.get("gold_spans") or [],
# # #             }
# # #             sample_max_new_tokens = scaled_max_new_tokens_for_target(
# # #                 base_max_new_tokens=args.max_new_tokens,
# # #                 target_text=metadata["gold_text"],
# # #                 cap=args.max_new_tokens_cap,
# # #                 auto_scale=args.auto_scale_max_new_tokens_for_concat,
# # #                 tokens_per_segment=args.gen_tokens_per_target_segment,
# # #             )
# # #             pred_text = generate_prediction(
# # #                 model=model,
# # #                 processor=processor,
# # #                 prompt_builder=prompt_builder,
# # #                 audio=ex["audio"],
# # #                 sr=args.sr,
# # #                 max_new_tokens=sample_max_new_tokens,
# # #             )
# # #         except Exception as exc:
# # #             if is_fatal_eval_exception(exc):
# # #                 raise
# # #             eval_error = repr(exc)
# # #             print(
# # #                 f"[WARN] rank {rank} [{dataset.name}] eval index {i} failed "
# # #                 f"and will count as an empty prediction: {eval_error}"
# # #             )

# # #         if args.empty_cache_during_eval:
# # #             clear_gpu_cache()

# # #         gold_emotions = metadata.get("gold_emotions") or []
# # #         gold_spans = metadata.get("gold_spans") or []
# # #         pred_emotions = extract_emotions_from_text(pred_text)
# # #         pred_spans = extract_timestamp_spans(pred_text)

# # #         sample_metrics = evaluation_metrics_for_sample(
# # #             gold_emotions=gold_emotions,
# # #             gold_spans=gold_spans,
# # #             pred_emotions=pred_emotions,
# # #             pred_spans=pred_spans,
# # #             frame_step=args.duration_frame_step,
# # #             max_time=args.max_seconds,
# # #         )

# # #         record: Dict[str, Any] = {
# # #             "index": i,
# # #             "rank": rank,
# # #             "id": metadata.get("id", str(i)),
# # #             "dataset": metadata.get("dataset", dataset.name),
# # #             "dataset_name": dataset.name,
# # #             "sample_type": sample_metrics["sample_type"],
# # #             "prompt_variant": prompt_builder.prompt_variant,
# # #             "gold_emotions": gold_emotions,
# # #             "pred_emotions": pred_emotions,
# # #             "gold_spans": gold_spans,
# # #             "pred_spans": pred_spans,
# # #             "matched_segment_pairs": sample_metrics["matched_segment_pairs"],
# # #             "duration_precision": sample_metrics["duration_precision"],
# # #             "duration_recall": sample_metrics["duration_recall"],
# # #             "duration_f1": sample_metrics["duration_f1"],
# # #             "span_metrics": sample_metrics["span_metrics"],
# # #             "timestamp_start_abs_errors": sample_metrics["timestamp_start_abs_errors"],
# # #             "timestamp_end_abs_errors": sample_metrics["timestamp_end_abs_errors"],
# # #             "timestamp_span_abs_errors": sample_metrics["timestamp_span_abs_errors"],
# # #             "timestamp_start_mae_sec": sample_metrics["timestamp_start_mae_sec"],
# # #             "timestamp_end_mae_sec": sample_metrics["timestamp_end_mae_sec"],
# # #             "timestamp_span_mae_sec": sample_metrics["timestamp_span_mae_sec"],
# # #             "prediction": pred_text,
# # #             "gold_text": metadata.get("gold_text", ""),
# # #         }

# # #         if sample_metrics["sample_type"] == "single_span":
# # #             record["emotion_accuracy"] = bool(sample_metrics["emotion_correct"])
# # #             record["emotion_hit_accuracy"] = bool(sample_metrics["emotion_hit_correct"])
# # #         else:
# # #             record["emotion_segment_precision"] = sample_metrics["emotion_segment_precision"]
# # #             record["emotion_segment_recall"] = sample_metrics["emotion_segment_recall"]
# # #             record["emotion_segment_f1"] = sample_metrics["emotion_segment_f1"]

# # #         if eval_error is not None:
# # #             record["eval_error"] = eval_error

# # #         records.append(record)

# # #     return records


# # # def summarize_records(
# # #     dataset_name: str,
# # #     checkpoint_name: str,
# # #     checkpoint_path: str,
# # #     checkpoint_step: Optional[int],
# # #     records: List[Dict[str, Any]],
# # #     pred_path: Path,
# # #     duration_frame_step: float,
# # #     max_time: float,
# # #     prompt_variant: str,
# # # ) -> Dict[str, Any]:
# # #     single = {
# # #         "samples": 0,
# # #         "emotion_correct": 0,
# # #         "emotion_hit_correct": 0,
# # #         "duration_tp": 0,
# # #         "duration_fp": 0,
# # #         "duration_fn": 0,
# # #         "span": {
# # #             f"{tolerance:.2f}": {"correct": 0, "gold": 0, "pred": 0}
# # #             for tolerance in SPAN_EVAL_TOLERANCES
# # #         },
# # #         "start_errors": [],
# # #         "end_errors": [],
# # #         "span_errors": [],
# # #     }
# # #     multi = {
# # #         "samples": 0,
# # #         "emotion_tp": 0,
# # #         "emotion_gold": 0,
# # #         "emotion_pred": 0,
# # #         "duration_tp": 0,
# # #         "duration_fp": 0,
# # #         "duration_fn": 0,
# # #         "span": {
# # #             f"{tolerance:.2f}": {"correct": 0, "gold": 0, "pred": 0}
# # #             for tolerance in SPAN_EVAL_TOLERANCES
# # #         },
# # #         "start_errors": [],
# # #         "end_errors": [],
# # #         "span_errors": [],
# # #     }

# # #     eval_errors = 0

# # #     for item in records:
# # #         if item.get("eval_error"):
# # #             eval_errors += 1

# # #         sample_metrics = evaluation_metrics_for_sample(
# # #             gold_emotions=item.get("gold_emotions") or [],
# # #             gold_spans=item.get("gold_spans") or [],
# # #             pred_emotions=item.get("pred_emotions") or [],
# # #             pred_spans=item.get("pred_spans") or [],
# # #             frame_step=duration_frame_step,
# # #             max_time=max_time,
# # #         )

# # #         target = single if sample_metrics["sample_type"] == "single_span" else multi
# # #         target["samples"] += 1
# # #         target["duration_tp"] += sample_metrics["duration_tp"]
# # #         target["duration_fp"] += sample_metrics["duration_fp"]
# # #         target["duration_fn"] += sample_metrics["duration_fn"]
# # #         target["start_errors"].extend(sample_metrics["timestamp_start_abs_errors"])
# # #         target["end_errors"].extend(sample_metrics["timestamp_end_abs_errors"])
# # #         target["span_errors"].extend(sample_metrics["timestamp_span_abs_errors"])

# # #         for tolerance_key, counts in sample_metrics["span_metrics"].items():
# # #             target["span"][tolerance_key]["correct"] += counts["correct"]
# # #             target["span"][tolerance_key]["gold"] += counts["gold"]
# # #             target["span"][tolerance_key]["pred"] += counts["pred"]

# # #         if sample_metrics["sample_type"] == "single_span":
# # #             single["emotion_correct"] += sample_metrics["emotion_correct"]
# # #             single["emotion_hit_correct"] += sample_metrics["emotion_hit_correct"]
# # #         else:
# # #             multi["emotion_tp"] += sample_metrics["emotion_tp"]
# # #             multi["emotion_gold"] += sample_metrics["emotion_gold"]
# # #             multi["emotion_pred"] += sample_metrics["emotion_pred"]

# # #     summary: Dict[str, Any] = {
# # #         "checkpoint": checkpoint_name,
# # #         "checkpoint_path": checkpoint_path,
# # #         "checkpoint_step": checkpoint_step,
# # #         "prompt_variant": prompt_variant,
# # #         "dataset": dataset_name,
# # #         "num_samples": len(records),
# # #         "num_successful_generations": len(records) - eval_errors,
# # #         "eval_errors": eval_errors,
# # #         "single_span_num_samples": single["samples"],
# # #         "multi_span_num_samples": multi["samples"],
# # #         "predictions_path": str(pred_path),
# # #     }

# # #     if single["samples"] > 0:
# # #         summary["single_span_emotion_accuracy"] = (
# # #             single["emotion_correct"] / single["samples"]
# # #         )
# # #         summary["single_span_emotion_hit_accuracy"] = (
# # #             single["emotion_hit_correct"] / single["samples"]
# # #         )
# # #         precision, recall, f1 = precision_recall_f1_from_counts(
# # #             single["duration_tp"],
# # #             single["duration_fp"],
# # #             single["duration_fn"],
# # #         )
# # #         summary["single_span_duration_precision"] = precision
# # #         summary["single_span_duration_recall"] = recall
# # #         summary["single_span_duration_f1"] = f1

# # #         for tolerance_key, counts in single["span"].items():
# # #             precision, recall, f1 = precision_recall_f1_from_counts(
# # #                 counts["correct"],
# # #                 counts["pred"] - counts["correct"],
# # #                 counts["gold"] - counts["correct"],
# # #             )
# # #             summary[f"single_span_span_precision_at_{tolerance_key}"] = precision
# # #             summary[f"single_span_span_recall_at_{tolerance_key}"] = recall
# # #             summary[f"single_span_span_f1_at_{tolerance_key}"] = f1

# # #         summary["single_span_timestamp_start_mae_sec"] = mean_or_none(single["start_errors"])
# # #         summary["single_span_timestamp_end_mae_sec"] = mean_or_none(single["end_errors"])
# # #         summary["single_span_timestamp_span_mae_sec"] = mean_or_none(single["span_errors"])

# # #     if multi["samples"] > 0:
# # #         precision, recall, f1 = precision_recall_f1_from_counts(
# # #             multi["emotion_tp"],
# # #             multi["emotion_pred"] - multi["emotion_tp"],
# # #             multi["emotion_gold"] - multi["emotion_tp"],
# # #         )
# # #         summary["multi_span_emotion_segment_precision"] = precision
# # #         summary["multi_span_emotion_segment_recall"] = recall
# # #         summary["multi_span_emotion_segment_f1"] = f1

# # #         precision, recall, f1 = precision_recall_f1_from_counts(
# # #             multi["duration_tp"],
# # #             multi["duration_fp"],
# # #             multi["duration_fn"],
# # #         )
# # #         summary["multi_span_duration_precision"] = precision
# # #         summary["multi_span_duration_recall"] = recall
# # #         summary["multi_span_duration_f1"] = f1

# # #         for tolerance_key, counts in multi["span"].items():
# # #             precision, recall, f1 = precision_recall_f1_from_counts(
# # #                 counts["correct"],
# # #                 counts["pred"] - counts["correct"],
# # #                 counts["gold"] - counts["correct"],
# # #             )
# # #             summary[f"multi_span_span_precision_at_{tolerance_key}"] = precision
# # #             summary[f"multi_span_span_recall_at_{tolerance_key}"] = recall
# # #             summary[f"multi_span_span_f1_at_{tolerance_key}"] = f1

# # #         summary["multi_span_timestamp_start_mae_sec"] = mean_or_none(multi["start_errors"])
# # #         summary["multi_span_timestamp_end_mae_sec"] = mean_or_none(multi["end_errors"])
# # #         summary["multi_span_timestamp_span_mae_sec"] = mean_or_none(multi["span_errors"])

# # #     return summary


# # # def evaluate_checkpoint(
# # #     checkpoint: str,
# # #     checkpoint_index: int,
# # #     datasets: List[AudioJsonlEvalDataset],
# # #     args: argparse.Namespace,
# # # ) -> List[Dict[str, Any]]:
# # #     rank = get_rank()
# # #     world_size = get_world_size()
# # #     ckpt_name = checkpoint_display_name(checkpoint, checkpoint_index)
# # #     ckpt_step = parse_checkpoint_step(checkpoint)

# # #     if rank == 0:
# # #         print("\n" + "=" * 100)
# # #         print(f"Evaluating checkpoint {checkpoint_index + 1}: {checkpoint}")
# # #         print(f"checkpoint_name={ckpt_name}; checkpoint_step={ckpt_step}; world_size={world_size}")
# # #         print("=" * 100)

# # #     processor = prepare_processor(checkpoint, args.model_id, args.max_seconds, args.timestamp_step)
# # #     model = load_model_for_checkpoint(
# # #         checkpoint=checkpoint,
# # #         model_id=args.model_id,
# # #         processor=processor,
# # #         use_4bit=args.use_4bit,
# # #         bf16=args.bf16,
# # #         gpu_id=args.gpu_id,
# # #     )
# # #     prompt_variant, system_prompt, user_prompt = select_checkpoint_prompts(checkpoint, args)
# # #     prompt_builder = QwenAudioPromptBuilder(
# # #         processor=processor,
# # #         system_prompt=system_prompt,
# # #         user_prompt=user_prompt,
# # #         prompt_variant=prompt_variant,
# # #     )
# # #     if rank == 0:
# # #         print(f"Prompt variant: {prompt_variant} (keyword={args.vanilla_keyword!r})")

# # #     ckpt_out_dir = Path(args.output_dir) / ckpt_name
# # #     pred_dir = ckpt_out_dir / "predictions"
# # #     summary_dir = ckpt_out_dir / "summaries"
# # #     if rank == 0:
# # #         pred_dir.mkdir(parents=True, exist_ok=True)
# # #         summary_dir.mkdir(parents=True, exist_ok=True)

# # #     distributed_barrier()

# # #     all_summaries: List[Dict[str, Any]] = []

# # #     for dataset in datasets:
# # #         if rank == 0:
# # #             print("\n" + "#" * 80)
# # #             print(f"Evaluating dataset: {dataset.name} ({len(dataset)} loaded samples)")
# # #             print("#" * 80)

# # #         local_records = evaluate_one_dataset_local_shard(
# # #             model=model,
# # #             processor=processor,
# # #             prompt_builder=prompt_builder,
# # #             dataset=dataset,
# # #             args=args,
# # #             rank=rank,
# # #             world_size=world_size,
# # #         )
# # #         gathered = gather_object_from_all_ranks(local_records)

# # #         if rank != 0:
# # #             continue

# # #         records: List[Dict[str, Any]] = []
# # #         for shard in gathered:
# # #             if shard:
# # #                 records.extend(shard)
# # #         records.sort(key=lambda item: item.get("index", -1))

# # #         safe_dataset = safe_name_for_file(dataset.name)
# # #         pred_path = pred_dir / f"{safe_dataset}.jsonl"
# # #         with pred_path.open("w", encoding="utf-8") as f:
# # #             for item in records:
# # #                 f.write(json.dumps(item, ensure_ascii=False) + "\n")

# # #         for item in records[: args.print_first]:
# # #             if item.get("eval_error"):
# # #                 print(f"[{dataset.name}] sample {item.get('index')}: ERROR {item.get('eval_error')}")
# # #                 continue
# # #             print("\n" + "-" * 80)
# # #             print(f"[{dataset.name}] sample {item['index']}: {item['id']} (rank {item['rank']})")
# # #             print("GOLD EMOTIONS:", item.get("gold_emotions"))
# # #             print("PRED EMOTIONS:", item.get("pred_emotions"))
# # #             print("GOLD SPANS:", item.get("gold_spans"))
# # #             print("PRED SPANS:", item.get("pred_spans"))
# # #             print("SAMPLE TYPE:", item.get("sample_type"))
# # #             print("DURATION F1:", item.get("duration_f1"))
# # #             print("SPAN METRICS:", item.get("span_metrics"))
# # #             print("TIMESTAMP SPAN MAE:", item.get("timestamp_span_mae_sec"))
# # #             print("PRED TEXT:", item.get("prediction"))
# # #             print("GOLD TEXT:", item.get("gold_text"))

# # #         summary = summarize_records(
# # #             dataset_name=dataset.name,
# # #             checkpoint_name=ckpt_name,
# # #             checkpoint_path=str(checkpoint),
# # #             checkpoint_step=ckpt_step,
# # #             records=records,
# # #             pred_path=pred_path,
# # #             duration_frame_step=args.duration_frame_step,
# # #             max_time=args.max_seconds,
# # #             prompt_variant=prompt_builder.prompt_variant,
# # #         )
# # #         summary_path = summary_dir / f"{safe_dataset}_summary.json"
# # #         with summary_path.open("w", encoding="utf-8") as f:
# # #             json.dump(summary, f, indent=2, ensure_ascii=False)

# # #         print("\nSUMMARY")
# # #         print(json.dumps(summary, indent=2, ensure_ascii=False))
# # #         all_summaries.append(summary)

# # #     if rank == 0:
# # #         all_path = summary_dir / "all_datasets_summary.json"
# # #         with all_path.open("w", encoding="utf-8") as f:
# # #             json.dump(all_summaries, f, indent=2, ensure_ascii=False)

# # #     del model
# # #     clear_gpu_cache()
# # #     distributed_barrier()
# # #     return all_summaries


# # # # ============================================================
# # # # W&B logging
# # # # ============================================================


# # # def init_wandb_run(args: argparse.Namespace):
# # #     """Create one shared W&B run for the entire checkpoint sweep."""
# # #     if get_rank() != 0 or not args.wandb:
# # #         return None
# # #     try:
# # #         import wandb
# # #     except Exception as exc:
# # #         print(f"[WARN] wandb import failed; continuing without W&B: {repr(exc)}")
# # #         return None

# # #     run = wandb.init(
# # #         project=args.wandb_project,
# # #         entity=args.wandb_entity,
# # #         group=args.wandb_group,
# # #         name=args.wandb_run_name,
# # #         job_type="checkpoint_eval_sweep",
# # #         config={
# # #             "model_id": args.model_id,
# # #             "eval_config": args.eval_config,
# # #             "max_samples_per_dataset": args.max_samples_per_dataset,
# # #             "max_new_tokens": args.max_new_tokens,
# # #             "max_new_tokens_cap": args.max_new_tokens_cap,
# # #             "duration_frame_step": args.duration_frame_step,
# # #             "span_tolerance_025": SPAN_TOLERANCE_025,
# # #             "span_tolerance_050": SPAN_TOLERANCE_050,
# # #             "span_tolerance_max_fraction": SPAN_TOLERANCE_MAX_FRACTION,
# # #             "span_tolerance_min_sec": SPAN_TOLERANCE_MIN_SEC,
# # #             "sr": args.sr,
# # #             "max_seconds": args.max_seconds,
# # #             "timestamp_step": args.timestamp_step,
# # #             "bf16": args.bf16,
# # #             "use_4bit": args.use_4bit,
# # #             "gpu_id": args.gpu_id,
# # #             "vanilla_keyword": args.vanilla_keyword,
# # #             "vanilla_system_prompt": args.vanilla_system_prompt,
# # #             "vanilla_user_prompt": args.vanilla_user_prompt,
# # #             "non_vanilla_system_prompt": args.non_vanilla_system_prompt,
# # #             "non_vanilla_user_prompt": args.non_vanilla_user_prompt,
# # #         },
# # #     )

# # #     # Keep W&B's internal _step monotonic while exposing the actual training
# # #     # checkpoint step as the x-axis for every dataset metric.
# # #     run.define_metric("checkpoint/train_step")
# # #     run.define_metric("*", step_metric="checkpoint/train_step")
# # #     return run


# # # def log_summaries_to_wandb(
# # #     wandb_run: Any,
# # #     summaries: List[Dict[str, Any]],
# # #     checkpoint: str,
# # #     checkpoint_index: int,
# # # ) -> None:
# # #     if get_rank() != 0 or wandb_run is None:
# # #         return

# # #     checkpoint_step = parse_checkpoint_step(checkpoint)
# # #     train_step = checkpoint_step if checkpoint_step is not None else checkpoint_index

# # #     log_data: Dict[str, Any] = {
# # #         "checkpoint/index": checkpoint_index,
# # #         "checkpoint/train_step": train_step,
# # #     }

# # #     metric_keys = [
# # #         "num_samples",
# # #         "num_successful_generations",
# # #         "eval_errors",
# # #         "single_span_num_samples",
# # #         "multi_span_num_samples",
# # #         "single_span_emotion_accuracy",
# # #         "single_span_emotion_hit_accuracy",
# # #         "single_span_duration_precision",
# # #         "single_span_duration_recall",
# # #         "single_span_duration_f1",
# # #         "single_span_span_precision_at_0.25",
# # #         "single_span_span_recall_at_0.25",
# # #         "single_span_span_f1_at_0.25",
# # #         "single_span_span_precision_at_0.50",
# # #         "single_span_span_recall_at_0.50",
# # #         "single_span_span_f1_at_0.50",
# # #         "single_span_timestamp_start_mae_sec",
# # #         "single_span_timestamp_end_mae_sec",
# # #         "single_span_timestamp_span_mae_sec",
# # #         "multi_span_emotion_segment_precision",
# # #         "multi_span_emotion_segment_recall",
# # #         "multi_span_emotion_segment_f1",
# # #         "multi_span_duration_precision",
# # #         "multi_span_duration_recall",
# # #         "multi_span_duration_f1",
# # #         "multi_span_span_precision_at_0.25",
# # #         "multi_span_span_recall_at_0.25",
# # #         "multi_span_span_f1_at_0.25",
# # #         "multi_span_span_precision_at_0.50",
# # #         "multi_span_span_recall_at_0.50",
# # #         "multi_span_span_f1_at_0.50",
# # #         "multi_span_timestamp_start_mae_sec",
# # #         "multi_span_timestamp_end_mae_sec",
# # #         "multi_span_timestamp_span_mae_sec",
# # #     ]

# # #     for summary in summaries:
# # #         prefix = summary["dataset"]
# # #         for key in metric_keys:
# # #             value = summary.get(key)
# # #             if value is not None:
# # #                 log_data[f"{prefix}/{key}"] = value

# # #     if log_data:
# # #         wandb_run.log(log_data)


# # # # ============================================================
# # # # CLI
# # # # ============================================================


# # # def parse_checkpoint_list(values: Optional[List[str]]) -> List[str]:
# # #     if values:
# # #         out: List[str] = []
# # #         for value in values:
# # #             out.extend([part.strip() for part in value.split(",") if part.strip()])
# # #         return out
# # #     env_value = os.environ.get("CHECKPOINTS", "")
# # #     return [part.strip() for part in env_value.split(",") if part.strip()]


# # # def build_arg_parser() -> argparse.ArgumentParser:
# # #     work = Path(os.environ.get("WORK", ".")).expanduser()
# # #     parser = argparse.ArgumentParser(description="Standalone Qwen2-Audio JSONL checkpoint evaluation.")
# # #     parser.add_argument("--model_id", default=os.environ.get("MODEL_ID", "Qwen/Qwen2-Audio-7B-Instruct"))
# # #     parser.add_argument("--checkpoints", nargs="*", default=None, help="Checkpoint/adapter dirs, HF model ids, or 'base'. Can also use CHECKPOINTS env comma-list.")
# # #     parser.add_argument("--eval_config", default=os.environ.get("EVAL_CONFIG", str(work / "code" / "emote" / "eval_datasets.json")))
# # #     parser.add_argument("--output_dir", default=os.environ.get("EVAL_OUTPUT_DIR", str(work / "checkpoint_eval_outputs")))
# # #     parser.add_argument("--cache_eval_audio_dir", default=os.environ.get("CACHE_EVAL_AUDIO_DIR", str(work / "cached_eval_audio")))
# # #     parser.add_argument("--gpu_id", type=int, default=env_int("GPU_ID", 0), help="Single visible CUDA device index. With CUDA_VISIBLE_DEVICES set, this is usually 0.")

# # #     parser.add_argument("--sr", type=int, default=env_int("SR", 16000))
# # #     parser.add_argument("--max_seconds", type=float, default=env_float("MAX_SECONDS", 30.0))
# # #     parser.add_argument("--timestamp_step", type=float, default=env_float("TIMESTAMP_STEP", 0.25))
# # #     parser.add_argument("--duration_frame_step", type=float, default=env_float("DURATION_FRAME_STEP", 0.25))
# # #     parser.add_argument("--max_samples_per_dataset", type=int, default=env_optional_int("EVAL_MAX_SAMPLES_PER_DATASET", None))
# # #     # max_samples_per_dataset = None
# # #     parser.add_argument("--skip_bad_eval_samples", action=argparse.BooleanOptionalAction, default=env_bool("SKIP_BAD_EVAL_SAMPLES", True))

# # #     parser.add_argument("--max_new_tokens", type=int, default=env_int("EVAL_MAX_NEW_TOKENS", 120))
# # #     parser.add_argument("--max_new_tokens_cap", type=int, default=env_int("EVAL_MAX_NEW_TOKENS_CAP", 512))
# # #     parser.add_argument("--auto_scale_max_new_tokens_for_concat", action=argparse.BooleanOptionalAction, default=env_bool("AUTO_SCALE_MAX_NEW_TOKENS_FOR_CONCAT", True))
# # #     parser.add_argument("--gen_tokens_per_target_segment", type=int, default=env_int("GEN_TOKENS_PER_TARGET_SEGMENT", 90))
# # #     parser.add_argument("--print_first", type=int, default=env_int("EVAL_PRINT_FIRST", 3))
# # #     parser.add_argument("--empty_cache_during_eval", action=argparse.BooleanOptionalAction, default=env_bool("EMPTY_CACHE_DURING_EVAL", True))


# # #     parser.add_argument("--bf16", action=argparse.BooleanOptionalAction, default=env_bool("BF16", True))
# # #     parser.add_argument("--use_4bit", action=argparse.BooleanOptionalAction, default=env_bool("USE_4BIT", False))

# # #     parser.add_argument(
# # #         "--vanilla_keyword",
# # #         default=os.environ.get("VANILLA_KEYWORD", "vanilla"),
# # #         help="Case-insensitive checkpoint-path keyword that selects the vanilla prompt.",
# # #     )
# # #     parser.add_argument(
# # #         "--vanilla_system_prompt",
# # #         default=os.environ.get("VANILLA_SYSTEM_PROMPT", DEFAULT_VANILLA_SYSTEM_PROMPT),
# # #     )
# # #     parser.add_argument(
# # #         "--vanilla_user_prompt",
# # #         default=os.environ.get("VANILLA_USER_PROMPT", DEFAULT_VANILLA_USER_PROMPT),
# # #     )
# # #     parser.add_argument(
# # #         "--non_vanilla_system_prompt",
# # #         default=os.environ.get("NON_VANILLA_SYSTEM_PROMPT", DEFAULT_NON_VANILLA_SYSTEM_PROMPT),
# # #     )
# # #     parser.add_argument(
# # #         "--non_vanilla_user_prompt",
# # #         default=os.environ.get("NON_VANILLA_USER_PROMPT", DEFAULT_NON_VANILLA_USER_PROMPT),
# # #     )

# # #     parser.add_argument("--wandb", action=argparse.BooleanOptionalAction, default=env_bool("WANDB", True))
# # #     parser.add_argument("--wandb_project", default=os.environ.get("WANDB_PROJECT", "qwen2_audio_sft_lumi"))
# # #     parser.add_argument("--wandb_entity", default=os.environ.get("WANDB_ENTITY"))
# # #     parser.add_argument("--wandb_group", default=os.environ.get("WANDB_GROUP", "checkpoint_eval"))
# # #     parser.add_argument("--wandb_run_name", default=os.environ.get("WANDB_RUN_NAME", "checkpoint_eval"))
# # #     return parser


# # # def main() -> None:
# # #     parser = build_arg_parser()
# # #     args = parser.parse_args()
# # #     setup_single_gpu(args.gpu_id)

# # #     default_checkpoints = [
# # # #         "/scratch/project_465002706/abdelram/checkpoints/timestamp_emotion_vanilla_original/checkpoint-6000",
# # # #         "/scratch/project_465002706/abdelram/checkpoints/timestamp_emotion_vanilla_/checkpoint-22000",
# # # # "/scratch/project_465002706/abdelram/checkpoints/timestamp_emotion_vanilla_/best_checkpoint",
# # # # "/scratch/project_465002706/abdelram/checkpoints/timestamp_emotion_vanilla_triple/checkpoint-18000",
# # # # "/scratch/project_465002706/abdelram/checkpoints/timestamp_emotion_vanilla_triple/best_checkpoint",
# # # "/scratch/project_465002706/abdelram/checkpoints/lora-multiple-triple-final/checkpoint-11000",
# # # "/scratch/project_465002706/abdelram/checkpoints/lora-multiple-triple-final/best_checkpoint",
# # # "/scratch/project_465002706/abdelram/checkpoints/lora-projector-multiple-triple-new-final/checkpoint-11000",
# # # "/scratch/project_465002706/abdelram/checkpoints/lora-projector-multiple-triple-new-final/best_checkpoint",
# # #   ]
# # #     checkpoints = parse_checkpoint_list(args.checkpoints) or default_checkpoints
# # #     if not checkpoints:
# # #         raise SystemExit("No checkpoints provided. Pass --checkpoints ... or set CHECKPOINTS=/path/ckpt1,/path/ckpt2")

# # #     rank = get_rank()
# # #     if rank == 0:
# # #         Path(args.output_dir).mkdir(parents=True, exist_ok=True)
# # #         Path(args.cache_eval_audio_dir).mkdir(parents=True, exist_ok=True)
# # #         print("=" * 100)
# # #         print("Standalone checkpoint evaluation")
# # #         print("=" * 100)
# # #         print(f"MODEL_ID: {args.model_id}")
# # #         print(f"GPU_ID: {args.gpu_id}")
# # #         print(f"CHECKPOINTS: {checkpoints}")
# # #         print(f"VANILLA_KEYWORD: {args.vanilla_keyword!r}")
# # #         print(f"EVAL_CONFIG: {args.eval_config}")
# # #         print(f"OUTPUT_DIR: {args.output_dir}")
# # #         print(f"CACHE_EVAL_AUDIO_DIR: {args.cache_eval_audio_dir}")
# # #         print(f"MAX_SAMPLES_PER_DATASET: {args.max_samples_per_dataset}")
# # #         print(f"WANDB: {args.wandb}; project={args.wandb_project}; group={args.wandb_group}")
# # #         print(f"torch.cuda.is_available(): {torch.cuda.is_available()}")
# # #         print(f"torch.cuda.device_count(): {torch.cuda.device_count()}")
# # #         print(f"rank/world_size: {rank}/{get_world_size()}")
# # #         print("=" * 100)

# # #     datasets = load_eval_datasets(
# # #         config_path=args.eval_config,
# # #         sr=args.sr,
# # #         max_seconds=args.max_seconds,
# # #         timestamp_step=args.timestamp_step,
# # #         cache_dir=args.cache_eval_audio_dir,
# # #         max_samples_per_dataset=args.max_samples_per_dataset,
# # #         skip_bad_samples=args.skip_bad_eval_samples,
# # #     )
# # #     if not datasets:
# # #         raise SystemExit("No valid eval datasets were loaded.")

# # #     all_checkpoint_summaries: Dict[str, List[Dict[str, Any]]] = {}
# # #     wandb_run = init_wandb_run(args)

# # #     for checkpoint_index, checkpoint in enumerate(checkpoints):
# # #         summaries = evaluate_checkpoint(checkpoint, checkpoint_index, datasets, args)
# # #         if rank == 0:
# # #             log_summaries_to_wandb(
# # #                 wandb_run,
# # #                 summaries,
# # #                 checkpoint,
# # #                 checkpoint_index,
# # #             )
# # #             all_checkpoint_summaries[
# # #                 checkpoint_display_name(checkpoint, checkpoint_index)
# # #             ] = summaries

# # #     if rank == 0 and wandb_run is not None:
# # #         wandb_run.finish()

# # #     if rank == 0:
# # #         aggregate_path = Path(args.output_dir) / "all_checkpoint_summaries.json"
# # #         with aggregate_path.open("w", encoding="utf-8") as f:
# # #             json.dump(all_checkpoint_summaries, f, indent=2, ensure_ascii=False)
# # #         print(f"\nSaved aggregate checkpoint summaries to: {aggregate_path}")

# # #     distributed_barrier()


# # # if __name__ == "__main__":
# # #     main()


# # #!/usr/bin/env python3
# # """Standalone generation evaluation for Qwen2-Audio checkpoints.

# # What this does:
# # - Loads one or more checkpoints/adapters.
# # - Runs the same JSONL audio eval logic used in the training callback.
# # - Logs all checkpoint metrics to one shared W&B run.
# # - Saves predictions and summaries to disk.

# # Typical usage:
# #   python evaluate_checkpoints_single_gpu_batched_v2.py \
# #     --model_id Qwen/Qwen2-Audio-7B-Instruct \
# #     --checkpoints /path/checkpoint-1000 /path/checkpoint-2000 /path/best_checkpoint \
# #     --eval_config /path/eval_datasets.json \
# #     --output_dir /path/offline_eval \
# #     --wandb_project qwen2_audio_sft_lumi \
# #     --wandb_group sft_eval_sweep

# # You can also use env vars:
# #   CHECKPOINTS=/path/checkpoint-1000,/path/checkpoint-2000 \
# #   EVAL_CONFIG=/path/eval_datasets.json \
# #   python evaluate_checkpoints_single_gpu_batched_v2.py
# # """

# # # import argparse
# # # import json
# # # import os
# # # import re
# # # import subprocess
# # # from collections import defaultdict
# # # from pathlib import Path
# # # from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

# # # import librosa
# # # import numpy as np
# # # import torch
# # # from torch.utils.data import Dataset
# # # from transformers import AutoProcessor, Qwen2AudioForConditionalGeneration

# # # SCRIPT_VERSION = "single-gpu-batched-v2"

# # # try:
# # #     from peft import PeftModel
# # # except Exception:  # pragma: no cover - handled at runtime with a clearer error
# # #     PeftModel = None


# # # # ============================================================
# # # # Small config helpers
# # # # ============================================================


# # # def env_bool(name: str, default: bool) -> bool:
# # #     value = os.environ.get(name)
# # #     if value is None:
# # #         return default
# # #     return str(value).strip().lower() in {"1", "true", "yes", "y", "on"}


# # # def env_int(name: str, default: int) -> int:
# # #     value = os.environ.get(name)
# # #     if value is None or str(value).strip() == "":
# # #         return default
# # #     return int(value)


# # # def env_float(name: str, default: float) -> float:
# # #     value = os.environ.get(name)
# # #     if value is None or str(value).strip() == "":
# # #         return default
# # #     return float(value)


# # # def env_optional_int(name: str, default: Optional[int] = None) -> Optional[int]:
# # #     value = os.environ.get(name)
# # #     if value is None or str(value).strip().lower() in {"", "none", "null"}:
# # #         return default
# # #     return int(value)


# # # # ============================================================
# # # # Evaluation metric configuration
# # # # ============================================================

# # # DURATION_FRAME_STEP = env_float("DURATION_FRAME_STEP", 0.25)
# # # SPAN_TOLERANCE_025 = env_float("SPAN_TOLERANCE_025", 0.25)
# # # SPAN_TOLERANCE_050 = env_float("SPAN_TOLERANCE_050", 0.50)
# # # SPAN_TOLERANCE_MAX_FRACTION = env_float("SPAN_TOLERANCE_MAX_FRACTION", 0.25)
# # # SPAN_TOLERANCE_MIN_SEC = env_float("SPAN_TOLERANCE_MIN_SEC", 0.25)
# # # SPAN_EVAL_TOLERANCES = (SPAN_TOLERANCE_025, SPAN_TOLERANCE_050)


# # # # ============================================================
# # # # Emotion helpers
# # # # ============================================================


# # # EMOTION_MAP = {
# # #     "neu": "neutral",
# # #     "fru": "frustration",
# # #     "ang": "anger",
# # #     "sad": "sadness",
# # #     "hap": "happiness",
# # #     "exc": "excitement",
# # #     "sur": "surprise",
# # #     "fea": "fear",
# # #     "dis": "disgust",
# # #     "oth": "other",
# # #     "xxx": "unknown",
# # #     "1": "happiness",
# # #     "2": "sadness",
# # #     "3": "neutral",
# # #     "4": "anger",
# # #     "5": "surprise",
# # #     "6": "disgust",
# # #     "7": "fear",
# # #     "neutral": "neutral",
# # #     "frustration": "frustration",
# # #     "anger": "anger",
# # #     "angry": "anger",
# # #     "sadness": "sadness",
# # #     "sad": "sadness",
# # #     "happiness": "happiness",
# # #     "happy": "happiness",
# # #     "joy": "happiness",
# # #     "excitement": "excitement",
# # #     "surprise": "surprise",
# # #     "fear": "fear",
# # #     "disgust": "disgust",
# # #     "other": "other",
# # #     "unknown": "unknown",
# # # }


# # # def normalize_emotion_label(label: Any) -> str:
# # #     if label is None:
# # #         return "unknown"
# # #     key = str(label).strip().lower().strip(".")
# # #     return EMOTION_MAP.get(key, key)


# # # def extract_emotions_from_text(text: str) -> List[str]:
# # #     if not text:
# # #         return []
# # #     matches = re.findall(r"\[emotion\]\s*([A-Za-z0-9_+-]+)", text, flags=re.IGNORECASE)
# # #     return [normalize_emotion_label(m) for m in matches]


# # # def extract_emotion_from_text(text: str) -> str:
# # #     emotions = extract_emotions_from_text(text)
# # #     return emotions[-1] if emotions else "unknown"


# # # def normalize_emotions_in_text(text: str) -> str:
# # #     if not text:
# # #         return text

# # #     def repl(match: re.Match) -> str:
# # #         return f"[emotion] {normalize_emotion_label(match.group(1))}"

# # #     return re.sub(r"\[emotion\]\s*([A-Za-z0-9_+-]+)", repl, text, flags=re.IGNORECASE)


# # # def precision_recall_f1_from_counts(tp: float, fp: float, fn: float) -> Tuple[float, float, float]:
# # #     tp = float(tp)
# # #     fp = float(fp)
# # #     fn = float(fn)
# # #     precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
# # #     recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
# # #     f1 = (
# # #         2.0 * precision * recall / (precision + recall)
# # #         if (precision + recall) > 0
# # #         else 0.0
# # #     )
# # #     return precision, recall, f1


# # # # ============================================================
# # # # Timestamp helpers
# # # # ============================================================


# # # def make_timestamp_tokens(max_time: float = 30.0, step: float = 0.25) -> List[str]:
# # #     return [f"<|{i * step:.2f}|>" for i in range(int(max_time / step) + 1)]


# # # def quantize_timestamps(text: str, max_time: float = 30.0, step: float = 0.25) -> str:
# # #     if not text:
# # #         return text

# # #     def repl(match: re.Match) -> str:
# # #         t = float(match.group(1))
# # #         t = max(0.0, min(t, max_time))
# # #         q = round(t / step) * step
# # #         q = max(0.0, min(q, max_time))
# # #         return f"<|{q:.2f}|>"

# # #     return re.sub(r"<\|(\d+(?:\.\d+)?)\|>", repl, text)


# # # def parse_ts_token(token: str) -> Optional[float]:
# # #     match = re.match(r"<\|(\d+(?:\.\d+)?)\|>", token)
# # #     if not match:
# # #         return None
# # #     return float(match.group(1))


# # # def extract_timestamp_spans(text: str) -> List[Tuple[float, float]]:
# # #     """Extract spans from generated/gold text.

# # #     Primary expected format:
# # #       from <|0.00|>s to <|1.25|>s

# # #     Fallback:
# # #       Pair consecutive timestamp tokens in order.
# # #     """
# # #     if not text:
# # #         return []

# # #     spans: List[Tuple[float, float]] = []
# # #     pattern = re.compile(
# # #         r"from\s*<\|(\d+(?:\.\d+)?)\|>\s*s?\s*to\s*<\|(\d+(?:\.\d+)?)\|>\s*s?",
# # #         flags=re.IGNORECASE,
# # #     )
# # #     for match in pattern.finditer(text):
# # #         spans.append((float(match.group(1)), float(match.group(2))))

# # #     if spans:
# # #         return spans

# # #     tokens = re.findall(r"<\|\d+(?:\.\d+)?\|>", text)
# # #     values = [parse_ts_token(token) for token in tokens]
# # #     values = [v for v in values if v is not None]
# # #     if len(values) < 2:
# # #         return []

# # #     return [(values[i], values[i + 1]) for i in range(0, len(values) - 1, 2)]


# # # def clean_span(span: Any) -> Optional[Tuple[float, float]]:
# # #     if span is None or len(span) != 2:
# # #         return None
# # #     try:
# # #         start = float(span[0])
# # #         end = float(span[1])
# # #     except Exception:
# # #         return None
# # #     if not np.isfinite(start) or not np.isfinite(end) or end <= start:
# # #         return None
# # #     return start, end


# # # def build_segments(
# # #     emotions: Sequence[str],
# # #     spans: Sequence[Tuple[float, float]],
# # # ) -> List[Dict[str, Any]]:
# # #     """Pair ordered emotion labels and spans without silently dropping extras."""
# # #     emotions = list(emotions or [])
# # #     spans = list(spans or [])
# # #     n = max(len(emotions), len(spans))
# # #     segments: List[Dict[str, Any]] = []
# # #     for index in range(n):
# # #         emotion = (
# # #             normalize_emotion_label(emotions[index])
# # #             if index < len(emotions)
# # #             else "unknown"
# # #         )
# # #         span = clean_span(spans[index]) if index < len(spans) else None
# # #         segments.append({"index": index, "emotion": emotion, "span": span})
# # #     return segments


# # # def span_overlap_and_iou(
# # #     first: Tuple[float, float],
# # #     second: Tuple[float, float],
# # # ) -> Tuple[float, float]:
# # #     overlap = max(0.0, min(first[1], second[1]) - max(first[0], second[0]))
# # #     union = max(first[1], second[1]) - min(first[0], second[0])
# # #     return overlap, overlap / union if union > 0 else 0.0


# # # def effective_span_tolerance(
# # #     gold_span: Tuple[float, float],
# # #     nominal_tolerance: float,
# # # ) -> float:
# # #     duration = max(0.0, gold_span[1] - gold_span[0])
# # #     return min(
# # #         float(nominal_tolerance),
# # #         max(
# # #             float(SPAN_TOLERANCE_MIN_SEC),
# # #             float(SPAN_TOLERANCE_MAX_FRACTION) * duration,
# # #         ),
# # #     )


# # # def match_segments_by_time(
# # #     gold_segments: Sequence[Dict[str, Any]],
# # #     pred_segments: Sequence[Dict[str, Any]],
# # # ) -> List[Tuple[int, int]]:
# # #     """Monotonic one-to-one temporal matching; emotion does not affect matching."""
# # #     gold_entries = sorted(
# # #         [
# # #             (segment["index"], segment["span"])
# # #             for segment in gold_segments
# # #             if segment.get("span") is not None
# # #         ],
# # #         key=lambda item: (item[1][0], item[1][1], item[0]),
# # #     )
# # #     pred_entries = sorted(
# # #         [
# # #             (segment["index"], segment["span"])
# # #             for segment in pred_segments
# # #             if segment.get("span") is not None
# # #         ],
# # #         key=lambda item: (item[1][0], item[1][1], item[0]),
# # #     )

# # #     memo: Dict[Tuple[int, int], Tuple[int, float, Tuple[Tuple[int, int], ...]]] = {}
# # #     largest_tolerance = max(SPAN_EVAL_TOLERANCES)

# # #     def better(first, second):
# # #         if first[0] != second[0]:
# # #             return first if first[0] > second[0] else second
# # #         return first if first[1] >= second[1] else second

# # #     def solve(gold_position: int, pred_position: int):
# # #         key = (gold_position, pred_position)
# # #         if key in memo:
# # #             return memo[key]
# # #         if gold_position >= len(gold_entries) or pred_position >= len(pred_entries):
# # #             memo[key] = (0, 0.0, ())
# # #             return memo[key]

# # #         best = better(
# # #             solve(gold_position + 1, pred_position),
# # #             solve(gold_position, pred_position + 1),
# # #         )

# # #         gold_index, gold_span = gold_entries[gold_position]
# # #         pred_index, pred_span = pred_entries[pred_position]
# # #         overlap, iou = span_overlap_and_iou(gold_span, pred_span)
# # #         start_error = abs(pred_span[0] - gold_span[0])
# # #         end_error = abs(pred_span[1] - gold_span[1])
# # #         allowed_tolerance = effective_span_tolerance(gold_span, largest_tolerance)

# # #         if overlap > 0.0 or (
# # #             start_error <= allowed_tolerance and end_error <= allowed_tolerance
# # #         ):
# # #             next_count, next_score, next_pairs = solve(
# # #                 gold_position + 1,
# # #                 pred_position + 1,
# # #             )
# # #             temporal_score = (
# # #                 2.0 * iou
# # #                 + (1.0 if overlap > 0.0 else 0.0)
# # #                 - 0.001 * (start_error + end_error)
# # #             )
# # #             candidate = (
# # #                 next_count + 1,
# # #                 next_score + temporal_score,
# # #                 ((gold_index, pred_index),) + next_pairs,
# # #             )
# # #             best = better(best, candidate)

# # #         memo[key] = best
# # #         return best

# # #     return list(solve(0, 0)[2])


# # # def frame_label_sets(
# # #     segments: Sequence[Dict[str, Any]],
# # #     frame_step: float,
# # #     max_time: float,
# # #     is_gold: bool,
# # # ) -> Dict[int, set]:
# # #     frame_to_labels: Dict[int, set] = defaultdict(set)
# # #     maximum_frames = int(np.ceil(max_time / frame_step))

# # #     for segment in segments:
# # #         span = segment.get("span")
# # #         if span is None:
# # #             continue
# # #         start = max(0.0, min(float(span[0]), max_time))
# # #         end = max(0.0, min(float(span[1]), max_time))
# # #         if end <= start:
# # #             continue

# # #         emotion = normalize_emotion_label(segment.get("emotion"))
# # #         if emotion == "unknown":
# # #             if is_gold:
# # #                 continue
# # #             emotion = "__invalid_or_missing_emotion__"

# # #         first_frame = max(0, int(np.floor(start / frame_step + 1e-9)))
# # #         end_frame_exclusive = min(
# # #             maximum_frames,
# # #             int(np.ceil(end / frame_step - 1e-9)),
# # #         )
# # #         for frame_index in range(first_frame, end_frame_exclusive):
# # #             frame_to_labels[frame_index].add(emotion)

# # #     return frame_to_labels


# # # def framewise_duration_counts(
# # #     gold_segments: Sequence[Dict[str, Any]],
# # #     pred_segments: Sequence[Dict[str, Any]],
# # #     frame_step: float,
# # #     max_time: float,
# # # ) -> Dict[str, int]:
# # #     gold_frames = frame_label_sets(gold_segments, frame_step, max_time, is_gold=True)
# # #     pred_frames = frame_label_sets(pred_segments, frame_step, max_time, is_gold=False)

# # #     tp = fp = fn = 0
# # #     for frame_index in set(gold_frames) | set(pred_frames):
# # #         gold_labels = gold_frames.get(frame_index, set())
# # #         pred_labels = pred_frames.get(frame_index, set())
# # #         tp += len(gold_labels & pred_labels)
# # #         fp += len(pred_labels - gold_labels)
# # #         fn += len(gold_labels - pred_labels)
# # #     return {"tp": tp, "fp": fp, "fn": fn}


# # # def span_detection_counts(
# # #     gold_segments: Sequence[Dict[str, Any]],
# # #     pred_segments: Sequence[Dict[str, Any]],
# # #     matched_pairs: Sequence[Tuple[int, int]],
# # #     nominal_tolerance: float,
# # #     raw_gold_span_count: int,
# # #     raw_pred_span_count: int,
# # # ) -> Dict[str, int]:
# # #     gold_by_index = {segment["index"]: segment for segment in gold_segments}
# # #     pred_by_index = {segment["index"]: segment for segment in pred_segments}

# # #     correct = 0
# # #     for gold_index, pred_index in matched_pairs:
# # #         gold_span = gold_by_index[gold_index].get("span")
# # #         pred_span = pred_by_index[pred_index].get("span")
# # #         if gold_span is None or pred_span is None:
# # #             continue
# # #         tolerance = effective_span_tolerance(gold_span, nominal_tolerance)
# # #         correct += int(
# # #             abs(pred_span[0] - gold_span[0]) <= tolerance
# # #             and abs(pred_span[1] - gold_span[1]) <= tolerance
# # #         )

# # #     return {
# # #         "correct": int(correct),
# # #         "gold": int(raw_gold_span_count),
# # #         "pred": int(raw_pred_span_count),
# # #     }


# # # def matched_timestamp_errors(
# # #     gold_segments: Sequence[Dict[str, Any]],
# # #     pred_segments: Sequence[Dict[str, Any]],
# # #     matched_pairs: Sequence[Tuple[int, int]],
# # # ) -> Dict[str, List[float]]:
# # #     gold_by_index = {segment["index"]: segment for segment in gold_segments}
# # #     pred_by_index = {segment["index"]: segment for segment in pred_segments}
# # #     start_errors: List[float] = []
# # #     end_errors: List[float] = []
# # #     span_errors: List[float] = []

# # #     for gold_index, pred_index in matched_pairs:
# # #         gold_span = gold_by_index[gold_index].get("span")
# # #         pred_span = pred_by_index[pred_index].get("span")
# # #         if gold_span is None or pred_span is None:
# # #             continue
# # #         start_error = abs(pred_span[0] - gold_span[0])
# # #         end_error = abs(pred_span[1] - gold_span[1])
# # #         start_errors.append(start_error)
# # #         end_errors.append(end_error)
# # #         span_errors.append((start_error + end_error) / 2.0)

# # #     return {"start": start_errors, "end": end_errors, "span": span_errors}


# # # def mean_or_none(values: Sequence[float]) -> Optional[float]:
# # #     return float(np.mean(values)) if values else None


# # # def evaluation_metrics_for_sample(
# # #     gold_emotions: Sequence[str],
# # #     gold_spans: Sequence[Tuple[float, float]],
# # #     pred_emotions: Sequence[str],
# # #     pred_spans: Sequence[Tuple[float, float]],
# # #     frame_step: float,
# # #     max_time: float,
# # # ) -> Dict[str, Any]:
# # #     gold_emotions = [normalize_emotion_label(value) for value in (gold_emotions or [])]
# # #     pred_emotions = [normalize_emotion_label(value) for value in (pred_emotions or [])]
# # #     gold_spans = list(gold_spans or [])
# # #     pred_spans = list(pred_spans or [])

# # #     gold_segments = build_segments(gold_emotions, gold_spans)
# # #     pred_segments = build_segments(pred_emotions, pred_spans)
# # #     matched_pairs = match_segments_by_time(gold_segments, pred_segments)

# # #     duration_counts = framewise_duration_counts(
# # #         gold_segments,
# # #         pred_segments,
# # #         frame_step=frame_step,
# # #         max_time=max_time,
# # #     )
# # #     duration_precision, duration_recall, duration_f1 = precision_recall_f1_from_counts(
# # #         duration_counts["tp"],
# # #         duration_counts["fp"],
# # #         duration_counts["fn"],
# # #     )

# # #     span_metrics: Dict[str, Dict[str, Any]] = {}
# # #     for nominal_tolerance in SPAN_EVAL_TOLERANCES:
# # #         counts = span_detection_counts(
# # #             gold_segments=gold_segments,
# # #             pred_segments=pred_segments,
# # #             matched_pairs=matched_pairs,
# # #             nominal_tolerance=nominal_tolerance,
# # #             raw_gold_span_count=len(gold_spans),
# # #             raw_pred_span_count=len(pred_spans),
# # #         )
# # #         precision, recall, f1 = precision_recall_f1_from_counts(
# # #             counts["correct"],
# # #             counts["pred"] - counts["correct"],
# # #             counts["gold"] - counts["correct"],
# # #         )
# # #         span_metrics[f"{nominal_tolerance:.2f}"] = {
# # #             **counts,
# # #             "precision": precision,
# # #             "recall": recall,
# # #             "f1": f1,
# # #         }

# # #     errors = matched_timestamp_errors(gold_segments, pred_segments, matched_pairs)
# # #     sample_type = "single_span" if len(gold_spans) == 1 else "multi_span"

# # #     metrics: Dict[str, Any] = {
# # #         "sample_type": sample_type,
# # #         "matched_segment_pairs": [list(pair) for pair in matched_pairs],
# # #         "duration_tp": duration_counts["tp"],
# # #         "duration_fp": duration_counts["fp"],
# # #         "duration_fn": duration_counts["fn"],
# # #         "duration_precision": duration_precision,
# # #         "duration_recall": duration_recall,
# # #         "duration_f1": duration_f1,
# # #         "span_metrics": span_metrics,
# # #         "timestamp_start_abs_errors": errors["start"],
# # #         "timestamp_end_abs_errors": errors["end"],
# # #         "timestamp_span_abs_errors": errors["span"],
# # #         "timestamp_start_mae_sec": mean_or_none(errors["start"]),
# # #         "timestamp_end_mae_sec": mean_or_none(errors["end"]),
# # #         "timestamp_span_mae_sec": mean_or_none(errors["span"]),
# # #     }

# # #     if sample_type == "single_span":
# # #         gold_emotion = gold_emotions[0] if gold_emotions else "unknown"
# # #         primary_prediction = pred_emotions[0] if pred_emotions else "unknown"
# # #         metrics["emotion_correct"] = int(primary_prediction == gold_emotion)
# # #         metrics["emotion_hit_correct"] = int(gold_emotion in pred_emotions)
# # #     else:
# # #         gold_by_index = {segment["index"]: segment for segment in gold_segments}
# # #         pred_by_index = {segment["index"]: segment for segment in pred_segments}
# # #         emotion_tp = 0
# # #         for gold_index, pred_index in matched_pairs:
# # #             gold_emotion = gold_by_index[gold_index]["emotion"]
# # #             pred_emotion = pred_by_index[pred_index]["emotion"]
# # #             emotion_tp += int(
# # #                 gold_emotion != "unknown"
# # #                 and pred_emotion == gold_emotion
# # #             )

# # #         emotion_gold = len(gold_segments)
# # #         emotion_pred = len(pred_segments)
# # #         precision, recall, f1 = precision_recall_f1_from_counts(
# # #             emotion_tp,
# # #             emotion_pred - emotion_tp,
# # #             emotion_gold - emotion_tp,
# # #         )
# # #         metrics.update({
# # #             "emotion_tp": emotion_tp,
# # #             "emotion_gold": emotion_gold,
# # #             "emotion_pred": emotion_pred,
# # #             "emotion_segment_precision": precision,
# # #             "emotion_segment_recall": recall,
# # #             "emotion_segment_f1": f1,
# # #         })

# # #     return metrics


# # # # ============================================================
# # # # Record parsing
# # # # ============================================================


# # # def get_target_text(record: Dict[str, Any]) -> str:
# # #     for key in ["final_target_text", "target_text", "pseudo_target", "text"]:
# # #         value = record.get(key)
# # #         if isinstance(value, str) and value.strip():
# # #             return value.strip()

# # #     for event in record.get("events", []):
# # #         if not isinstance(event, dict):
# # #             continue
# # #         for key in ["final_target_text", "target_text", "pseudo_target", "text"]:
# # #             value = event.get(key)
# # #             if isinstance(value, str) and value.strip():
# # #                 return value.strip()

# # #     return ""


# # # def get_gold_spans(record: Dict[str, Any]) -> List[Tuple[float, float]]:
# # #     target = get_target_text(record)
# # #     spans = extract_timestamp_spans(target)
# # #     if spans:
# # #         return spans

# # #     spans = []
# # #     for event in record.get("events", []):
# # #         if not isinstance(event, dict):
# # #             continue
# # #         start = event.get("start", event.get("start_sec"))
# # #         end = event.get("end", event.get("end_sec"))
# # #         if start is None or end is None:
# # #             continue
# # #         try:
# # #             spans.append((float(start), float(end)))
# # #         except Exception:
# # #             continue
# # #     return spans


# # # def get_gold_emotions(record: Dict[str, Any]) -> List[str]:
# # #     target = get_target_text(record)
# # #     emotions = [e for e in extract_emotions_from_text(target) if e != "unknown"]
# # #     if emotions:
# # #         return emotions

# # #     source_emotions = record.get("source_emotions")
# # #     if isinstance(source_emotions, list):
# # #         emotions = [normalize_emotion_label(e) for e in source_emotions]
# # #         emotions = [e for e in emotions if e != "unknown"]
# # #         if emotions:
# # #             return emotions

# # #     if record.get("emotion") is not None:
# # #         emotion = normalize_emotion_label(record.get("emotion"))
# # #         if emotion != "unknown":
# # #             return [emotion]

# # #     emotions = []
# # #     for event in record.get("events", []):
# # #         if isinstance(event, dict) and event.get("emotion") is not None:
# # #             emotion = normalize_emotion_label(event.get("emotion"))
# # #             if emotion != "unknown":
# # #                 emotions.append(emotion)
# # #     return emotions


# # # def keep_eval_sample(record: Dict[str, Any]) -> bool:
# # #     bad_emotions = {"unknown", "xxx", "oth", "other", None}
# # #     gold_emotions = get_gold_emotions(record)
# # #     if not gold_emotions or all(em in bad_emotions for em in gold_emotions):
# # #         return False
# # #     return len(get_gold_spans(record)) > 0


# # # # ============================================================
# # # # Audio helpers and dataset
# # # # ============================================================


# # # def extract_audio(video_path: Path, wav_path: Path, sr: int = 16000) -> Path:
# # #     video_path = Path(video_path)
# # #     wav_path = Path(wav_path)
# # #     wav_path.parent.mkdir(parents=True, exist_ok=True)
# # #     if wav_path.exists():
# # #         return wav_path
# # #     subprocess.run(
# # #         ["ffmpeg", "-y", "-i", str(video_path), "-ac", "1", "-ar", str(sr), str(wav_path)],
# # #         check=True,
# # #     )
# # #     return wav_path


# # # def load_audio(path: Path, sr: int = 16000, max_seconds: float = 30.0) -> np.ndarray:
# # #     audio, _ = librosa.load(path, sr=sr, mono=True)
# # #     audio = audio.astype(np.float32)
# # #     max_len = int(sr * max_seconds)
# # #     return audio[:max_len]


# # # def resolve_media_path(record: Dict[str, Any], audio_root: Path, video_root: Path) -> Tuple[Optional[Path], Optional[str]]:
# # #     audio_root = Path(audio_root)
# # #     video_root = Path(video_root)

# # #     audio_fields = [
# # #         "audio_path_used_for_target",
# # #         "audio_path",
# # #         "trimmed_wav",
# # #         "wide_whisper_audio_path",
# # #         "original_audio_path",
# # #         "source_wav",
# # #     ]
# # #     video_fields = ["video_path", "source_video", "media_path"]

# # #     for key in audio_fields:
# # #         if record.get(key):
# # #             path = Path(record[key])
# # #             return (path if path.is_absolute() else audio_root / path), "audio"

# # #     for key in video_fields:
# # #         if record.get(key):
# # #             path = Path(record[key])
# # #             return (path if path.is_absolute() else video_root / path), "video"

# # #     for event in record.get("events", []):
# # #         if not isinstance(event, dict):
# # #             continue
# # #         for key in audio_fields:
# # #             if event.get(key):
# # #                 path = Path(event[key])
# # #                 return (path if path.is_absolute() else audio_root / path), "audio"
# # #         for key in video_fields:
# # #             if event.get(key):
# # #                 path = Path(event[key])
# # #                 return (path if path.is_absolute() else video_root / path), "video"

# # #     return None, None


# # # class AudioJsonlEvalDataset(Dataset):
# # #     def __init__(
# # #         self,
# # #         name: str,
# # #         jsonl_path: str,
# # #         audio_root: Optional[str] = None,
# # #         video_root: Optional[str] = None,
# # #         sr: int = 16000,
# # #         max_seconds: float = 30.0,
# # #         timestamp_step: float = 0.25,
# # #         cache_dir: str = "./cached_eval_audio",
# # #         max_samples: Optional[int] = None,
# # #         skip_bad_samples: bool = True,
# # #     ):
# # #         self.name = name
# # #         self.jsonl_path = Path(jsonl_path)
# # #         self.audio_root = Path(audio_root) if audio_root else self.jsonl_path.parent
# # #         self.video_root = Path(video_root) if video_root else self.jsonl_path.parent
# # #         self.sr = sr
# # #         self.max_seconds = max_seconds
# # #         self.timestamp_step = timestamp_step
# # #         self.cache_dir = Path(cache_dir)
# # #         self.samples: List[Dict[str, Any]] = []
# # #         self.skip_bad_samples = skip_bad_samples

# # #         skipped = defaultdict(int)
# # #         warned_missing_media = 0

# # #         if not self.jsonl_path.exists():
# # #             print(f"[WARN] [{self.name}] Eval JSONL does not exist: {self.jsonl_path}")
# # #             return

# # #         with self.jsonl_path.open("r", encoding="utf-8") as f:
# # #             for line_idx, line in enumerate(f, start=1):
# # #                 if not line.strip():
# # #                     continue
# # #                 try:
# # #                     record = json.loads(line)
# # #                 except Exception as exc:
# # #                     skipped["bad_json"] += 1
# # #                     print(f"[WARN] [{self.name}] Bad JSON at line {line_idx}: {exc}")
# # #                     if not skip_bad_samples:
# # #                         raise
# # #                     continue

# # #                 try:
# # #                     if not keep_eval_sample(record):
# # #                         skipped["invalid_gold"] += 1
# # #                         continue

# # #                     media_path, media_type = resolve_media_path(record, self.audio_root, self.video_root)
# # #                     if media_path is None:
# # #                         skipped["missing_media_field"] += 1
# # #                         continue

# # #                     media_path = Path(media_path)
# # #                     if not media_path.exists():
# # #                         skipped["missing_media_file"] += 1
# # #                         if warned_missing_media < 10:
# # #                             print(f"[WARN] [{self.name}] Missing eval media file: {media_path}")
# # #                             warned_missing_media += 1
# # #                         continue

# # #                     gold_text = get_target_text(record)
# # #                     if not gold_text:
# # #                         skipped["empty_gold_text"] += 1
# # #                         continue

# # #                     gold_text = normalize_emotions_in_text(gold_text)
# # #                     gold_text = quantize_timestamps(gold_text, max_time=max_seconds, step=timestamp_step)

# # #                     record_for_gold = dict(record)
# # #                     record_for_gold["final_target_text"] = gold_text
# # #                     gold_spans = get_gold_spans(record_for_gold)
# # #                     gold_emotions = get_gold_emotions(record_for_gold)

# # #                     self.samples.append(
# # #                         {
# # #                             "id": record.get("id", media_path.stem),
# # #                             "dataset": record.get("dataset", name),
# # #                             "dataset_name": name,
# # #                             "record": record_for_gold,
# # #                             "media_path": str(media_path),
# # #                             "media_type": media_type,
# # #                             "gold_text": gold_text,
# # #                             "gold_emotions": gold_emotions,
# # #                             "gold_emotion": gold_emotions[-1] if gold_emotions else "unknown",
# # #                             "gold_spans": gold_spans,
# # #                             "num_gold_spans": len(gold_spans),
# # #                         }
# # #                     )

# # #                     if max_samples is not None and len(self.samples) >= max_samples:
# # #                         break
# # #                 except Exception as exc:
# # #                     skipped["other_load_error"] += 1
# # #                     print(f"[WARN] [{self.name}] Skipping eval line {line_idx} due to error: {repr(exc)}")
# # #                     if not skip_bad_samples:
# # #                         raise
# # #                     continue

# # #         print(f"[{self.name}] Loaded {len(self.samples)} eval samples.")
# # #         if skipped:
# # #             print(f"[{self.name}] Skipped eval samples: {dict(skipped)}")

# # #     def __len__(self) -> int:
# # #         return len(self.samples)

# # #     def _get_audio_path(self, sample: Dict[str, Any]) -> Path:
# # #         path = Path(sample["media_path"])
# # #         if sample["media_type"] == "audio":
# # #             return path
# # #         safe_id = str(sample["id"]).replace("/", "_")
# # #         wav_path = self.cache_dir / sample["dataset"] / f"{safe_id}.wav"
# # #         return extract_audio(path, wav_path, sr=self.sr)

# # #     def __getitem__(self, idx: int) -> Dict[str, Any]:
# # #         sample = self.samples[idx]
# # #         audio_path = self._get_audio_path(sample)
# # #         audio = load_audio(audio_path, sr=self.sr, max_seconds=self.max_seconds)
# # #         return {**sample, "audio": audio}


# # # def load_eval_datasets(
# # #     config_path: str,
# # #     sr: int,
# # #     max_seconds: float,
# # #     timestamp_step: float,
# # #     cache_dir: str,
# # #     max_samples_per_dataset: Optional[int],
# # #     skip_bad_samples: bool,
# # # ) -> List[AudioJsonlEvalDataset]:
# # #     path = Path(config_path)
# # #     if not path.exists():
# # #         raise FileNotFoundError(f"Eval config does not exist: {path}")
# # #     with path.open("r", encoding="utf-8") as f:
# # #         dataset_configs = json.load(f)
# # #     if not isinstance(dataset_configs, list):
# # #         raise ValueError(f"Eval config must be a list, got {type(dataset_configs).__name__}")

# # #     datasets: List[AudioJsonlEvalDataset] = []
# # #     for cfg_idx, cfg in enumerate(dataset_configs):
# # #         if not isinstance(cfg, dict) or "name" not in cfg or "jsonl_path" not in cfg:
# # #             print(f"[WARN] Bad eval config item {cfg_idx}; expected name/jsonl_path. Skipping: {cfg}")
# # #             continue
# # #         dataset = AudioJsonlEvalDataset(
# # #             name=cfg["name"],
# # #             jsonl_path=cfg["jsonl_path"],
# # #             audio_root=cfg.get("audio_root"),
# # #             video_root=cfg.get("video_root"),
# # #             sr=sr,
# # #             max_seconds=max_seconds,
# # #             timestamp_step=timestamp_step,
# # #             cache_dir=cache_dir,
# # #             max_samples=max_samples_per_dataset,
# # #             skip_bad_samples=skip_bad_samples,
# # #         )
# # #         if len(dataset) == 0:
# # #             print(f"[WARN] Eval dataset {cfg['name']!r} loaded 0 valid samples; skipping.")
# # #             continue
# # #         datasets.append(dataset)
# # #     return datasets


# # # # ============================================================
# # # # Prompt/generation helpers
# # # # ============================================================


# # # DEFAULT_NON_VANILLA_SYSTEM_PROMPT = (
# # #     "You are an affective audio expert in emotion recognition.\n\n"
# # #     "Guidelines:\n"
# # #     "- Focus only on the audio.\n"
# # #     "- Infer tone and speech before emotion.\n"
# # #     "- Describe tone using audible cues such as pitch, loudness, speaking rate, "
# # #     "pauses, hesitation, tension, shakiness, breathiness, emphasis, sighing, "
# # #     "confidence, uncertainty, or sarcasm when clearly supported.\n"
# # #     "- Use the acoustic evidence to support the emotion label.\n"
# # #     "- Do not invent details that are not supported by the audio.\n"
# # #     "- Use timestamp tokens exactly as provided.\n"
# # #     "- Follow the requested output format exactly."
# # # )

# # # DEFAULT_NON_VANILLA_USER_PROMPT = (
# # #     "Analyze the input audio and generate structured annotation(s) for emotion recognition.\n\n"
# # #     "First determine each speaker segment's vocal tone and delivery from the audio, "
# # #     "then output the final emotion label for that segment.\n\n"
# # #     "For every detected segment, output exactly in this format:\n"
# # #     "[speech] <speakerX>: \"transcript\" from <|0.00|>s to <|0.25|>s, "
# # #     "[tone] tone description, [emotion] emotion label.\n\n"
# # #     "Requirements:\n"
# # #     "- Use valid timestamp tokens such as <|0.00|>, <|0.25|>, <|0.50|>, and so on.\n"
# # #     "- Preserve the temporal order when there is more than one segment.\n"
# # #     "- The emotion label must be the final affective interpretation of the audio."
# # # )

# # # DEFAULT_VANILLA_SYSTEM_PROMPT = (
# # #     "You are an affective audio expert in emotion recognition. "
# # #     "Use only audible evidence and follow the requested output format exactly."
# # # )

# # # DEFAULT_VANILLA_USER_PROMPT = (
# # #     "Identify the emotion and speech time span for each audible segment.\n\n"
# # #     "Output only one line per segment in temporal order, using exactly this format:\n"
# # #     "from <|0.00|>s to <|0.25|>s, [emotion] emotion label.\n\n"
# # #     "Do not output a transcript, tone description, explanation, or any extra text. "
# # #     "Use valid timestamp tokens such as <|0.00|>, <|0.25|>, <|0.50|>, and so on."
# # # )


# # # class QwenAudioPromptBuilder:
# # #     """Build the evaluation prompt selected for the current checkpoint."""

# # #     def __init__(
# # #         self,
# # #         processor: AutoProcessor,
# # #         system_prompt: str,
# # #         user_prompt: str,
# # #         prompt_variant: str,
# # #     ):
# # #         self.processor = processor
# # #         self.system_prompt = system_prompt
# # #         self.user_prompt = user_prompt
# # #         self.prompt_variant = prompt_variant

# # #     def build_prompt_only(self) -> List[Dict[str, Any]]:
# # #         return [
# # #             {"role": "system", "content": [{"type": "text", "text": self.system_prompt}]},
# # #             {
# # #                 "role": "user",
# # #                 "content": [{"type": "audio"}, {"type": "text", "text": self.user_prompt}],
# # #             },
# # #         ]


# # # def select_checkpoint_prompts(
# # #     checkpoint: str,
# # #     args: argparse.Namespace,
# # # ) -> Tuple[str, str, str]:
# # #     """Select prompts from the checkpoint name/path.

# # #     Any checkpoint whose full path contains ``args.vanilla_keyword``
# # #     (case-insensitive) uses the vanilla prompt. All other checkpoints use the
# # #     non-vanilla prompt.
# # #     """
# # #     keyword = str(args.vanilla_keyword).strip().lower()
# # #     is_vanilla = bool(keyword) and keyword in str(checkpoint).lower()

# # #     if is_vanilla:
# # #         return "vanilla", args.vanilla_system_prompt, args.vanilla_user_prompt
# # #     return "non_vanilla", args.non_vanilla_system_prompt, args.non_vanilla_user_prompt


# # # @torch.no_grad()
# # # def generate_predictions_batch(
# # #     model: torch.nn.Module,
# # #     processor: AutoProcessor,
# # #     prompt_builder: QwenAudioPromptBuilder,
# # #     audios: Sequence[np.ndarray],
# # #     sr: int,
# # #     max_new_tokens: int,
# # # ) -> List[str]:
# # #     if not audios:
# # #         return []

# # #     prompt_text = processor.apply_chat_template(
# # #         prompt_builder.build_prompt_only(),
# # #         add_generation_prompt=True,
# # #         tokenize=False,
# # #     )
# # #     texts = [prompt_text] * len(audios)
# # #     inputs = processor(
# # #         text=texts,
# # #         audio=list(audios),
# # #         sampling_rate=sr,
# # #         return_tensors="pt",
# # #         padding=True,
# # #     )
# # #     device = get_model_device(model)
# # #     inputs = {k: v.to(device) if hasattr(v, "to") else v for k, v in inputs.items()}
# # #     input_len = inputs["input_ids"].shape[1]

# # #     output_ids = model.generate(
# # #         **inputs,
# # #         max_new_tokens=max_new_tokens,
# # #         do_sample=False,
# # #     )
# # #     gen_ids = output_ids[:, input_len:]
# # #     return [
# # #         prediction.strip()
# # #         for prediction in processor.batch_decode(gen_ids, skip_special_tokens=False)
# # #     ]


# # # def generate_prediction(
# # #     model: torch.nn.Module,
# # #     processor: AutoProcessor,
# # #     prompt_builder: QwenAudioPromptBuilder,
# # #     audio: np.ndarray,
# # #     sr: int,
# # #     max_new_tokens: int,
# # # ) -> str:
# # #     return generate_predictions_batch(
# # #         model=model,
# # #         processor=processor,
# # #         prompt_builder=prompt_builder,
# # #         audios=[audio],
# # #         sr=sr,
# # #         max_new_tokens=max_new_tokens,
# # #     )[0]


# # # def count_target_segments(text: str) -> int:
# # #     if not text:
# # #         return 1
# # #     return max(
# # #         1,
# # #         len(re.findall(r"\[speech\]", text, flags=re.IGNORECASE)),
# # #         len(re.findall(r"\[emotion\]", text, flags=re.IGNORECASE)),
# # #         len(extract_timestamp_spans(text)),
# # #     )


# # # def scaled_max_new_tokens_for_target(
# # #     base_max_new_tokens: int,
# # #     target_text: str,
# # #     cap: Optional[int],
# # #     auto_scale: bool,
# # #     tokens_per_segment: int,
# # # ) -> int:
# # #     if not auto_scale:
# # #         return int(base_max_new_tokens)
# # #     n_segments = count_target_segments(target_text)
# # #     scaled = max(int(base_max_new_tokens), n_segments * int(tokens_per_segment))
# # #     if cap is not None:
# # #         scaled = min(scaled, int(cap))
# # #     return int(scaled)


# # # # ============================================================
# # # # Single-GPU helpers
# # # # ============================================================


# # # def setup_single_gpu(gpu_id: int) -> None:
# # #     """Configure one process on one CUDA device.

# # #     Launch this script with plain ``python``. Using torchrun or a multi-process
# # #     Accelerate launch is rejected to prevent duplicate checkpoint evaluation.
# # #     """
# # #     world_size = int(os.environ.get("WORLD_SIZE", "1"))
# # #     if world_size > 1:
# # #         raise RuntimeError(
# # #             "This evaluator is single-GPU only. Run it with `python script.py`, "
# # #             "not `torchrun` or `accelerate launch --num_processes > 1`."
# # #         )

# # #     if torch.cuda.is_available():
# # #         if gpu_id < 0 or gpu_id >= torch.cuda.device_count():
# # #             raise ValueError(
# # #                 f"Invalid --gpu_id={gpu_id}; visible CUDA device count is "
# # #                 f"{torch.cuda.device_count()}."
# # #             )
# # #         torch.cuda.set_device(gpu_id)
# # #         print(f"Using single GPU: cuda:{gpu_id} ({torch.cuda.get_device_name(gpu_id)})")
# # #     else:
# # #         print("[WARN] CUDA is unavailable; evaluation will fall back to CPU.")


# # # def is_distributed() -> bool:
# # #     return False


# # # def distributed_barrier() -> None:
# # #     return None


# # # def get_rank() -> int:
# # #     return 0


# # # def get_world_size() -> int:
# # #     return 1


# # # def get_local_rank() -> int:
# # #     return 0


# # # def gather_object_from_all_ranks(obj: Any) -> List[Any]:
# # #     return [obj]


# # # def get_model_device(model: torch.nn.Module) -> torch.device:
# # #     try:
# # #         return next(model.parameters()).device
# # #     except StopIteration:
# # #         return torch.device("cuda" if torch.cuda.is_available() else "cpu")


# # # def clear_gpu_cache() -> None:
# # #     if torch.cuda.is_available():
# # #         try:
# # #             torch.cuda.empty_cache()
# # #         except Exception as exc:
# # #             print(f"[WARN] torch.cuda.empty_cache failed: {repr(exc)}")


# # # def is_fatal_eval_exception(exc: Exception) -> bool:
# # #     msg = str(exc).lower()
# # #     fatal_terms = ["out of memory", "hip out of memory", "cuda out of memory"]
# # #     return any(term in msg for term in fatal_terms)


# # # # ============================================================
# # # # Model/checkpoint loading
# # # # ============================================================


# # # def safe_name_for_file(name: str) -> str:
# # #     return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(name)).strip("_") or "item"


# # # def parse_checkpoint_step(checkpoint: str) -> Optional[int]:
# # #     text = str(checkpoint)
# # #     patterns = [r"checkpoint[-_](\d+)", r"step[-_](\d+)"]
# # #     for pattern in patterns:
# # #         matches = re.findall(pattern, text, flags=re.IGNORECASE)
# # #         if matches:
# # #             return int(matches[-1])

# # #     checkpoint_path = Path(checkpoint)
# # #     metadata_path = checkpoint_path / "best_checkpoint_metrics.json"
# # #     if metadata_path.exists():
# # #         try:
# # #             with metadata_path.open("r", encoding="utf-8") as f:
# # #                 metadata = json.load(f)
# # #             step = metadata.get("step")
# # #             if step is not None:
# # #                 return int(step)
# # #         except Exception as exc:
# # #             print(
# # #                 f"[WARN] Could not read checkpoint step from {metadata_path}: "
# # #                 f"{repr(exc)}"
# # #             )

# # #     return None


# # # def checkpoint_display_name(checkpoint: str, index: int) -> str:
# # #     lower = str(checkpoint).strip().lower()
# # #     if lower in {"base", "none", "model_id"}:
# # #         return "base_model"
# # #     path = Path(checkpoint)
# # #     if path.exists():
# # #         parent = path.parent.name
# # #         name = path.name
# # #         if name.startswith("checkpoint-") and parent:
# # #             return safe_name_for_file(f"{parent}_{name}")
# # #         return safe_name_for_file(name)
# # #     return safe_name_for_file(f"checkpoint_{index}_{checkpoint}")


# # # def prepare_processor(source: str, model_id: str, max_seconds: float, timestamp_step: float) -> AutoProcessor:
# # #     """Load processor from checkpoint when possible, else from base model.

# # #     Checkpoint-* directories created by Trainer often do not contain processor
# # #     files, so falling back to MODEL_ID and re-adding timestamp tokens is expected.
# # #     """
# # #     source_path = Path(source)
# # #     candidates: List[str] = []
# # #     if source_path.exists():
# # #         candidates.append(str(source_path))
# # #     candidates.append(model_id)

# # #     last_error: Optional[Exception] = None
# # #     processor = None
# # #     for candidate in candidates:
# # #         try:
# # #             processor = AutoProcessor.from_pretrained(candidate)
# # #             print(f"Loaded processor from: {candidate}")
# # #             break
# # #         except Exception as exc:
# # #             last_error = exc
# # #             continue
# # #     if processor is None:
# # #         raise RuntimeError(f"Could not load processor from checkpoint or model_id. Last error: {last_error}")

# # #     timestamp_tokens = make_timestamp_tokens(max_time=max_seconds, step=timestamp_step)
# # #     existing_vocab = processor.tokenizer.get_vocab()
# # #     missing_tokens = [token for token in timestamp_tokens if token not in existing_vocab]
# # #     if missing_tokens:
# # #         processor.tokenizer.add_special_tokens({"additional_special_tokens": timestamp_tokens})
# # #     if processor.tokenizer.pad_token is None:
# # #         processor.tokenizer.pad_token = processor.tokenizer.eos_token
# # #     # Required for correct batched generation with variable-length audio prompts.
# # #     processor.tokenizer.padding_side = "left"
# # #     return processor


# # # def load_model_for_checkpoint(
# # #     checkpoint: str,
# # #     model_id: str,
# # #     processor: AutoProcessor,
# # #     bf16: bool,
# # #     gpu_id: int,
# # # ) -> torch.nn.Module:
# # #     checkpoint_lower = str(checkpoint).strip().lower()
# # #     checkpoint_path = Path(checkpoint)

# # #     dtype = torch.bfloat16 if bf16 else torch.float16
# # #     device = torch.device(f"cuda:{gpu_id}" if torch.cuda.is_available() else "cpu")

# # #     def load_pretrained(source: str) -> torch.nn.Module:
# # #         model = Qwen2AudioForConditionalGeneration.from_pretrained(
# # #             source,
# # #             torch_dtype=dtype,
# # #             low_cpu_mem_usage=True,
# # #         )
# # #         if model.get_input_embeddings().weight.shape[0] != len(processor.tokenizer):
# # #             model.resize_token_embeddings(len(processor.tokenizer))
# # #         model.config.use_cache = True
# # #         return model

# # #     if checkpoint_lower in {"base", "none", "model_id"}:
# # #         model = load_pretrained(model_id)
# # #     elif checkpoint_path.exists() and (checkpoint_path / "adapter_config.json").exists():
# # #         if PeftModel is None:
# # #             raise RuntimeError("This looks like a PEFT adapter checkpoint, but `peft.PeftModel` could not be imported.")
# # #         base_model = load_pretrained(model_id)
# # #         model = PeftModel.from_pretrained(base_model, str(checkpoint_path), is_trainable=False)
# # #         model.config.use_cache = True
# # #     elif checkpoint_path.exists():
# # #         model = load_pretrained(str(checkpoint_path))
# # #     else:
# # #         model = load_pretrained(str(checkpoint))

# # #     model.to(device)
# # #     model.eval()
# # #     return model


# # # # ============================================================
# # # # Evaluation
# # # # ============================================================


# # # def eval_metadata_without_audio(
# # #     dataset: AudioJsonlEvalDataset,
# # #     index: int,
# # # ) -> Dict[str, Any]:
# # #     try:
# # #         sample = dataset.samples[index]
# # #         return {
# # #             "id": sample.get("id", str(index)),
# # #             "dataset": sample.get("dataset", dataset.name),
# # #             "gold_text": sample.get("gold_text", ""),
# # #             "gold_emotions": sample.get("gold_emotions") or [],
# # #             "gold_spans": sample.get("gold_spans") or [],
# # #         }
# # #     except Exception:
# # #         return {
# # #             "id": str(index),
# # #             "dataset": dataset.name,
# # #             "gold_text": "",
# # #             "gold_emotions": [],
# # #             "gold_spans": [],
# # #         }


# # # def build_prediction_record(
# # #     index: int,
# # #     rank: int,
# # #     dataset_name: str,
# # #     prompt_variant: str,
# # #     metadata: Dict[str, Any],
# # #     pred_text: str,
# # #     eval_error: Optional[str],
# # #     args: argparse.Namespace,
# # # ) -> Dict[str, Any]:
# # #     gold_emotions = metadata.get("gold_emotions") or []
# # #     gold_spans = metadata.get("gold_spans") or []
# # #     pred_emotions = extract_emotions_from_text(pred_text)
# # #     pred_spans = extract_timestamp_spans(pred_text)

# # #     sample_metrics = evaluation_metrics_for_sample(
# # #         gold_emotions=gold_emotions,
# # #         gold_spans=gold_spans,
# # #         pred_emotions=pred_emotions,
# # #         pred_spans=pred_spans,
# # #         frame_step=args.duration_frame_step,
# # #         max_time=args.max_seconds,
# # #     )

# # #     record: Dict[str, Any] = {
# # #         "index": index,
# # #         "rank": rank,
# # #         "id": metadata.get("id", str(index)),
# # #         "dataset": metadata.get("dataset", dataset_name),
# # #         "dataset_name": dataset_name,
# # #         "sample_type": sample_metrics["sample_type"],
# # #         "prompt_variant": prompt_variant,
# # #         "gold_emotions": gold_emotions,
# # #         "pred_emotions": pred_emotions,
# # #         "gold_spans": gold_spans,
# # #         "pred_spans": pred_spans,
# # #         "matched_segment_pairs": sample_metrics["matched_segment_pairs"],
# # #         "duration_precision": sample_metrics["duration_precision"],
# # #         "duration_recall": sample_metrics["duration_recall"],
# # #         "duration_f1": sample_metrics["duration_f1"],
# # #         "span_metrics": sample_metrics["span_metrics"],
# # #         "timestamp_start_abs_errors": sample_metrics["timestamp_start_abs_errors"],
# # #         "timestamp_end_abs_errors": sample_metrics["timestamp_end_abs_errors"],
# # #         "timestamp_span_abs_errors": sample_metrics["timestamp_span_abs_errors"],
# # #         "timestamp_start_mae_sec": sample_metrics["timestamp_start_mae_sec"],
# # #         "timestamp_end_mae_sec": sample_metrics["timestamp_end_mae_sec"],
# # #         "timestamp_span_mae_sec": sample_metrics["timestamp_span_mae_sec"],
# # #         "prediction": pred_text,
# # #         "gold_text": metadata.get("gold_text", ""),
# # #     }

# # #     if sample_metrics["sample_type"] == "single_span":
# # #         record["emotion_accuracy"] = bool(sample_metrics["emotion_correct"])
# # #         record["emotion_hit_accuracy"] = bool(sample_metrics["emotion_hit_correct"])
# # #     else:
# # #         record["emotion_segment_precision"] = sample_metrics["emotion_segment_precision"]
# # #         record["emotion_segment_recall"] = sample_metrics["emotion_segment_recall"]
# # #         record["emotion_segment_f1"] = sample_metrics["emotion_segment_f1"]

# # #     if eval_error is not None:
# # #         record["eval_error"] = eval_error

# # #     return record


# # # def evaluate_one_dataset_batched(
# # #     model: torch.nn.Module,
# # #     processor: AutoProcessor,
# # #     prompt_builder: QwenAudioPromptBuilder,
# # #     dataset: AudioJsonlEvalDataset,
# # #     args: argparse.Namespace,
# # # ) -> List[Dict[str, Any]]:
# # #     """Evaluate one dataset on one GPU using real generation batches."""
# # #     records: List[Dict[str, Any]] = []
# # #     indices = list(range(len(dataset)))
# # #     batch_size = max(1, int(args.batch_size))
# # #     rank = 0

# # #     for batch_start in range(0, len(indices), batch_size):
# # #         batch_indices = indices[batch_start : batch_start + batch_size]
# # #         valid_items: List[Tuple[int, Dict[str, Any], Dict[str, Any], int]] = []

# # #         for index in batch_indices:
# # #             metadata = eval_metadata_without_audio(dataset, index)
# # #             try:
# # #                 example = dataset[index]
# # #                 metadata = {
# # #                     "id": example["id"],
# # #                     "dataset": example["dataset"],
# # #                     "gold_text": example["gold_text"],
# # #                     "gold_emotions": example.get("gold_emotions") or [],
# # #                     "gold_spans": example.get("gold_spans") or [],
# # #                 }
# # #                 sample_max_new_tokens = scaled_max_new_tokens_for_target(
# # #                     base_max_new_tokens=args.max_new_tokens,
# # #                     target_text=metadata["gold_text"],
# # #                     cap=args.max_new_tokens_cap,
# # #                     auto_scale=args.auto_scale_max_new_tokens_for_concat,
# # #                     tokens_per_segment=args.gen_tokens_per_target_segment,
# # #                 )
# # #                 valid_items.append((index, example, metadata, sample_max_new_tokens))
# # #             except Exception as exc:
# # #                 if is_fatal_eval_exception(exc):
# # #                     raise
# # #                 eval_error = repr(exc)
# # #                 print(
# # #                     f"[WARN] [{dataset.name}] eval index {index} failed while loading "
# # #                     f"and will count as an empty prediction: {eval_error}"
# # #                 )
# # #                 records.append(
# # #                     build_prediction_record(
# # #                         index=index,
# # #                         rank=rank,
# # #                         dataset_name=dataset.name,
# # #                         prompt_variant=prompt_builder.prompt_variant,
# # #                         metadata=metadata,
# # #                         pred_text="",
# # #                         eval_error=eval_error,
# # #                         args=args,
# # #                     )
# # #                 )

# # #         if not valid_items:
# # #             continue

# # #         batch_max_new_tokens = max(item[3] for item in valid_items)
# # #         try:
# # #             predictions = generate_predictions_batch(
# # #                 model=model,
# # #                 processor=processor,
# # #                 prompt_builder=prompt_builder,
# # #                 audios=[item[1]["audio"] for item in valid_items],
# # #                 sr=args.sr,
# # #                 max_new_tokens=batch_max_new_tokens,
# # #             )
# # #             if len(predictions) != len(valid_items):
# # #                 raise RuntimeError(
# # #                     f"Batch generation returned {len(predictions)} predictions for "
# # #                     f"{len(valid_items)} inputs."
# # #                 )

# # #             for (index, _example, metadata, _), pred_text in zip(valid_items, predictions):
# # #                 records.append(
# # #                     build_prediction_record(
# # #                         index=index,
# # #                         rank=rank,
# # #                         dataset_name=dataset.name,
# # #                         prompt_variant=prompt_builder.prompt_variant,
# # #                         metadata=metadata,
# # #                         pred_text=pred_text,
# # #                         eval_error=None,
# # #                         args=args,
# # #                     )
# # #                 )
# # #         except Exception as batch_exc:
# # #             print(
# # #                 f"[WARN] [{dataset.name}] batch generation failed for "
# # #                 f"{len(valid_items)} samples; falling back to sample-by-sample: "
# # #                 f"{repr(batch_exc)}"
# # #             )
# # #             clear_gpu_cache()

# # #             for index, example, metadata, sample_max_new_tokens in valid_items:
# # #                 pred_text = ""
# # #                 eval_error = None
# # #                 try:
# # #                     pred_text = generate_prediction(
# # #                         model=model,
# # #                         processor=processor,
# # #                         prompt_builder=prompt_builder,
# # #                         audio=example["audio"],
# # #                         sr=args.sr,
# # #                         max_new_tokens=sample_max_new_tokens,
# # #                     )
# # #                 except Exception as exc:
# # #                     if is_fatal_eval_exception(exc):
# # #                         raise
# # #                     eval_error = repr(exc)
# # #                     print(
# # #                         f"[WARN] [{dataset.name}] eval index {index} failed "
# # #                         f"and will count as an empty prediction: {eval_error}"
# # #                     )

# # #                 records.append(
# # #                     build_prediction_record(
# # #                         index=index,
# # #                         rank=rank,
# # #                         dataset_name=dataset.name,
# # #                         prompt_variant=prompt_builder.prompt_variant,
# # #                         metadata=metadata,
# # #                         pred_text=pred_text,
# # #                         eval_error=eval_error,
# # #                         args=args,
# # #                     )
# # #                 )

# # #         if args.empty_cache_during_eval:
# # #             clear_gpu_cache()

# # #     records.sort(key=lambda item: item.get("index", -1))
# # #     return records


# # # def summarize_records(
# # #     dataset_name: str,
# # #     checkpoint_name: str,
# # #     checkpoint_path: str,
# # #     checkpoint_step: Optional[int],
# # #     records: List[Dict[str, Any]],
# # #     pred_path: Path,
# # #     duration_frame_step: float,
# # #     max_time: float,
# # #     prompt_variant: str,
# # # ) -> Dict[str, Any]:
# # #     single = {
# # #         "samples": 0,
# # #         "emotion_correct": 0,
# # #         "emotion_hit_correct": 0,
# # #         "duration_tp": 0,
# # #         "duration_fp": 0,
# # #         "duration_fn": 0,
# # #         "span": {
# # #             f"{tolerance:.2f}": {"correct": 0, "gold": 0, "pred": 0}
# # #             for tolerance in SPAN_EVAL_TOLERANCES
# # #         },
# # #         "start_errors": [],
# # #         "end_errors": [],
# # #         "span_errors": [],
# # #     }
# # #     multi = {
# # #         "samples": 0,
# # #         "emotion_tp": 0,
# # #         "emotion_gold": 0,
# # #         "emotion_pred": 0,
# # #         "duration_tp": 0,
# # #         "duration_fp": 0,
# # #         "duration_fn": 0,
# # #         "span": {
# # #             f"{tolerance:.2f}": {"correct": 0, "gold": 0, "pred": 0}
# # #             for tolerance in SPAN_EVAL_TOLERANCES
# # #         },
# # #         "start_errors": [],
# # #         "end_errors": [],
# # #         "span_errors": [],
# # #     }

# # #     eval_errors = 0

# # #     for item in records:
# # #         if item.get("eval_error"):
# # #             eval_errors += 1

# # #         sample_metrics = evaluation_metrics_for_sample(
# # #             gold_emotions=item.get("gold_emotions") or [],
# # #             gold_spans=item.get("gold_spans") or [],
# # #             pred_emotions=item.get("pred_emotions") or [],
# # #             pred_spans=item.get("pred_spans") or [],
# # #             frame_step=duration_frame_step,
# # #             max_time=max_time,
# # #         )

# # #         target = single if sample_metrics["sample_type"] == "single_span" else multi
# # #         target["samples"] += 1
# # #         target["duration_tp"] += sample_metrics["duration_tp"]
# # #         target["duration_fp"] += sample_metrics["duration_fp"]
# # #         target["duration_fn"] += sample_metrics["duration_fn"]
# # #         target["start_errors"].extend(sample_metrics["timestamp_start_abs_errors"])
# # #         target["end_errors"].extend(sample_metrics["timestamp_end_abs_errors"])
# # #         target["span_errors"].extend(sample_metrics["timestamp_span_abs_errors"])

# # #         for tolerance_key, counts in sample_metrics["span_metrics"].items():
# # #             target["span"][tolerance_key]["correct"] += counts["correct"]
# # #             target["span"][tolerance_key]["gold"] += counts["gold"]
# # #             target["span"][tolerance_key]["pred"] += counts["pred"]

# # #         if sample_metrics["sample_type"] == "single_span":
# # #             single["emotion_correct"] += sample_metrics["emotion_correct"]
# # #             single["emotion_hit_correct"] += sample_metrics["emotion_hit_correct"]
# # #         else:
# # #             multi["emotion_tp"] += sample_metrics["emotion_tp"]
# # #             multi["emotion_gold"] += sample_metrics["emotion_gold"]
# # #             multi["emotion_pred"] += sample_metrics["emotion_pred"]

# # #     summary: Dict[str, Any] = {
# # #         "checkpoint": checkpoint_name,
# # #         "checkpoint_path": checkpoint_path,
# # #         "checkpoint_step": checkpoint_step,
# # #         "prompt_variant": prompt_variant,
# # #         "dataset": dataset_name,
# # #         "num_samples": len(records),
# # #         "num_successful_generations": len(records) - eval_errors,
# # #         "eval_errors": eval_errors,
# # #         "single_span_num_samples": single["samples"],
# # #         "multi_span_num_samples": multi["samples"],
# # #         "predictions_path": str(pred_path),
# # #     }

# # #     if single["samples"] > 0:
# # #         summary["single_span_emotion_accuracy"] = (
# # #             single["emotion_correct"] / single["samples"]
# # #         )
# # #         summary["single_span_emotion_hit_accuracy"] = (
# # #             single["emotion_hit_correct"] / single["samples"]
# # #         )
# # #         precision, recall, f1 = precision_recall_f1_from_counts(
# # #             single["duration_tp"],
# # #             single["duration_fp"],
# # #             single["duration_fn"],
# # #         )
# # #         summary["single_span_duration_precision"] = precision
# # #         summary["single_span_duration_recall"] = recall
# # #         summary["single_span_duration_f1"] = f1

# # #         for tolerance_key, counts in single["span"].items():
# # #             precision, recall, f1 = precision_recall_f1_from_counts(
# # #                 counts["correct"],
# # #                 counts["pred"] - counts["correct"],
# # #                 counts["gold"] - counts["correct"],
# # #             )
# # #             summary[f"single_span_span_precision_at_{tolerance_key}"] = precision
# # #             summary[f"single_span_span_recall_at_{tolerance_key}"] = recall
# # #             summary[f"single_span_span_f1_at_{tolerance_key}"] = f1

# # #         summary["single_span_timestamp_start_mae_sec"] = mean_or_none(single["start_errors"])
# # #         summary["single_span_timestamp_end_mae_sec"] = mean_or_none(single["end_errors"])
# # #         summary["single_span_timestamp_span_mae_sec"] = mean_or_none(single["span_errors"])

# # #     if multi["samples"] > 0:
# # #         precision, recall, f1 = precision_recall_f1_from_counts(
# # #             multi["emotion_tp"],
# # #             multi["emotion_pred"] - multi["emotion_tp"],
# # #             multi["emotion_gold"] - multi["emotion_tp"],
# # #         )
# # #         summary["multi_span_emotion_segment_precision"] = precision
# # #         summary["multi_span_emotion_segment_recall"] = recall
# # #         summary["multi_span_emotion_segment_f1"] = f1

# # #         precision, recall, f1 = precision_recall_f1_from_counts(
# # #             multi["duration_tp"],
# # #             multi["duration_fp"],
# # #             multi["duration_fn"],
# # #         )
# # #         summary["multi_span_duration_precision"] = precision
# # #         summary["multi_span_duration_recall"] = recall
# # #         summary["multi_span_duration_f1"] = f1

# # #         for tolerance_key, counts in multi["span"].items():
# # #             precision, recall, f1 = precision_recall_f1_from_counts(
# # #                 counts["correct"],
# # #                 counts["pred"] - counts["correct"],
# # #                 counts["gold"] - counts["correct"],
# # #             )
# # #             summary[f"multi_span_span_precision_at_{tolerance_key}"] = precision
# # #             summary[f"multi_span_span_recall_at_{tolerance_key}"] = recall
# # #             summary[f"multi_span_span_f1_at_{tolerance_key}"] = f1

# # #         summary["multi_span_timestamp_start_mae_sec"] = mean_or_none(multi["start_errors"])
# # #         summary["multi_span_timestamp_end_mae_sec"] = mean_or_none(multi["end_errors"])
# # #         summary["multi_span_timestamp_span_mae_sec"] = mean_or_none(multi["span_errors"])

# # #     return summary


# # # def evaluate_checkpoint(
# # #     checkpoint: str,
# # #     checkpoint_index: int,
# # #     datasets: List[AudioJsonlEvalDataset],
# # #     args: argparse.Namespace,
# # # ) -> List[Dict[str, Any]]:
# # #     rank = get_rank()
# # #     world_size = get_world_size()
# # #     ckpt_name = checkpoint_display_name(checkpoint, checkpoint_index)
# # #     ckpt_step = parse_checkpoint_step(checkpoint)

# # #     if rank == 0:
# # #         print("\n" + "=" * 100)
# # #         print(f"Evaluating checkpoint {checkpoint_index + 1}: {checkpoint}")
# # #         print(f"checkpoint_name={ckpt_name}; checkpoint_step={ckpt_step}; world_size={world_size}")
# # #         print("=" * 100)

# # #     processor = prepare_processor(checkpoint, args.model_id, args.max_seconds, args.timestamp_step)
# # #     model = load_model_for_checkpoint(
# # #         checkpoint=checkpoint,
# # #         model_id=args.model_id,
# # #         processor=processor,
# # #         bf16=args.bf16,
# # #         gpu_id=args.gpu_id,
# # #     )
# # #     prompt_variant, system_prompt, user_prompt = select_checkpoint_prompts(checkpoint, args)
# # #     prompt_builder = QwenAudioPromptBuilder(
# # #         processor=processor,
# # #         system_prompt=system_prompt,
# # #         user_prompt=user_prompt,
# # #         prompt_variant=prompt_variant,
# # #     )
# # #     if rank == 0:
# # #         print(f"Prompt variant: {prompt_variant} (keyword={args.vanilla_keyword!r})")

# # #     ckpt_out_dir = Path(args.output_dir) / ckpt_name
# # #     pred_dir = ckpt_out_dir / "predictions"
# # #     summary_dir = ckpt_out_dir / "summaries"
# # #     if rank == 0:
# # #         pred_dir.mkdir(parents=True, exist_ok=True)
# # #         summary_dir.mkdir(parents=True, exist_ok=True)

# # #     distributed_barrier()

# # #     all_summaries: List[Dict[str, Any]] = []

# # #     for dataset in datasets:
# # #         if rank == 0:
# # #             print("\n" + "#" * 80)
# # #             print(f"Evaluating dataset: {dataset.name} ({len(dataset)} loaded samples)")
# # #             print("#" * 80)

# # #         records = evaluate_one_dataset_batched(
# # #             model=model,
# # #             processor=processor,
# # #             prompt_builder=prompt_builder,
# # #             dataset=dataset,
# # #             args=args,
# # #         )
# # #         records.sort(key=lambda item: item.get("index", -1))

# # #         safe_dataset = safe_name_for_file(dataset.name)
# # #         pred_path = pred_dir / f"{safe_dataset}.jsonl"
# # #         with pred_path.open("w", encoding="utf-8") as f:
# # #             for item in records:
# # #                 f.write(json.dumps(item, ensure_ascii=False) + "\n")

# # #         for item in records[: args.print_first]:
# # #             if item.get("eval_error"):
# # #                 print(f"[{dataset.name}] sample {item.get('index')}: ERROR {item.get('eval_error')}")
# # #                 continue
# # #             print("\n" + "-" * 80)
# # #             print(f"[{dataset.name}] sample {item['index']}: {item['id']} (rank {item['rank']})")
# # #             print("GOLD EMOTIONS:", item.get("gold_emotions"))
# # #             print("PRED EMOTIONS:", item.get("pred_emotions"))
# # #             print("GOLD SPANS:", item.get("gold_spans"))
# # #             print("PRED SPANS:", item.get("pred_spans"))
# # #             print("SAMPLE TYPE:", item.get("sample_type"))
# # #             print("DURATION F1:", item.get("duration_f1"))
# # #             print("SPAN METRICS:", item.get("span_metrics"))
# # #             print("TIMESTAMP SPAN MAE:", item.get("timestamp_span_mae_sec"))
# # #             print("PRED TEXT:", item.get("prediction"))
# # #             print("GOLD TEXT:", item.get("gold_text"))

# # #         summary = summarize_records(
# # #             dataset_name=dataset.name,
# # #             checkpoint_name=ckpt_name,
# # #             checkpoint_path=str(checkpoint),
# # #             checkpoint_step=ckpt_step,
# # #             records=records,
# # #             pred_path=pred_path,
# # #             duration_frame_step=args.duration_frame_step,
# # #             max_time=args.max_seconds,
# # #             prompt_variant=prompt_builder.prompt_variant,
# # #         )
# # #         summary_path = summary_dir / f"{safe_dataset}_summary.json"
# # #         with summary_path.open("w", encoding="utf-8") as f:
# # #             json.dump(summary, f, indent=2, ensure_ascii=False)

# # #         print("\nSUMMARY")
# # #         print(json.dumps(summary, indent=2, ensure_ascii=False))
# # #         all_summaries.append(summary)

# # #     if rank == 0:
# # #         all_path = summary_dir / "all_datasets_summary.json"
# # #         with all_path.open("w", encoding="utf-8") as f:
# # #             json.dump(all_summaries, f, indent=2, ensure_ascii=False)

# # #     del model
# # #     clear_gpu_cache()
# # #     distributed_barrier()
# # #     return all_summaries


# # # # ============================================================
# # # # W&B logging
# # # # ============================================================


# # # def init_wandb_run(args: argparse.Namespace):
# # #     """Create one shared W&B run for the entire checkpoint sweep."""
# # #     if get_rank() != 0 or not args.wandb:
# # #         return None
# # #     try:
# # #         import wandb
# # #     except Exception as exc:
# # #         print(f"[WARN] wandb import failed; continuing without W&B: {repr(exc)}")
# # #         return None

# # #     run = wandb.init(
# # #         project=args.wandb_project,
# # #         entity=args.wandb_entity,
# # #         group=args.wandb_group,
# # #         name=args.wandb_run_name,
# # #         job_type="checkpoint_eval_sweep",
# # #         config={
# # #             "model_id": args.model_id,
# # #             "eval_config": args.eval_config,
# # #             "max_samples_per_dataset": args.max_samples_per_dataset,
# # #             "max_new_tokens": args.max_new_tokens,
# # #             "max_new_tokens_cap": args.max_new_tokens_cap,
# # #             "duration_frame_step": args.duration_frame_step,
# # #             "span_tolerance_025": SPAN_TOLERANCE_025,
# # #             "span_tolerance_050": SPAN_TOLERANCE_050,
# # #             "span_tolerance_max_fraction": SPAN_TOLERANCE_MAX_FRACTION,
# # #             "span_tolerance_min_sec": SPAN_TOLERANCE_MIN_SEC,
# # #             "sr": args.sr,
# # #             "max_seconds": args.max_seconds,
# # #             "timestamp_step": args.timestamp_step,
# # #             "bf16": args.bf16,
# # #             "batch_size": args.batch_size,
# # #             "gpu_id": args.gpu_id,
# # #             "vanilla_keyword": args.vanilla_keyword,
# # #             "vanilla_system_prompt": args.vanilla_system_prompt,
# # #             "vanilla_user_prompt": args.vanilla_user_prompt,
# # #             "non_vanilla_system_prompt": args.non_vanilla_system_prompt,
# # #             "non_vanilla_user_prompt": args.non_vanilla_user_prompt,
# # #         },
# # #     )

# # #     # Keep W&B's internal _step monotonic while exposing the actual training
# # #     # checkpoint step as the x-axis for every dataset metric.
# # #     run.define_metric("checkpoint/train_step")
# # #     run.define_metric("*", step_metric="checkpoint/train_step")
# # #     return run


# # # def log_summaries_to_wandb(
# # #     wandb_run: Any,
# # #     summaries: List[Dict[str, Any]],
# # #     checkpoint: str,
# # #     checkpoint_index: int,
# # # ) -> None:
# # #     if get_rank() != 0 or wandb_run is None:
# # #         return

# # #     checkpoint_step = parse_checkpoint_step(checkpoint)
# # #     train_step = checkpoint_step if checkpoint_step is not None else checkpoint_index

# # #     log_data: Dict[str, Any] = {
# # #         "checkpoint/index": checkpoint_index,
# # #         "checkpoint/train_step": train_step,
# # #     }

# # #     metric_keys = [
# # #         "num_samples",
# # #         "num_successful_generations",
# # #         "eval_errors",
# # #         "single_span_num_samples",
# # #         "multi_span_num_samples",
# # #         "single_span_emotion_accuracy",
# # #         "single_span_emotion_hit_accuracy",
# # #         "single_span_duration_precision",
# # #         "single_span_duration_recall",
# # #         "single_span_duration_f1",
# # #         "single_span_span_precision_at_0.25",
# # #         "single_span_span_recall_at_0.25",
# # #         "single_span_span_f1_at_0.25",
# # #         "single_span_span_precision_at_0.50",
# # #         "single_span_span_recall_at_0.50",
# # #         "single_span_span_f1_at_0.50",
# # #         "single_span_timestamp_start_mae_sec",
# # #         "single_span_timestamp_end_mae_sec",
# # #         "single_span_timestamp_span_mae_sec",
# # #         "multi_span_emotion_segment_precision",
# # #         "multi_span_emotion_segment_recall",
# # #         "multi_span_emotion_segment_f1",
# # #         "multi_span_duration_precision",
# # #         "multi_span_duration_recall",
# # #         "multi_span_duration_f1",
# # #         "multi_span_span_precision_at_0.25",
# # #         "multi_span_span_recall_at_0.25",
# # #         "multi_span_span_f1_at_0.25",
# # #         "multi_span_span_precision_at_0.50",
# # #         "multi_span_span_recall_at_0.50",
# # #         "multi_span_span_f1_at_0.50",
# # #         "multi_span_timestamp_start_mae_sec",
# # #         "multi_span_timestamp_end_mae_sec",
# # #         "multi_span_timestamp_span_mae_sec",
# # #     ]

# # #     for summary in summaries:
# # #         prefix = summary["dataset"]
# # #         for key in metric_keys:
# # #             value = summary.get(key)
# # #             if value is not None:
# # #                 log_data[f"{prefix}/{key}"] = value

# # #     if log_data:
# # #         wandb_run.log(log_data)


# # # # ============================================================
# # # # CLI
# # # # ============================================================


# # # def parse_checkpoint_list(values: Optional[List[str]]) -> List[str]:
# # #     if values:
# # #         out: List[str] = []
# # #         for value in values:
# # #             out.extend([part.strip() for part in value.split(",") if part.strip()])
# # #         return out
# # #     env_value = os.environ.get("CHECKPOINTS", "")
# # #     return [part.strip() for part in env_value.split(",") if part.strip()]


# # # def build_arg_parser() -> argparse.ArgumentParser:
# # #     work = Path(os.environ.get("WORK", ".")).expanduser()
# # #     parser = argparse.ArgumentParser(description="Standalone Qwen2-Audio JSONL checkpoint evaluation.")
# # #     parser.add_argument("--model_id", default=os.environ.get("MODEL_ID", "Qwen/Qwen2-Audio-7B-Instruct"))
# # #     parser.add_argument("--checkpoints", nargs="*", default=None, help="Checkpoint/adapter dirs, HF model ids, or 'base'. Can also use CHECKPOINTS env comma-list.")
# # #     parser.add_argument("--eval_config", default=os.environ.get("EVAL_CONFIG", str(work / "code" / "emote" / "eval_datasets.json")))
# # #     parser.add_argument("--output_dir", default=os.environ.get("EVAL_OUTPUT_DIR", str(work / "checkpoint_eval_outputs")))
# # #     parser.add_argument("--cache_eval_audio_dir", default=os.environ.get("CACHE_EVAL_AUDIO_DIR", str(work / "cached_eval_audio")))
# # #     parser.add_argument("--gpu_id", type=int, default=env_int("GPU_ID", 0), help="Single visible CUDA device index. With CUDA_VISIBLE_DEVICES set, this is usually 0.")

# # #     parser.add_argument("--sr", type=int, default=env_int("SR", 16000))
# # #     parser.add_argument("--max_seconds", type=float, default=env_float("MAX_SECONDS", 30.0))
# # #     parser.add_argument("--timestamp_step", type=float, default=env_float("TIMESTAMP_STEP", 0.25))
# # #     parser.add_argument("--duration_frame_step", type=float, default=env_float("DURATION_FRAME_STEP", 0.25))
# # #     parser.add_argument("--max_samples_per_dataset", type=int, default=env_optional_int("EVAL_MAX_SAMPLES_PER_DATASET", None))
# # #     parser.add_argument("--batch_size", type=int, default=env_int("EVAL_BATCH_SIZE", 6), help="Number of audio samples generated together on the single GPU.")
# # #     # max_samples_per_dataset = None
# # #     parser.add_argument("--skip_bad_eval_samples", action=argparse.BooleanOptionalAction, default=env_bool("SKIP_BAD_EVAL_SAMPLES", True))

# # #     parser.add_argument("--max_new_tokens", type=int, default=env_int("EVAL_MAX_NEW_TOKENS", 120))
# # #     parser.add_argument("--max_new_tokens_cap", type=int, default=env_int("EVAL_MAX_NEW_TOKENS_CAP", 512))
# # #     parser.add_argument("--auto_scale_max_new_tokens_for_concat", action=argparse.BooleanOptionalAction, default=env_bool("AUTO_SCALE_MAX_NEW_TOKENS_FOR_CONCAT", True))
# # #     parser.add_argument("--gen_tokens_per_target_segment", type=int, default=env_int("GEN_TOKENS_PER_TARGET_SEGMENT", 90))
# # #     parser.add_argument("--print_first", type=int, default=env_int("EVAL_PRINT_FIRST", 3))
# # #     parser.add_argument("--empty_cache_during_eval", action=argparse.BooleanOptionalAction, default=env_bool("EMPTY_CACHE_DURING_EVAL", True))


# # #     parser.add_argument("--bf16", action=argparse.BooleanOptionalAction, default=env_bool("BF16", True))

# # #     parser.add_argument(
# # #         "--vanilla_keyword",
# # #         default=os.environ.get("VANILLA_KEYWORD", "vanilla"),
# # #         help="Case-insensitive checkpoint-path keyword that selects the vanilla prompt.",
# # #     )
# # #     parser.add_argument(
# # #         "--vanilla_system_prompt",
# # #         default=os.environ.get("VANILLA_SYSTEM_PROMPT", DEFAULT_VANILLA_SYSTEM_PROMPT),
# # #     )
# # #     parser.add_argument(
# # #         "--vanilla_user_prompt",
# # #         default=os.environ.get("VANILLA_USER_PROMPT", DEFAULT_VANILLA_USER_PROMPT),
# # #     )
# # #     parser.add_argument(
# # #         "--non_vanilla_system_prompt",
# # #         default=os.environ.get("NON_VANILLA_SYSTEM_PROMPT", DEFAULT_NON_VANILLA_SYSTEM_PROMPT),
# # #     )
# # #     parser.add_argument(
# # #         "--non_vanilla_user_prompt",
# # #         default=os.environ.get("NON_VANILLA_USER_PROMPT", DEFAULT_NON_VANILLA_USER_PROMPT),
# # #     )

# # #     parser.add_argument("--wandb", action=argparse.BooleanOptionalAction, default=env_bool("WANDB", True))
# # #     parser.add_argument("--wandb_project", default=os.environ.get("WANDB_PROJECT", "qwen2_audio_sft_lumi"))
# # #     parser.add_argument("--wandb_entity", default=os.environ.get("WANDB_ENTITY"))
# # #     parser.add_argument("--wandb_group", default=os.environ.get("WANDB_GROUP", "checkpoint_eval"))
# # #     parser.add_argument("--wandb_run_name", default=os.environ.get("WANDB_RUN_NAME", "checkpoint_eval"))
# # #     return parser


# # # def main() -> None:
# # #     parser = build_arg_parser()
# # #     args = parser.parse_args()
# # #     if args.batch_size < 1:
# # #         raise SystemExit("--batch_size must be at least 1")
# # #     setup_single_gpu(args.gpu_id)

# # #     default_checkpoints = [
# # # "/scratch/project_465002706/abdelram/checkpoints/lora-multiple-triple-final/checkpoint-11000",
# # # "/scratch/project_465002706/abdelram/checkpoints/lora-multiple-triple-final/best_checkpoint",
# # # "/scratch/project_465002706/abdelram/checkpoints/lora-projector-multiple-triple-new-final/checkpoint-11000",
# # # "/scratch/project_465002706/abdelram/checkpoints/lora-projector-multiple-triple-new-final/best_checkpoint",
# # #   ]
# # #     checkpoints = parse_checkpoint_list(args.checkpoints) or default_checkpoints
# # #     if not checkpoints:
# # #         raise SystemExit("No checkpoints provided. Pass --checkpoints ... or set CHECKPOINTS=/path/ckpt1,/path/ckpt2")

# # #     rank = get_rank()
# # #     if rank == 0:
# # #         Path(args.output_dir).mkdir(parents=True, exist_ok=True)
# # #         Path(args.cache_eval_audio_dir).mkdir(parents=True, exist_ok=True)
# # #         print("=" * 100)
# # #         print("Standalone checkpoint evaluation")
# # #         print(f"SCRIPT_VERSION: {SCRIPT_VERSION}")
# # #         print("=" * 100)
# # #         print(f"MODEL_ID: {args.model_id}")
# # #         print(f"GPU_ID: {args.gpu_id}")
# # #         print(f"CHECKPOINTS: {checkpoints}")
# # #         print(f"VANILLA_KEYWORD: {args.vanilla_keyword!r}")
# # #         print(f"EVAL_CONFIG: {args.eval_config}")
# # #         print(f"OUTPUT_DIR: {args.output_dir}")
# # #         print(f"CACHE_EVAL_AUDIO_DIR: {args.cache_eval_audio_dir}")
# # #         print(f"MAX_SAMPLES_PER_DATASET: {args.max_samples_per_dataset}")
# # #         print(f"BATCH_SIZE: {args.batch_size}")
# # #         print(f"WANDB: {args.wandb}; project={args.wandb_project}; group={args.wandb_group}")
# # #         print(f"torch.cuda.is_available(): {torch.cuda.is_available()}")
# # #         print(f"torch.cuda.device_count(): {torch.cuda.device_count()}")
# # #         print(f"rank/world_size: {rank}/{get_world_size()}")
# # #         print("=" * 100)

# # #     datasets = load_eval_datasets(
# # #         config_path=args.eval_config,
# # #         sr=args.sr,
# # #         max_seconds=args.max_seconds,
# # #         timestamp_step=args.timestamp_step,
# # #         cache_dir=args.cache_eval_audio_dir,
# # #         max_samples_per_dataset=args.max_samples_per_dataset,
# # #         skip_bad_samples=args.skip_bad_eval_samples,
# # #     )
# # #     if not datasets:
# # #         raise SystemExit("No valid eval datasets were loaded.")

# # #     all_checkpoint_summaries: Dict[str, List[Dict[str, Any]]] = {}
# # #     wandb_run = init_wandb_run(args)

# # #     for checkpoint_index, checkpoint in enumerate(checkpoints):
# # #         summaries = evaluate_checkpoint(checkpoint, checkpoint_index, datasets, args)
# # #         if rank == 0:
# # #             log_summaries_to_wandb(
# # #                 wandb_run,
# # #                 summaries,
# # #                 checkpoint,
# # #                 checkpoint_index,
# # #             )
# # #             all_checkpoint_summaries[
# # #                 checkpoint_display_name(checkpoint, checkpoint_index)
# # #             ] = summaries

# # #     if rank == 0 and wandb_run is not None:
# # #         wandb_run.finish()

# # #     if rank == 0:
# # #         aggregate_path = Path(args.output_dir) / "all_checkpoint_summaries.json"
# # #         with aggregate_path.open("w", encoding="utf-8") as f:
# # #             json.dump(all_checkpoint_summaries, f, indent=2, ensure_ascii=False)
# # #         print(f"\nSaved aggregate checkpoint summaries to: {aggregate_path}")

# # #     distributed_barrier()


# # # if __name__ == "__main__":
# # #     main()



# # import argparse
# # import json
# # import os
# # import re
# # import subprocess
# # from collections import defaultdict
# # from pathlib import Path
# # from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

# # import librosa
# # import numpy as np
# # import torch
# # from torch.utils.data import Dataset
# # from transformers import AutoProcessor, Qwen2AudioForConditionalGeneration

# # SCRIPT_VERSION = "single-gpu-batched-v3-metrics-sync"

# # try:
# #     from peft import PeftModel
# # except Exception:  # pragma: no cover - handled at runtime with a clearer error
# #     PeftModel = None


# # # ============================================================
# # # Small config helpers
# # # ============================================================


# # def env_bool(name: str, default: bool) -> bool:
# #     value = os.environ.get(name)
# #     if value is None:
# #         return default
# #     return str(value).strip().lower() in {"1", "true", "yes", "y", "on"}


# # def env_int(name: str, default: int) -> int:
# #     value = os.environ.get(name)
# #     if value is None or str(value).strip() == "":
# #         return default
# #     return int(value)


# # def env_float(name: str, default: float) -> float:
# #     value = os.environ.get(name)
# #     if value is None or str(value).strip() == "":
# #         return default
# #     return float(value)


# # def env_optional_int(name: str, default: Optional[int] = None) -> Optional[int]:
# #     value = os.environ.get(name)
# #     if value is None or str(value).strip().lower() in {"", "none", "null"}:
# #         return default
# #     return int(value)


# # # ============================================================
# # # Evaluation metric configuration
# # # ============================================================

# # DURATION_FRAME_STEP = env_float("DURATION_FRAME_STEP", 0.25)
# # SPAN_TOLERANCE_025 = env_float("SPAN_TOLERANCE_025", 0.25)
# # SPAN_TOLERANCE_050 = env_float("SPAN_TOLERANCE_050", 0.50)
# # SPAN_TOLERANCE_MAX_FRACTION = env_float("SPAN_TOLERANCE_MAX_FRACTION", 0.25)
# # SPAN_TOLERANCE_MIN_SEC = env_float("SPAN_TOLERANCE_MIN_SEC", 0.25)
# # SPAN_EVAL_TOLERANCES = (SPAN_TOLERANCE_025, SPAN_TOLERANCE_050)

# # # Temporal IoU is computed from timestamps only (emotion labels are ignored).
# # # IoU@0.70 is gold-normalized: unmatched gold spans contribute zero.
# # TIMESTAMP_IOU_THRESHOLD = 0.70


# # # ============================================================
# # # Emotion helpers
# # # ============================================================


# # EMOTION_MAP = {
# #     "neu": "neutral",
# #     "fru": "frustration",
# #     "ang": "anger",
# #     "sad": "sadness",
# #     "hap": "happiness",
# #     "exc": "excitement",
# #     "sur": "surprise",
# #     "fea": "fear",
# #     "dis": "disgust",
# #     "oth": "other",
# #     "xxx": "unknown",
# #     "1": "happiness",
# #     "2": "sadness",
# #     "3": "neutral",
# #     "4": "anger",
# #     "5": "surprise",
# #     "6": "disgust",
# #     "7": "fear",
# #     "neutral": "neutral",
# #     "frustration": "frustration",
# #     "anger": "anger",
# #     "angry": "anger",
# #     "sadness": "sadness",
# #     "sad": "sadness",
# #     "happiness": "happiness",
# #     "happy": "happiness",
# #     "joy": "happiness",
# #     "excitement": "excitement",
# #     "disgusted": "disgust",
# #     "amused": "happiness",
# #     "surprise": "surprise",
# #     "fear": "fear",
# #     "disgust": "disgust",
# #     "other": "other",
# #     "sleepy": "other",
# #     "unknown": "unknown",
# # }


# # # Canonical evaluation labels used to seed per-class metric buckets.
# # # Valid labels observed only at evaluation time are still added dynamically.
# # EMOTION_AUXILIARY_LABELS = tuple(
# #     sorted(set(EMOTION_MAP.values()) - {"other", "unknown"})
# # )


# # def normalize_emotion_label(label: Any) -> str:
# #     if label is None:
# #         return "unknown"
# #     key = str(label).strip().lower().strip(".")
# #     return EMOTION_MAP.get(key, key)


# # def extract_emotions_from_text(text: str) -> List[str]:
# #     if not text:
# #         return []
# #     matches = re.findall(r"\[emotion\]\s*([A-Za-z0-9_+-]+)", text, flags=re.IGNORECASE)
# #     return [normalize_emotion_label(m) for m in matches]


# # def extract_emotion_from_text(text: str) -> str:
# #     emotions = extract_emotions_from_text(text)
# #     return emotions[-1] if emotions else "unknown"


# # def normalize_emotions_in_text(text: str) -> str:
# #     if not text:
# #         return text

# #     def repl(match: re.Match) -> str:
# #         return f"[emotion] {normalize_emotion_label(match.group(1))}"

# #     return re.sub(r"\[emotion\]\s*([A-Za-z0-9_+-]+)", repl, text, flags=re.IGNORECASE)


# # def precision_recall_f1_from_counts(tp, fp, fn):
# #     """Return precision, recall, and F1 from non-negative counts."""
# #     tp = float(tp)
# #     fp = float(fp)
# #     fn = float(fn)

# #     precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
# #     recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
# #     f1 = (
# #         2.0 * precision * recall / (precision + recall)
# #         if (precision + recall) > 0
# #         else 0.0
# #     )
# #     return precision, recall, f1


# # # ============================================================
# # # Timestamp helpers
# # # ============================================================


# # def make_timestamp_tokens(max_time: float = 30.0, step: float = 0.25) -> List[str]:
# #     return [f"<|{i * step:.2f}|>" for i in range(int(max_time / step) + 1)]


# # def quantize_timestamps(text: str, max_time: float = 30.0, step: float = 0.25) -> str:
# #     if not text:
# #         return text

# #     def repl(match: re.Match) -> str:
# #         t = float(match.group(1))
# #         t = max(0.0, min(t, max_time))
# #         q = round(t / step) * step
# #         q = max(0.0, min(q, max_time))
# #         return f"<|{q:.2f}|>"

# #     return re.sub(r"<\|(\d+(?:\.\d+)?)\|>", repl, text)


# # def parse_ts_token(token: str) -> Optional[float]:
# #     match = re.match(r"<\|(\d+(?:\.\d+)?)\|>", token)
# #     if not match:
# #         return None
# #     return float(match.group(1))


# # def extract_timestamp_spans(text: str) -> List[Tuple[float, float]]:
# #     """Extract spans from generated/gold text.

# #     Primary expected format:
# #       from <|0.00|>s to <|1.25|>s

# #     Fallback:
# #       Pair consecutive timestamp tokens in order.
# #     """
# #     if not text:
# #         return []

# #     spans: List[Tuple[float, float]] = []
# #     pattern = re.compile(
# #         r"from\s*<\|(\d+(?:\.\d+)?)\|>\s*s?\s*to\s*<\|(\d+(?:\.\d+)?)\|>\s*s?",
# #         flags=re.IGNORECASE,
# #     )
# #     for match in pattern.finditer(text):
# #         spans.append((float(match.group(1)), float(match.group(2))))

# #     if spans:
# #         return spans

# #     tokens = re.findall(r"<\|\d+(?:\.\d+)?\|>", text)
# #     values = [parse_ts_token(token) for token in tokens]
# #     values = [v for v in values if v is not None]
# #     if len(values) < 2:
# #         return []

# #     return [(values[i], values[i + 1]) for i in range(0, len(values) - 1, 2)]


# # def emotion_f1_averages_from_class_counts(class_counts):
# #     """Compute macro and support-weighted F1 from per-emotion counts.

# #     Macro F1 is the unweighted mean of the per-class F1 values for emotions
# #     with gold support in the evaluated split. Weighted F1 uses each class's
# #     gold support as its weight. Both metrics use the original emotion labels;
# #     the optional fear/frustration equivalence is intentionally limited to its
# #     separate accuracy metric.
# #     """
# #     per_class_f1 = {}
# #     supported_f1_values = []
# #     weighted_f1_sum = 0.0
# #     total_support = 0

# #     for label, counts in (class_counts or {}).items():
# #         true_positive = int(counts.get("true_positive", 0) or 0)
# #         predicted = int(counts.get("predicted", 0) or 0)
# #         support = int(counts.get("support", 0) or 0)
# #         false_positive = max(0, predicted - true_positive)
# #         false_negative = max(0, support - true_positive)
# #         _, _, f1 = precision_recall_f1_from_counts(
# #             true_positive,
# #             false_positive,
# #             false_negative,
# #         )
# #         per_class_f1[label] = f1

# #         if support > 0:
# #             supported_f1_values.append(f1)
# #             weighted_f1_sum += support * f1
# #             total_support += support

# #     return {
# #         "macro_f1": (
# #             sum(supported_f1_values) / len(supported_f1_values)
# #             if supported_f1_values
# #             else 0.0
# #         ),
# #         "weighted_f1": (
# #             weighted_f1_sum / total_support
# #             if total_support > 0
# #             else 0.0
# #         ),
# #         "per_class_f1": per_class_f1,
# #         "total_support": total_support,
# #     }

# # def emotion_class_counts_from_segments(
# #     gold_segments,
# #     selected_pred_segments,
# #     matched_pairs,
# # ):
# #     """Build per-class TP/prediction/support counts for multi-span emotion F1.

# #     This follows the existing gold-anchored emotion policy: all valid gold
# #     segments contribute support, only temporally selected predictions contribute
# #     predicted counts, and an exact label match within a matched pair contributes
# #     a true positive. Unmatched predictions remain excluded, matching the current
# #     multi-span emotion precision/recall/F1 definition.
# #     """
# #     counts = {}

# #     def bucket(label):
# #         label = normalize_emotion_label(label)
# #         if label in {"unknown", "other"}:
# #             return None
# #         if label not in counts:
# #             counts[label] = {
# #                 "true_positive": 0,
# #                 "predicted": 0,
# #                 "support": 0,
# #             }
# #         return counts[label]

# #     gold_by_index = {segment["index"]: segment for segment in gold_segments}
# #     pred_by_index = {
# #         segment["index"]: segment
# #         for segment in selected_pred_segments
# #     }

# #     for segment in gold_segments:
# #         label_bucket = bucket(segment.get("emotion"))
# #         if label_bucket is not None:
# #             label_bucket["support"] += 1

# #     for segment in selected_pred_segments:
# #         label_bucket = bucket(segment.get("emotion"))
# #         if label_bucket is not None:
# #             label_bucket["predicted"] += 1

# #     for gold_idx, pred_idx in matched_pairs:
# #         gold_segment = gold_by_index.get(gold_idx)
# #         pred_segment = pred_by_index.get(pred_idx)
# #         if gold_segment is None or pred_segment is None:
# #             continue

# #         gold_label = normalize_emotion_label(gold_segment.get("emotion"))
# #         pred_label = normalize_emotion_label(pred_segment.get("emotion"))
# #         if gold_label == pred_label and gold_label not in {"unknown", "other"}:
# #             bucket(gold_label)["true_positive"] += 1

# #     return counts

# # def fear_frustration_merged_match(gold_emotion, pred_emotion):
# #     """Return True for an exact match or a fear/frustration interchange."""
# #     gold_emotion = normalize_emotion_label(gold_emotion)
# #     pred_emotion = normalize_emotion_label(pred_emotion)
# #     if gold_emotion == pred_emotion:
# #         return True
# #     return {
# #         gold_emotion,
# #         pred_emotion,
# #     } == {"fear", "frustration"}

# # def clean_span(span):
# #     """Convert a parsed span to floats; return None if it is unusable."""
# #     if span is None or len(span) != 2:
# #         return None

# #     try:
# #         start = float(span[0])
# #         end = float(span[1])
# #     except Exception:
# #         return None

# #     if not np.isfinite(start) or not np.isfinite(end):
# #         return None
# #     if end <= start:
# #         return None

# #     return (start, end)


# # def build_segments(emotions, spans):
# #     """Pair ordered emotion labels and spans without silently dropping extras.

# #     The returned list length is max(number of emotions, number of spans). A
# #     missing emotion becomes ``unknown`` and a missing/invalid span becomes None.
# #     This lets extra malformed output segments be penalized by segment precision.
# #     """
# #     emotions = list(emotions or [])
# #     spans = list(spans or [])
# #     n = max(len(emotions), len(spans))

# #     segments = []
# #     for i in range(n):
# #         emotion = (
# #             normalize_emotion_label(emotions[i])
# #             if i < len(emotions)
# #             else "unknown"
# #         )
# #         span = clean_span(spans[i]) if i < len(spans) else None
# #         segments.append({
# #             "index": i,
# #             "emotion": emotion,
# #             "span": span,
# #         })

# #     return segments


# # def span_overlap_and_iou(span_a, span_b):
# #     a_start, a_end = span_a
# #     b_start, b_end = span_b

# #     overlap = max(0.0, min(a_end, b_end) - max(a_start, b_start))
# #     union = max(a_end, b_end) - min(a_start, b_start)
# #     iou = overlap / union if union > 0 else 0.0
# #     return overlap, iou

# # def timestamp_overlap_metrics(
# #     gold_segments,
# #     pred_segments,
# #     matched_pairs,
# #     raw_gold_span_count,
# #     iou_threshold=TIMESTAMP_IOU_THRESHOLD,
# # ):
# #     """Return gold-normalized temporal overlap metrics.

# #     Matching follows the evaluator's existing gold-anchored, monotonic,
# #     one-to-one policy. Mean temporal IoU is the sum of matched-pair IoUs divided
# #     by the number of gold spans, so every unmatched or invalid gold span adds a
# #     zero. IoU@threshold is the fraction of gold spans whose matched prediction
# #     reaches the requested IoU threshold. Emotion labels do not affect either
# #     metric.
# #     """
# #     gold_by_index = {segment["index"]: segment for segment in gold_segments}
# #     pred_by_index = {segment["index"]: segment for segment in pred_segments}

# #     iou_sum = 0.0
# #     hits_at_threshold = 0

# #     for gold_idx, pred_idx in matched_pairs:
# #         gold_span = gold_by_index[gold_idx].get("span")
# #         pred_span = pred_by_index[pred_idx].get("span")
# #         if gold_span is None or pred_span is None:
# #             continue

# #         _, iou = span_overlap_and_iou(gold_span, pred_span)
# #         iou_sum += float(iou)
# #         hits_at_threshold += int(iou >= float(iou_threshold))

# #     gold_count = int(raw_gold_span_count)
# #     return {
# #         "iou_sum": iou_sum,
# #         "hits_at_threshold": int(hits_at_threshold),
# #         "gold": gold_count,
# #         "mean_iou": iou_sum / gold_count if gold_count > 0 else 0.0,
# #         "iou_at_threshold": (
# #             hits_at_threshold / gold_count
# #             if gold_count > 0
# #             else 0.0
# #         ),
# #     }


# # def effective_span_tolerance(gold_span, nominal_tolerance):
# #     """Adaptive boundary tolerance for one gold segment.

# #     effective tolerance = min(
# #         nominal tolerance,
# #         max(one timestamp step, 25% of gold duration),
# #     )
# #     """
# #     gold_start, gold_end = gold_span
# #     duration = max(0.0, float(gold_end) - float(gold_start))
# #     duration_based = SPAN_TOLERANCE_MAX_FRACTION * duration
# #     return min(
# #         float(nominal_tolerance),
# #         max(float(SPAN_TOLERANCE_MIN_SEC), duration_based),
# #     )


# # def match_segments_by_time(gold_segments, pred_segments):
# #     """Gold-anchored, monotonic, one-to-one maximum-overlap matching.

# #     Matching is based only on timestamps, never emotion labels. A predicted
# #     segment is eligible for a gold segment only when their intersection has
# #     positive duration. Dynamic programming selects a chronological one-to-one
# #     assignment that maximizes the total duration of gold spans covered by the
# #     selected predictions.

# #     Tie-breaking is deterministic:
# #       1) larger total intersection duration
# #       2) more matched gold spans
# #       3) larger total IoU
# #       4) smaller total start/end boundary error

# #     Predicted segments that are not selected are intentionally excluded from
# #     the primary emotion, duration, and span metrics. They are returned through
# #     per-sample diagnostics as unmatched predictions so noisy, incompletely
# #     annotated audio does not create false penalties.

# #     Returns pairs of original segment indices: [(gold_idx, pred_idx), ...].
# #     """
# #     gold_entries = [
# #         (segment["index"], segment["span"])
# #         for segment in gold_segments
# #         if segment["span"] is not None
# #     ]
# #     pred_entries = [
# #         (segment["index"], segment["span"])
# #         for segment in pred_segments
# #         if segment["span"] is not None
# #     ]

# #     gold_entries.sort(key=lambda item: (item[1][0], item[1][1], item[0]))
# #     pred_entries.sort(key=lambda item: (item[1][0], item[1][1], item[0]))

# #     memo = {}

# #     def better(a, b):
# #         # total_overlap, num_matches, total_iou, total_boundary_error, pairs
# #         if abs(a[0] - b[0]) > 1e-12:
# #             return a if a[0] > b[0] else b
# #         if a[1] != b[1]:
# #             return a if a[1] > b[1] else b
# #         if abs(a[2] - b[2]) > 1e-12:
# #             return a if a[2] > b[2] else b
# #         if abs(a[3] - b[3]) > 1e-12:
# #             return a if a[3] < b[3] else b
# #         return a

# #     def solve(gold_pos, pred_pos):
# #         key = (gold_pos, pred_pos)
# #         if key in memo:
# #             return memo[key]

# #         if gold_pos >= len(gold_entries) or pred_pos >= len(pred_entries):
# #             result = (0.0, 0, 0.0, 0.0, ())
# #             memo[key] = result
# #             return result

# #         best = solve(gold_pos + 1, pred_pos)
# #         best = better(best, solve(gold_pos, pred_pos + 1))

# #         gold_idx, gold_span = gold_entries[gold_pos]
# #         pred_idx, pred_span = pred_entries[pred_pos]

# #         overlap, iou = span_overlap_and_iou(gold_span, pred_span)
# #         start_error = abs(pred_span[0] - gold_span[0])
# #         end_error = abs(pred_span[1] - gold_span[1])

# #         if overlap > 0.0:
# #             (
# #                 next_overlap,
# #                 next_matches,
# #                 next_iou,
# #                 next_boundary_error,
# #                 next_pairs,
# #             ) = solve(
# #                 gold_pos + 1,
# #                 pred_pos + 1,
# #             )
# #             matched = (
# #                 next_overlap + overlap,
# #                 next_matches + 1,
# #                 next_iou + iou,
# #                 next_boundary_error + start_error + end_error,
# #                 ((gold_idx, pred_idx),) + next_pairs,
# #             )
# #             best = better(best, matched)

# #         memo[key] = best
# #         return best

# #     return list(solve(0, 0)[4])


# # def frame_label_sets(segments, frame_step=0.25, max_time=30.0, is_gold=False):
# #     """Map each 0.25-second frame to the set of active emotion labels."""
# #     frame_step = float(frame_step)
# #     max_time = float(max_time)
# #     max_frames = int(np.ceil(max_time / frame_step))
# #     frame_to_labels = defaultdict(set)

# #     for segment in segments:
# #         span = segment.get("span")
# #         if span is None:
# #             continue

# #         start = max(0.0, min(float(span[0]), max_time))
# #         end = max(0.0, min(float(span[1]), max_time))
# #         if end <= start:
# #             continue

# #         emotion = normalize_emotion_label(segment.get("emotion"))
# #         if emotion == "unknown":
# #             if is_gold:
# #                 # Evaluation gold is filtered before this point, but do not create
# #                 # an artificial gold class if malformed data slips through.
# #                 continue
# #             emotion = "__invalid_or_missing_emotion__"

# #         first_frame = max(0, int(np.floor(start / frame_step + 1e-9)))
# #         end_frame_exclusive = min(
# #             max_frames,
# #             int(np.ceil(end / frame_step - 1e-9)),
# #         )

# #         for frame_idx in range(first_frame, end_frame_exclusive):
# #             frame_to_labels[frame_idx].add(emotion)

# #     return frame_to_labels


# # def framewise_duration_counts(
# #     gold_segments,
# #     pred_segments,
# #     frame_step=0.25,
# #     max_time=30.0,
# # ):
# #     """Framewise emotion-duration TP/FP/FN using label sets per frame."""
# #     gold_frames = frame_label_sets(
# #         gold_segments,
# #         frame_step=frame_step,
# #         max_time=max_time,
# #         is_gold=True,
# #     )
# #     pred_frames = frame_label_sets(
# #         pred_segments,
# #         frame_step=frame_step,
# #         max_time=max_time,
# #         is_gold=False,
# #     )

# #     tp = 0
# #     fp = 0
# #     fn = 0

# #     all_frame_indices = set(gold_frames) | set(pred_frames)
# #     for frame_idx in all_frame_indices:
# #         gold_labels = gold_frames.get(frame_idx, set())
# #         pred_labels = pred_frames.get(frame_idx, set())

# #         tp += len(gold_labels & pred_labels)
# #         fp += len(pred_labels - gold_labels)
# #         fn += len(gold_labels - pred_labels)

# #     return {"tp": tp, "fp": fp, "fn": fn}


# # def span_detection_counts(
# #     gold_segments,
# #     pred_segments,
# #     matched_pairs,
# #     nominal_tolerance,
# #     raw_gold_span_count,
# #     evaluated_pred_span_count,
# # ):
# #     """Count correct spans after gold-anchored prediction selection."""
# #     gold_by_index = {segment["index"]: segment for segment in gold_segments}
# #     pred_by_index = {segment["index"]: segment for segment in pred_segments}

# #     correct = 0
# #     for gold_idx, pred_idx in matched_pairs:
# #         gold_span = gold_by_index[gold_idx].get("span")
# #         pred_span = pred_by_index[pred_idx].get("span")
# #         if gold_span is None or pred_span is None:
# #             continue

# #         tolerance = effective_span_tolerance(gold_span, nominal_tolerance)
# #         start_ok = abs(pred_span[0] - gold_span[0]) <= tolerance
# #         end_ok = abs(pred_span[1] - gold_span[1]) <= tolerance
# #         correct += int(start_ok and end_ok)

# #     return {
# #         "correct": int(correct),
# #         "gold": int(raw_gold_span_count),
# #         "pred": int(evaluated_pred_span_count),
# #     }






# # def evaluation_metrics_for_sample(
# #     gold_emotions,
# #     gold_spans,
# #     pred_emotions,
# #     pred_spans,
# #     frame_step=0.25,
# #     max_time=30.0,
# # ):
# #     """Compute only the agreed single-span or multi-span evaluation metrics."""
# #     gold_emotions = [
# #         normalize_emotion_label(emotion)
# #         for emotion in (gold_emotions or [])
# #     ]
# #     pred_emotions = [
# #         normalize_emotion_label(emotion)
# #         for emotion in (pred_emotions or [])
# #     ]
# #     gold_spans = list(gold_spans or [])
# #     pred_spans = list(pred_spans or [])

# #     gold_segments = build_segments(gold_emotions, gold_spans)
# #     pred_segments = build_segments(pred_emotions, pred_spans)
# #     matched_pairs = match_segments_by_time(gold_segments, pred_segments)

# #     selected_pred_indices = {
# #         pred_idx
# #         for _, pred_idx in matched_pairs
# #     }
# #     selected_pred_segments = [
# #         segment
# #         for segment in pred_segments
# #         if segment["index"] in selected_pred_indices
# #     ]
# #     unmatched_pred_segment_indices = [
# #         segment["index"]
# #         for segment in pred_segments
# #         if segment["index"] not in selected_pred_indices
# #     ]

# #     # Only the prediction selected by maximum temporal overlap for each gold
# #     # span contributes to the primary metrics. The selected prediction keeps
# #     # its original boundaries; it is never cropped to the gold interval.
# #     duration_counts = framewise_duration_counts(
# #         gold_segments,
# #         selected_pred_segments,
# #         frame_step=frame_step,
# #         max_time=max_time,
# #     )
# #     duration_precision, duration_recall, duration_f1 = precision_recall_f1_from_counts(
# #         duration_counts["tp"],
# #         duration_counts["fp"],
# #         duration_counts["fn"],
# #     )

# #     timestamp_metrics = timestamp_overlap_metrics(
# #         gold_segments=gold_segments,
# #         pred_segments=pred_segments,
# #         matched_pairs=matched_pairs,
# #         raw_gold_span_count=len(gold_spans),
# #     )

# #     span_metrics = {}
# #     for nominal_tolerance in SPAN_EVAL_TOLERANCES:
# #         counts = span_detection_counts(
# #             gold_segments=gold_segments,
# #             pred_segments=pred_segments,
# #             matched_pairs=matched_pairs,
# #             nominal_tolerance=nominal_tolerance,
# #             raw_gold_span_count=len(gold_spans),
# #             evaluated_pred_span_count=len(selected_pred_segments),
# #         )
# #         precision, recall, f1 = precision_recall_f1_from_counts(
# #             counts["correct"],
# #             counts["pred"] - counts["correct"],
# #             counts["gold"] - counts["correct"],
# #         )
# #         key = f"{nominal_tolerance:.2f}"
# #         span_metrics[key] = {
# #             **counts,
# #             "precision": precision,
# #             "recall": recall,
# #             "f1": f1,
# #         }

# #     is_single_span = len(gold_spans) == 1
# #     output = {
# #         "sample_type": "single_span" if is_single_span else "multi_span",
# #         "matching_policy": "gold_anchored_maximum_overlap",
# #         "matched_segment_pairs": matched_pairs,
# #         "selected_pred_segment_indices": sorted(selected_pred_indices),
# #         "unmatched_pred_segment_indices": unmatched_pred_segment_indices,
# #         "total_predicted_segments": len(pred_segments),
# #         "selected_predicted_segments": len(selected_pred_segments),
# #         "unmatched_predicted_segments": len(unmatched_pred_segment_indices),
# #         "duration_tp": duration_counts["tp"],
# #         "duration_fp": duration_counts["fp"],
# #         "duration_fn": duration_counts["fn"],
# #         "duration_precision": duration_precision,
# #         "duration_recall": duration_recall,
# #         "duration_f1": duration_f1,
# #         "timestamp_iou_sum": timestamp_metrics["iou_sum"],
# #         "timestamp_iou_hits_at_0.70": timestamp_metrics[
# #             "hits_at_threshold"
# #         ],
# #         "timestamp_iou_gold": timestamp_metrics["gold"],
# #         "timestamp_mean_iou": timestamp_metrics["mean_iou"],
# #         "timestamp_iou_at_0.70": timestamp_metrics[
# #             "iou_at_threshold"
# #         ],
# #         "span_metrics": span_metrics,
# #     }

# #     if is_single_span:
# #         gold_emotion = gold_emotions[0] if gold_emotions else "unknown"
# #         gold_span = gold_segments[0]["span"] if gold_segments else None
# #         matched_pred_idx = next(
# #             (
# #                 pred_idx
# #                 for gold_idx, pred_idx in matched_pairs
# #                 if gold_idx == 0
# #             ),
# #             None,
# #         )
# #         primary_prediction = (
# #             pred_segments[matched_pred_idx]["emotion"]
# #             if matched_pred_idx is not None
# #             else "unknown"
# #         )
# #         emotion_correct = int(primary_prediction == gold_emotion)
# #         emotion_fear_frustration_merged_correct = int(
# #             fear_frustration_merged_match(
# #                 gold_emotion,
# #                 primary_prediction,
# #             )
# #         )

# #         # Hit accuracy is the forgiving single-span emotion metric. Standard
# #         # accuracy evaluates only the primary (maximum-overlap) prediction.
# #         # Hit accuracy instead succeeds when *any* predicted segment that
# #         # overlaps the gold span carries the correct emotion label.
# #         emotion_hit_correct = 0
# #         if gold_emotion != "unknown" and gold_span is not None:
# #             for pred_segment in pred_segments:
# #                 pred_span = pred_segment.get("span")
# #                 if (
# #                     pred_span is None
# #                     or pred_segment.get("emotion") != gold_emotion
# #                 ):
# #                     continue
# #                 overlap, _ = span_overlap_and_iou(gold_span, pred_span)
# #                 if overlap > 0.0:
# #                     emotion_hit_correct = 1
# #                     break

# #         output.update({
# #             "gold_emotion": gold_emotion,
# #             "primary_pred_emotion": primary_prediction,
# #             "emotion_correct": emotion_correct,
# #             "emotion_fear_frustration_merged_correct": (
# #                 emotion_fear_frustration_merged_correct
# #             ),
# #             "emotion_hit_correct": emotion_hit_correct,
# #         })
# #     else:
# #         gold_by_index = {segment["index"]: segment for segment in gold_segments}
# #         pred_by_index = {segment["index"]: segment for segment in pred_segments}

# #         emotion_tp = 0
# #         for gold_idx, pred_idx in matched_pairs:
# #             gold_emotion = gold_by_index[gold_idx]["emotion"]
# #             pred_emotion = pred_by_index[pred_idx]["emotion"]
# #             emotion_tp += int(
# #                 gold_emotion != "unknown"
# #                 and gold_emotion == pred_emotion
# #             )

# #         emotion_gold = len(gold_segments)
# #         # Unmatched predictions are reported separately but are not false
# #         # positives in the gold-anchored primary emotion metric.
# #         emotion_pred = len(selected_pred_segments)
# #         emotion_precision, emotion_recall, emotion_f1 = precision_recall_f1_from_counts(
# #             emotion_tp,
# #             emotion_pred - emotion_tp,
# #             emotion_gold - emotion_tp,
# #         )
# #         emotion_per_class_counts = emotion_class_counts_from_segments(
# #             gold_segments=gold_segments,
# #             selected_pred_segments=selected_pred_segments,
# #             matched_pairs=matched_pairs,
# #         )
# #         output.update({
# #             "emotion_tp": emotion_tp,
# #             "emotion_gold": emotion_gold,
# #             "emotion_pred": emotion_pred,
# #             "emotion_segment_precision": emotion_precision,
# #             "emotion_segment_recall": emotion_recall,
# #             "emotion_segment_f1": emotion_f1,
# #             "emotion_per_class_counts": emotion_per_class_counts,
# #         })

# #     return output


# # # ============================================================
# # # Record parsing
# # # ============================================================


# # def get_target_text(record: Dict[str, Any]) -> str:
# #     for key in ["final_target_text", "target_text", "pseudo_target", "text"]:
# #         value = record.get(key)
# #         if isinstance(value, str) and value.strip():
# #             return value.strip()

# #     for event in record.get("events", []):
# #         if not isinstance(event, dict):
# #             continue
# #         for key in ["final_target_text", "target_text", "pseudo_target", "text"]:
# #             value = event.get(key)
# #             if isinstance(value, str) and value.strip():
# #                 return value.strip()

# #     return ""


# # def get_gold_spans(record: Dict[str, Any]) -> List[Tuple[float, float]]:
# #     target = get_target_text(record)
# #     spans = extract_timestamp_spans(target)
# #     if spans:
# #         return spans

# #     spans = []
# #     for event in record.get("events", []):
# #         if not isinstance(event, dict):
# #             continue
# #         start = event.get("start", event.get("start_sec"))
# #         end = event.get("end", event.get("end_sec"))
# #         if start is None or end is None:
# #             continue
# #         try:
# #             spans.append((float(start), float(end)))
# #         except Exception:
# #             continue
# #     return spans


# # def get_gold_emotions(record: Dict[str, Any]) -> List[str]:
# #     target = get_target_text(record)
# #     emotions = [e for e in extract_emotions_from_text(target) if e != "unknown"]
# #     if emotions:
# #         return emotions

# #     source_emotions = record.get("source_emotions")
# #     if isinstance(source_emotions, list):
# #         emotions = [normalize_emotion_label(e) for e in source_emotions]
# #         emotions = [e for e in emotions if e != "unknown"]
# #         if emotions:
# #             return emotions

# #     if record.get("emotion") is not None:
# #         emotion = normalize_emotion_label(record.get("emotion"))
# #         if emotion != "unknown":
# #             return [emotion]

# #     emotions = []
# #     for event in record.get("events", []):
# #         if isinstance(event, dict) and event.get("emotion") is not None:
# #             emotion = normalize_emotion_label(event.get("emotion"))
# #             if emotion != "unknown":
# #                 emotions.append(emotion)
# #     return emotions


# # def keep_eval_sample(record: Dict[str, Any]) -> bool:
# #     bad_emotions = {"unknown", "xxx", "oth", "other", None}
# #     gold_emotions = get_gold_emotions(record)
# #     if not gold_emotions or all(em in bad_emotions for em in gold_emotions):
# #         return False
# #     return len(get_gold_spans(record)) > 0


# # # ============================================================
# # # Audio helpers and dataset
# # # ============================================================


# # def extract_audio(video_path: Path, wav_path: Path, sr: int = 16000) -> Path:
# #     video_path = Path(video_path)
# #     wav_path = Path(wav_path)
# #     wav_path.parent.mkdir(parents=True, exist_ok=True)
# #     if wav_path.exists():
# #         return wav_path
# #     subprocess.run(
# #         ["ffmpeg", "-y", "-i", str(video_path), "-ac", "1", "-ar", str(sr), str(wav_path)],
# #         check=True,
# #     )
# #     return wav_path


# # def load_audio(path: Path, sr: int = 16000, max_seconds: float = 30.0) -> np.ndarray:
# #     audio, _ = librosa.load(path, sr=sr, mono=True)
# #     audio = audio.astype(np.float32)
# #     max_len = int(sr * max_seconds)
# #     return audio[:max_len]


# # def resolve_media_path(record: Dict[str, Any], audio_root: Path, video_root: Path) -> Tuple[Optional[Path], Optional[str]]:
# #     audio_root = Path(audio_root)
# #     video_root = Path(video_root)

# #     audio_fields = [
# #         "audio_path_used_for_target",
# #         "audio_path",
# #         "trimmed_wav",
# #         "wide_whisper_audio_path",
# #         "original_audio_path",
# #         "source_wav",
# #     ]
# #     video_fields = ["video_path", "source_video", "media_path"]

# #     for key in audio_fields:
# #         if record.get(key):
# #             path = Path(record[key])
# #             return (path if path.is_absolute() else audio_root / path), "audio"

# #     for key in video_fields:
# #         if record.get(key):
# #             path = Path(record[key])
# #             return (path if path.is_absolute() else video_root / path), "video"

# #     for event in record.get("events", []):
# #         if not isinstance(event, dict):
# #             continue
# #         for key in audio_fields:
# #             if event.get(key):
# #                 path = Path(event[key])
# #                 return (path if path.is_absolute() else audio_root / path), "audio"
# #         for key in video_fields:
# #             if event.get(key):
# #                 path = Path(event[key])
# #                 return (path if path.is_absolute() else video_root / path), "video"

# #     return None, None


# # class AudioJsonlEvalDataset(Dataset):
# #     def __init__(
# #         self,
# #         name: str,
# #         jsonl_path: str,
# #         audio_root: Optional[str] = None,
# #         video_root: Optional[str] = None,
# #         sr: int = 16000,
# #         max_seconds: float = 30.0,
# #         timestamp_step: float = 0.25,
# #         cache_dir: str = "./cached_eval_audio",
# #         max_samples: Optional[int] = None,
# #         skip_bad_samples: bool = True,
# #     ):
# #         self.name = name
# #         self.jsonl_path = Path(jsonl_path)
# #         self.audio_root = Path(audio_root) if audio_root else self.jsonl_path.parent
# #         self.video_root = Path(video_root) if video_root else self.jsonl_path.parent
# #         self.sr = sr
# #         self.max_seconds = max_seconds
# #         self.timestamp_step = timestamp_step
# #         self.cache_dir = Path(cache_dir)
# #         self.samples: List[Dict[str, Any]] = []
# #         self.skip_bad_samples = skip_bad_samples

# #         skipped = defaultdict(int)
# #         warned_missing_media = 0

# #         if not self.jsonl_path.exists():
# #             print(f"[WARN] [{self.name}] Eval JSONL does not exist: {self.jsonl_path}")
# #             return

# #         with self.jsonl_path.open("r", encoding="utf-8") as f:
# #             for line_idx, line in enumerate(f, start=1):
# #                 if not line.strip():
# #                     continue
# #                 try:
# #                     record = json.loads(line)
# #                 except Exception as exc:
# #                     skipped["bad_json"] += 1
# #                     print(f"[WARN] [{self.name}] Bad JSON at line {line_idx}: {exc}")
# #                     if not skip_bad_samples:
# #                         raise
# #                     continue

# #                 try:
# #                     if not keep_eval_sample(record):
# #                         skipped["invalid_gold"] += 1
# #                         continue

# #                     media_path, media_type = resolve_media_path(record, self.audio_root, self.video_root)
# #                     if media_path is None:
# #                         skipped["missing_media_field"] += 1
# #                         continue

# #                     media_path = Path(media_path)
# #                     if not media_path.exists():
# #                         skipped["missing_media_file"] += 1
# #                         if warned_missing_media < 10:
# #                             print(f"[WARN] [{self.name}] Missing eval media file: {media_path}")
# #                             warned_missing_media += 1
# #                         continue

# #                     gold_text = get_target_text(record)
# #                     if not gold_text:
# #                         skipped["empty_gold_text"] += 1
# #                         continue

# #                     gold_text = normalize_emotions_in_text(gold_text)
# #                     gold_text = quantize_timestamps(gold_text, max_time=max_seconds, step=timestamp_step)

# #                     record_for_gold = dict(record)
# #                     record_for_gold["final_target_text"] = gold_text
# #                     gold_spans = get_gold_spans(record_for_gold)
# #                     gold_emotions = get_gold_emotions(record_for_gold)

# #                     self.samples.append(
# #                         {
# #                             "id": record.get("id", media_path.stem),
# #                             "dataset": record.get("dataset", name),
# #                             "dataset_name": name,
# #                             "record": record_for_gold,
# #                             "media_path": str(media_path),
# #                             "media_type": media_type,
# #                             "gold_text": gold_text,
# #                             "gold_emotions": gold_emotions,
# #                             "gold_emotion": gold_emotions[-1] if gold_emotions else "unknown",
# #                             "gold_spans": gold_spans,
# #                             "num_gold_spans": len(gold_spans),
# #                         }
# #                     )

# #                     if max_samples is not None and len(self.samples) >= max_samples:
# #                         break
# #                 except Exception as exc:
# #                     skipped["other_load_error"] += 1
# #                     print(f"[WARN] [{self.name}] Skipping eval line {line_idx} due to error: {repr(exc)}")
# #                     if not skip_bad_samples:
# #                         raise
# #                     continue

# #         print(f"[{self.name}] Loaded {len(self.samples)} eval samples.")
# #         if skipped:
# #             print(f"[{self.name}] Skipped eval samples: {dict(skipped)}")

# #     def __len__(self) -> int:
# #         return len(self.samples)

# #     def _get_audio_path(self, sample: Dict[str, Any]) -> Path:
# #         path = Path(sample["media_path"])
# #         if sample["media_type"] == "audio":
# #             return path
# #         safe_id = str(sample["id"]).replace("/", "_")
# #         wav_path = self.cache_dir / sample["dataset"] / f"{safe_id}.wav"
# #         return extract_audio(path, wav_path, sr=self.sr)

# #     def __getitem__(self, idx: int) -> Dict[str, Any]:
# #         sample = self.samples[idx]
# #         audio_path = self._get_audio_path(sample)
# #         audio = load_audio(audio_path, sr=self.sr, max_seconds=self.max_seconds)
# #         return {**sample, "audio": audio}


# # def load_eval_datasets(
# #     config_path: str,
# #     sr: int,
# #     max_seconds: float,
# #     timestamp_step: float,
# #     cache_dir: str,
# #     max_samples_per_dataset: Optional[int],
# #     skip_bad_samples: bool,
# # ) -> List[AudioJsonlEvalDataset]:
# #     path = Path(config_path)
# #     if not path.exists():
# #         raise FileNotFoundError(f"Eval config does not exist: {path}")
# #     with path.open("r", encoding="utf-8") as f:
# #         dataset_configs = json.load(f)
# #     if not isinstance(dataset_configs, list):
# #         raise ValueError(f"Eval config must be a list, got {type(dataset_configs).__name__}")

# #     datasets: List[AudioJsonlEvalDataset] = []
# #     for cfg_idx, cfg in enumerate(dataset_configs):
# #         if not isinstance(cfg, dict) or "name" not in cfg or "jsonl_path" not in cfg:
# #             print(f"[WARN] Bad eval config item {cfg_idx}; expected name/jsonl_path. Skipping: {cfg}")
# #             continue
# #         dataset = AudioJsonlEvalDataset(
# #             name=cfg["name"],
# #             jsonl_path=cfg["jsonl_path"],
# #             audio_root=cfg.get("audio_root"),
# #             video_root=cfg.get("video_root"),
# #             sr=sr,
# #             max_seconds=max_seconds,
# #             timestamp_step=timestamp_step,
# #             cache_dir=cache_dir,
# #             max_samples=max_samples_per_dataset,
# #             skip_bad_samples=skip_bad_samples,
# #         )
# #         if len(dataset) == 0:
# #             print(f"[WARN] Eval dataset {cfg['name']!r} loaded 0 valid samples; skipping.")
# #             continue
# #         datasets.append(dataset)
# #     return datasets


# # # ============================================================
# # # Prompt/generation helpers
# # # ============================================================


# # DEFAULT_NON_VANILLA_SYSTEM_PROMPT = (
# #     "You are an affective audio expert in emotion recognition.\n\n"
# #     "Guidelines:\n"
# #     "- Focus only on the audio.\n"
# #     "- Infer tone and speech before emotion.\n"
# #     "- Describe tone using audible cues such as pitch, loudness, speaking rate, "
# #     "pauses, hesitation, tension, shakiness, breathiness, emphasis, sighing, "
# #     "confidence, uncertainty, or sarcasm when clearly supported.\n"
# #     "- Use the acoustic evidence to support the emotion label.\n"
# #     "- Do not invent details that are not supported by the audio.\n"
# #     "- Use timestamp tokens exactly as provided.\n"
# #     "- Follow the requested output format exactly."
# # )

# # DEFAULT_NON_VANILLA_USER_PROMPT = (
# #     "Analyze the input audio and generate structured annotation(s) for emotion recognition.\n\n"
# #     "First determine each speaker segment's vocal tone and delivery from the audio, "
# #     "then output the final emotion label for that segment.\n\n"
# #     "For every detected segment, output exactly in this format:\n"
# #     "[speech] <speakerX>: \"transcript\" from <|0.00|>s to <|0.25|>s, "
# #     "[tone] tone description, [emotion] emotion label.\n\n"
# #     "Requirements:\n"
# #     "- Use valid timestamp tokens such as <|0.00|>, <|0.25|>, <|0.50|>, and so on.\n"
# #     "- Preserve the temporal order when there is more than one segment.\n"
# #     "- The emotion label must be the final affective interpretation of the audio."
# # )

# # DEFAULT_VANILLA_SYSTEM_PROMPT = (
# #     "You are an affective audio expert in emotion recognition. "
# #     "Use only audible evidence and follow the requested output format exactly."
# # )

# # DEFAULT_VANILLA_USER_PROMPT = (
# #     "Identify the emotion and speech time span for each audible segment.\n\n"
# #     "Output only one line per segment in temporal order, using exactly this format:\n"
# #     "from <|0.00|>s to <|0.25|>s, [emotion] emotion label.\n\n"
# #     "Do not output a transcript, tone description, explanation, or any extra text. "
# #     "Use valid timestamp tokens such as <|0.00|>, <|0.25|>, <|0.50|>, and so on."
# # )


# # class QwenAudioPromptBuilder:
# #     """Build the evaluation prompt selected for the current checkpoint."""

# #     def __init__(
# #         self,
# #         processor: AutoProcessor,
# #         system_prompt: str,
# #         user_prompt: str,
# #         prompt_variant: str,
# #     ):
# #         self.processor = processor
# #         self.system_prompt = system_prompt
# #         self.user_prompt = user_prompt
# #         self.prompt_variant = prompt_variant

# #     def build_prompt_only(self) -> List[Dict[str, Any]]:
# #         return [
# #             {"role": "system", "content": [{"type": "text", "text": self.system_prompt}]},
# #             {
# #                 "role": "user",
# #                 "content": [{"type": "audio"}, {"type": "text", "text": self.user_prompt}],
# #             },
# #         ]


# # def select_checkpoint_prompts(
# #     checkpoint: str,
# #     args: argparse.Namespace,
# # ) -> Tuple[str, str, str]:
# #     """Select prompts from the checkpoint name/path.

# #     Any checkpoint whose full path contains ``args.vanilla_keyword``
# #     (case-insensitive) uses the vanilla prompt. All other checkpoints use the
# #     non-vanilla prompt.
# #     """
# #     keyword = str(args.vanilla_keyword).strip().lower()
# #     is_vanilla = bool(keyword) and keyword in str(checkpoint).lower()

# #     if is_vanilla:
# #         return "vanilla", args.vanilla_system_prompt, args.vanilla_user_prompt
# #     return "non_vanilla", args.non_vanilla_system_prompt, args.non_vanilla_user_prompt


# # @torch.no_grad()
# # def generate_predictions_batch(
# #     model: torch.nn.Module,
# #     processor: AutoProcessor,
# #     prompt_builder: QwenAudioPromptBuilder,
# #     audios: Sequence[np.ndarray],
# #     sr: int,
# #     max_new_tokens: int,
# # ) -> List[str]:
# #     if not audios:
# #         return []

# #     prompt_text = processor.apply_chat_template(
# #         prompt_builder.build_prompt_only(),
# #         add_generation_prompt=True,
# #         tokenize=False,
# #     )
# #     texts = [prompt_text] * len(audios)
# #     inputs = processor(
# #         text=texts,
# #         audio=list(audios),
# #         sampling_rate=sr,
# #         return_tensors="pt",
# #         padding=True,
# #     )
# #     device = get_model_device(model)
# #     inputs = {k: v.to(device) if hasattr(v, "to") else v for k, v in inputs.items()}
# #     input_len = inputs["input_ids"].shape[1]

# #     output_ids = model.generate(
# #         **inputs,
# #         max_new_tokens=max_new_tokens,
# #         do_sample=False,
# #     )
# #     gen_ids = output_ids[:, input_len:]
# #     return [
# #         prediction.strip()
# #         for prediction in processor.batch_decode(gen_ids, skip_special_tokens=False)
# #     ]


# # def generate_prediction(
# #     model: torch.nn.Module,
# #     processor: AutoProcessor,
# #     prompt_builder: QwenAudioPromptBuilder,
# #     audio: np.ndarray,
# #     sr: int,
# #     max_new_tokens: int,
# # ) -> str:
# #     return generate_predictions_batch(
# #         model=model,
# #         processor=processor,
# #         prompt_builder=prompt_builder,
# #         audios=[audio],
# #         sr=sr,
# #         max_new_tokens=max_new_tokens,
# #     )[0]


# # def count_target_segments(text: str) -> int:
# #     if not text:
# #         return 1
# #     return max(
# #         1,
# #         len(re.findall(r"\[speech\]", text, flags=re.IGNORECASE)),
# #         len(re.findall(r"\[emotion\]", text, flags=re.IGNORECASE)),
# #         len(extract_timestamp_spans(text)),
# #     )


# # def scaled_max_new_tokens_for_target(
# #     base_max_new_tokens: int,
# #     target_text: str,
# #     cap: Optional[int],
# #     auto_scale: bool,
# #     tokens_per_segment: int,
# # ) -> int:
# #     if not auto_scale:
# #         return int(base_max_new_tokens)
# #     n_segments = count_target_segments(target_text)
# #     scaled = max(int(base_max_new_tokens), n_segments * int(tokens_per_segment))
# #     if cap is not None:
# #         scaled = min(scaled, int(cap))
# #     return int(scaled)


# # # ============================================================
# # # Single-GPU helpers
# # # ============================================================


# # def setup_single_gpu(gpu_id: int) -> None:
# #     """Configure one process on one CUDA device.

# #     Launch this script with plain ``python``. Using torchrun or a multi-process
# #     Accelerate launch is rejected to prevent duplicate checkpoint evaluation.
# #     """
# #     world_size = int(os.environ.get("WORLD_SIZE", "1"))
# #     if world_size > 1:
# #         raise RuntimeError(
# #             "This evaluator is single-GPU only. Run it with `python script.py`, "
# #             "not `torchrun` or `accelerate launch --num_processes > 1`."
# #         )

# #     if torch.cuda.is_available():
# #         if gpu_id < 0 or gpu_id >= torch.cuda.device_count():
# #             raise ValueError(
# #                 f"Invalid --gpu_id={gpu_id}; visible CUDA device count is "
# #                 f"{torch.cuda.device_count()}."
# #             )
# #         torch.cuda.set_device(gpu_id)
# #         print(f"Using single GPU: cuda:{gpu_id} ({torch.cuda.get_device_name(gpu_id)})")
# #     else:
# #         print("[WARN] CUDA is unavailable; evaluation will fall back to CPU.")


# # def is_distributed() -> bool:
# #     return False


# # def distributed_barrier() -> None:
# #     return None


# # def get_rank() -> int:
# #     return 0


# # def get_world_size() -> int:
# #     return 1


# # def get_local_rank() -> int:
# #     return 0


# # def gather_object_from_all_ranks(obj: Any) -> List[Any]:
# #     return [obj]


# # def get_model_device(model: torch.nn.Module) -> torch.device:
# #     try:
# #         return next(model.parameters()).device
# #     except StopIteration:
# #         return torch.device("cuda" if torch.cuda.is_available() else "cpu")


# # def clear_gpu_cache() -> None:
# #     if torch.cuda.is_available():
# #         try:
# #             torch.cuda.empty_cache()
# #         except Exception as exc:
# #             print(f"[WARN] torch.cuda.empty_cache failed: {repr(exc)}")


# # def is_fatal_eval_exception(exc: Exception) -> bool:
# #     msg = str(exc).lower()
# #     fatal_terms = ["out of memory", "hip out of memory", "cuda out of memory"]
# #     return any(term in msg for term in fatal_terms)


# # # ============================================================
# # # Model/checkpoint loading
# # # ============================================================


# # def safe_name_for_file(name: str) -> str:
# #     return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(name)).strip("_") or "item"


# # def parse_checkpoint_step(checkpoint: str) -> Optional[int]:
# #     text = str(checkpoint)
# #     patterns = [r"checkpoint[-_](\d+)", r"step[-_](\d+)"]
# #     for pattern in patterns:
# #         matches = re.findall(pattern, text, flags=re.IGNORECASE)
# #         if matches:
# #             return int(matches[-1])

# #     checkpoint_path = Path(checkpoint)
# #     metadata_path = checkpoint_path / "best_checkpoint_metrics.json"
# #     if metadata_path.exists():
# #         try:
# #             with metadata_path.open("r", encoding="utf-8") as f:
# #                 metadata = json.load(f)
# #             step = metadata.get("step")
# #             if step is not None:
# #                 return int(step)
# #         except Exception as exc:
# #             print(
# #                 f"[WARN] Could not read checkpoint step from {metadata_path}: "
# #                 f"{repr(exc)}"
# #             )

# #     return None


# # def checkpoint_display_name(checkpoint: str, index: int) -> str:
# #     lower = str(checkpoint).strip().lower()
# #     if lower in {"base", "none", "model_id"}:
# #         return "base_model"
# #     path = Path(checkpoint)
# #     if path.exists():
# #         parent = path.parent.name
# #         name = path.name
# #         if name.startswith("checkpoint-") and parent:
# #             return safe_name_for_file(f"{parent}_{name}")
# #         return safe_name_for_file(name)
# #     return safe_name_for_file(f"checkpoint_{index}_{checkpoint}")


# # def prepare_processor(source: str, model_id: str, max_seconds: float, timestamp_step: float) -> AutoProcessor:
# #     """Load processor from checkpoint when possible, else from base model.

# #     Checkpoint-* directories created by Trainer often do not contain processor
# #     files, so falling back to MODEL_ID and re-adding timestamp tokens is expected.
# #     """
# #     source_path = Path(source)
# #     candidates: List[str] = []
# #     if source_path.exists():
# #         candidates.append(str(source_path))
# #     candidates.append(model_id)

# #     last_error: Optional[Exception] = None
# #     processor = None
# #     for candidate in candidates:
# #         try:
# #             processor = AutoProcessor.from_pretrained(candidate)
# #             print(f"Loaded processor from: {candidate}")
# #             break
# #         except Exception as exc:
# #             last_error = exc
# #             continue
# #     if processor is None:
# #         raise RuntimeError(f"Could not load processor from checkpoint or model_id. Last error: {last_error}")

# #     timestamp_tokens = make_timestamp_tokens(max_time=max_seconds, step=timestamp_step)
# #     existing_vocab = processor.tokenizer.get_vocab()
# #     missing_tokens = [token for token in timestamp_tokens if token not in existing_vocab]
# #     if missing_tokens:
# #         processor.tokenizer.add_special_tokens({"additional_special_tokens": timestamp_tokens})
# #     if processor.tokenizer.pad_token is None:
# #         processor.tokenizer.pad_token = processor.tokenizer.eos_token
# #     # Required for correct batched generation with variable-length audio prompts.
# #     processor.tokenizer.padding_side = "left"
# #     return processor


# # def load_model_for_checkpoint(
# #     checkpoint: str,
# #     model_id: str,
# #     processor: AutoProcessor,
# #     bf16: bool,
# #     gpu_id: int,
# # ) -> torch.nn.Module:
# #     checkpoint_lower = str(checkpoint).strip().lower()
# #     checkpoint_path = Path(checkpoint)

# #     dtype = torch.bfloat16 if bf16 else torch.float16
# #     device = torch.device(f"cuda:{gpu_id}" if torch.cuda.is_available() else "cpu")

# #     def load_pretrained(source: str) -> torch.nn.Module:
# #         model = Qwen2AudioForConditionalGeneration.from_pretrained(
# #             source,
# #             torch_dtype=dtype,
# #             low_cpu_mem_usage=True,
# #         )
# #         if model.get_input_embeddings().weight.shape[0] != len(processor.tokenizer):
# #             model.resize_token_embeddings(len(processor.tokenizer))
# #         model.config.use_cache = True
# #         return model

# #     if checkpoint_lower in {"base", "none", "model_id"}:
# #         model = load_pretrained(model_id)
# #     elif checkpoint_path.exists() and (checkpoint_path / "adapter_config.json").exists():
# #         if PeftModel is None:
# #             raise RuntimeError("This looks like a PEFT adapter checkpoint, but `peft.PeftModel` could not be imported.")
# #         base_model = load_pretrained(model_id)
# #         model = PeftModel.from_pretrained(base_model, str(checkpoint_path), is_trainable=False)
# #         model.config.use_cache = True
# #     elif checkpoint_path.exists():
# #         model = load_pretrained(str(checkpoint_path))
# #     else:
# #         model = load_pretrained(str(checkpoint))

# #     model.to(device)
# #     model.eval()
# #     return model


# # # ============================================================
# # # Evaluation
# # # ============================================================


# # def eval_metadata_without_audio(
# #     dataset: AudioJsonlEvalDataset,
# #     index: int,
# # ) -> Dict[str, Any]:
# #     try:
# #         sample = dataset.samples[index]
# #         return {
# #             "id": sample.get("id", str(index)),
# #             "dataset": sample.get("dataset", dataset.name),
# #             "gold_text": sample.get("gold_text", ""),
# #             "gold_emotions": sample.get("gold_emotions") or [],
# #             "gold_spans": sample.get("gold_spans") or [],
# #         }
# #     except Exception:
# #         return {
# #             "id": str(index),
# #             "dataset": dataset.name,
# #             "gold_text": "",
# #             "gold_emotions": [],
# #             "gold_spans": [],
# #         }


# # def build_prediction_record(
# #     index: int,
# #     rank: int,
# #     dataset_name: str,
# #     prompt_variant: str,
# #     metadata: Dict[str, Any],
# #     pred_text: str,
# #     eval_error: Optional[str],
# #     args: argparse.Namespace,
# # ) -> Dict[str, Any]:
# #     gold_emotions = metadata.get("gold_emotions") or []
# #     gold_spans = metadata.get("gold_spans") or []
# #     pred_emotions = extract_emotions_from_text(pred_text)
# #     pred_spans = extract_timestamp_spans(pred_text)

# #     sample_metrics = evaluation_metrics_for_sample(
# #         gold_emotions=gold_emotions,
# #         gold_spans=gold_spans,
# #         pred_emotions=pred_emotions,
# #         pred_spans=pred_spans,
# #         frame_step=args.duration_frame_step,
# #         max_time=args.max_seconds,
# #     )

# #     record: Dict[str, Any] = {
# #         "index": index,
# #         "rank": rank,
# #         "id": metadata.get("id", str(index)),
# #         "dataset": metadata.get("dataset", dataset_name),
# #         "dataset_name": dataset_name,
# #         "sample_type": sample_metrics["sample_type"],
# #         "prompt_variant": prompt_variant,
# #         "gold_emotions": gold_emotions,
# #         "pred_emotions": pred_emotions,
# #         "gold_spans": gold_spans,
# #         "pred_spans": pred_spans,
# #         "matching_policy": sample_metrics["matching_policy"],
# #         "matched_segment_pairs": sample_metrics["matched_segment_pairs"],
# #         "selected_pred_segment_indices": sample_metrics[
# #             "selected_pred_segment_indices"
# #         ],
# #         "unmatched_pred_segment_indices": sample_metrics[
# #             "unmatched_pred_segment_indices"
# #         ],
# #         "total_predicted_segments": sample_metrics["total_predicted_segments"],
# #         "selected_predicted_segments": sample_metrics[
# #             "selected_predicted_segments"
# #         ],
# #         "unmatched_predicted_segments": sample_metrics[
# #             "unmatched_predicted_segments"
# #         ],
# #         "duration_tp": sample_metrics["duration_tp"],
# #         "duration_fp": sample_metrics["duration_fp"],
# #         "duration_fn": sample_metrics["duration_fn"],
# #         "duration_precision": sample_metrics["duration_precision"],
# #         "duration_recall": sample_metrics["duration_recall"],
# #         "duration_f1": sample_metrics["duration_f1"],
# #         "timestamp_iou_sum": sample_metrics["timestamp_iou_sum"],
# #         "timestamp_iou_hits_at_0.70": sample_metrics[
# #             "timestamp_iou_hits_at_0.70"
# #         ],
# #         "timestamp_iou_gold": sample_metrics["timestamp_iou_gold"],
# #         "timestamp_mean_iou": sample_metrics["timestamp_mean_iou"],
# #         "timestamp_iou_at_0.70": sample_metrics["timestamp_iou_at_0.70"],
# #         "span_metrics": sample_metrics["span_metrics"],
# #         "prediction": pred_text,
# #         "gold_text": metadata.get("gold_text", ""),
# #     }

# #     if sample_metrics["sample_type"] == "single_span":
# #         record["gold_emotion"] = sample_metrics["gold_emotion"]
# #         record["primary_pred_emotion"] = sample_metrics["primary_pred_emotion"]
# #         record["emotion_accuracy"] = bool(sample_metrics["emotion_correct"])
# #         record["emotion_accuracy_fear_frustration_merged"] = bool(
# #             sample_metrics["emotion_fear_frustration_merged_correct"]
# #         )
# #         record["emotion_hit_accuracy"] = bool(sample_metrics["emotion_hit_correct"])
# #     else:
# #         record["emotion_segment_precision"] = sample_metrics[
# #             "emotion_segment_precision"
# #         ]
# #         record["emotion_segment_recall"] = sample_metrics["emotion_segment_recall"]
# #         record["emotion_segment_f1"] = sample_metrics["emotion_segment_f1"]
# #         record["emotion_tp"] = sample_metrics["emotion_tp"]
# #         record["emotion_gold"] = sample_metrics["emotion_gold"]
# #         record["emotion_pred"] = sample_metrics["emotion_pred"]
# #         record["emotion_per_class_counts"] = sample_metrics[
# #             "emotion_per_class_counts"
# #         ]

# #     # Generation/load errors remain in local JSON artifacts for debugging, but
# #     # they are intentionally not part of the W&B headline metric set.
# #     if eval_error is not None:
# #         record["eval_error"] = eval_error

# #     return record


# # def evaluate_one_dataset_batched(
# #     model: torch.nn.Module,
# #     processor: AutoProcessor,
# #     prompt_builder: QwenAudioPromptBuilder,
# #     dataset: AudioJsonlEvalDataset,
# #     args: argparse.Namespace,
# # ) -> List[Dict[str, Any]]:
# #     """Evaluate one dataset on one GPU using real generation batches."""
# #     records: List[Dict[str, Any]] = []
# #     indices = list(range(len(dataset)))
# #     batch_size = max(1, int(args.batch_size))
# #     rank = 0

# #     for batch_start in range(0, len(indices), batch_size):
# #         batch_indices = indices[batch_start : batch_start + batch_size]
# #         valid_items: List[Tuple[int, Dict[str, Any], Dict[str, Any], int]] = []

# #         for index in batch_indices:
# #             metadata = eval_metadata_without_audio(dataset, index)
# #             try:
# #                 example = dataset[index]
# #                 metadata = {
# #                     "id": example["id"],
# #                     "dataset": example["dataset"],
# #                     "gold_text": example["gold_text"],
# #                     "gold_emotions": example.get("gold_emotions") or [],
# #                     "gold_spans": example.get("gold_spans") or [],
# #                 }
# #                 sample_max_new_tokens = scaled_max_new_tokens_for_target(
# #                     base_max_new_tokens=args.max_new_tokens,
# #                     target_text=metadata["gold_text"],
# #                     cap=args.max_new_tokens_cap,
# #                     auto_scale=args.auto_scale_max_new_tokens_for_concat,
# #                     tokens_per_segment=args.gen_tokens_per_target_segment,
# #                 )
# #                 valid_items.append((index, example, metadata, sample_max_new_tokens))
# #             except Exception as exc:
# #                 if is_fatal_eval_exception(exc):
# #                     raise
# #                 eval_error = repr(exc)
# #                 print(
# #                     f"[WARN] [{dataset.name}] eval index {index} failed while loading "
# #                     f"and will count as an empty prediction: {eval_error}"
# #                 )
# #                 records.append(
# #                     build_prediction_record(
# #                         index=index,
# #                         rank=rank,
# #                         dataset_name=dataset.name,
# #                         prompt_variant=prompt_builder.prompt_variant,
# #                         metadata=metadata,
# #                         pred_text="",
# #                         eval_error=eval_error,
# #                         args=args,
# #                     )
# #                 )

# #         if not valid_items:
# #             continue

# #         batch_max_new_tokens = max(item[3] for item in valid_items)
# #         try:
# #             predictions = generate_predictions_batch(
# #                 model=model,
# #                 processor=processor,
# #                 prompt_builder=prompt_builder,
# #                 audios=[item[1]["audio"] for item in valid_items],
# #                 sr=args.sr,
# #                 max_new_tokens=batch_max_new_tokens,
# #             )
# #             if len(predictions) != len(valid_items):
# #                 raise RuntimeError(
# #                     f"Batch generation returned {len(predictions)} predictions for "
# #                     f"{len(valid_items)} inputs."
# #                 )

# #             for (index, _example, metadata, _), pred_text in zip(valid_items, predictions):
# #                 records.append(
# #                     build_prediction_record(
# #                         index=index,
# #                         rank=rank,
# #                         dataset_name=dataset.name,
# #                         prompt_variant=prompt_builder.prompt_variant,
# #                         metadata=metadata,
# #                         pred_text=pred_text,
# #                         eval_error=None,
# #                         args=args,
# #                     )
# #                 )
# #         except Exception as batch_exc:
# #             print(
# #                 f"[WARN] [{dataset.name}] batch generation failed for "
# #                 f"{len(valid_items)} samples; falling back to sample-by-sample: "
# #                 f"{repr(batch_exc)}"
# #             )
# #             clear_gpu_cache()

# #             for index, example, metadata, sample_max_new_tokens in valid_items:
# #                 pred_text = ""
# #                 eval_error = None
# #                 try:
# #                     pred_text = generate_prediction(
# #                         model=model,
# #                         processor=processor,
# #                         prompt_builder=prompt_builder,
# #                         audio=example["audio"],
# #                         sr=args.sr,
# #                         max_new_tokens=sample_max_new_tokens,
# #                     )
# #                 except Exception as exc:
# #                     if is_fatal_eval_exception(exc):
# #                         raise
# #                     eval_error = repr(exc)
# #                     print(
# #                         f"[WARN] [{dataset.name}] eval index {index} failed "
# #                         f"and will count as an empty prediction: {eval_error}"
# #                     )

# #                 records.append(
# #                     build_prediction_record(
# #                         index=index,
# #                         rank=rank,
# #                         dataset_name=dataset.name,
# #                         prompt_variant=prompt_builder.prompt_variant,
# #                         metadata=metadata,
# #                         pred_text=pred_text,
# #                         eval_error=eval_error,
# #                         args=args,
# #                     )
# #                 )

# #         if args.empty_cache_during_eval:
# #             clear_gpu_cache()

# #     records.sort(key=lambda item: item.get("index", -1))
# #     return records


# # def summarize_records(
# #     dataset_name: str,
# #     checkpoint_name: str,
# #     checkpoint_path: str,
# #     checkpoint_step: Optional[int],
# #     records: List[Dict[str, Any]],
# #     pred_path: Path,
# #     duration_frame_step: float,
# #     max_time: float,
# #     prompt_variant: str,
# # ) -> Dict[str, Any]:
# #     """Aggregate the per-sample counts already computed during generation."""
# #     del duration_frame_step, max_time  # Metrics are already stored per record.

# #     def empty_class_counts() -> Dict[str, Dict[str, int]]:
# #         return {
# #             label: {"true_positive": 0, "predicted": 0, "support": 0}
# #             for label in EMOTION_AUXILIARY_LABELS
# #         }

# #     single = {
# #         "samples": 0,
# #         "emotion_correct": 0,
# #         "emotion_fear_frustration_merged_correct": 0,
# #         "emotion_hit_correct": 0,
# #         "total_predicted_segments": 0,
# #         "selected_predicted_segments": 0,
# #         "unmatched_predicted_segments": 0,
# #         "duration_tp": 0,
# #         "duration_fp": 0,
# #         "duration_fn": 0,
# #         "timestamp_iou_sum": 0.0,
# #         "timestamp_iou_hits_at_0.70": 0,
# #         "timestamp_iou_gold": 0,
# #         "emotion_per_class_counts": empty_class_counts(),
# #         "span": {
# #             f"{tolerance:.2f}": {"correct": 0, "gold": 0, "pred": 0}
# #             for tolerance in SPAN_EVAL_TOLERANCES
# #         },
# #     }
# #     multi = {
# #         "samples": 0,
# #         "emotion_tp": 0,
# #         "emotion_gold": 0,
# #         "emotion_pred": 0,
# #         "total_predicted_segments": 0,
# #         "selected_predicted_segments": 0,
# #         "unmatched_predicted_segments": 0,
# #         "duration_tp": 0,
# #         "duration_fp": 0,
# #         "duration_fn": 0,
# #         "timestamp_iou_sum": 0.0,
# #         "timestamp_iou_hits_at_0.70": 0,
# #         "timestamp_iou_gold": 0,
# #         "emotion_per_class_counts": empty_class_counts(),
# #         "span": {
# #             f"{tolerance:.2f}": {"correct": 0, "gold": 0, "pred": 0}
# #             for tolerance in SPAN_EVAL_TOLERANCES
# #         },
# #     }

# #     eval_errors = 0

# #     for item in records:
# #         if item.get("eval_error"):
# #             eval_errors += 1

# #         target = single if item["sample_type"] == "single_span" else multi
# #         target["samples"] += 1
# #         target["duration_tp"] += int(item.get("duration_tp", 0) or 0)
# #         target["duration_fp"] += int(item.get("duration_fp", 0) or 0)
# #         target["duration_fn"] += int(item.get("duration_fn", 0) or 0)
# #         target["timestamp_iou_sum"] += float(item.get("timestamp_iou_sum", 0.0) or 0.0)
# #         target["timestamp_iou_hits_at_0.70"] += int(
# #             item.get("timestamp_iou_hits_at_0.70", 0) or 0
# #         )
# #         target["timestamp_iou_gold"] += int(item.get("timestamp_iou_gold", 0) or 0)
# #         target["total_predicted_segments"] += int(
# #             item.get("total_predicted_segments", 0) or 0
# #         )
# #         target["selected_predicted_segments"] += int(
# #             item.get("selected_predicted_segments", 0) or 0
# #         )
# #         target["unmatched_predicted_segments"] += int(
# #             item.get("unmatched_predicted_segments", 0) or 0
# #         )

# #         for tolerance_key, counts in item.get("span_metrics", {}).items():
# #             if tolerance_key not in target["span"]:
# #                 target["span"][tolerance_key] = {"correct": 0, "gold": 0, "pred": 0}
# #             target["span"][tolerance_key]["correct"] += int(counts.get("correct", 0) or 0)
# #             target["span"][tolerance_key]["gold"] += int(counts.get("gold", 0) or 0)
# #             target["span"][tolerance_key]["pred"] += int(counts.get("pred", 0) or 0)

# #         if item["sample_type"] == "single_span":
# #             single["emotion_correct"] += int(item.get("emotion_accuracy", False))
# #             single["emotion_fear_frustration_merged_correct"] += int(
# #                 item.get("emotion_accuracy_fear_frustration_merged", False)
# #             )
# #             single["emotion_hit_correct"] += int(item.get("emotion_hit_accuracy", False))

# #             gold_emotion = normalize_emotion_label(item.get("gold_emotion"))
# #             pred_emotion = normalize_emotion_label(item.get("primary_pred_emotion"))

# #             for label in (gold_emotion, pred_emotion):
# #                 if (
# #                     label not in {"unknown", "other"}
# #                     and label not in single["emotion_per_class_counts"]
# #                 ):
# #                     single["emotion_per_class_counts"][label] = {
# #                         "true_positive": 0,
# #                         "predicted": 0,
# #                         "support": 0,
# #                     }

# #             if gold_emotion in single["emotion_per_class_counts"]:
# #                 single["emotion_per_class_counts"][gold_emotion]["support"] += 1
# #             if pred_emotion in single["emotion_per_class_counts"]:
# #                 single["emotion_per_class_counts"][pred_emotion]["predicted"] += 1
# #             if (
# #                 gold_emotion == pred_emotion
# #                 and gold_emotion in single["emotion_per_class_counts"]
# #             ):
# #                 single["emotion_per_class_counts"][gold_emotion]["true_positive"] += 1
# #         else:
# #             multi["emotion_tp"] += int(item.get("emotion_tp", 0) or 0)
# #             multi["emotion_gold"] += int(item.get("emotion_gold", 0) or 0)
# #             multi["emotion_pred"] += int(item.get("emotion_pred", 0) or 0)
# #             for label, counts in item.get("emotion_per_class_counts", {}).items():
# #                 if label not in multi["emotion_per_class_counts"]:
# #                     multi["emotion_per_class_counts"][label] = {
# #                         "true_positive": 0,
# #                         "predicted": 0,
# #                         "support": 0,
# #                     }
# #                 for count_key in ("true_positive", "predicted", "support"):
# #                     multi["emotion_per_class_counts"][label][count_key] += int(
# #                         counts.get(count_key, 0) or 0
# #                     )

# #     total_predicted_segments = (
# #         single["total_predicted_segments"] + multi["total_predicted_segments"]
# #     )
# #     selected_predicted_segments = (
# #         single["selected_predicted_segments"] + multi["selected_predicted_segments"]
# #     )
# #     unmatched_predicted_segments = (
# #         single["unmatched_predicted_segments"] + multi["unmatched_predicted_segments"]
# #     )
# #     timestamp_iou_sum = single["timestamp_iou_sum"] + multi["timestamp_iou_sum"]
# #     timestamp_iou_hits_at_070 = (
# #         single["timestamp_iou_hits_at_0.70"] + multi["timestamp_iou_hits_at_0.70"]
# #     )
# #     timestamp_iou_gold = single["timestamp_iou_gold"] + multi["timestamp_iou_gold"]

# #     summary: Dict[str, Any] = {
# #         "checkpoint": checkpoint_name,
# #         "checkpoint_path": checkpoint_path,
# #         "checkpoint_step": checkpoint_step,
# #         "prompt_variant": prompt_variant,
# #         "dataset": dataset_name,
# #         "matching_policy": "gold_anchored_maximum_overlap",
# #         "num_samples": len(records),
# #         "num_successful_generations": len(records) - eval_errors,
# #         "eval_errors": eval_errors,
# #         "single_span_num_samples": single["samples"],
# #         "multi_span_num_samples": multi["samples"],
# #         "total_predicted_segments": total_predicted_segments,
# #         "selected_predicted_segments": selected_predicted_segments,
# #         "unmatched_predicted_segments": unmatched_predicted_segments,
# #         "unmatched_prediction_rate": (
# #             unmatched_predicted_segments / total_predicted_segments
# #             if total_predicted_segments > 0
# #             else 0.0
# #         ),
# #         "timestamp_mean_iou": (
# #             timestamp_iou_sum / timestamp_iou_gold if timestamp_iou_gold > 0 else 0.0
# #         ),
# #         "timestamp_iou_at_0.70": (
# #             timestamp_iou_hits_at_070 / timestamp_iou_gold
# #             if timestamp_iou_gold > 0
# #             else 0.0
# #         ),
# #         "predictions_path": str(pred_path),
# #     }

# #     if single["samples"] > 0:
# #         summary["single_span_total_predicted_segments"] = single[
# #             "total_predicted_segments"
# #         ]
# #         summary["single_span_selected_predicted_segments"] = single[
# #             "selected_predicted_segments"
# #         ]
# #         summary["single_span_unmatched_predicted_segments"] = single[
# #             "unmatched_predicted_segments"
# #         ]
# #         summary["single_span_unmatched_prediction_rate"] = (
# #             single["unmatched_predicted_segments"] / single["total_predicted_segments"]
# #             if single["total_predicted_segments"] > 0
# #             else 0.0
# #         )
# #         summary["single_span_emotion_accuracy"] = (
# #             single["emotion_correct"] / single["samples"]
# #         )
# #         summary["single_span_emotion_accuracy_fear_frustration_merged"] = (
# #             single["emotion_fear_frustration_merged_correct"] / single["samples"]
# #         )
# #         summary["single_span_emotion_fear_frustration_merged_correct"] = single[
# #             "emotion_fear_frustration_merged_correct"
# #         ]
# #         summary["single_span_emotion_hit_accuracy"] = (
# #             single["emotion_hit_correct"] / single["samples"]
# #         )
# #         summary["single_span_emotion_per_class_counts"] = single[
# #             "emotion_per_class_counts"
# #         ]
# #         single_emotion_f1 = emotion_f1_averages_from_class_counts(
# #             single["emotion_per_class_counts"]
# #         )
# #         summary["single_span_emotion_macro_f1"] = single_emotion_f1["macro_f1"]
# #         summary["single_span_emotion_weighted_f1"] = single_emotion_f1[
# #             "weighted_f1"
# #         ]

# #         precision, recall, f1 = precision_recall_f1_from_counts(
# #             single["duration_tp"], single["duration_fp"], single["duration_fn"]
# #         )
# #         summary["single_span_duration_precision"] = precision
# #         summary["single_span_duration_recall"] = recall
# #         summary["single_span_duration_f1"] = f1
# #         summary["single_span_timestamp_mean_iou"] = (
# #             single["timestamp_iou_sum"] / single["timestamp_iou_gold"]
# #             if single["timestamp_iou_gold"] > 0
# #             else 0.0
# #         )
# #         summary["single_span_timestamp_iou_at_0.70"] = (
# #             single["timestamp_iou_hits_at_0.70"] / single["timestamp_iou_gold"]
# #             if single["timestamp_iou_gold"] > 0
# #             else 0.0
# #         )

# #         for tolerance_key, counts in single["span"].items():
# #             precision, recall, f1 = precision_recall_f1_from_counts(
# #                 counts["correct"],
# #                 counts["pred"] - counts["correct"],
# #                 counts["gold"] - counts["correct"],
# #             )
# #             summary[f"single_span_span_precision_at_{tolerance_key}"] = precision
# #             summary[f"single_span_span_recall_at_{tolerance_key}"] = recall
# #             summary[f"single_span_span_f1_at_{tolerance_key}"] = f1

# #     if multi["samples"] > 0:
# #         summary["multi_span_total_predicted_segments"] = multi[
# #             "total_predicted_segments"
# #         ]
# #         summary["multi_span_selected_predicted_segments"] = multi[
# #             "selected_predicted_segments"
# #         ]
# #         summary["multi_span_unmatched_predicted_segments"] = multi[
# #             "unmatched_predicted_segments"
# #         ]
# #         summary["multi_span_unmatched_prediction_rate"] = (
# #             multi["unmatched_predicted_segments"] / multi["total_predicted_segments"]
# #             if multi["total_predicted_segments"] > 0
# #             else 0.0
# #         )
# #         precision, recall, f1 = precision_recall_f1_from_counts(
# #             multi["emotion_tp"],
# #             multi["emotion_pred"] - multi["emotion_tp"],
# #             multi["emotion_gold"] - multi["emotion_tp"],
# #         )
# #         summary["multi_span_emotion_segment_precision"] = precision
# #         summary["multi_span_emotion_segment_recall"] = recall
# #         summary["multi_span_emotion_segment_f1"] = f1
# #         summary["multi_span_emotion_per_class_counts"] = multi[
# #             "emotion_per_class_counts"
# #         ]
# #         multi_emotion_f1 = emotion_f1_averages_from_class_counts(
# #             multi["emotion_per_class_counts"]
# #         )
# #         summary["multi_span_emotion_macro_f1"] = multi_emotion_f1["macro_f1"]
# #         summary["multi_span_emotion_weighted_f1"] = multi_emotion_f1["weighted_f1"]

# #         precision, recall, f1 = precision_recall_f1_from_counts(
# #             multi["duration_tp"], multi["duration_fp"], multi["duration_fn"]
# #         )
# #         summary["multi_span_duration_precision"] = precision
# #         summary["multi_span_duration_recall"] = recall
# #         summary["multi_span_duration_f1"] = f1
# #         summary["multi_span_timestamp_mean_iou"] = (
# #             multi["timestamp_iou_sum"] / multi["timestamp_iou_gold"]
# #             if multi["timestamp_iou_gold"] > 0
# #             else 0.0
# #         )
# #         summary["multi_span_timestamp_iou_at_0.70"] = (
# #             multi["timestamp_iou_hits_at_0.70"] / multi["timestamp_iou_gold"]
# #             if multi["timestamp_iou_gold"] > 0
# #             else 0.0
# #         )

# #         for tolerance_key, counts in multi["span"].items():
# #             precision, recall, f1 = precision_recall_f1_from_counts(
# #                 counts["correct"],
# #                 counts["pred"] - counts["correct"],
# #                 counts["gold"] - counts["correct"],
# #             )
# #             summary[f"multi_span_span_precision_at_{tolerance_key}"] = precision
# #             summary[f"multi_span_span_recall_at_{tolerance_key}"] = recall
# #             summary[f"multi_span_span_f1_at_{tolerance_key}"] = f1

# #     return summary


# # def aggregate_single_span_emotion_classification(
# #     all_summaries,
# #     step,
# #     scope_name,
# # ):
# #     """Pool per-class single-span counts across every summary.

# #     Precision, recall, macro F1, and weighted F1 are calculated from pooled
# #     TP/prediction/support counts, not by averaging dataset-level percentages.
# #     This gives each single-span example equal weight regardless of which eval
# #     dataset contains it.
# #     """
# #     totals = {
# #         label: {
# #             "true_positive": 0,
# #             "predicted": 0,
# #             "support": 0,
# #         }
# #         for label in EMOTION_AUXILIARY_LABELS
# #     }
# #     contributing_datasets = 0
# #     fear_frustration_merged_correct = 0

# #     for summary in all_summaries:
# #         if int(summary.get("single_span_num_samples", 0) or 0) > 0:
# #             contributing_datasets += 1
# #         fear_frustration_merged_correct += int(
# #             summary.get(
# #                 "single_span_emotion_fear_frustration_merged_correct",
# #                 0,
# #             ) or 0
# #         )

# #         dataset_counts = summary.get(
# #             "single_span_emotion_per_class_counts",
# #             {},
# #         )
# #         for label, counts in dataset_counts.items():
# #             if label not in totals:
# #                 totals[label] = {
# #                     "true_positive": 0,
# #                     "predicted": 0,
# #                     "support": 0,
# #                 }
# #             totals[label]["true_positive"] += int(
# #                 counts.get("true_positive", 0) or 0
# #             )
# #             totals[label]["predicted"] += int(
# #                 counts.get("predicted", 0) or 0
# #             )
# #             totals[label]["support"] += int(
# #                 counts.get("support", 0) or 0
# #             )

# #     per_emotion = {}
# #     observed_precisions = []
# #     observed_recalls = []
# #     observed_f1_values = []
# #     weighted_f1_sum = 0.0
# #     total_true_positive = 0
# #     total_support = 0

# #     output_labels = sorted(
# #         label
# #         for label, counts in totals.items()
# #         if (
# #             label in EMOTION_AUXILIARY_LABELS
# #             or counts["support"] > 0
# #         )
# #     )

# #     for label in output_labels:
# #         true_positive = totals[label]["true_positive"]
# #         predicted = totals[label]["predicted"]
# #         support = totals[label]["support"]
# #         false_positive = max(0, predicted - true_positive)
# #         false_negative = max(0, support - true_positive)

# #         precision = (
# #             true_positive / predicted
# #             if predicted > 0
# #             else 0.0
# #         )
# #         recall = (
# #             true_positive / support
# #             if support > 0
# #             else 0.0
# #         )
# #         _, _, f1 = precision_recall_f1_from_counts(
# #             true_positive,
# #             false_positive,
# #             false_negative,
# #         )

# #         per_emotion[label] = {
# #             "precision": precision,
# #             "recall": recall,
# #             "f1": f1,
# #             "support": support,
# #             "true_positive": true_positive,
# #             "false_positive": false_positive,
# #             "false_negative": false_negative,
# #             "predicted": predicted,
# #         }

# #         if support > 0:
# #             observed_precisions.append(precision)
# #             observed_recalls.append(recall)
# #             observed_f1_values.append(f1)
# #             weighted_f1_sum += support * f1
# #             total_true_positive += true_positive
# #             total_support += support

# #     return {
# #         "scope": scope_name,
# #         "step": int(step),
# #         "num_contributing_datasets": contributing_datasets,
# #         "total_support": total_support,
# #         "accuracy": (
# #             total_true_positive / total_support
# #             if total_support > 0
# #             else 0.0
# #         ),
# #         "fear_frustration_merged_accuracy": (
# #             fear_frustration_merged_correct / total_support
# #             if total_support > 0
# #             else 0.0
# #         ),
# #         "macro_precision": (
# #             sum(observed_precisions) / len(observed_precisions)
# #             if observed_precisions
# #             else 0.0
# #         ),
# #         "macro_recall": (
# #             sum(observed_recalls) / len(observed_recalls)
# #             if observed_recalls
# #             else 0.0
# #         ),
# #         "macro_f1": (
# #             sum(observed_f1_values) / len(observed_f1_values)
# #             if observed_f1_values
# #             else 0.0
# #         ),
# #         "weighted_f1": (
# #             weighted_f1_sum / total_support
# #             if total_support > 0
# #             else 0.0
# #         ),
# #         "per_emotion": per_emotion,
# #     }


# # def evaluate_checkpoint(
# #     checkpoint: str,
# #     checkpoint_index: int,
# #     datasets: List[AudioJsonlEvalDataset],
# #     args: argparse.Namespace,
# # ) -> List[Dict[str, Any]]:
# #     rank = get_rank()
# #     world_size = get_world_size()
# #     ckpt_name = checkpoint_display_name(checkpoint, checkpoint_index)
# #     ckpt_step = parse_checkpoint_step(checkpoint)

# #     if rank == 0:
# #         print("\n" + "=" * 100)
# #         print(f"Evaluating checkpoint {checkpoint_index + 1}: {checkpoint}")
# #         print(f"checkpoint_name={ckpt_name}; checkpoint_step={ckpt_step}; world_size={world_size}")
# #         print("=" * 100)

# #     processor = prepare_processor(checkpoint, args.model_id, args.max_seconds, args.timestamp_step)
# #     model = load_model_for_checkpoint(
# #         checkpoint=checkpoint,
# #         model_id=args.model_id,
# #         processor=processor,
# #         bf16=args.bf16,
# #         gpu_id=args.gpu_id,
# #     )
# #     prompt_variant, system_prompt, user_prompt = select_checkpoint_prompts(checkpoint, args)
# #     prompt_builder = QwenAudioPromptBuilder(
# #         processor=processor,
# #         system_prompt=system_prompt,
# #         user_prompt=user_prompt,
# #         prompt_variant=prompt_variant,
# #     )
# #     if rank == 0:
# #         print(f"Prompt variant: {prompt_variant} (keyword={args.vanilla_keyword!r})")

# #     ckpt_out_dir = Path(args.output_dir) / ckpt_name
# #     pred_dir = ckpt_out_dir / "predictions"
# #     summary_dir = ckpt_out_dir / "summaries"
# #     if rank == 0:
# #         pred_dir.mkdir(parents=True, exist_ok=True)
# #         summary_dir.mkdir(parents=True, exist_ok=True)

# #     distributed_barrier()

# #     all_summaries: List[Dict[str, Any]] = []

# #     for dataset in datasets:
# #         if rank == 0:
# #             print("\n" + "#" * 80)
# #             print(f"Evaluating dataset: {dataset.name} ({len(dataset)} loaded samples)")
# #             print("#" * 80)

# #         records = evaluate_one_dataset_batched(
# #             model=model,
# #             processor=processor,
# #             prompt_builder=prompt_builder,
# #             dataset=dataset,
# #             args=args,
# #         )
# #         records.sort(key=lambda item: item.get("index", -1))

# #         safe_dataset = safe_name_for_file(dataset.name)
# #         pred_path = pred_dir / f"{safe_dataset}.jsonl"
# #         with pred_path.open("w", encoding="utf-8") as f:
# #             for item in records:
# #                 f.write(json.dumps(item, ensure_ascii=False) + "\n")

# #         printed = 0
# #         for item in records:
# #             if printed >= args.print_first:
# #                 break
# #             if item.get("eval_error"):
# #                 continue
# #             print("\n" + "-" * 80)
# #             print(f"[{dataset.name}] sample {item['index']}: {item['id']} (rank {item['rank']})")
# #             print("SAMPLE TYPE:", item.get("sample_type"))
# #             print("GOLD EMOTIONS:", item.get("gold_emotions"))
# #             print("PRED EMOTIONS:", item.get("pred_emotions"))
# #             if item.get("sample_type") == "single_span":
# #                 print("EMOTION ACCURACY:", item.get("emotion_accuracy"))
# #                 print(
# #                     "EMOTION ACCURACY (FEAR=FRUSTRATION):",
# #                     item.get("emotion_accuracy_fear_frustration_merged"),
# #                 )
# #                 print("EMOTION HIT ACCURACY:", item.get("emotion_hit_accuracy"))
# #             else:
# #                 print("EMOTION SEGMENT PRECISION:", item.get("emotion_segment_precision"))
# #                 print("EMOTION SEGMENT RECALL:", item.get("emotion_segment_recall"))
# #                 print("EMOTION SEGMENT F1:", item.get("emotion_segment_f1"))
# #             print(
# #                 "DURATION P/R/F1:",
# #                 item.get("duration_precision"),
# #                 item.get("duration_recall"),
# #                 item.get("duration_f1"),
# #             )
# #             print("TIMESTAMP MEAN IOU:", item.get("timestamp_mean_iou"))
# #             print("TIMESTAMP IOU@0.70:", item.get("timestamp_iou_at_0.70"))
# #             print("SPAN METRICS:", item.get("span_metrics"))
# #             print("GOLD SPANS:", item.get("gold_spans"))
# #             print("PRED SPANS:", item.get("pred_spans"))
# #             print("MATCHED SEGMENT PAIRS:", item.get("matched_segment_pairs"))
# #             print(
# #                 "SELECTED/UNMATCHED PREDICTED SEGMENTS:",
# #                 item.get("selected_pred_segment_indices"),
# #                 item.get("unmatched_pred_segment_indices"),
# #             )
# #             print("PRED TEXT:", item.get("prediction"))
# #             print("GOLD TEXT:", item.get("gold_text"))
# #             printed += 1

# #         summary = summarize_records(
# #             dataset_name=dataset.name,
# #             checkpoint_name=ckpt_name,
# #             checkpoint_path=str(checkpoint),
# #             checkpoint_step=ckpt_step,
# #             records=records,
# #             pred_path=pred_path,
# #             duration_frame_step=args.duration_frame_step,
# #             max_time=args.max_seconds,
# #             prompt_variant=prompt_builder.prompt_variant,
# #         )
# #         summary_path = summary_dir / f"{safe_dataset}_summary.json"
# #         with summary_path.open("w", encoding="utf-8") as f:
# #             json.dump(summary, f, indent=2, ensure_ascii=False)

# #         print("\nSUMMARY")
# #         print(json.dumps(summary, indent=2, ensure_ascii=False))
# #         concise_keys = (
# #             "num_samples",
# #             "timestamp_mean_iou",
# #             "timestamp_iou_at_0.70",
# #             "single_span_emotion_accuracy",
# #             "single_span_emotion_accuracy_fear_frustration_merged",
# #             "single_span_emotion_macro_f1",
# #             "single_span_emotion_weighted_f1",
# #             "single_span_duration_f1",
# #             "single_span_span_f1_at_0.25",
# #             "single_span_span_f1_at_0.50",
# #             "multi_span_emotion_segment_f1",
# #             "multi_span_emotion_macro_f1",
# #             "multi_span_emotion_weighted_f1",
# #             "multi_span_duration_f1",
# #             "multi_span_span_f1_at_0.25",
# #             "multi_span_span_f1_at_0.50",
# #         )
# #         concise_summary = {key: summary[key] for key in concise_keys if key in summary}
# #         print(
# #             f"[eval-summary] {dataset.name}: "
# #             + json.dumps(concise_summary, ensure_ascii=False)
# #         )
# #         all_summaries.append(summary)

# #     if rank == 0:
# #         all_path = summary_dir / "all_datasets_summary.json"
# #         with all_path.open("w", encoding="utf-8") as f:
# #             json.dump(all_summaries, f, indent=2, ensure_ascii=False)

# #         pooled_single_span_emotion = aggregate_single_span_emotion_classification(
# #             all_summaries=all_summaries,
# #             step=ckpt_step if ckpt_step is not None else checkpoint_index,
# #             scope_name=args.aggregate_log_prefix,
# #         )
# #         pooled_single_span_emotion.update({
# #             "checkpoint": ckpt_name,
# #             "checkpoint_path": str(checkpoint),
# #             "checkpoint_step": ckpt_step,
# #         })
# #         pooled_path = summary_dir / "single_span_emotion_per_class.json"
# #         pooled_single_span_emotion["summary_path"] = str(pooled_path)
# #         with pooled_path.open("w", encoding="utf-8") as f:
# #             json.dump(pooled_single_span_emotion, f, indent=2, ensure_ascii=False)

# #         print(
# #             "[pooled-single-span] "
# #             f"{args.aggregate_log_prefix}: "
# #             + json.dumps(
# #                 {
# #                     "accuracy": pooled_single_span_emotion["accuracy"],
# #                     "macro_precision": pooled_single_span_emotion["macro_precision"],
# #                     "macro_recall": pooled_single_span_emotion["macro_recall"],
# #                     "macro_f1": pooled_single_span_emotion["macro_f1"],
# #                     "weighted_f1": pooled_single_span_emotion["weighted_f1"],
# #                     "fear_frustration_merged_accuracy": pooled_single_span_emotion[
# #                         "fear_frustration_merged_accuracy"
# #                     ],
# #                     "total_support": pooled_single_span_emotion["total_support"],
# #                 },
# #                 ensure_ascii=False,
# #             )
# #         )

# #     del model
# #     clear_gpu_cache()
# #     distributed_barrier()
# #     return all_summaries


# # # ============================================================
# # # W&B logging
# # # ============================================================


# # def init_wandb_run(args: argparse.Namespace):
# #     """Create one shared W&B run for the entire checkpoint sweep."""
# #     if get_rank() != 0 or not args.wandb:
# #         return None
# #     try:
# #         import wandb
# #     except Exception as exc:
# #         print(f"[WARN] wandb import failed; continuing without W&B: {repr(exc)}")
# #         return None

# #     run = wandb.init(
# #         project=args.wandb_project,
# #         entity=args.wandb_entity,
# #         group=args.wandb_group,
# #         name=args.wandb_run_name,
# #         job_type="checkpoint_eval_sweep",
# #         config={
# #             "model_id": args.model_id,
# #             "eval_config": args.eval_config,
# #             "max_samples_per_dataset": args.max_samples_per_dataset,
# #             "max_new_tokens": args.max_new_tokens,
# #             "max_new_tokens_cap": args.max_new_tokens_cap,
# #             "duration_frame_step": args.duration_frame_step,
# #             "span_tolerance_025": SPAN_TOLERANCE_025,
# #             "span_tolerance_050": SPAN_TOLERANCE_050,
# #             "span_tolerance_max_fraction": SPAN_TOLERANCE_MAX_FRACTION,
# #             "span_tolerance_min_sec": SPAN_TOLERANCE_MIN_SEC,
# #             "timestamp_iou_threshold": TIMESTAMP_IOU_THRESHOLD,
# #             "aggregate_log_prefix": args.aggregate_log_prefix,
# #             "log_per_emotion_metrics": args.log_per_emotion_metrics,
# #             "sr": args.sr,
# #             "max_seconds": args.max_seconds,
# #             "timestamp_step": args.timestamp_step,
# #             "bf16": args.bf16,
# #             "batch_size": args.batch_size,
# #             "gpu_id": args.gpu_id,
# #             "vanilla_keyword": args.vanilla_keyword,
# #             "vanilla_system_prompt": args.vanilla_system_prompt,
# #             "vanilla_user_prompt": args.vanilla_user_prompt,
# #             "non_vanilla_system_prompt": args.non_vanilla_system_prompt,
# #             "non_vanilla_user_prompt": args.non_vanilla_user_prompt,
# #         },
# #     )

# #     # Keep W&B's internal _step monotonic while exposing the actual training
# #     # checkpoint step as the x-axis for every dataset metric.
# #     run.define_metric("checkpoint/train_step")
# #     run.define_metric("*", step_metric="checkpoint/train_step")
# #     return run


# # def log_summaries_to_wandb(
# #     wandb_run: Any,
# #     summaries: List[Dict[str, Any]],
# #     checkpoint: str,
# #     checkpoint_index: int,
# #     aggregate_log_prefix: str = "all_single_span_eval",
# #     log_per_emotion_metrics: bool = True,
# # ) -> None:
# #     if get_rank() != 0 or wandb_run is None:
# #         return

# #     checkpoint_step = parse_checkpoint_step(checkpoint)
# #     train_step = checkpoint_step if checkpoint_step is not None else checkpoint_index

# #     log_data: Dict[str, Any] = {
# #         "checkpoint/index": checkpoint_index,
# #         "checkpoint/train_step": train_step,
# #     }

# #     # Keep W&B focused on headline task metrics. Generation error counters and
# #     # low-level diagnostics remain available in the local prediction/summary JSON.
# #     metric_keys = [
# #         "timestamp_mean_iou",
# #         "timestamp_iou_at_0.70",
# #         "single_span_emotion_accuracy",
# #         "single_span_emotion_accuracy_fear_frustration_merged",
# #         "single_span_emotion_hit_accuracy",
# #         "single_span_emotion_macro_f1",
# #         "single_span_emotion_weighted_f1",
# #         "single_span_duration_f1",
# #         "single_span_span_f1_at_0.25",
# #         "single_span_span_f1_at_0.50",
# #         "multi_span_emotion_segment_f1",
# #         "multi_span_emotion_macro_f1",
# #         "multi_span_emotion_weighted_f1",
# #         "multi_span_duration_f1",
# #         "multi_span_span_f1_at_0.25",
# #         "multi_span_span_f1_at_0.50",
# #     ]

# #     for summary in summaries:
# #         prefix = summary["dataset"]
# #         for key in metric_keys:
# #             value = summary.get(key)
# #             if value is not None:
# #                 log_data[f"{prefix}/{key}"] = value

# #         # Sample counts are useful dashboard context without cluttering it with
# #         # generation/error diagnostics.
# #         log_data[f"{prefix}/num_samples"] = summary.get("num_samples", 0)
# #         log_data[f"{prefix}/single_span_num_samples"] = summary.get(
# #             "single_span_num_samples", 0
# #         )
# #         log_data[f"{prefix}/multi_span_num_samples"] = summary.get(
# #             "multi_span_num_samples", 0
# #         )

# #     pooled = aggregate_single_span_emotion_classification(
# #         all_summaries=summaries,
# #         step=train_step,
# #         scope_name=aggregate_log_prefix,
# #     )
# #     pooled_prefix = safe_name_for_file(aggregate_log_prefix)
# #     log_data[f"{pooled_prefix}/emotion/accuracy"] = pooled["accuracy"]
# #     log_data[f"{pooled_prefix}/emotion/macro_precision"] = pooled["macro_precision"]
# #     log_data[f"{pooled_prefix}/emotion/macro_recall"] = pooled["macro_recall"]
# #     log_data[f"{pooled_prefix}/emotion/macro_f1"] = pooled["macro_f1"]
# #     log_data[f"{pooled_prefix}/emotion/weighted_f1"] = pooled["weighted_f1"]
# #     log_data[
# #         f"{pooled_prefix}/emotion/fear_frustration_merged_accuracy"
# #     ] = pooled["fear_frustration_merged_accuracy"]
# #     log_data[f"{pooled_prefix}/emotion/total_support"] = pooled["total_support"]

# #     if log_per_emotion_metrics:
# #         for label, class_metrics in pooled["per_emotion"].items():
# #             label_key = safe_name_for_file(label)
# #             class_prefix = f"{pooled_prefix}/emotion/{label_key}"
# #             log_data[f"{class_prefix}/precision"] = class_metrics["precision"]
# #             log_data[f"{class_prefix}/recall"] = class_metrics["recall"]
# #             log_data[f"{class_prefix}/support"] = class_metrics["support"]

# #     wandb_run.log(log_data)


# # # ============================================================
# # # CLI
# # # ============================================================


# # def parse_checkpoint_list(values: Optional[List[str]]) -> List[str]:
# #     if values:
# #         out: List[str] = []
# #         for value in values:
# #             out.extend([part.strip() for part in value.split(",") if part.strip()])
# #         return out
# #     env_value = os.environ.get("CHECKPOINTS", "")
# #     return [part.strip() for part in env_value.split(",") if part.strip()]


# # def build_arg_parser() -> argparse.ArgumentParser:
# #     work = Path(os.environ.get("WORK", ".")).expanduser()
# #     parser = argparse.ArgumentParser(description="Standalone Qwen2-Audio JSONL checkpoint evaluation.")
# #     parser.add_argument("--model_id", default=os.environ.get("MODEL_ID", "Qwen/Qwen2-Audio-7B-Instruct"))
# #     parser.add_argument("--checkpoints", nargs="*", default=None, help="Checkpoint/adapter dirs, HF model ids, or 'base'. Can also use CHECKPOINTS env comma-list.")
# #     parser.add_argument("--eval_config", default=os.environ.get("EVAL_CONFIG", str(work / "code" / "emote" / "eval_datasets.json")))
# #     parser.add_argument("--output_dir", default=os.environ.get("EVAL_OUTPUT_DIR", str(work / "checkpoint_eval_outputs")))
# #     parser.add_argument("--cache_eval_audio_dir", default=os.environ.get("CACHE_EVAL_AUDIO_DIR", str(work / "cached_eval_audio")))
# #     parser.add_argument("--gpu_id", type=int, default=env_int("GPU_ID", 0), help="Single visible CUDA device index. With CUDA_VISIBLE_DEVICES set, this is usually 0.")

# #     parser.add_argument("--sr", type=int, default=env_int("SR", 16000))
# #     parser.add_argument("--max_seconds", type=float, default=env_float("MAX_SECONDS", 30.0))
# #     parser.add_argument("--timestamp_step", type=float, default=env_float("TIMESTAMP_STEP", 0.25))
# #     parser.add_argument("--duration_frame_step", type=float, default=env_float("DURATION_FRAME_STEP", 0.25))
# #     parser.add_argument("--max_samples_per_dataset", type=int, default=env_optional_int("EVAL_MAX_SAMPLES_PER_DATASET", None))
# #     parser.add_argument("--batch_size", type=int, default=env_int("EVAL_BATCH_SIZE", 6), help="Number of audio samples generated together on the single GPU.")
# #     # max_samples_per_dataset = None
# #     parser.add_argument("--skip_bad_eval_samples", action=argparse.BooleanOptionalAction, default=env_bool("SKIP_BAD_EVAL_SAMPLES", True))

# #     parser.add_argument("--max_new_tokens", type=int, default=env_int("EVAL_MAX_NEW_TOKENS", 120))
# #     parser.add_argument("--max_new_tokens_cap", type=int, default=env_int("EVAL_MAX_NEW_TOKENS_CAP", 512))
# #     parser.add_argument("--auto_scale_max_new_tokens_for_concat", action=argparse.BooleanOptionalAction, default=env_bool("AUTO_SCALE_MAX_NEW_TOKENS_FOR_CONCAT", True))
# #     parser.add_argument("--gen_tokens_per_target_segment", type=int, default=env_int("GEN_TOKENS_PER_TARGET_SEGMENT", 90))
# #     parser.add_argument("--print_first", type=int, default=env_int("EVAL_PRINT_FIRST", 3))
# #     parser.add_argument("--empty_cache_during_eval", action=argparse.BooleanOptionalAction, default=env_bool("EMPTY_CACHE_DURING_EVAL", True))


# #     parser.add_argument("--bf16", action=argparse.BooleanOptionalAction, default=env_bool("BF16", True))

# #     parser.add_argument(
# #         "--vanilla_keyword",
# #         default=os.environ.get("VANILLA_KEYWORD", "vanilla"),
# #         help="Case-insensitive checkpoint-path keyword that selects the vanilla prompt.",
# #     )
# #     parser.add_argument(
# #         "--vanilla_system_prompt",
# #         default=os.environ.get("VANILLA_SYSTEM_PROMPT", DEFAULT_VANILLA_SYSTEM_PROMPT),
# #     )
# #     parser.add_argument(
# #         "--vanilla_user_prompt",
# #         default=os.environ.get("VANILLA_USER_PROMPT", DEFAULT_VANILLA_USER_PROMPT),
# #     )
# #     parser.add_argument(
# #         "--non_vanilla_system_prompt",
# #         default=os.environ.get("NON_VANILLA_SYSTEM_PROMPT", DEFAULT_NON_VANILLA_SYSTEM_PROMPT),
# #     )
# #     parser.add_argument(
# #         "--non_vanilla_user_prompt",
# #         default=os.environ.get("NON_VANILLA_USER_PROMPT", DEFAULT_NON_VANILLA_USER_PROMPT),
# #     )

# #     parser.add_argument("--wandb", action=argparse.BooleanOptionalAction, default=env_bool("WANDB", True))
# #     parser.add_argument("--wandb_project", default=os.environ.get("WANDB_PROJECT", "qwen2_audio_sft_lumi"))
# #     parser.add_argument("--wandb_entity", default=os.environ.get("WANDB_ENTITY"))
# #     parser.add_argument("--wandb_group", default=os.environ.get("WANDB_GROUP", "checkpoint_eval"))
# #     parser.add_argument("--wandb_run_name", default=os.environ.get("WANDB_RUN_NAME", "checkpoint_eval"))
# #     parser.add_argument(
# #         "--aggregate_log_prefix",
# #         default=os.environ.get("EVAL_AGGREGATE_LOG_PREFIX", "all_single_span_eval"),
# #         help="Prefix for pooled single-span emotion metrics across eval datasets.",
# #     )
# #     parser.add_argument(
# #         "--log_per_emotion_metrics",
# #         action=argparse.BooleanOptionalAction,
# #         default=env_bool("LOG_PER_EMOTION_METRICS", True),
# #         help="Log pooled per-emotion precision/recall/support to W&B.",
# #     )
# #     return parser


# # def main() -> None:
# #     parser = build_arg_parser()
# #     args = parser.parse_args()
# #     if args.batch_size < 1:
# #         raise SystemExit("--batch_size must be at least 1")
# #     setup_single_gpu(args.gpu_id)

# #     default_checkpoints = [
# # "/scratch/project_465002706/abdelram/checkpoints/Emo-Chrono-lora-emov_new-proj_ordered-overlap-0.4mask-cont-cont/checkpoint-12000",
# # "/scratch/project_465002706/abdelram/checkpoints/Emo-Chrono-lora-emov_new-proj_ordered-overlap-0.4mask-warm5-single10-cont-cont/checkpoint-11000",
# # "/scratch/project_465002706/abdelram/checkpoints/Emo-Chrono-lora-emov_new-proj_ordered-overlap-0.4mask-warm10-cont-cont/checkpoint-11000",
# # "/scratch/project_465002706/abdelram/checkpoints/Emo-Chrono-lora-emov_new-proj_ordered-overlap-deafult-final-cont-cont/checkpoint-12000",
# #   ]
# #     checkpoints = parse_checkpoint_list(args.checkpoints) or default_checkpoints
# #     if not checkpoints:
# #         raise SystemExit("No checkpoints provided. Pass --checkpoints ... or set CHECKPOINTS=/path/ckpt1,/path/ckpt2")

# #     rank = get_rank()
# #     if rank == 0:
# #         Path(args.output_dir).mkdir(parents=True, exist_ok=True)
# #         Path(args.cache_eval_audio_dir).mkdir(parents=True, exist_ok=True)
# #         print("=" * 100)
# #         print("Standalone checkpoint evaluation")
# #         print(f"SCRIPT_VERSION: {SCRIPT_VERSION}")
# #         print("=" * 100)
# #         print(f"MODEL_ID: {args.model_id}")
# #         print(f"GPU_ID: {args.gpu_id}")
# #         print(f"CHECKPOINTS: {checkpoints}")
# #         print(f"VANILLA_KEYWORD: {args.vanilla_keyword!r}")
# #         print(f"EVAL_CONFIG: {args.eval_config}")
# #         print(f"OUTPUT_DIR: {args.output_dir}")
# #         print(f"CACHE_EVAL_AUDIO_DIR: {args.cache_eval_audio_dir}")
# #         print(f"MAX_SAMPLES_PER_DATASET: {args.max_samples_per_dataset}")
# #         print(f"BATCH_SIZE: {args.batch_size}")
# #         print(f"WANDB: {args.wandb}; project={args.wandb_project}; group={args.wandb_group}")
# #         print(f"AGGREGATE_LOG_PREFIX: {args.aggregate_log_prefix}; LOG_PER_EMOTION_METRICS: {args.log_per_emotion_metrics}")
# #         print(f"torch.cuda.is_available(): {torch.cuda.is_available()}")
# #         print(f"torch.cuda.device_count(): {torch.cuda.device_count()}")
# #         print(f"rank/world_size: {rank}/{get_world_size()}")
# #         print("=" * 100)

# #     datasets = load_eval_datasets(
# #         config_path=args.eval_config,
# #         sr=args.sr,
# #         max_seconds=args.max_seconds,
# #         timestamp_step=args.timestamp_step,
# #         cache_dir=args.cache_eval_audio_dir,
# #         max_samples_per_dataset=args.max_samples_per_dataset,
# #         skip_bad_samples=args.skip_bad_eval_samples,
# #     )
# #     if not datasets:
# #         raise SystemExit("No valid eval datasets were loaded.")

# #     all_checkpoint_summaries: Dict[str, List[Dict[str, Any]]] = {}
# #     wandb_run = init_wandb_run(args)

# #     for checkpoint_index, checkpoint in enumerate(checkpoints):
# #         summaries = evaluate_checkpoint(checkpoint, checkpoint_index, datasets, args)
# #         if rank == 0:
# #             log_summaries_to_wandb(
# #                 wandb_run,
# #                 summaries,
# #                 checkpoint,
# #                 checkpoint_index,
# #                 aggregate_log_prefix=args.aggregate_log_prefix,
# #                 log_per_emotion_metrics=args.log_per_emotion_metrics,
# #             )
# #             all_checkpoint_summaries[
# #                 checkpoint_display_name(checkpoint, checkpoint_index)
# #             ] = summaries

# #     if rank == 0 and wandb_run is not None:
# #         wandb_run.finish()

# #     if rank == 0:
# #         aggregate_path = Path(args.output_dir) / "all_checkpoint_summaries.json"
# #         with aggregate_path.open("w", encoding="utf-8") as f:
# #             json.dump(all_checkpoint_summaries, f, indent=2, ensure_ascii=False)
# #         print(f"\nSaved aggregate checkpoint summaries to: {aggregate_path}")

# #     distributed_barrier()


# # if __name__ == "__main__":
# #     main()



# import argparse
# import json
# import os
# import re
# import subprocess
# from collections import defaultdict
# from pathlib import Path
# from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

# import librosa
# import numpy as np
# import torch
# from torch.utils.data import Dataset
# from transformers import AutoProcessor, Qwen2AudioForConditionalGeneration

# SCRIPT_VERSION = "single-gpu-batched-v4-emotion-only"

# try:
#     from peft import PeftModel
# except Exception:  # pragma: no cover - handled at runtime with a clearer error
#     PeftModel = None


# # ============================================================
# # Small config helpers
# # ============================================================


# def env_bool(name: str, default: bool) -> bool:
#     value = os.environ.get(name)
#     if value is None:
#         return default
#     return str(value).strip().lower() in {"1", "true", "yes", "y", "on"}


# def env_int(name: str, default: int) -> int:
#     value = os.environ.get(name)
#     if value is None or str(value).strip() == "":
#         return default
#     return int(value)


# def env_float(name: str, default: float) -> float:
#     value = os.environ.get(name)
#     if value is None or str(value).strip() == "":
#         return default
#     return float(value)


# def env_optional_int(name: str, default: Optional[int] = None) -> Optional[int]:
#     value = os.environ.get(name)
#     if value is None or str(value).strip().lower() in {"", "none", "null"}:
#         return default
#     return int(value)


# # ============================================================
# # Evaluation metric configuration
# # ============================================================

# DURATION_FRAME_STEP = env_float("DURATION_FRAME_STEP", 0.25)
# SPAN_TOLERANCE_025 = env_float("SPAN_TOLERANCE_025", 0.25)
# SPAN_TOLERANCE_050 = env_float("SPAN_TOLERANCE_050", 0.50)
# SPAN_TOLERANCE_MAX_FRACTION = env_float("SPAN_TOLERANCE_MAX_FRACTION", 0.25)
# SPAN_TOLERANCE_MIN_SEC = env_float("SPAN_TOLERANCE_MIN_SEC", 0.25)
# SPAN_EVAL_TOLERANCES = (SPAN_TOLERANCE_025, SPAN_TOLERANCE_050)

# # Temporal IoU is computed from timestamps only (emotion labels are ignored).
# # IoU@0.70 is gold-normalized: unmatched gold spans contribute zero.
# TIMESTAMP_IOU_THRESHOLD = 0.70


# # ============================================================
# # Emotion helpers
# # ============================================================


# EMOTION_MAP = {
#     "neu": "neutral",
#     "fru": "frustration",
#     "ang": "anger",
#     "sad": "sadness",
#     "hap": "happiness",
#     "exc": "excitement",
#     "sur": "surprise",
#     "fea": "fear",
#     "dis": "disgust",
#     "oth": "other",
#     "xxx": "unknown",
#     "1": "happiness",
#     "2": "sadness",
#     "3": "neutral",
#     "4": "anger",
#     "5": "surprise",
#     "6": "disgust",
#     "7": "fear",
#     "neutral": "neutral",
#     "frustration": "frustration",
#     "anger": "anger",
#     "angry": "anger",
#     "sadness": "sadness",
#     "sad": "sadness",
#     "happiness": "happiness",
#     "happy": "happiness",
#     "joy": "happiness",
#     "excitement": "excitement",
#     "disgusted": "disgust",
#     "amused": "happiness",
#     "surprise": "surprise",
#     "fear": "fear",
#     "disgust": "disgust",
#     "other": "other",
#     "sleepy": "other",
#     "unknown": "unknown",
# }


# # Canonical evaluation labels used to seed per-class metric buckets.
# # Valid labels observed only at evaluation time are still added dynamically.
# EMOTION_AUXILIARY_LABELS = tuple(
#     sorted(set(EMOTION_MAP.values()) - {"other", "unknown"})
# )


# def normalize_emotion_label(label: Any) -> str:
#     if label is None:
#         return "unknown"
#     key = str(label).strip().lower().strip(".")
#     return EMOTION_MAP.get(key, key)


# def extract_emotions_from_text(text: str) -> List[str]:
#     if not text:
#         return []
#     matches = re.findall(r"\[emotion\]\s*([A-Za-z0-9_+-]+)", text, flags=re.IGNORECASE)
#     return [normalize_emotion_label(m) for m in matches]


# def extract_emotion_from_text(text: str) -> str:
#     emotions = extract_emotions_from_text(text)
#     return emotions[-1] if emotions else "unknown"


# def normalize_emotions_in_text(text: str) -> str:
#     if not text:
#         return text

#     def repl(match: re.Match) -> str:
#         return f"[emotion] {normalize_emotion_label(match.group(1))}"

#     return re.sub(r"\[emotion\]\s*([A-Za-z0-9_+-]+)", repl, text, flags=re.IGNORECASE)


# def precision_recall_f1_from_counts(tp, fp, fn):
#     """Return precision, recall, and F1 from non-negative counts."""
#     tp = float(tp)
#     fp = float(fp)
#     fn = float(fn)

#     precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
#     recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
#     f1 = (
#         2.0 * precision * recall / (precision + recall)
#         if (precision + recall) > 0
#         else 0.0
#     )
#     return precision, recall, f1


# # ============================================================
# # Timestamp helpers
# # ============================================================


# def make_timestamp_tokens(max_time: float = 30.0, step: float = 0.25) -> List[str]:
#     return [f"<|{i * step:.2f}|>" for i in range(int(max_time / step) + 1)]


# def quantize_timestamps(text: str, max_time: float = 30.0, step: float = 0.25) -> str:
#     if not text:
#         return text

#     def repl(match: re.Match) -> str:
#         t = float(match.group(1))
#         t = max(0.0, min(t, max_time))
#         q = round(t / step) * step
#         q = max(0.0, min(q, max_time))
#         return f"<|{q:.2f}|>"

#     return re.sub(r"<\|(\d+(?:\.\d+)?)\|>", repl, text)


# def parse_ts_token(token: str) -> Optional[float]:
#     match = re.match(r"<\|(\d+(?:\.\d+)?)\|>", token)
#     if not match:
#         return None
#     return float(match.group(1))


# def extract_timestamp_spans(text: str) -> List[Tuple[float, float]]:
#     """Extract spans from generated/gold text.

#     Primary expected format:
#       from <|0.00|>s to <|1.25|>s

#     Fallback:
#       Pair consecutive timestamp tokens in order.
#     """
#     if not text:
#         return []

#     spans: List[Tuple[float, float]] = []
#     pattern = re.compile(
#         r"from\s*<\|(\d+(?:\.\d+)?)\|>\s*s?\s*to\s*<\|(\d+(?:\.\d+)?)\|>\s*s?",
#         flags=re.IGNORECASE,
#     )
#     for match in pattern.finditer(text):
#         spans.append((float(match.group(1)), float(match.group(2))))

#     if spans:
#         return spans

#     tokens = re.findall(r"<\|\d+(?:\.\d+)?\|>", text)
#     values = [parse_ts_token(token) for token in tokens]
#     values = [v for v in values if v is not None]
#     if len(values) < 2:
#         return []

#     return [(values[i], values[i + 1]) for i in range(0, len(values) - 1, 2)]


# def emotion_f1_averages_from_class_counts(class_counts):
#     """Compute macro and support-weighted F1 from per-emotion counts.

#     Macro F1 is the unweighted mean of the per-class F1 values for emotions
#     with gold support in the evaluated split. Weighted F1 uses each class's
#     gold support as its weight. Both metrics use the original emotion labels;
#     the optional fear/frustration equivalence is intentionally limited to its
#     separate accuracy metric.
#     """
#     per_class_f1 = {}
#     supported_f1_values = []
#     weighted_f1_sum = 0.0
#     total_support = 0

#     for label, counts in (class_counts or {}).items():
#         true_positive = int(counts.get("true_positive", 0) or 0)
#         predicted = int(counts.get("predicted", 0) or 0)
#         support = int(counts.get("support", 0) or 0)
#         false_positive = max(0, predicted - true_positive)
#         false_negative = max(0, support - true_positive)
#         _, _, f1 = precision_recall_f1_from_counts(
#             true_positive,
#             false_positive,
#             false_negative,
#         )
#         per_class_f1[label] = f1

#         if support > 0:
#             supported_f1_values.append(f1)
#             weighted_f1_sum += support * f1
#             total_support += support

#     return {
#         "macro_f1": (
#             sum(supported_f1_values) / len(supported_f1_values)
#             if supported_f1_values
#             else 0.0
#         ),
#         "weighted_f1": (
#             weighted_f1_sum / total_support
#             if total_support > 0
#             else 0.0
#         ),
#         "per_class_f1": per_class_f1,
#         "total_support": total_support,
#     }

# def emotion_class_counts_from_segments(
#     gold_segments,
#     selected_pred_segments,
#     matched_pairs,
# ):
#     """Build per-class TP/prediction/support counts for multi-span emotion F1.

#     This follows the existing gold-anchored emotion policy: all valid gold
#     segments contribute support, only temporally selected predictions contribute
#     predicted counts, and an exact label match within a matched pair contributes
#     a true positive. Unmatched predictions remain excluded, matching the current
#     multi-span emotion precision/recall/F1 definition.
#     """
#     counts = {}

#     def bucket(label):
#         label = normalize_emotion_label(label)
#         if label in {"unknown", "other"}:
#             return None
#         if label not in counts:
#             counts[label] = {
#                 "true_positive": 0,
#                 "predicted": 0,
#                 "support": 0,
#             }
#         return counts[label]

#     gold_by_index = {segment["index"]: segment for segment in gold_segments}
#     pred_by_index = {
#         segment["index"]: segment
#         for segment in selected_pred_segments
#     }

#     for segment in gold_segments:
#         label_bucket = bucket(segment.get("emotion"))
#         if label_bucket is not None:
#             label_bucket["support"] += 1

#     for segment in selected_pred_segments:
#         label_bucket = bucket(segment.get("emotion"))
#         if label_bucket is not None:
#             label_bucket["predicted"] += 1

#     for gold_idx, pred_idx in matched_pairs:
#         gold_segment = gold_by_index.get(gold_idx)
#         pred_segment = pred_by_index.get(pred_idx)
#         if gold_segment is None or pred_segment is None:
#             continue

#         gold_label = normalize_emotion_label(gold_segment.get("emotion"))
#         pred_label = normalize_emotion_label(pred_segment.get("emotion"))
#         if gold_label == pred_label and gold_label not in {"unknown", "other"}:
#             bucket(gold_label)["true_positive"] += 1

#     return counts

# def fear_frustration_merged_match(gold_emotion, pred_emotion):
#     """Return True for an exact match or a fear/frustration interchange."""
#     gold_emotion = normalize_emotion_label(gold_emotion)
#     pred_emotion = normalize_emotion_label(pred_emotion)
#     if gold_emotion == pred_emotion:
#         return True
#     return {
#         gold_emotion,
#         pred_emotion,
#     } == {"fear", "frustration"}

# def clean_span(span):
#     """Convert a parsed span to floats; return None if it is unusable."""
#     if span is None or len(span) != 2:
#         return None

#     try:
#         start = float(span[0])
#         end = float(span[1])
#     except Exception:
#         return None

#     if not np.isfinite(start) or not np.isfinite(end):
#         return None
#     if end <= start:
#         return None

#     return (start, end)


# def build_segments(emotions, spans):
#     """Pair ordered emotion labels and spans without silently dropping extras.

#     The returned list length is max(number of emotions, number of spans). A
#     missing emotion becomes ``unknown`` and a missing/invalid span becomes None.
#     This lets extra malformed output segments be penalized by segment precision.
#     """
#     emotions = list(emotions or [])
#     spans = list(spans or [])
#     n = max(len(emotions), len(spans))

#     segments = []
#     for i in range(n):
#         emotion = (
#             normalize_emotion_label(emotions[i])
#             if i < len(emotions)
#             else "unknown"
#         )
#         span = clean_span(spans[i]) if i < len(spans) else None
#         segments.append({
#             "index": i,
#             "emotion": emotion,
#             "span": span,
#         })

#     return segments


# def span_overlap_and_iou(span_a, span_b):
#     a_start, a_end = span_a
#     b_start, b_end = span_b

#     overlap = max(0.0, min(a_end, b_end) - max(a_start, b_start))
#     union = max(a_end, b_end) - min(a_start, b_start)
#     iou = overlap / union if union > 0 else 0.0
#     return overlap, iou

# def timestamp_overlap_metrics(
#     gold_segments,
#     pred_segments,
#     matched_pairs,
#     raw_gold_span_count,
#     iou_threshold=TIMESTAMP_IOU_THRESHOLD,
# ):
#     """Return gold-normalized temporal overlap metrics.

#     Matching follows the evaluator's existing gold-anchored, monotonic,
#     one-to-one policy. Mean temporal IoU is the sum of matched-pair IoUs divided
#     by the number of gold spans, so every unmatched or invalid gold span adds a
#     zero. IoU@threshold is the fraction of gold spans whose matched prediction
#     reaches the requested IoU threshold. Emotion labels do not affect either
#     metric.
#     """
#     gold_by_index = {segment["index"]: segment for segment in gold_segments}
#     pred_by_index = {segment["index"]: segment for segment in pred_segments}

#     iou_sum = 0.0
#     hits_at_threshold = 0

#     for gold_idx, pred_idx in matched_pairs:
#         gold_span = gold_by_index[gold_idx].get("span")
#         pred_span = pred_by_index[pred_idx].get("span")
#         if gold_span is None or pred_span is None:
#             continue

#         _, iou = span_overlap_and_iou(gold_span, pred_span)
#         iou_sum += float(iou)
#         hits_at_threshold += int(iou >= float(iou_threshold))

#     gold_count = int(raw_gold_span_count)
#     return {
#         "iou_sum": iou_sum,
#         "hits_at_threshold": int(hits_at_threshold),
#         "gold": gold_count,
#         "mean_iou": iou_sum / gold_count if gold_count > 0 else 0.0,
#         "iou_at_threshold": (
#             hits_at_threshold / gold_count
#             if gold_count > 0
#             else 0.0
#         ),
#     }


# def effective_span_tolerance(gold_span, nominal_tolerance):
#     """Adaptive boundary tolerance for one gold segment.

#     effective tolerance = min(
#         nominal tolerance,
#         max(one timestamp step, 25% of gold duration),
#     )
#     """
#     gold_start, gold_end = gold_span
#     duration = max(0.0, float(gold_end) - float(gold_start))
#     duration_based = SPAN_TOLERANCE_MAX_FRACTION * duration
#     return min(
#         float(nominal_tolerance),
#         max(float(SPAN_TOLERANCE_MIN_SEC), duration_based),
#     )


# def match_segments_by_time(gold_segments, pred_segments):
#     """Gold-anchored, monotonic, one-to-one maximum-overlap matching.

#     Matching is based only on timestamps, never emotion labels. A predicted
#     segment is eligible for a gold segment only when their intersection has
#     positive duration. Dynamic programming selects a chronological one-to-one
#     assignment that maximizes the total duration of gold spans covered by the
#     selected predictions.

#     Tie-breaking is deterministic:
#       1) larger total intersection duration
#       2) more matched gold spans
#       3) larger total IoU
#       4) smaller total start/end boundary error

#     Predicted segments that are not selected are intentionally excluded from
#     the primary emotion, duration, and span metrics. They are returned through
#     per-sample diagnostics as unmatched predictions so noisy, incompletely
#     annotated audio does not create false penalties.

#     Returns pairs of original segment indices: [(gold_idx, pred_idx), ...].
#     """
#     gold_entries = [
#         (segment["index"], segment["span"])
#         for segment in gold_segments
#         if segment["span"] is not None
#     ]
#     pred_entries = [
#         (segment["index"], segment["span"])
#         for segment in pred_segments
#         if segment["span"] is not None
#     ]

#     gold_entries.sort(key=lambda item: (item[1][0], item[1][1], item[0]))
#     pred_entries.sort(key=lambda item: (item[1][0], item[1][1], item[0]))

#     memo = {}

#     def better(a, b):
#         # total_overlap, num_matches, total_iou, total_boundary_error, pairs
#         if abs(a[0] - b[0]) > 1e-12:
#             return a if a[0] > b[0] else b
#         if a[1] != b[1]:
#             return a if a[1] > b[1] else b
#         if abs(a[2] - b[2]) > 1e-12:
#             return a if a[2] > b[2] else b
#         if abs(a[3] - b[3]) > 1e-12:
#             return a if a[3] < b[3] else b
#         return a

#     def solve(gold_pos, pred_pos):
#         key = (gold_pos, pred_pos)
#         if key in memo:
#             return memo[key]

#         if gold_pos >= len(gold_entries) or pred_pos >= len(pred_entries):
#             result = (0.0, 0, 0.0, 0.0, ())
#             memo[key] = result
#             return result

#         best = solve(gold_pos + 1, pred_pos)
#         best = better(best, solve(gold_pos, pred_pos + 1))

#         gold_idx, gold_span = gold_entries[gold_pos]
#         pred_idx, pred_span = pred_entries[pred_pos]

#         overlap, iou = span_overlap_and_iou(gold_span, pred_span)
#         start_error = abs(pred_span[0] - gold_span[0])
#         end_error = abs(pred_span[1] - gold_span[1])

#         if overlap > 0.0:
#             (
#                 next_overlap,
#                 next_matches,
#                 next_iou,
#                 next_boundary_error,
#                 next_pairs,
#             ) = solve(
#                 gold_pos + 1,
#                 pred_pos + 1,
#             )
#             matched = (
#                 next_overlap + overlap,
#                 next_matches + 1,
#                 next_iou + iou,
#                 next_boundary_error + start_error + end_error,
#                 ((gold_idx, pred_idx),) + next_pairs,
#             )
#             best = better(best, matched)

#         memo[key] = best
#         return best

#     return list(solve(0, 0)[4])


# def frame_label_sets(segments, frame_step=0.25, max_time=30.0, is_gold=False):
#     """Map each 0.25-second frame to the set of active emotion labels."""
#     frame_step = float(frame_step)
#     max_time = float(max_time)
#     max_frames = int(np.ceil(max_time / frame_step))
#     frame_to_labels = defaultdict(set)

#     for segment in segments:
#         span = segment.get("span")
#         if span is None:
#             continue

#         start = max(0.0, min(float(span[0]), max_time))
#         end = max(0.0, min(float(span[1]), max_time))
#         if end <= start:
#             continue

#         emotion = normalize_emotion_label(segment.get("emotion"))
#         if emotion == "unknown":
#             if is_gold:
#                 # Evaluation gold is filtered before this point, but do not create
#                 # an artificial gold class if malformed data slips through.
#                 continue
#             emotion = "__invalid_or_missing_emotion__"

#         first_frame = max(0, int(np.floor(start / frame_step + 1e-9)))
#         end_frame_exclusive = min(
#             max_frames,
#             int(np.ceil(end / frame_step - 1e-9)),
#         )

#         for frame_idx in range(first_frame, end_frame_exclusive):
#             frame_to_labels[frame_idx].add(emotion)

#     return frame_to_labels


# def framewise_duration_counts(
#     gold_segments,
#     pred_segments,
#     frame_step=0.25,
#     max_time=30.0,
# ):
#     """Framewise emotion-duration TP/FP/FN using label sets per frame."""
#     gold_frames = frame_label_sets(
#         gold_segments,
#         frame_step=frame_step,
#         max_time=max_time,
#         is_gold=True,
#     )
#     pred_frames = frame_label_sets(
#         pred_segments,
#         frame_step=frame_step,
#         max_time=max_time,
#         is_gold=False,
#     )

#     tp = 0
#     fp = 0
#     fn = 0

#     all_frame_indices = set(gold_frames) | set(pred_frames)
#     for frame_idx in all_frame_indices:
#         gold_labels = gold_frames.get(frame_idx, set())
#         pred_labels = pred_frames.get(frame_idx, set())

#         tp += len(gold_labels & pred_labels)
#         fp += len(pred_labels - gold_labels)
#         fn += len(gold_labels - pred_labels)

#     return {"tp": tp, "fp": fp, "fn": fn}


# def span_detection_counts(
#     gold_segments,
#     pred_segments,
#     matched_pairs,
#     nominal_tolerance,
#     raw_gold_span_count,
#     evaluated_pred_span_count,
# ):
#     """Count correct spans after gold-anchored prediction selection."""
#     gold_by_index = {segment["index"]: segment for segment in gold_segments}
#     pred_by_index = {segment["index"]: segment for segment in pred_segments}

#     correct = 0
#     for gold_idx, pred_idx in matched_pairs:
#         gold_span = gold_by_index[gold_idx].get("span")
#         pred_span = pred_by_index[pred_idx].get("span")
#         if gold_span is None or pred_span is None:
#             continue

#         tolerance = effective_span_tolerance(gold_span, nominal_tolerance)
#         start_ok = abs(pred_span[0] - gold_span[0]) <= tolerance
#         end_ok = abs(pred_span[1] - gold_span[1]) <= tolerance
#         correct += int(start_ok and end_ok)

#     return {
#         "correct": int(correct),
#         "gold": int(raw_gold_span_count),
#         "pred": int(evaluated_pred_span_count),
#     }






# def evaluation_metrics_for_sample(
#     gold_emotions,
#     gold_spans,
#     pred_emotions,
#     pred_spans,
#     frame_step=0.25,
#     max_time=30.0,
# ):
#     """Compute emotion-only, single-span, or multi-span evaluation metrics.

#     Samples with valid gold emotion labels but no gold timestamps are treated as
#     ``emotion_only``. They contribute only emotion metrics; generated timestamps
#     are retained for inspection but never enter temporal metrics.
#     """
#     gold_emotions = [
#         normalize_emotion_label(emotion)
#         for emotion in (gold_emotions or [])
#     ]
#     pred_emotions = [
#         normalize_emotion_label(emotion)
#         for emotion in (pred_emotions or [])
#     ]
#     gold_spans = list(gold_spans or [])
#     pred_spans = list(pred_spans or [])

#     if not gold_spans:
#         gold_emotion = gold_emotions[0] if gold_emotions else "unknown"
#         primary_prediction = pred_emotions[0] if pred_emotions else "unknown"
#         return {
#             "sample_type": "emotion_only",
#             "matching_policy": "not_applicable_emotion_only",
#             "gold_emotion": gold_emotion,
#             "primary_pred_emotion": primary_prediction,
#             "emotion_correct": int(primary_prediction == gold_emotion),
#             "emotion_fear_frustration_merged_correct": int(
#                 fear_frustration_merged_match(gold_emotion, primary_prediction)
#             ),
#             # Forgiving diagnostic only: succeeds if the gold label appears
#             # anywhere in a malformed/multi-label generation.
#             "emotion_hit_correct": int(
#                 gold_emotion != "unknown" and gold_emotion in pred_emotions
#             ),
#         }

#     gold_segments = build_segments(gold_emotions, gold_spans)
#     pred_segments = build_segments(pred_emotions, pred_spans)
#     matched_pairs = match_segments_by_time(gold_segments, pred_segments)

#     selected_pred_indices = {
#         pred_idx
#         for _, pred_idx in matched_pairs
#     }
#     selected_pred_segments = [
#         segment
#         for segment in pred_segments
#         if segment["index"] in selected_pred_indices
#     ]
#     unmatched_pred_segment_indices = [
#         segment["index"]
#         for segment in pred_segments
#         if segment["index"] not in selected_pred_indices
#     ]

#     # Only the prediction selected by maximum temporal overlap for each gold
#     # span contributes to the primary metrics. The selected prediction keeps
#     # its original boundaries; it is never cropped to the gold interval.
#     duration_counts = framewise_duration_counts(
#         gold_segments,
#         selected_pred_segments,
#         frame_step=frame_step,
#         max_time=max_time,
#     )
#     duration_precision, duration_recall, duration_f1 = precision_recall_f1_from_counts(
#         duration_counts["tp"],
#         duration_counts["fp"],
#         duration_counts["fn"],
#     )

#     timestamp_metrics = timestamp_overlap_metrics(
#         gold_segments=gold_segments,
#         pred_segments=pred_segments,
#         matched_pairs=matched_pairs,
#         raw_gold_span_count=len(gold_spans),
#     )

#     span_metrics = {}
#     for nominal_tolerance in SPAN_EVAL_TOLERANCES:
#         counts = span_detection_counts(
#             gold_segments=gold_segments,
#             pred_segments=pred_segments,
#             matched_pairs=matched_pairs,
#             nominal_tolerance=nominal_tolerance,
#             raw_gold_span_count=len(gold_spans),
#             evaluated_pred_span_count=len(selected_pred_segments),
#         )
#         precision, recall, f1 = precision_recall_f1_from_counts(
#             counts["correct"],
#             counts["pred"] - counts["correct"],
#             counts["gold"] - counts["correct"],
#         )
#         key = f"{nominal_tolerance:.2f}"
#         span_metrics[key] = {
#             **counts,
#             "precision": precision,
#             "recall": recall,
#             "f1": f1,
#         }

#     is_single_span = len(gold_spans) == 1
#     output = {
#         "sample_type": "single_span" if is_single_span else "multi_span",
#         "matching_policy": "gold_anchored_maximum_overlap",
#         "matched_segment_pairs": matched_pairs,
#         "selected_pred_segment_indices": sorted(selected_pred_indices),
#         "unmatched_pred_segment_indices": unmatched_pred_segment_indices,
#         "total_predicted_segments": len(pred_segments),
#         "selected_predicted_segments": len(selected_pred_segments),
#         "unmatched_predicted_segments": len(unmatched_pred_segment_indices),
#         "duration_tp": duration_counts["tp"],
#         "duration_fp": duration_counts["fp"],
#         "duration_fn": duration_counts["fn"],
#         "duration_precision": duration_precision,
#         "duration_recall": duration_recall,
#         "duration_f1": duration_f1,
#         "timestamp_iou_sum": timestamp_metrics["iou_sum"],
#         "timestamp_iou_hits_at_0.70": timestamp_metrics[
#             "hits_at_threshold"
#         ],
#         "timestamp_iou_gold": timestamp_metrics["gold"],
#         "timestamp_mean_iou": timestamp_metrics["mean_iou"],
#         "timestamp_iou_at_0.70": timestamp_metrics[
#             "iou_at_threshold"
#         ],
#         "span_metrics": span_metrics,
#     }

#     if is_single_span:
#         gold_emotion = gold_emotions[0] if gold_emotions else "unknown"
#         gold_span = gold_segments[0]["span"] if gold_segments else None
#         matched_pred_idx = next(
#             (
#                 pred_idx
#                 for gold_idx, pred_idx in matched_pairs
#                 if gold_idx == 0
#             ),
#             None,
#         )
#         primary_prediction = (
#             pred_segments[matched_pred_idx]["emotion"]
#             if matched_pred_idx is not None
#             else "unknown"
#         )
#         emotion_correct = int(primary_prediction == gold_emotion)
#         emotion_fear_frustration_merged_correct = int(
#             fear_frustration_merged_match(
#                 gold_emotion,
#                 primary_prediction,
#             )
#         )

#         # Hit accuracy is the forgiving single-span emotion metric. Standard
#         # accuracy evaluates only the primary (maximum-overlap) prediction.
#         # Hit accuracy instead succeeds when *any* predicted segment that
#         # overlaps the gold span carries the correct emotion label.
#         emotion_hit_correct = 0
#         if gold_emotion != "unknown" and gold_span is not None:
#             for pred_segment in pred_segments:
#                 pred_span = pred_segment.get("span")
#                 if (
#                     pred_span is None
#                     or pred_segment.get("emotion") != gold_emotion
#                 ):
#                     continue
#                 overlap, _ = span_overlap_and_iou(gold_span, pred_span)
#                 if overlap > 0.0:
#                     emotion_hit_correct = 1
#                     break

#         output.update({
#             "gold_emotion": gold_emotion,
#             "primary_pred_emotion": primary_prediction,
#             "emotion_correct": emotion_correct,
#             "emotion_fear_frustration_merged_correct": (
#                 emotion_fear_frustration_merged_correct
#             ),
#             "emotion_hit_correct": emotion_hit_correct,
#         })
#     else:
#         gold_by_index = {segment["index"]: segment for segment in gold_segments}
#         pred_by_index = {segment["index"]: segment for segment in pred_segments}

#         emotion_tp = 0
#         for gold_idx, pred_idx in matched_pairs:
#             gold_emotion = gold_by_index[gold_idx]["emotion"]
#             pred_emotion = pred_by_index[pred_idx]["emotion"]
#             emotion_tp += int(
#                 gold_emotion != "unknown"
#                 and gold_emotion == pred_emotion
#             )

#         emotion_gold = len(gold_segments)
#         # Unmatched predictions are reported separately but are not false
#         # positives in the gold-anchored primary emotion metric.
#         emotion_pred = len(selected_pred_segments)
#         emotion_precision, emotion_recall, emotion_f1 = precision_recall_f1_from_counts(
#             emotion_tp,
#             emotion_pred - emotion_tp,
#             emotion_gold - emotion_tp,
#         )
#         emotion_per_class_counts = emotion_class_counts_from_segments(
#             gold_segments=gold_segments,
#             selected_pred_segments=selected_pred_segments,
#             matched_pairs=matched_pairs,
#         )
#         output.update({
#             "emotion_tp": emotion_tp,
#             "emotion_gold": emotion_gold,
#             "emotion_pred": emotion_pred,
#             "emotion_segment_precision": emotion_precision,
#             "emotion_segment_recall": emotion_recall,
#             "emotion_segment_f1": emotion_f1,
#             "emotion_per_class_counts": emotion_per_class_counts,
#         })

#     return output

# # ============================================================
# # Record parsing
# # ============================================================


# def get_target_text(record: Dict[str, Any]) -> str:
#     for key in ["final_target_text", "target_text", "pseudo_target", "text"]:
#         value = record.get(key)
#         if isinstance(value, str) and value.strip():
#             return value.strip()

#     for event in record.get("events", []):
#         if not isinstance(event, dict):
#             continue
#         for key in ["final_target_text", "target_text", "pseudo_target", "text"]:
#             value = event.get(key)
#             if isinstance(value, str) and value.strip():
#                 return value.strip()

#     return ""


# def get_gold_spans(record: Dict[str, Any]) -> List[Tuple[float, float]]:
#     target = get_target_text(record)
#     spans = extract_timestamp_spans(target)
#     if spans:
#         return spans

#     spans = []
#     for event in record.get("events", []):
#         if not isinstance(event, dict):
#             continue
#         start = event.get("start", event.get("start_sec"))
#         end = event.get("end", event.get("end_sec"))
#         if start is None or end is None:
#             continue
#         try:
#             spans.append((float(start), float(end)))
#         except Exception:
#             continue
#     return spans


# def get_gold_emotions(record: Dict[str, Any]) -> List[str]:
#     target = get_target_text(record)
#     emotions = [e for e in extract_emotions_from_text(target) if e != "unknown"]
#     if emotions:
#         return emotions

#     source_emotions = record.get("source_emotions")
#     if isinstance(source_emotions, list):
#         emotions = [normalize_emotion_label(e) for e in source_emotions]
#         emotions = [e for e in emotions if e != "unknown"]
#         if emotions:
#             return emotions

#     if record.get("emotion") is not None:
#         emotion = normalize_emotion_label(record.get("emotion"))
#         if emotion != "unknown":
#             return [emotion]

#     emotions = []
#     for event in record.get("events", []):
#         if isinstance(event, dict) and event.get("emotion") is not None:
#             emotion = normalize_emotion_label(event.get("emotion"))
#             if emotion != "unknown":
#                 emotions.append(emotion)
#     return emotions


# def keep_eval_sample(record: Dict[str, Any]) -> bool:
#     """Keep any sample with at least one valid gold emotion.

#     Gold timestamps are optional. Samples without them are evaluated through the
#     emotion-only path instead of being rejected as ``invalid_gold``.
#     """
#     bad_emotions = {"unknown", "xxx", "oth", "other", None}
#     gold_emotions = get_gold_emotions(record)
#     if not gold_emotions or all(em in bad_emotions for em in gold_emotions):
#         return False
#     return True

# # ============================================================
# # Audio helpers and dataset
# # ============================================================


# def extract_audio(video_path: Path, wav_path: Path, sr: int = 16000) -> Path:
#     video_path = Path(video_path)
#     wav_path = Path(wav_path)
#     wav_path.parent.mkdir(parents=True, exist_ok=True)
#     if wav_path.exists():
#         return wav_path
#     subprocess.run(
#         ["ffmpeg", "-y", "-i", str(video_path), "-ac", "1", "-ar", str(sr), str(wav_path)],
#         check=True,
#     )
#     return wav_path


# def load_audio(path: Path, sr: int = 16000, max_seconds: float = 30.0) -> np.ndarray:
#     audio, _ = librosa.load(path, sr=sr, mono=True)
#     audio = audio.astype(np.float32)
#     max_len = int(sr * max_seconds)
#     return audio[:max_len]


# def resolve_media_path(record: Dict[str, Any], audio_root: Path, video_root: Path) -> Tuple[Optional[Path], Optional[str]]:
#     audio_root = Path(audio_root)
#     video_root = Path(video_root)

#     audio_fields = [
#         "audio_path_used_for_target",
#         "audio_path",
#         "trimmed_wav",
#         "wide_whisper_audio_path",
#         "original_audio_path",
#         "source_wav",
#     ]
#     video_fields = ["video_path", "source_video", "media_path"]

#     for key in audio_fields:
#         if record.get(key):
#             path = Path(record[key])
#             return (path if path.is_absolute() else audio_root / path), "audio"

#     for key in video_fields:
#         if record.get(key):
#             path = Path(record[key])
#             return (path if path.is_absolute() else video_root / path), "video"

#     for event in record.get("events", []):
#         if not isinstance(event, dict):
#             continue
#         for key in audio_fields:
#             if event.get(key):
#                 path = Path(event[key])
#                 return (path if path.is_absolute() else audio_root / path), "audio"
#         for key in video_fields:
#             if event.get(key):
#                 path = Path(event[key])
#                 return (path if path.is_absolute() else video_root / path), "video"

#     return None, None


# class AudioJsonlEvalDataset(Dataset):
#     def __init__(
#         self,
#         name: str,
#         jsonl_path: str,
#         audio_root: Optional[str] = None,
#         video_root: Optional[str] = None,
#         sr: int = 16000,
#         max_seconds: float = 30.0,
#         timestamp_step: float = 0.25,
#         cache_dir: str = "./cached_eval_audio",
#         max_samples: Optional[int] = None,
#         skip_bad_samples: bool = True,
#     ):
#         self.name = name
#         self.jsonl_path = Path(jsonl_path)
#         self.audio_root = Path(audio_root) if audio_root else self.jsonl_path.parent
#         self.video_root = Path(video_root) if video_root else self.jsonl_path.parent
#         self.sr = sr
#         self.max_seconds = max_seconds
#         self.timestamp_step = timestamp_step
#         self.cache_dir = Path(cache_dir)
#         self.samples: List[Dict[str, Any]] = []
#         self.skip_bad_samples = skip_bad_samples

#         skipped = defaultdict(int)
#         warned_missing_media = 0

#         if not self.jsonl_path.exists():
#             print(f"[WARN] [{self.name}] Eval JSONL does not exist: {self.jsonl_path}")
#             return

#         with self.jsonl_path.open("r", encoding="utf-8") as f:
#             for line_idx, line in enumerate(f, start=1):
#                 if not line.strip():
#                     continue
#                 try:
#                     record = json.loads(line)
#                 except Exception as exc:
#                     skipped["bad_json"] += 1
#                     print(f"[WARN] [{self.name}] Bad JSON at line {line_idx}: {exc}")
#                     if not skip_bad_samples:
#                         raise
#                     continue

#                 try:
#                     if not keep_eval_sample(record):
#                         skipped["invalid_gold"] += 1
#                         continue

#                     media_path, media_type = resolve_media_path(record, self.audio_root, self.video_root)
#                     if media_path is None:
#                         skipped["missing_media_field"] += 1
#                         continue

#                     media_path = Path(media_path)
#                     if not media_path.exists():
#                         skipped["missing_media_file"] += 1
#                         if warned_missing_media < 10:
#                             print(f"[WARN] [{self.name}] Missing eval media file: {media_path}")
#                             warned_missing_media += 1
#                         continue

#                     gold_text = get_target_text(record)
#                     if not gold_text:
#                         skipped["empty_gold_text"] += 1
#                         continue

#                     gold_text = normalize_emotions_in_text(gold_text)
#                     gold_text = quantize_timestamps(gold_text, max_time=max_seconds, step=timestamp_step)

#                     record_for_gold = dict(record)
#                     record_for_gold["final_target_text"] = gold_text
#                     gold_spans = get_gold_spans(record_for_gold)
#                     gold_emotions = get_gold_emotions(record_for_gold)

#                     self.samples.append(
#                         {
#                             "id": record.get("id", media_path.stem),
#                             "dataset": record.get("dataset", name),
#                             "dataset_name": name,
#                             "record": record_for_gold,
#                             "media_path": str(media_path),
#                             "media_type": media_type,
#                             "gold_text": gold_text,
#                             "gold_emotions": gold_emotions,
#                             "gold_emotion": gold_emotions[-1] if gold_emotions else "unknown",
#                             "gold_spans": gold_spans,
#                             "num_gold_spans": len(gold_spans),
#                             "evaluation_mode": (
#                                 "emotion_only" if len(gold_spans) == 0 else "temporal"
#                             ),
#                         }
#                     )

#                     if max_samples is not None and len(self.samples) >= max_samples:
#                         break
#                 except Exception as exc:
#                     skipped["other_load_error"] += 1
#                     print(f"[WARN] [{self.name}] Skipping eval line {line_idx} due to error: {repr(exc)}")
#                     if not skip_bad_samples:
#                         raise
#                     continue

#         print(f"[{self.name}] Loaded {len(self.samples)} eval samples.")
#         if skipped:
#             print(f"[{self.name}] Skipped eval samples: {dict(skipped)}")

#     def __len__(self) -> int:
#         return len(self.samples)

#     def _get_audio_path(self, sample: Dict[str, Any]) -> Path:
#         path = Path(sample["media_path"])
#         if sample["media_type"] == "audio":
#             return path
#         safe_id = str(sample["id"]).replace("/", "_")
#         wav_path = self.cache_dir / sample["dataset"] / f"{safe_id}.wav"
#         return extract_audio(path, wav_path, sr=self.sr)

#     def __getitem__(self, idx: int) -> Dict[str, Any]:
#         sample = self.samples[idx]
#         audio_path = self._get_audio_path(sample)
#         audio = load_audio(audio_path, sr=self.sr, max_seconds=self.max_seconds)
#         return {**sample, "audio": audio}


# def load_eval_datasets(
#     config_path: str,
#     sr: int,
#     max_seconds: float,
#     timestamp_step: float,
#     cache_dir: str,
#     max_samples_per_dataset: Optional[int],
#     skip_bad_samples: bool,
# ) -> List[AudioJsonlEvalDataset]:
#     path = Path(config_path)
#     if not path.exists():
#         raise FileNotFoundError(f"Eval config does not exist: {path}")
#     with path.open("r", encoding="utf-8") as f:
#         dataset_configs = json.load(f)
#     if not isinstance(dataset_configs, list):
#         raise ValueError(f"Eval config must be a list, got {type(dataset_configs).__name__}")

#     datasets: List[AudioJsonlEvalDataset] = []
#     for cfg_idx, cfg in enumerate(dataset_configs):
#         if not isinstance(cfg, dict) or "name" not in cfg or "jsonl_path" not in cfg:
#             print(f"[WARN] Bad eval config item {cfg_idx}; expected name/jsonl_path. Skipping: {cfg}")
#             continue
#         dataset = AudioJsonlEvalDataset(
#             name=cfg["name"],
#             jsonl_path=cfg["jsonl_path"],
#             audio_root=cfg.get("audio_root"),
#             video_root=cfg.get("video_root"),
#             sr=sr,
#             max_seconds=max_seconds,
#             timestamp_step=timestamp_step,
#             cache_dir=cache_dir,
#             max_samples=max_samples_per_dataset,
#             skip_bad_samples=skip_bad_samples,
#         )
#         if len(dataset) == 0:
#             print(f"[WARN] Eval dataset {cfg['name']!r} loaded 0 valid samples; skipping.")
#             continue
#         datasets.append(dataset)
#     return datasets


# # ============================================================
# # Prompt/generation helpers
# # ============================================================


# DEFAULT_NON_VANILLA_SYSTEM_PROMPT = (
#     "You are an affective audio expert in emotion recognition.\n\n"
#     "Guidelines:\n"
#     "- Focus only on the audio.\n"
#     "- Infer tone and speech before emotion.\n"
#     "- Describe tone using audible cues such as pitch, loudness, speaking rate, "
#     "pauses, hesitation, tension, shakiness, breathiness, emphasis, sighing, "
#     "confidence, uncertainty, or sarcasm when clearly supported.\n"
#     "- Use the acoustic evidence to support the emotion label.\n"
#     "- Do not invent details that are not supported by the audio.\n"
#     "- Use timestamp tokens exactly as provided.\n"
#     "- Follow the requested output format exactly."
# )

# DEFAULT_NON_VANILLA_USER_PROMPT = (
#     "Analyze the input audio and generate structured annotation(s) for emotion recognition.\n\n"
#     "First determine each speaker segment's vocal tone and delivery from the audio, "
#     "then output the final emotion label for that segment.\n\n"
#     "For every detected segment, output exactly in this format:\n"
#     "[speech] <speakerX>: \"transcript\" from <|0.00|>s to <|0.25|>s, "
#     "[tone] tone description, [emotion] emotion label.\n\n"
#     "Requirements:\n"
#     "- Use valid timestamp tokens such as <|0.00|>, <|0.25|>, <|0.50|>, and so on.\n"
#     "- Preserve the temporal order when there is more than one segment.\n"
#     "- The emotion label must be the final affective interpretation of the audio."
# )

# DEFAULT_VANILLA_SYSTEM_PROMPT = (
#     "You are an affective audio expert in emotion recognition. "
#     "Use only audible evidence and follow the requested output format exactly."
# )

# DEFAULT_VANILLA_USER_PROMPT = (
#     "Identify the emotion and speech time span for each audible segment.\n\n"
#     "Output only one line per segment in temporal order, using exactly this format:\n"
#     "from <|0.00|>s to <|0.25|>s, [emotion] emotion label.\n\n"
#     "Do not output a transcript, tone description, explanation, or any extra text. "
#     "Use valid timestamp tokens such as <|0.00|>, <|0.25|>, <|0.50|>, and so on."
# )


# DEFAULT_EMOTION_ONLY_SYSTEM_PROMPT = (
#     "You are an affective audio expert in emotion recognition. "
#     "Use only audible evidence and follow the requested output format exactly."
# )

# DEFAULT_EMOTION_ONLY_USER_PROMPT = (
#     "Identify the emotion expressed in the audio.\n\n"
#     "Output exactly one line using this format:\n"
#     "[emotion] emotion label.\n\n"
#     "Do not output timestamps, a transcript, a tone description, an explanation, "
#     "or any extra text."
# )


# class QwenAudioPromptBuilder:
#     """Build the evaluation prompt selected for the current checkpoint."""

#     def __init__(
#         self,
#         processor: AutoProcessor,
#         system_prompt: str,
#         user_prompt: str,
#         prompt_variant: str,
#     ):
#         self.processor = processor
#         self.system_prompt = system_prompt
#         self.user_prompt = user_prompt
#         self.prompt_variant = prompt_variant

#     def build_prompt_only(self) -> List[Dict[str, Any]]:
#         return [
#             {"role": "system", "content": [{"type": "text", "text": self.system_prompt}]},
#             {
#                 "role": "user",
#                 "content": [{"type": "audio"}, {"type": "text", "text": self.user_prompt}],
#             },
#         ]


# def select_checkpoint_prompts(
#     checkpoint: str,
#     args: argparse.Namespace,
# ) -> Tuple[str, str, str]:
#     """Select prompts from the checkpoint name/path.

#     Any checkpoint whose full path contains ``args.vanilla_keyword``
#     (case-insensitive) uses the vanilla prompt. All other checkpoints use the
#     non-vanilla prompt.
#     """
#     keyword = str(args.vanilla_keyword).strip().lower()
#     is_vanilla = bool(keyword) and keyword in str(checkpoint).lower()

#     if is_vanilla:
#         return "vanilla", args.vanilla_system_prompt, args.vanilla_user_prompt
#     return "non_vanilla", args.non_vanilla_system_prompt, args.non_vanilla_user_prompt


# @torch.no_grad()
# def generate_predictions_batch(
#     model: torch.nn.Module,
#     processor: AutoProcessor,
#     prompt_builder: QwenAudioPromptBuilder,
#     audios: Sequence[np.ndarray],
#     sr: int,
#     max_new_tokens: int,
# ) -> List[str]:
#     if not audios:
#         return []

#     prompt_text = processor.apply_chat_template(
#         prompt_builder.build_prompt_only(),
#         add_generation_prompt=True,
#         tokenize=False,
#     )
#     texts = [prompt_text] * len(audios)
#     inputs = processor(
#         text=texts,
#         audio=list(audios),
#         sampling_rate=sr,
#         return_tensors="pt",
#         padding=True,
#     )
#     device = get_model_device(model)
#     inputs = {k: v.to(device) if hasattr(v, "to") else v for k, v in inputs.items()}
#     input_len = inputs["input_ids"].shape[1]

#     output_ids = model.generate(
#         **inputs,
#         max_new_tokens=max_new_tokens,
#         do_sample=False,
#     )
#     gen_ids = output_ids[:, input_len:]
#     return [
#         prediction.strip()
#         for prediction in processor.batch_decode(gen_ids, skip_special_tokens=False)
#     ]


# def generate_prediction(
#     model: torch.nn.Module,
#     processor: AutoProcessor,
#     prompt_builder: QwenAudioPromptBuilder,
#     audio: np.ndarray,
#     sr: int,
#     max_new_tokens: int,
# ) -> str:
#     return generate_predictions_batch(
#         model=model,
#         processor=processor,
#         prompt_builder=prompt_builder,
#         audios=[audio],
#         sr=sr,
#         max_new_tokens=max_new_tokens,
#     )[0]


# def count_target_segments(text: str) -> int:
#     if not text:
#         return 1
#     return max(
#         1,
#         len(re.findall(r"\[speech\]", text, flags=re.IGNORECASE)),
#         len(re.findall(r"\[emotion\]", text, flags=re.IGNORECASE)),
#         len(extract_timestamp_spans(text)),
#     )


# def scaled_max_new_tokens_for_target(
#     base_max_new_tokens: int,
#     target_text: str,
#     cap: Optional[int],
#     auto_scale: bool,
#     tokens_per_segment: int,
# ) -> int:
#     if not auto_scale:
#         return int(base_max_new_tokens)
#     n_segments = count_target_segments(target_text)
#     scaled = max(int(base_max_new_tokens), n_segments * int(tokens_per_segment))
#     if cap is not None:
#         scaled = min(scaled, int(cap))
#     return int(scaled)


# # ============================================================
# # Single-GPU helpers
# # ============================================================


# def setup_single_gpu(gpu_id: int) -> None:
#     """Configure one process on one CUDA device.

#     Launch this script with plain ``python``. Using torchrun or a multi-process
#     Accelerate launch is rejected to prevent duplicate checkpoint evaluation.
#     """
#     world_size = int(os.environ.get("WORLD_SIZE", "1"))
#     if world_size > 1:
#         raise RuntimeError(
#             "This evaluator is single-GPU only. Run it with `python script.py`, "
#             "not `torchrun` or `accelerate launch --num_processes > 1`."
#         )

#     if torch.cuda.is_available():
#         if gpu_id < 0 or gpu_id >= torch.cuda.device_count():
#             raise ValueError(
#                 f"Invalid --gpu_id={gpu_id}; visible CUDA device count is "
#                 f"{torch.cuda.device_count()}."
#             )
#         torch.cuda.set_device(gpu_id)
#         print(f"Using single GPU: cuda:{gpu_id} ({torch.cuda.get_device_name(gpu_id)})")
#     else:
#         print("[WARN] CUDA is unavailable; evaluation will fall back to CPU.")


# def is_distributed() -> bool:
#     return False


# def distributed_barrier() -> None:
#     return None


# def get_rank() -> int:
#     return 0


# def get_world_size() -> int:
#     return 1


# def get_local_rank() -> int:
#     return 0


# def gather_object_from_all_ranks(obj: Any) -> List[Any]:
#     return [obj]


# def get_model_device(model: torch.nn.Module) -> torch.device:
#     try:
#         return next(model.parameters()).device
#     except StopIteration:
#         return torch.device("cuda" if torch.cuda.is_available() else "cpu")


# def clear_gpu_cache() -> None:
#     if torch.cuda.is_available():
#         try:
#             torch.cuda.empty_cache()
#         except Exception as exc:
#             print(f"[WARN] torch.cuda.empty_cache failed: {repr(exc)}")


# def is_fatal_eval_exception(exc: Exception) -> bool:
#     msg = str(exc).lower()
#     fatal_terms = ["out of memory", "hip out of memory", "cuda out of memory"]
#     return any(term in msg for term in fatal_terms)


# # ============================================================
# # Model/checkpoint loading
# # ============================================================


# def safe_name_for_file(name: str) -> str:
#     return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(name)).strip("_") or "item"


# def parse_checkpoint_step(checkpoint: str) -> Optional[int]:
#     text = str(checkpoint)
#     patterns = [r"checkpoint[-_](\d+)", r"step[-_](\d+)"]
#     for pattern in patterns:
#         matches = re.findall(pattern, text, flags=re.IGNORECASE)
#         if matches:
#             return int(matches[-1])

#     checkpoint_path = Path(checkpoint)
#     metadata_path = checkpoint_path / "best_checkpoint_metrics.json"
#     if metadata_path.exists():
#         try:
#             with metadata_path.open("r", encoding="utf-8") as f:
#                 metadata = json.load(f)
#             step = metadata.get("step")
#             if step is not None:
#                 return int(step)
#         except Exception as exc:
#             print(
#                 f"[WARN] Could not read checkpoint step from {metadata_path}: "
#                 f"{repr(exc)}"
#             )

#     return None


# def checkpoint_display_name(checkpoint: str, index: int) -> str:
#     lower = str(checkpoint).strip().lower()
#     if lower in {"base", "none", "model_id"}:
#         return "base_model"
#     path = Path(checkpoint)
#     if path.exists():
#         parent = path.parent.name
#         name = path.name
#         if name.startswith("checkpoint-") and parent:
#             return safe_name_for_file(f"{parent}_{name}")
#         return safe_name_for_file(name)
#     return safe_name_for_file(f"checkpoint_{index}_{checkpoint}")


# def prepare_processor(source: str, model_id: str, max_seconds: float, timestamp_step: float) -> AutoProcessor:
#     """Load processor from checkpoint when possible, else from base model.

#     Checkpoint-* directories created by Trainer often do not contain processor
#     files, so falling back to MODEL_ID and re-adding timestamp tokens is expected.
#     """
#     source_path = Path(source)
#     candidates: List[str] = []
#     if source_path.exists():
#         candidates.append(str(source_path))
#     candidates.append(model_id)

#     last_error: Optional[Exception] = None
#     processor = None
#     for candidate in candidates:
#         try:
#             processor = AutoProcessor.from_pretrained(candidate)
#             print(f"Loaded processor from: {candidate}")
#             break
#         except Exception as exc:
#             last_error = exc
#             continue
#     if processor is None:
#         raise RuntimeError(f"Could not load processor from checkpoint or model_id. Last error: {last_error}")

#     timestamp_tokens = make_timestamp_tokens(max_time=max_seconds, step=timestamp_step)
#     existing_vocab = processor.tokenizer.get_vocab()
#     missing_tokens = [token for token in timestamp_tokens if token not in existing_vocab]
#     if missing_tokens:
#         processor.tokenizer.add_special_tokens({"additional_special_tokens": timestamp_tokens})
#     if processor.tokenizer.pad_token is None:
#         processor.tokenizer.pad_token = processor.tokenizer.eos_token
#     # Required for correct batched generation with variable-length audio prompts.
#     processor.tokenizer.padding_side = "left"
#     return processor


# def load_model_for_checkpoint(
#     checkpoint: str,
#     model_id: str,
#     processor: AutoProcessor,
#     bf16: bool,
#     gpu_id: int,
# ) -> torch.nn.Module:
#     checkpoint_lower = str(checkpoint).strip().lower()
#     checkpoint_path = Path(checkpoint)

#     dtype = torch.bfloat16 if bf16 else torch.float16
#     device = torch.device(f"cuda:{gpu_id}" if torch.cuda.is_available() else "cpu")

#     def load_pretrained(source: str) -> torch.nn.Module:
#         model = Qwen2AudioForConditionalGeneration.from_pretrained(
#             source,
#             torch_dtype=dtype,
#             low_cpu_mem_usage=True,
#         )
#         if model.get_input_embeddings().weight.shape[0] != len(processor.tokenizer):
#             model.resize_token_embeddings(len(processor.tokenizer))
#         model.config.use_cache = True
#         return model

#     if checkpoint_lower in {"base", "none", "model_id"}:
#         model = load_pretrained(model_id)
#     elif checkpoint_path.exists() and (checkpoint_path / "adapter_config.json").exists():
#         if PeftModel is None:
#             raise RuntimeError("This looks like a PEFT adapter checkpoint, but `peft.PeftModel` could not be imported.")
#         base_model = load_pretrained(model_id)
#         model = PeftModel.from_pretrained(base_model, str(checkpoint_path), is_trainable=False)
#         model.config.use_cache = True
#     elif checkpoint_path.exists():
#         model = load_pretrained(str(checkpoint_path))
#     else:
#         model = load_pretrained(str(checkpoint))

#     model.to(device)
#     model.eval()
#     return model


# # ============================================================
# # Evaluation
# # ============================================================


# def eval_metadata_without_audio(
#     dataset: AudioJsonlEvalDataset,
#     index: int,
# ) -> Dict[str, Any]:
#     try:
#         sample = dataset.samples[index]
#         return {
#             "id": sample.get("id", str(index)),
#             "dataset": sample.get("dataset", dataset.name),
#             "gold_text": sample.get("gold_text", ""),
#             "gold_emotions": sample.get("gold_emotions") or [],
#             "gold_spans": sample.get("gold_spans") or [],
#         }
#     except Exception:
#         return {
#             "id": str(index),
#             "dataset": dataset.name,
#             "gold_text": "",
#             "gold_emotions": [],
#             "gold_spans": [],
#         }


# def build_prediction_record(
#     index: int,
#     rank: int,
#     dataset_name: str,
#     prompt_variant: str,
#     metadata: Dict[str, Any],
#     pred_text: str,
#     eval_error: Optional[str],
#     args: argparse.Namespace,
# ) -> Dict[str, Any]:
#     gold_emotions = metadata.get("gold_emotions") or []
#     gold_spans = metadata.get("gold_spans") or []
#     pred_emotions = extract_emotions_from_text(pred_text)
#     pred_spans = extract_timestamp_spans(pred_text)

#     sample_metrics = evaluation_metrics_for_sample(
#         gold_emotions=gold_emotions,
#         gold_spans=gold_spans,
#         pred_emotions=pred_emotions,
#         pred_spans=pred_spans,
#         frame_step=args.duration_frame_step,
#         max_time=args.max_seconds,
#     )

#     record: Dict[str, Any] = {
#         "index": index,
#         "rank": rank,
#         "id": metadata.get("id", str(index)),
#         "dataset": metadata.get("dataset", dataset_name),
#         "dataset_name": dataset_name,
#         "sample_type": sample_metrics["sample_type"],
#         "prompt_variant": prompt_variant,
#         "gold_emotions": gold_emotions,
#         "pred_emotions": pred_emotions,
#         "gold_spans": gold_spans,
#         # Keep model-generated spans for inspection even for emotion-only rows.
#         # They are deliberately not scored when no gold timestamps exist.
#         "pred_spans": pred_spans,
#         "matching_policy": sample_metrics["matching_policy"],
#         "prediction": pred_text,
#         "gold_text": metadata.get("gold_text", ""),
#     }

#     if sample_metrics["sample_type"] == "emotion_only":
#         record["gold_emotion"] = sample_metrics["gold_emotion"]
#         record["primary_pred_emotion"] = sample_metrics["primary_pred_emotion"]
#         record["emotion_accuracy"] = bool(sample_metrics["emotion_correct"])
#         record["emotion_accuracy_fear_frustration_merged"] = bool(
#             sample_metrics["emotion_fear_frustration_merged_correct"]
#         )
#         record["emotion_hit_accuracy"] = bool(sample_metrics["emotion_hit_correct"])
#     else:
#         record.update({
#             "matched_segment_pairs": sample_metrics["matched_segment_pairs"],
#             "selected_pred_segment_indices": sample_metrics[
#                 "selected_pred_segment_indices"
#             ],
#             "unmatched_pred_segment_indices": sample_metrics[
#                 "unmatched_pred_segment_indices"
#             ],
#             "total_predicted_segments": sample_metrics["total_predicted_segments"],
#             "selected_predicted_segments": sample_metrics[
#                 "selected_predicted_segments"
#             ],
#             "unmatched_predicted_segments": sample_metrics[
#                 "unmatched_predicted_segments"
#             ],
#             "duration_tp": sample_metrics["duration_tp"],
#             "duration_fp": sample_metrics["duration_fp"],
#             "duration_fn": sample_metrics["duration_fn"],
#             "duration_precision": sample_metrics["duration_precision"],
#             "duration_recall": sample_metrics["duration_recall"],
#             "duration_f1": sample_metrics["duration_f1"],
#             "timestamp_iou_sum": sample_metrics["timestamp_iou_sum"],
#             "timestamp_iou_hits_at_0.70": sample_metrics[
#                 "timestamp_iou_hits_at_0.70"
#             ],
#             "timestamp_iou_gold": sample_metrics["timestamp_iou_gold"],
#             "timestamp_mean_iou": sample_metrics["timestamp_mean_iou"],
#             "timestamp_iou_at_0.70": sample_metrics["timestamp_iou_at_0.70"],
#             "span_metrics": sample_metrics["span_metrics"],
#         })

#         if sample_metrics["sample_type"] == "single_span":
#             record["gold_emotion"] = sample_metrics["gold_emotion"]
#             record["primary_pred_emotion"] = sample_metrics["primary_pred_emotion"]
#             record["emotion_accuracy"] = bool(sample_metrics["emotion_correct"])
#             record["emotion_accuracy_fear_frustration_merged"] = bool(
#                 sample_metrics["emotion_fear_frustration_merged_correct"]
#             )
#             record["emotion_hit_accuracy"] = bool(sample_metrics["emotion_hit_correct"])
#         else:
#             record["emotion_segment_precision"] = sample_metrics[
#                 "emotion_segment_precision"
#             ]
#             record["emotion_segment_recall"] = sample_metrics["emotion_segment_recall"]
#             record["emotion_segment_f1"] = sample_metrics["emotion_segment_f1"]
#             record["emotion_tp"] = sample_metrics["emotion_tp"]
#             record["emotion_gold"] = sample_metrics["emotion_gold"]
#             record["emotion_pred"] = sample_metrics["emotion_pred"]
#             record["emotion_per_class_counts"] = sample_metrics[
#                 "emotion_per_class_counts"
#             ]

#     # Generation/load errors remain in local JSON artifacts for debugging, but
#     # they are intentionally not part of the W&B headline metric set.
#     if eval_error is not None:
#         record["eval_error"] = eval_error

#     return record

# def evaluate_one_dataset_batched(
#     model: torch.nn.Module,
#     processor: AutoProcessor,
#     temporal_prompt_builder: QwenAudioPromptBuilder,
#     emotion_only_prompt_builder: QwenAudioPromptBuilder,
#     dataset: AudioJsonlEvalDataset,
#     args: argparse.Namespace,
# ) -> List[Dict[str, Any]]:
#     """Evaluate one dataset, automatically batching by required prompt type."""
#     records: List[Dict[str, Any]] = []
#     indices = list(range(len(dataset)))
#     batch_size = max(1, int(args.batch_size))
#     rank = 0

#     def builder_for_metadata(metadata: Dict[str, Any]) -> QwenAudioPromptBuilder:
#         return (
#             emotion_only_prompt_builder
#             if len(metadata.get("gold_spans") or []) == 0
#             else temporal_prompt_builder
#         )

#     for batch_start in range(0, len(indices), batch_size):
#         batch_indices = indices[batch_start : batch_start + batch_size]
#         valid_items: List[
#             Tuple[int, Dict[str, Any], Dict[str, Any], int, QwenAudioPromptBuilder]
#         ] = []

#         for index in batch_indices:
#             metadata = eval_metadata_without_audio(dataset, index)
#             try:
#                 example = dataset[index]
#                 metadata = {
#                     "id": example["id"],
#                     "dataset": example["dataset"],
#                     "gold_text": example["gold_text"],
#                     "gold_emotions": example.get("gold_emotions") or [],
#                     "gold_spans": example.get("gold_spans") or [],
#                 }
#                 active_builder = builder_for_metadata(metadata)
#                 if len(metadata["gold_spans"]) == 0:
#                     sample_max_new_tokens = int(args.emotion_only_max_new_tokens)
#                 else:
#                     sample_max_new_tokens = scaled_max_new_tokens_for_target(
#                         base_max_new_tokens=args.max_new_tokens,
#                         target_text=metadata["gold_text"],
#                         cap=args.max_new_tokens_cap,
#                         auto_scale=args.auto_scale_max_new_tokens_for_concat,
#                         tokens_per_segment=args.gen_tokens_per_target_segment,
#                     )
#                 valid_items.append(
#                     (index, example, metadata, sample_max_new_tokens, active_builder)
#                 )
#             except Exception as exc:
#                 if is_fatal_eval_exception(exc):
#                     raise
#                 eval_error = repr(exc)
#                 active_builder = builder_for_metadata(metadata)
#                 print(
#                     f"[WARN] [{dataset.name}] eval index {index} failed while loading "
#                     f"and will count as an empty prediction: {eval_error}"
#                 )
#                 records.append(
#                     build_prediction_record(
#                         index=index,
#                         rank=rank,
#                         dataset_name=dataset.name,
#                         prompt_variant=active_builder.prompt_variant,
#                         metadata=metadata,
#                         pred_text="",
#                         eval_error=eval_error,
#                         args=args,
#                     )
#                 )

#         if not valid_items:
#             continue

#         # A generation batch must share one prompt. Mixed JSONLs are therefore
#         # split only within the current batch into temporal vs emotion-only rows.
#         for active_builder in (temporal_prompt_builder, emotion_only_prompt_builder):
#             group_items = [item for item in valid_items if item[4] is active_builder]
#             if not group_items:
#                 continue

#             batch_max_new_tokens = max(item[3] for item in group_items)
#             try:
#                 predictions = generate_predictions_batch(
#                     model=model,
#                     processor=processor,
#                     prompt_builder=active_builder,
#                     audios=[item[1]["audio"] for item in group_items],
#                     sr=args.sr,
#                     max_new_tokens=batch_max_new_tokens,
#                 )
#                 if len(predictions) != len(group_items):
#                     raise RuntimeError(
#                         f"Batch generation returned {len(predictions)} predictions for "
#                         f"{len(group_items)} inputs."
#                     )

#                 for (index, _example, metadata, _, _), pred_text in zip(
#                     group_items, predictions
#                 ):
#                     records.append(
#                         build_prediction_record(
#                             index=index,
#                             rank=rank,
#                             dataset_name=dataset.name,
#                             prompt_variant=active_builder.prompt_variant,
#                             metadata=metadata,
#                             pred_text=pred_text,
#                             eval_error=None,
#                             args=args,
#                         )
#                     )
#             except Exception as batch_exc:
#                 print(
#                     f"[WARN] [{dataset.name}] {active_builder.prompt_variant} batch "
#                     f"generation failed for {len(group_items)} samples; falling back "
#                     f"to sample-by-sample: {repr(batch_exc)}"
#                 )
#                 clear_gpu_cache()

#                 for index, example, metadata, sample_max_new_tokens, item_builder in group_items:
#                     pred_text = ""
#                     eval_error = None
#                     try:
#                         pred_text = generate_prediction(
#                             model=model,
#                             processor=processor,
#                             prompt_builder=item_builder,
#                             audio=example["audio"],
#                             sr=args.sr,
#                             max_new_tokens=sample_max_new_tokens,
#                         )
#                     except Exception as exc:
#                         if is_fatal_eval_exception(exc):
#                             raise
#                         eval_error = repr(exc)
#                         print(
#                             f"[WARN] [{dataset.name}] eval index {index} failed "
#                             f"and will count as an empty prediction: {eval_error}"
#                         )

#                     records.append(
#                         build_prediction_record(
#                             index=index,
#                             rank=rank,
#                             dataset_name=dataset.name,
#                             prompt_variant=item_builder.prompt_variant,
#                             metadata=metadata,
#                             pred_text=pred_text,
#                             eval_error=eval_error,
#                             args=args,
#                         )
#                     )

#         if args.empty_cache_during_eval:
#             clear_gpu_cache()

#     records.sort(key=lambda item: item.get("index", -1))
#     return records

# def summarize_records(
#     dataset_name: str,
#     checkpoint_name: str,
#     checkpoint_path: str,
#     checkpoint_step: Optional[int],
#     records: List[Dict[str, Any]],
#     pred_path: Path,
#     duration_frame_step: float,
#     max_time: float,
#     prompt_variant: str,
# ) -> Dict[str, Any]:
#     """Aggregate per-sample counts without mixing emotion-only rows into time metrics."""
#     del duration_frame_step, max_time  # Metrics are already stored per record.

#     def empty_class_counts() -> Dict[str, Dict[str, int]]:
#         return {
#             label: {"true_positive": 0, "predicted": 0, "support": 0}
#             for label in EMOTION_AUXILIARY_LABELS
#         }

#     def empty_single_label_bucket() -> Dict[str, Any]:
#         return {
#             "samples": 0,
#             "emotion_correct": 0,
#             "emotion_fear_frustration_merged_correct": 0,
#             "emotion_hit_correct": 0,
#             "emotion_per_class_counts": empty_class_counts(),
#         }

#     single = {
#         **empty_single_label_bucket(),
#         "total_predicted_segments": 0,
#         "selected_predicted_segments": 0,
#         "unmatched_predicted_segments": 0,
#         "duration_tp": 0,
#         "duration_fp": 0,
#         "duration_fn": 0,
#         "timestamp_iou_sum": 0.0,
#         "timestamp_iou_hits_at_0.70": 0,
#         "timestamp_iou_gold": 0,
#         "span": {
#             f"{tolerance:.2f}": {"correct": 0, "gold": 0, "pred": 0}
#             for tolerance in SPAN_EVAL_TOLERANCES
#         },
#     }
#     multi = {
#         "samples": 0,
#         "emotion_tp": 0,
#         "emotion_gold": 0,
#         "emotion_pred": 0,
#         "total_predicted_segments": 0,
#         "selected_predicted_segments": 0,
#         "unmatched_predicted_segments": 0,
#         "duration_tp": 0,
#         "duration_fp": 0,
#         "duration_fn": 0,
#         "timestamp_iou_sum": 0.0,
#         "timestamp_iou_hits_at_0.70": 0,
#         "timestamp_iou_gold": 0,
#         "emotion_per_class_counts": empty_class_counts(),
#         "span": {
#             f"{tolerance:.2f}": {"correct": 0, "gold": 0, "pred": 0}
#             for tolerance in SPAN_EVAL_TOLERANCES
#         },
#     }
#     emotion_only = empty_single_label_bucket()

#     def accumulate_single_label_emotion(target: Dict[str, Any], item: Dict[str, Any]) -> None:
#         target["samples"] += 1
#         target["emotion_correct"] += int(item.get("emotion_accuracy", False))
#         target["emotion_fear_frustration_merged_correct"] += int(
#             item.get("emotion_accuracy_fear_frustration_merged", False)
#         )
#         target["emotion_hit_correct"] += int(item.get("emotion_hit_accuracy", False))

#         gold_emotion = normalize_emotion_label(item.get("gold_emotion"))
#         pred_emotion = normalize_emotion_label(item.get("primary_pred_emotion"))
#         for label in (gold_emotion, pred_emotion):
#             if (
#                 label not in {"unknown", "other"}
#                 and label not in target["emotion_per_class_counts"]
#             ):
#                 target["emotion_per_class_counts"][label] = {
#                     "true_positive": 0,
#                     "predicted": 0,
#                     "support": 0,
#                 }

#         if gold_emotion in target["emotion_per_class_counts"]:
#             target["emotion_per_class_counts"][gold_emotion]["support"] += 1
#         if pred_emotion in target["emotion_per_class_counts"]:
#             target["emotion_per_class_counts"][pred_emotion]["predicted"] += 1
#         if (
#             gold_emotion == pred_emotion
#             and gold_emotion in target["emotion_per_class_counts"]
#         ):
#             target["emotion_per_class_counts"][gold_emotion]["true_positive"] += 1

#     eval_errors = 0

#     for item in records:
#         if item.get("eval_error"):
#             eval_errors += 1

#         sample_type = item.get("sample_type")
#         if sample_type == "emotion_only":
#             accumulate_single_label_emotion(emotion_only, item)
#             continue

#         target = single if sample_type == "single_span" else multi
#         target["samples"] += 1
#         target["duration_tp"] += int(item.get("duration_tp", 0) or 0)
#         target["duration_fp"] += int(item.get("duration_fp", 0) or 0)
#         target["duration_fn"] += int(item.get("duration_fn", 0) or 0)
#         target["timestamp_iou_sum"] += float(item.get("timestamp_iou_sum", 0.0) or 0.0)
#         target["timestamp_iou_hits_at_0.70"] += int(
#             item.get("timestamp_iou_hits_at_0.70", 0) or 0
#         )
#         target["timestamp_iou_gold"] += int(item.get("timestamp_iou_gold", 0) or 0)
#         target["total_predicted_segments"] += int(
#             item.get("total_predicted_segments", 0) or 0
#         )
#         target["selected_predicted_segments"] += int(
#             item.get("selected_predicted_segments", 0) or 0
#         )
#         target["unmatched_predicted_segments"] += int(
#             item.get("unmatched_predicted_segments", 0) or 0
#         )

#         for tolerance_key, counts in item.get("span_metrics", {}).items():
#             if tolerance_key not in target["span"]:
#                 target["span"][tolerance_key] = {"correct": 0, "gold": 0, "pred": 0}
#             target["span"][tolerance_key]["correct"] += int(counts.get("correct", 0) or 0)
#             target["span"][tolerance_key]["gold"] += int(counts.get("gold", 0) or 0)
#             target["span"][tolerance_key]["pred"] += int(counts.get("pred", 0) or 0)

#         if sample_type == "single_span":
#             # samples was already incremented above, so accumulate only emotion
#             # fields here rather than using accumulate_single_label_emotion().
#             single["emotion_correct"] += int(item.get("emotion_accuracy", False))
#             single["emotion_fear_frustration_merged_correct"] += int(
#                 item.get("emotion_accuracy_fear_frustration_merged", False)
#             )
#             single["emotion_hit_correct"] += int(item.get("emotion_hit_accuracy", False))
#             gold_emotion = normalize_emotion_label(item.get("gold_emotion"))
#             pred_emotion = normalize_emotion_label(item.get("primary_pred_emotion"))
#             for label in (gold_emotion, pred_emotion):
#                 if (
#                     label not in {"unknown", "other"}
#                     and label not in single["emotion_per_class_counts"]
#                 ):
#                     single["emotion_per_class_counts"][label] = {
#                         "true_positive": 0,
#                         "predicted": 0,
#                         "support": 0,
#                     }
#             if gold_emotion in single["emotion_per_class_counts"]:
#                 single["emotion_per_class_counts"][gold_emotion]["support"] += 1
#             if pred_emotion in single["emotion_per_class_counts"]:
#                 single["emotion_per_class_counts"][pred_emotion]["predicted"] += 1
#             if (
#                 gold_emotion == pred_emotion
#                 and gold_emotion in single["emotion_per_class_counts"]
#             ):
#                 single["emotion_per_class_counts"][gold_emotion]["true_positive"] += 1
#         else:
#             multi["emotion_tp"] += int(item.get("emotion_tp", 0) or 0)
#             multi["emotion_gold"] += int(item.get("emotion_gold", 0) or 0)
#             multi["emotion_pred"] += int(item.get("emotion_pred", 0) or 0)
#             for label, counts in item.get("emotion_per_class_counts", {}).items():
#                 if label not in multi["emotion_per_class_counts"]:
#                     multi["emotion_per_class_counts"][label] = {
#                         "true_positive": 0,
#                         "predicted": 0,
#                         "support": 0,
#                     }
#                 for count_key in ("true_positive", "predicted", "support"):
#                     multi["emotion_per_class_counts"][label][count_key] += int(
#                         counts.get(count_key, 0) or 0
#                     )

#     temporal_samples = single["samples"] + multi["samples"]
#     total_predicted_segments = (
#         single["total_predicted_segments"] + multi["total_predicted_segments"]
#     )
#     selected_predicted_segments = (
#         single["selected_predicted_segments"] + multi["selected_predicted_segments"]
#     )
#     unmatched_predicted_segments = (
#         single["unmatched_predicted_segments"] + multi["unmatched_predicted_segments"]
#     )
#     timestamp_iou_sum = single["timestamp_iou_sum"] + multi["timestamp_iou_sum"]
#     timestamp_iou_hits_at_070 = (
#         single["timestamp_iou_hits_at_0.70"] + multi["timestamp_iou_hits_at_0.70"]
#     )
#     timestamp_iou_gold = single["timestamp_iou_gold"] + multi["timestamp_iou_gold"]

#     if temporal_samples and emotion_only["samples"]:
#         matching_policy = "mixed_temporal_and_emotion_only"
#     elif temporal_samples:
#         matching_policy = "gold_anchored_maximum_overlap"
#     else:
#         matching_policy = "not_applicable_emotion_only"

#     summary: Dict[str, Any] = {
#         "checkpoint": checkpoint_name,
#         "checkpoint_path": checkpoint_path,
#         "checkpoint_step": checkpoint_step,
#         "prompt_variant": prompt_variant,
#         "dataset": dataset_name,
#         "matching_policy": matching_policy,
#         "num_samples": len(records),
#         "num_successful_generations": len(records) - eval_errors,
#         "eval_errors": eval_errors,
#         "single_span_num_samples": single["samples"],
#         "multi_span_num_samples": multi["samples"],
#         "emotion_only_num_samples": emotion_only["samples"],
#         "temporal_num_samples": temporal_samples,
#         "predictions_path": str(pred_path),
#     }

#     # Overall temporal summaries exclude emotion-only rows entirely.
#     if temporal_samples > 0:
#         summary.update({
#             "total_predicted_segments": total_predicted_segments,
#             "selected_predicted_segments": selected_predicted_segments,
#             "unmatched_predicted_segments": unmatched_predicted_segments,
#             "unmatched_prediction_rate": (
#                 unmatched_predicted_segments / total_predicted_segments
#                 if total_predicted_segments > 0
#                 else 0.0
#             ),
#             "timestamp_mean_iou": (
#                 timestamp_iou_sum / timestamp_iou_gold
#                 if timestamp_iou_gold > 0
#                 else 0.0
#             ),
#             "timestamp_iou_at_0.70": (
#                 timestamp_iou_hits_at_070 / timestamp_iou_gold
#                 if timestamp_iou_gold > 0
#                 else 0.0
#             ),
#         })

#     if emotion_only["samples"] > 0:
#         summary["emotion_only_emotion_accuracy"] = (
#             emotion_only["emotion_correct"] / emotion_only["samples"]
#         )
#         summary["emotion_only_emotion_accuracy_fear_frustration_merged"] = (
#             emotion_only["emotion_fear_frustration_merged_correct"]
#             / emotion_only["samples"]
#         )
#         summary["emotion_only_emotion_fear_frustration_merged_correct"] = emotion_only[
#             "emotion_fear_frustration_merged_correct"
#         ]
#         summary["emotion_only_emotion_hit_accuracy"] = (
#             emotion_only["emotion_hit_correct"] / emotion_only["samples"]
#         )
#         summary["emotion_only_emotion_per_class_counts"] = emotion_only[
#             "emotion_per_class_counts"
#         ]
#         emotion_only_f1 = emotion_f1_averages_from_class_counts(
#             emotion_only["emotion_per_class_counts"]
#         )
#         summary["emotion_only_emotion_macro_f1"] = emotion_only_f1["macro_f1"]
#         summary["emotion_only_emotion_weighted_f1"] = emotion_only_f1["weighted_f1"]

#     if single["samples"] > 0:
#         summary["single_span_total_predicted_segments"] = single[
#             "total_predicted_segments"
#         ]
#         summary["single_span_selected_predicted_segments"] = single[
#             "selected_predicted_segments"
#         ]
#         summary["single_span_unmatched_predicted_segments"] = single[
#             "unmatched_predicted_segments"
#         ]
#         summary["single_span_unmatched_prediction_rate"] = (
#             single["unmatched_predicted_segments"] / single["total_predicted_segments"]
#             if single["total_predicted_segments"] > 0
#             else 0.0
#         )
#         summary["single_span_emotion_accuracy"] = (
#             single["emotion_correct"] / single["samples"]
#         )
#         summary["single_span_emotion_accuracy_fear_frustration_merged"] = (
#             single["emotion_fear_frustration_merged_correct"] / single["samples"]
#         )
#         summary["single_span_emotion_fear_frustration_merged_correct"] = single[
#             "emotion_fear_frustration_merged_correct"
#         ]
#         summary["single_span_emotion_hit_accuracy"] = (
#             single["emotion_hit_correct"] / single["samples"]
#         )
#         summary["single_span_emotion_per_class_counts"] = single[
#             "emotion_per_class_counts"
#         ]
#         single_emotion_f1 = emotion_f1_averages_from_class_counts(
#             single["emotion_per_class_counts"]
#         )
#         summary["single_span_emotion_macro_f1"] = single_emotion_f1["macro_f1"]
#         summary["single_span_emotion_weighted_f1"] = single_emotion_f1[
#             "weighted_f1"
#         ]

#         precision, recall, f1 = precision_recall_f1_from_counts(
#             single["duration_tp"], single["duration_fp"], single["duration_fn"]
#         )
#         summary["single_span_duration_precision"] = precision
#         summary["single_span_duration_recall"] = recall
#         summary["single_span_duration_f1"] = f1
#         summary["single_span_timestamp_mean_iou"] = (
#             single["timestamp_iou_sum"] / single["timestamp_iou_gold"]
#             if single["timestamp_iou_gold"] > 0
#             else 0.0
#         )
#         summary["single_span_timestamp_iou_at_0.70"] = (
#             single["timestamp_iou_hits_at_0.70"] / single["timestamp_iou_gold"]
#             if single["timestamp_iou_gold"] > 0
#             else 0.0
#         )

#         for tolerance_key, counts in single["span"].items():
#             precision, recall, f1 = precision_recall_f1_from_counts(
#                 counts["correct"],
#                 counts["pred"] - counts["correct"],
#                 counts["gold"] - counts["correct"],
#             )
#             summary[f"single_span_span_precision_at_{tolerance_key}"] = precision
#             summary[f"single_span_span_recall_at_{tolerance_key}"] = recall
#             summary[f"single_span_span_f1_at_{tolerance_key}"] = f1

#     if multi["samples"] > 0:
#         summary["multi_span_total_predicted_segments"] = multi[
#             "total_predicted_segments"
#         ]
#         summary["multi_span_selected_predicted_segments"] = multi[
#             "selected_predicted_segments"
#         ]
#         summary["multi_span_unmatched_predicted_segments"] = multi[
#             "unmatched_predicted_segments"
#         ]
#         summary["multi_span_unmatched_prediction_rate"] = (
#             multi["unmatched_predicted_segments"] / multi["total_predicted_segments"]
#             if multi["total_predicted_segments"] > 0
#             else 0.0
#         )
#         precision, recall, f1 = precision_recall_f1_from_counts(
#             multi["emotion_tp"],
#             multi["emotion_pred"] - multi["emotion_tp"],
#             multi["emotion_gold"] - multi["emotion_tp"],
#         )
#         summary["multi_span_emotion_segment_precision"] = precision
#         summary["multi_span_emotion_segment_recall"] = recall
#         summary["multi_span_emotion_segment_f1"] = f1
#         summary["multi_span_emotion_per_class_counts"] = multi[
#             "emotion_per_class_counts"
#         ]
#         multi_emotion_f1 = emotion_f1_averages_from_class_counts(
#             multi["emotion_per_class_counts"]
#         )
#         summary["multi_span_emotion_macro_f1"] = multi_emotion_f1["macro_f1"]
#         summary["multi_span_emotion_weighted_f1"] = multi_emotion_f1["weighted_f1"]

#         precision, recall, f1 = precision_recall_f1_from_counts(
#             multi["duration_tp"], multi["duration_fp"], multi["duration_fn"]
#         )
#         summary["multi_span_duration_precision"] = precision
#         summary["multi_span_duration_recall"] = recall
#         summary["multi_span_duration_f1"] = f1
#         summary["multi_span_timestamp_mean_iou"] = (
#             multi["timestamp_iou_sum"] / multi["timestamp_iou_gold"]
#             if multi["timestamp_iou_gold"] > 0
#             else 0.0
#         )
#         summary["multi_span_timestamp_iou_at_0.70"] = (
#             multi["timestamp_iou_hits_at_0.70"] / multi["timestamp_iou_gold"]
#             if multi["timestamp_iou_gold"] > 0
#             else 0.0
#         )

#         for tolerance_key, counts in multi["span"].items():
#             precision, recall, f1 = precision_recall_f1_from_counts(
#                 counts["correct"],
#                 counts["pred"] - counts["correct"],
#                 counts["gold"] - counts["correct"],
#             )
#             summary[f"multi_span_span_precision_at_{tolerance_key}"] = precision
#             summary[f"multi_span_span_recall_at_{tolerance_key}"] = recall
#             summary[f"multi_span_span_f1_at_{tolerance_key}"] = f1

#     return summary

# def aggregate_single_span_emotion_classification(
#     all_summaries,
#     step,
#     scope_name,
# ):
#     """Pool single-label emotion counts across timestamped and label-only data.

#     This aggregate includes both ``single_span`` examples and ``emotion_only``
#     examples. Multi-span segment classification remains separate.
#     """
#     totals = {
#         label: {
#             "true_positive": 0,
#             "predicted": 0,
#             "support": 0,
#         }
#         for label in EMOTION_AUXILIARY_LABELS
#     }
#     contributing_datasets = 0
#     fear_frustration_merged_correct = 0

#     for summary in all_summaries:
#         has_single_label = (
#             int(summary.get("single_span_num_samples", 0) or 0) > 0
#             or int(summary.get("emotion_only_num_samples", 0) or 0) > 0
#         )
#         if has_single_label:
#             contributing_datasets += 1

#         fear_frustration_merged_correct += int(
#             summary.get("single_span_emotion_fear_frustration_merged_correct", 0) or 0
#         )
#         fear_frustration_merged_correct += int(
#             summary.get("emotion_only_emotion_fear_frustration_merged_correct", 0) or 0
#         )

#         for count_key in (
#             "single_span_emotion_per_class_counts",
#             "emotion_only_emotion_per_class_counts",
#         ):
#             dataset_counts = summary.get(count_key, {})
#             for label, counts in dataset_counts.items():
#                 if label not in totals:
#                     totals[label] = {
#                         "true_positive": 0,
#                         "predicted": 0,
#                         "support": 0,
#                     }
#                 totals[label]["true_positive"] += int(
#                     counts.get("true_positive", 0) or 0
#                 )
#                 totals[label]["predicted"] += int(
#                     counts.get("predicted", 0) or 0
#                 )
#                 totals[label]["support"] += int(
#                     counts.get("support", 0) or 0
#                 )

#     per_emotion = {}
#     observed_precisions = []
#     observed_recalls = []
#     observed_f1_values = []
#     weighted_f1_sum = 0.0
#     total_true_positive = 0
#     total_support = 0

#     output_labels = sorted(
#         label
#         for label, counts in totals.items()
#         if label in EMOTION_AUXILIARY_LABELS or counts["support"] > 0
#     )

#     for label in output_labels:
#         true_positive = totals[label]["true_positive"]
#         predicted = totals[label]["predicted"]
#         support = totals[label]["support"]
#         false_positive = max(0, predicted - true_positive)
#         false_negative = max(0, support - true_positive)

#         precision = true_positive / predicted if predicted > 0 else 0.0
#         recall = true_positive / support if support > 0 else 0.0
#         _, _, f1 = precision_recall_f1_from_counts(
#             true_positive,
#             false_positive,
#             false_negative,
#         )

#         per_emotion[label] = {
#             "precision": precision,
#             "recall": recall,
#             "f1": f1,
#             "support": support,
#             "true_positive": true_positive,
#             "false_positive": false_positive,
#             "false_negative": false_negative,
#             "predicted": predicted,
#         }

#         if support > 0:
#             observed_precisions.append(precision)
#             observed_recalls.append(recall)
#             observed_f1_values.append(f1)
#             weighted_f1_sum += support * f1
#             total_true_positive += true_positive
#             total_support += support

#     return {
#         "scope": scope_name,
#         "step": int(step),
#         "num_contributing_datasets": contributing_datasets,
#         "total_support": total_support,
#         "accuracy": total_true_positive / total_support if total_support > 0 else 0.0,
#         "fear_frustration_merged_accuracy": (
#             fear_frustration_merged_correct / total_support
#             if total_support > 0
#             else 0.0
#         ),
#         "macro_precision": (
#             sum(observed_precisions) / len(observed_precisions)
#             if observed_precisions
#             else 0.0
#         ),
#         "macro_recall": (
#             sum(observed_recalls) / len(observed_recalls)
#             if observed_recalls
#             else 0.0
#         ),
#         "macro_f1": (
#             sum(observed_f1_values) / len(observed_f1_values)
#             if observed_f1_values
#             else 0.0
#         ),
#         "weighted_f1": (
#             weighted_f1_sum / total_support
#             if total_support > 0
#             else 0.0
#         ),
#         "per_emotion": per_emotion,
#     }

# def evaluate_checkpoint(
#     checkpoint: str,
#     checkpoint_index: int,
#     datasets: List[AudioJsonlEvalDataset],
#     args: argparse.Namespace,
# ) -> List[Dict[str, Any]]:
#     rank = get_rank()
#     world_size = get_world_size()
#     ckpt_name = checkpoint_display_name(checkpoint, checkpoint_index)
#     ckpt_step = parse_checkpoint_step(checkpoint)

#     if rank == 0:
#         print("\n" + "=" * 100)
#         print(f"Evaluating checkpoint {checkpoint_index + 1}: {checkpoint}")
#         print(f"checkpoint_name={ckpt_name}; checkpoint_step={ckpt_step}; world_size={world_size}")
#         print("=" * 100)

#     processor = prepare_processor(checkpoint, args.model_id, args.max_seconds, args.timestamp_step)
#     model = load_model_for_checkpoint(
#         checkpoint=checkpoint,
#         model_id=args.model_id,
#         processor=processor,
#         bf16=args.bf16,
#         gpu_id=args.gpu_id,
#     )
#     prompt_variant, system_prompt, user_prompt = select_checkpoint_prompts(checkpoint, args)
#     temporal_prompt_builder = QwenAudioPromptBuilder(
#         processor=processor,
#         system_prompt=system_prompt,
#         user_prompt=user_prompt,
#         prompt_variant=prompt_variant,
#     )
#     emotion_only_prompt_builder = QwenAudioPromptBuilder(
#         processor=processor,
#         system_prompt=args.emotion_only_system_prompt,
#         user_prompt=args.emotion_only_user_prompt,
#         prompt_variant=f"{prompt_variant}_emotion_only",
#     )
#     if rank == 0:
#         print(f"Temporal prompt variant: {prompt_variant} (keyword={args.vanilla_keyword!r})")
#         print("Emotion-only rows: automatic label-only prompt")

#     ckpt_out_dir = Path(args.output_dir) / ckpt_name
#     pred_dir = ckpt_out_dir / "predictions"
#     summary_dir = ckpt_out_dir / "summaries"
#     if rank == 0:
#         pred_dir.mkdir(parents=True, exist_ok=True)
#         summary_dir.mkdir(parents=True, exist_ok=True)

#     distributed_barrier()

#     all_summaries: List[Dict[str, Any]] = []

#     for dataset in datasets:
#         if rank == 0:
#             print("\n" + "#" * 80)
#             print(f"Evaluating dataset: {dataset.name} ({len(dataset)} loaded samples)")
#             print("#" * 80)

#         records = evaluate_one_dataset_batched(
#             model=model,
#             processor=processor,
#             temporal_prompt_builder=temporal_prompt_builder,
#             emotion_only_prompt_builder=emotion_only_prompt_builder,
#             dataset=dataset,
#             args=args,
#         )
#         records.sort(key=lambda item: item.get("index", -1))

#         safe_dataset = safe_name_for_file(dataset.name)
#         pred_path = pred_dir / f"{safe_dataset}.jsonl"
#         with pred_path.open("w", encoding="utf-8") as f:
#             for item in records:
#                 f.write(json.dumps(item, ensure_ascii=False) + "\n")

#         printed = 0
#         for item in records:
#             if printed >= args.print_first:
#                 break
#             if item.get("eval_error"):
#                 continue
#             print("\n" + "-" * 80)
#             print(f"[{dataset.name}] sample {item['index']}: {item['id']} (rank {item['rank']})")
#             print("SAMPLE TYPE:", item.get("sample_type"))
#             print("PROMPT VARIANT:", item.get("prompt_variant"))
#             print("GOLD EMOTIONS:", item.get("gold_emotions"))
#             print("PRED EMOTIONS:", item.get("pred_emotions"))

#             if item.get("sample_type") in {"single_span", "emotion_only"}:
#                 print("EMOTION ACCURACY:", item.get("emotion_accuracy"))
#                 print(
#                     "EMOTION ACCURACY (FEAR=FRUSTRATION):",
#                     item.get("emotion_accuracy_fear_frustration_merged"),
#                 )
#                 print("EMOTION HIT ACCURACY:", item.get("emotion_hit_accuracy"))
#             else:
#                 print("EMOTION SEGMENT PRECISION:", item.get("emotion_segment_precision"))
#                 print("EMOTION SEGMENT RECALL:", item.get("emotion_segment_recall"))
#                 print("EMOTION SEGMENT F1:", item.get("emotion_segment_f1"))

#             if item.get("sample_type") != "emotion_only":
#                 print(
#                     "DURATION P/R/F1:",
#                     item.get("duration_precision"),
#                     item.get("duration_recall"),
#                     item.get("duration_f1"),
#                 )
#                 print("TIMESTAMP MEAN IOU:", item.get("timestamp_mean_iou"))
#                 print("TIMESTAMP IOU@0.70:", item.get("timestamp_iou_at_0.70"))
#                 print("SPAN METRICS:", item.get("span_metrics"))
#                 print("GOLD SPANS:", item.get("gold_spans"))
#                 print("PRED SPANS:", item.get("pred_spans"))
#                 print("MATCHED SEGMENT PAIRS:", item.get("matched_segment_pairs"))
#                 print(
#                     "SELECTED/UNMATCHED PREDICTED SEGMENTS:",
#                     item.get("selected_pred_segment_indices"),
#                     item.get("unmatched_pred_segment_indices"),
#                 )
#             else:
#                 print("PRED SPANS (not scored):", item.get("pred_spans"))

#             print("PRED TEXT:", item.get("prediction"))
#             print("GOLD TEXT:", item.get("gold_text"))
#             printed += 1

#         summary = summarize_records(
#             dataset_name=dataset.name,
#             checkpoint_name=ckpt_name,
#             checkpoint_path=str(checkpoint),
#             checkpoint_step=ckpt_step,
#             records=records,
#             pred_path=pred_path,
#             duration_frame_step=args.duration_frame_step,
#             max_time=args.max_seconds,
#             prompt_variant=temporal_prompt_builder.prompt_variant,
#         )
#         summary_path = summary_dir / f"{safe_dataset}_summary.json"
#         with summary_path.open("w", encoding="utf-8") as f:
#             json.dump(summary, f, indent=2, ensure_ascii=False)

#         print("\nSUMMARY")
#         print(json.dumps(summary, indent=2, ensure_ascii=False))
#         concise_keys = (
#             "num_samples",
#             "emotion_only_num_samples",
#             "emotion_only_emotion_accuracy",
#             "emotion_only_emotion_accuracy_fear_frustration_merged",
#             "emotion_only_emotion_macro_f1",
#             "emotion_only_emotion_weighted_f1",
#             "timestamp_mean_iou",
#             "timestamp_iou_at_0.70",
#             "single_span_emotion_accuracy",
#             "single_span_emotion_accuracy_fear_frustration_merged",
#             "single_span_emotion_macro_f1",
#             "single_span_emotion_weighted_f1",
#             "single_span_duration_f1",
#             "single_span_span_f1_at_0.25",
#             "single_span_span_f1_at_0.50",
#             "multi_span_emotion_segment_f1",
#             "multi_span_emotion_macro_f1",
#             "multi_span_emotion_weighted_f1",
#             "multi_span_duration_f1",
#             "multi_span_span_f1_at_0.25",
#             "multi_span_span_f1_at_0.50",
#         )
#         concise_summary = {key: summary[key] for key in concise_keys if key in summary}
#         print(
#             f"[eval-summary] {dataset.name}: "
#             + json.dumps(concise_summary, ensure_ascii=False)
#         )
#         all_summaries.append(summary)

#     if rank == 0:
#         all_path = summary_dir / "all_datasets_summary.json"
#         with all_path.open("w", encoding="utf-8") as f:
#             json.dump(all_summaries, f, indent=2, ensure_ascii=False)

#         pooled_single_label_emotion = aggregate_single_span_emotion_classification(
#             all_summaries=all_summaries,
#             step=ckpt_step if ckpt_step is not None else checkpoint_index,
#             scope_name=args.aggregate_log_prefix,
#         )
#         pooled_single_label_emotion.update({
#             "checkpoint": ckpt_name,
#             "checkpoint_path": str(checkpoint),
#             "checkpoint_step": ckpt_step,
#         })
#         pooled_path = summary_dir / "single_label_emotion_per_class.json"
#         pooled_single_label_emotion["summary_path"] = str(pooled_path)
#         with pooled_path.open("w", encoding="utf-8") as f:
#             json.dump(pooled_single_label_emotion, f, indent=2, ensure_ascii=False)

#         print(
#             "[pooled-single-label] "
#             f"{args.aggregate_log_prefix}: "
#             + json.dumps(
#                 {
#                     "accuracy": pooled_single_label_emotion["accuracy"],
#                     "macro_precision": pooled_single_label_emotion["macro_precision"],
#                     "macro_recall": pooled_single_label_emotion["macro_recall"],
#                     "macro_f1": pooled_single_label_emotion["macro_f1"],
#                     "weighted_f1": pooled_single_label_emotion["weighted_f1"],
#                     "fear_frustration_merged_accuracy": pooled_single_label_emotion[
#                         "fear_frustration_merged_accuracy"
#                     ],
#                     "total_support": pooled_single_label_emotion["total_support"],
#                 },
#                 ensure_ascii=False,
#             )
#         )

#     del model
#     clear_gpu_cache()
#     distributed_barrier()
#     return all_summaries

# # ============================================================
# # W&B logging
# # ============================================================


# def init_wandb_run(args: argparse.Namespace):
#     """Create one shared W&B run for the entire checkpoint sweep."""
#     if get_rank() != 0 or not args.wandb:
#         return None
#     try:
#         import wandb
#     except Exception as exc:
#         print(f"[WARN] wandb import failed; continuing without W&B: {repr(exc)}")
#         return None

#     run = wandb.init(
#         project=args.wandb_project,
#         entity=args.wandb_entity,
#         group=args.wandb_group,
#         name=args.wandb_run_name,
#         job_type="checkpoint_eval_sweep",
#         config={
#             "model_id": args.model_id,
#             "eval_config": args.eval_config,
#             "max_samples_per_dataset": args.max_samples_per_dataset,
#             "max_new_tokens": args.max_new_tokens,
#             "max_new_tokens_cap": args.max_new_tokens_cap,
#             "duration_frame_step": args.duration_frame_step,
#             "span_tolerance_025": SPAN_TOLERANCE_025,
#             "span_tolerance_050": SPAN_TOLERANCE_050,
#             "span_tolerance_max_fraction": SPAN_TOLERANCE_MAX_FRACTION,
#             "span_tolerance_min_sec": SPAN_TOLERANCE_MIN_SEC,
#             "timestamp_iou_threshold": TIMESTAMP_IOU_THRESHOLD,
#             "aggregate_log_prefix": args.aggregate_log_prefix,
#             "log_per_emotion_metrics": args.log_per_emotion_metrics,
#             "sr": args.sr,
#             "max_seconds": args.max_seconds,
#             "timestamp_step": args.timestamp_step,
#             "bf16": args.bf16,
#             "batch_size": args.batch_size,
#             "gpu_id": args.gpu_id,
#             "vanilla_keyword": args.vanilla_keyword,
#             "vanilla_system_prompt": args.vanilla_system_prompt,
#             "vanilla_user_prompt": args.vanilla_user_prompt,
#             "non_vanilla_system_prompt": args.non_vanilla_system_prompt,
#             "non_vanilla_user_prompt": args.non_vanilla_user_prompt,
#             "emotion_only_system_prompt": args.emotion_only_system_prompt,
#             "emotion_only_user_prompt": args.emotion_only_user_prompt,
#             "emotion_only_max_new_tokens": args.emotion_only_max_new_tokens,
#         },
#     )

#     # Keep W&B's internal _step monotonic while exposing the actual training
#     # checkpoint step as the x-axis for every dataset metric.
#     run.define_metric("checkpoint/train_step")
#     run.define_metric("*", step_metric="checkpoint/train_step")
#     return run


# def log_summaries_to_wandb(
#     wandb_run: Any,
#     summaries: List[Dict[str, Any]],
#     checkpoint: str,
#     checkpoint_index: int,
#     aggregate_log_prefix: str = "all_single_span_eval",
#     log_per_emotion_metrics: bool = True,
# ) -> None:
#     if get_rank() != 0 or wandb_run is None:
#         return

#     checkpoint_step = parse_checkpoint_step(checkpoint)
#     train_step = checkpoint_step if checkpoint_step is not None else checkpoint_index

#     log_data: Dict[str, Any] = {
#         "checkpoint/index": checkpoint_index,
#         "checkpoint/train_step": train_step,
#     }

#     # Keep W&B focused on headline task metrics. Generation error counters and
#     # low-level diagnostics remain available in the local prediction/summary JSON.
#     metric_keys = [
#         "emotion_only_emotion_accuracy",
#         "emotion_only_emotion_accuracy_fear_frustration_merged",
#         "emotion_only_emotion_hit_accuracy",
#         "emotion_only_emotion_macro_f1",
#         "emotion_only_emotion_weighted_f1",
#         "timestamp_mean_iou",
#         "timestamp_iou_at_0.70",
#         "single_span_emotion_accuracy",
#         "single_span_emotion_accuracy_fear_frustration_merged",
#         "single_span_emotion_hit_accuracy",
#         "single_span_emotion_macro_f1",
#         "single_span_emotion_weighted_f1",
#         "single_span_duration_f1",
#         "single_span_span_f1_at_0.25",
#         "single_span_span_f1_at_0.50",
#         "multi_span_emotion_segment_f1",
#         "multi_span_emotion_macro_f1",
#         "multi_span_emotion_weighted_f1",
#         "multi_span_duration_f1",
#         "multi_span_span_f1_at_0.25",
#         "multi_span_span_f1_at_0.50",
#     ]

#     for summary in summaries:
#         prefix = summary["dataset"]
#         for key in metric_keys:
#             value = summary.get(key)
#             if value is not None:
#                 log_data[f"{prefix}/{key}"] = value

#         # Sample counts are useful dashboard context without cluttering it with
#         # generation/error diagnostics.
#         log_data[f"{prefix}/num_samples"] = summary.get("num_samples", 0)
#         log_data[f"{prefix}/single_span_num_samples"] = summary.get(
#             "single_span_num_samples", 0
#         )
#         log_data[f"{prefix}/multi_span_num_samples"] = summary.get(
#             "multi_span_num_samples", 0
#         )
#         log_data[f"{prefix}/emotion_only_num_samples"] = summary.get(
#             "emotion_only_num_samples", 0
#         )

#     pooled = aggregate_single_span_emotion_classification(
#         all_summaries=summaries,
#         step=train_step,
#         scope_name=aggregate_log_prefix,
#     )
#     pooled_prefix = safe_name_for_file(aggregate_log_prefix)
#     log_data[f"{pooled_prefix}/emotion/accuracy"] = pooled["accuracy"]
#     log_data[f"{pooled_prefix}/emotion/macro_precision"] = pooled["macro_precision"]
#     log_data[f"{pooled_prefix}/emotion/macro_recall"] = pooled["macro_recall"]
#     log_data[f"{pooled_prefix}/emotion/macro_f1"] = pooled["macro_f1"]
#     log_data[f"{pooled_prefix}/emotion/weighted_f1"] = pooled["weighted_f1"]
#     log_data[
#         f"{pooled_prefix}/emotion/fear_frustration_merged_accuracy"
#     ] = pooled["fear_frustration_merged_accuracy"]
#     log_data[f"{pooled_prefix}/emotion/total_support"] = pooled["total_support"]

#     if log_per_emotion_metrics:
#         for label, class_metrics in pooled["per_emotion"].items():
#             label_key = safe_name_for_file(label)
#             class_prefix = f"{pooled_prefix}/emotion/{label_key}"
#             log_data[f"{class_prefix}/precision"] = class_metrics["precision"]
#             log_data[f"{class_prefix}/recall"] = class_metrics["recall"]
#             log_data[f"{class_prefix}/support"] = class_metrics["support"]

#     wandb_run.log(log_data)


# # ============================================================
# # CLI
# # ============================================================


# def parse_checkpoint_list(values: Optional[List[str]]) -> List[str]:
#     if values:
#         out: List[str] = []
#         for value in values:
#             out.extend([part.strip() for part in value.split(",") if part.strip()])
#         return out
#     env_value = os.environ.get("CHECKPOINTS", "")
#     return [part.strip() for part in env_value.split(",") if part.strip()]


# def build_arg_parser() -> argparse.ArgumentParser:
#     work = Path(os.environ.get("WORK", ".")).expanduser()
#     parser = argparse.ArgumentParser(description="Standalone Qwen2-Audio JSONL checkpoint evaluation.")
#     parser.add_argument("--model_id", default=os.environ.get("MODEL_ID", "Qwen/Qwen2-Audio-7B-Instruct"))
#     parser.add_argument("--checkpoints", nargs="*", default=None, help="Checkpoint/adapter dirs, HF model ids, or 'base'. Can also use CHECKPOINTS env comma-list.")
#     parser.add_argument("--eval_config", default=os.environ.get("EVAL_CONFIG", str(work / "code" / "emote" / "eval_datasets.json")))
#     parser.add_argument("--output_dir", default=os.environ.get("EVAL_OUTPUT_DIR", str(work / "checkpoint_eval_outputs")))
#     parser.add_argument("--cache_eval_audio_dir", default=os.environ.get("CACHE_EVAL_AUDIO_DIR", str(work / "cached_eval_audio")))
#     parser.add_argument("--gpu_id", type=int, default=env_int("GPU_ID", 0), help="Single visible CUDA device index. With CUDA_VISIBLE_DEVICES set, this is usually 0.")

#     parser.add_argument("--sr", type=int, default=env_int("SR", 16000))
#     parser.add_argument("--max_seconds", type=float, default=env_float("MAX_SECONDS", 30.0))
#     parser.add_argument("--timestamp_step", type=float, default=env_float("TIMESTAMP_STEP", 0.25))
#     parser.add_argument("--duration_frame_step", type=float, default=env_float("DURATION_FRAME_STEP", 0.25))
#     parser.add_argument("--max_samples_per_dataset", type=int, default=env_optional_int("EVAL_MAX_SAMPLES_PER_DATASET", None))
#     parser.add_argument("--batch_size", type=int, default=env_int("EVAL_BATCH_SIZE", 6), help="Number of audio samples generated together on the single GPU.")
#     # max_samples_per_dataset = None
#     parser.add_argument("--skip_bad_eval_samples", action=argparse.BooleanOptionalAction, default=env_bool("SKIP_BAD_EVAL_SAMPLES", True))

#     parser.add_argument("--max_new_tokens", type=int, default=env_int("EVAL_MAX_NEW_TOKENS", 120))
#     parser.add_argument(
#         "--emotion_only_max_new_tokens",
#         type=int,
#         default=env_int("EMOTION_ONLY_MAX_NEW_TOKENS", 24),
#         help="Generation cap for samples whose gold target contains emotion only.",
#     )
#     parser.add_argument("--max_new_tokens_cap", type=int, default=env_int("EVAL_MAX_NEW_TOKENS_CAP", 512))
#     parser.add_argument("--auto_scale_max_new_tokens_for_concat", action=argparse.BooleanOptionalAction, default=env_bool("AUTO_SCALE_MAX_NEW_TOKENS_FOR_CONCAT", True))
#     parser.add_argument("--gen_tokens_per_target_segment", type=int, default=env_int("GEN_TOKENS_PER_TARGET_SEGMENT", 90))
#     parser.add_argument("--print_first", type=int, default=env_int("EVAL_PRINT_FIRST", 3))
#     parser.add_argument("--empty_cache_during_eval", action=argparse.BooleanOptionalAction, default=env_bool("EMPTY_CACHE_DURING_EVAL", True))


#     parser.add_argument("--bf16", action=argparse.BooleanOptionalAction, default=env_bool("BF16", True))

#     parser.add_argument(
#         "--vanilla_keyword",
#         default=os.environ.get("VANILLA_KEYWORD", "vanilla"),
#         help="Case-insensitive checkpoint-path keyword that selects the vanilla prompt.",
#     )
#     parser.add_argument(
#         "--vanilla_system_prompt",
#         default=os.environ.get("VANILLA_SYSTEM_PROMPT", DEFAULT_VANILLA_SYSTEM_PROMPT),
#     )
#     parser.add_argument(
#         "--vanilla_user_prompt",
#         default=os.environ.get("VANILLA_USER_PROMPT", DEFAULT_VANILLA_USER_PROMPT),
#     )
#     parser.add_argument(
#         "--non_vanilla_system_prompt",
#         default=os.environ.get("NON_VANILLA_SYSTEM_PROMPT", DEFAULT_NON_VANILLA_SYSTEM_PROMPT),
#     )
#     parser.add_argument(
#         "--non_vanilla_user_prompt",
#         default=os.environ.get("NON_VANILLA_USER_PROMPT", DEFAULT_NON_VANILLA_USER_PROMPT),
#     )
#     parser.add_argument(
#         "--emotion_only_system_prompt",
#         default=os.environ.get(
#             "EMOTION_ONLY_SYSTEM_PROMPT",
#             DEFAULT_EMOTION_ONLY_SYSTEM_PROMPT,
#         ),
#     )
#     parser.add_argument(
#         "--emotion_only_user_prompt",
#         default=os.environ.get(
#             "EMOTION_ONLY_USER_PROMPT",
#             DEFAULT_EMOTION_ONLY_USER_PROMPT,
#         ),
#     )

#     parser.add_argument("--wandb", action=argparse.BooleanOptionalAction, default=env_bool("WANDB", True))
#     parser.add_argument("--wandb_project", default=os.environ.get("WANDB_PROJECT", "qwen2_audio_sft_lumi"))
#     parser.add_argument("--wandb_entity", default=os.environ.get("WANDB_ENTITY"))
#     parser.add_argument("--wandb_group", default=os.environ.get("WANDB_GROUP", "checkpoint_eval"))
#     parser.add_argument("--wandb_run_name", default=os.environ.get("WANDB_RUN_NAME", "checkpoint_eval"))
#     parser.add_argument(
#         "--aggregate_log_prefix",
#         default=os.environ.get("EVAL_AGGREGATE_LOG_PREFIX", "all_single_span_eval"),
#         help="Prefix for pooled single-label emotion metrics (single-span + emotion-only).",
#     )
#     parser.add_argument(
#         "--log_per_emotion_metrics",
#         action=argparse.BooleanOptionalAction,
#         default=env_bool("LOG_PER_EMOTION_METRICS", True),
#         help="Log pooled per-emotion precision/recall/support to W&B.",
#     )
#     return parser


# def main() -> None:
#     parser = build_arg_parser()
#     args = parser.parse_args()
#     if args.batch_size < 1:
#         raise SystemExit("--batch_size must be at least 1")
#     if args.emotion_only_max_new_tokens < 1:
#         raise SystemExit("--emotion_only_max_new_tokens must be at least 1")
#     setup_single_gpu(args.gpu_id)

#     default_checkpoints = [
# "/scratch/project_465002706/abdelram/checkpoints/Emo-Chrono-lora-emov_new-proj_ordered-overlap-0.4mask-cont-cont/checkpoint-12000",
# "/scratch/project_465002706/abdelram/checkpoints/Emo-Chrono-lora-emov_new-proj_ordered-overlap-0.4mask-warm5-single10-cont-cont/checkpoint-11000",
# "/scratch/project_465002706/abdelram/checkpoints/Emo-Chrono-lora-emov_new-proj_ordered-overlap-0.4mask-warm10-cont-cont/checkpoint-11000",
# "/scratch/project_465002706/abdelram/checkpoints/Emo-Chrono-lora-emov_new-proj_ordered-overlap-deafult-final-cont-cont/checkpoint-12000",
#   ]
#     checkpoints = parse_checkpoint_list(args.checkpoints) or default_checkpoints
#     if not checkpoints:
#         raise SystemExit("No checkpoints provided. Pass --checkpoints ... or set CHECKPOINTS=/path/ckpt1,/path/ckpt2")

#     rank = get_rank()
#     if rank == 0:
#         Path(args.output_dir).mkdir(parents=True, exist_ok=True)
#         Path(args.cache_eval_audio_dir).mkdir(parents=True, exist_ok=True)
#         print("=" * 100)
#         print("Standalone checkpoint evaluation")
#         print(f"SCRIPT_VERSION: {SCRIPT_VERSION}")
#         print("=" * 100)
#         print(f"MODEL_ID: {args.model_id}")
#         print(f"GPU_ID: {args.gpu_id}")
#         print(f"CHECKPOINTS: {checkpoints}")
#         print(f"VANILLA_KEYWORD: {args.vanilla_keyword!r}")
#         print(f"EVAL_CONFIG: {args.eval_config}")
#         print(f"OUTPUT_DIR: {args.output_dir}")
#         print(f"CACHE_EVAL_AUDIO_DIR: {args.cache_eval_audio_dir}")
#         print(f"MAX_SAMPLES_PER_DATASET: {args.max_samples_per_dataset}")
#         print(f"BATCH_SIZE: {args.batch_size}")
#         print(f"EMOTION_ONLY_MAX_NEW_TOKENS: {args.emotion_only_max_new_tokens}")
#         print(f"WANDB: {args.wandb}; project={args.wandb_project}; group={args.wandb_group}")
#         print(f"AGGREGATE_LOG_PREFIX: {args.aggregate_log_prefix}; LOG_PER_EMOTION_METRICS: {args.log_per_emotion_metrics}")
#         print(f"torch.cuda.is_available(): {torch.cuda.is_available()}")
#         print(f"torch.cuda.device_count(): {torch.cuda.device_count()}")
#         print(f"rank/world_size: {rank}/{get_world_size()}")
#         print("=" * 100)

#     datasets = load_eval_datasets(
#         config_path=args.eval_config,
#         sr=args.sr,
#         max_seconds=args.max_seconds,
#         timestamp_step=args.timestamp_step,
#         cache_dir=args.cache_eval_audio_dir,
#         max_samples_per_dataset=args.max_samples_per_dataset,
#         skip_bad_samples=args.skip_bad_eval_samples,
#     )
#     if not datasets:
#         raise SystemExit("No valid eval datasets were loaded.")

#     all_checkpoint_summaries: Dict[str, List[Dict[str, Any]]] = {}
#     wandb_run = init_wandb_run(args)

#     for checkpoint_index, checkpoint in enumerate(checkpoints):
#         summaries = evaluate_checkpoint(checkpoint, checkpoint_index, datasets, args)
#         if rank == 0:
#             log_summaries_to_wandb(
#                 wandb_run,
#                 summaries,
#                 checkpoint,
#                 checkpoint_index,
#                 aggregate_log_prefix=args.aggregate_log_prefix,
#                 log_per_emotion_metrics=args.log_per_emotion_metrics,
#             )
#             all_checkpoint_summaries[
#                 checkpoint_display_name(checkpoint, checkpoint_index)
#             ] = summaries

#     if rank == 0 and wandb_run is not None:
#         wandb_run.finish()

#     if rank == 0:
#         aggregate_path = Path(args.output_dir) / "all_checkpoint_summaries.json"
#         with aggregate_path.open("w", encoding="utf-8") as f:
#             json.dump(all_checkpoint_summaries, f, indent=2, ensure_ascii=False)
#         print(f"\nSaved aggregate checkpoint summaries to: {aggregate_path}")

#     distributed_barrier()


# if __name__ == "__main__":
#     main()



import argparse
import json
import os
import re
import subprocess
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import librosa
import numpy as np
import torch
from torch.utils.data import Dataset
from transformers import AutoProcessor, Qwen2AudioForConditionalGeneration

SCRIPT_VERSION = "single-gpu-batched-v4-emotion-only"

try:
    from peft import PeftModel
except Exception:  # pragma: no cover - handled at runtime with a clearer error
    PeftModel = None


# ============================================================
# Small config helpers
# ============================================================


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


# ============================================================
# Evaluation metric configuration
# ============================================================

DURATION_FRAME_STEP = env_float("DURATION_FRAME_STEP", 0.25)
SPAN_TOLERANCE_025 = env_float("SPAN_TOLERANCE_025", 0.25)
SPAN_TOLERANCE_050 = env_float("SPAN_TOLERANCE_050", 0.50)
SPAN_TOLERANCE_MAX_FRACTION = env_float("SPAN_TOLERANCE_MAX_FRACTION", 0.25)
SPAN_TOLERANCE_MIN_SEC = env_float("SPAN_TOLERANCE_MIN_SEC", 0.25)
SPAN_EVAL_TOLERANCES = (SPAN_TOLERANCE_025, SPAN_TOLERANCE_050)

# Temporal IoU is computed from timestamps only (emotion labels are ignored).
# IoU@0.70 is gold-normalized: unmatched gold spans contribute zero.
TIMESTAMP_IOU_THRESHOLD = 0.70


# ============================================================
# Emotion helpers
# ============================================================


EMOTION_MAP = {
    "neu": "neutral",
    "fru": "frustration",
    "ang": "anger",
    "sad": "sadness",
    "hap": "happiness",
    "exc": "excitement",
    "sur": "surprise",
    "fea": "fear",
    "dis": "disgust",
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
    "frustration": "frustration",
    "anger": "anger",
    "angry": "anger",
    "sadness": "sadness",
    "sad": "sadness",
    "happiness": "happiness",
    "happy": "happiness",
    "joy": "happiness",
    "excitement": "excitement",
    "disgusted": "disgust",
    "amused": "happiness",
    "surprise": "surprise",
    "fear": "fear",
    "disgust": "disgust",
    "other": "other",
    "sleepy": "other",
    "unknown": "unknown",
}


# Canonical evaluation labels used to seed per-class metric buckets.
# Valid labels observed only at evaluation time are still added dynamically.
EMOTION_AUXILIARY_LABELS = tuple(
    sorted(set(EMOTION_MAP.values()) - {"other", "unknown"})
)


def normalize_emotion_label(label: Any) -> str:
    if label is None:
        return "unknown"
    key = str(label).strip().lower().strip(".")
    return EMOTION_MAP.get(key, key)


def extract_emotions_from_text(text: str) -> List[str]:
    if not text:
        return []
    matches = re.findall(r"\[emotion\]\s*([A-Za-z0-9_+-]+)", text, flags=re.IGNORECASE)
    return [normalize_emotion_label(m) for m in matches]


def extract_emotion_from_text(text: str) -> str:
    emotions = extract_emotions_from_text(text)
    return emotions[-1] if emotions else "unknown"


def normalize_emotions_in_text(text: str) -> str:
    if not text:
        return text

    def repl(match: re.Match) -> str:
        return f"[emotion] {normalize_emotion_label(match.group(1))}"

    return re.sub(r"\[emotion\]\s*([A-Za-z0-9_+-]+)", repl, text, flags=re.IGNORECASE)


def precision_recall_f1_from_counts(tp, fp, fn):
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


# ============================================================
# Timestamp helpers
# ============================================================


def make_timestamp_tokens(max_time: float = 30.0, step: float = 0.25) -> List[str]:
    return [f"<|{i * step:.2f}|>" for i in range(int(max_time / step) + 1)]


def quantize_timestamps(text: str, max_time: float = 30.0, step: float = 0.25) -> str:
    if not text:
        return text

    def repl(match: re.Match) -> str:
        t = float(match.group(1))
        t = max(0.0, min(t, max_time))
        q = round(t / step) * step
        q = max(0.0, min(q, max_time))
        return f"<|{q:.2f}|>"

    return re.sub(r"<\|(\d+(?:\.\d+)?)\|>", repl, text)


def parse_ts_token(token: str) -> Optional[float]:
    match = re.match(r"<\|(\d+(?:\.\d+)?)\|>", token)
    if not match:
        return None
    return float(match.group(1))


def extract_timestamp_spans(text: str) -> List[Tuple[float, float]]:
    """Extract spans from generated/gold text.

    Primary expected format:
      from <|0.00|>s to <|1.25|>s

    Fallback:
      Pair consecutive timestamp tokens in order.
    """
    if not text:
        return []

    spans: List[Tuple[float, float]] = []
    pattern = re.compile(
        r"from\s*<\|(\d+(?:\.\d+)?)\|>\s*s?\s*to\s*<\|(\d+(?:\.\d+)?)\|>\s*s?",
        flags=re.IGNORECASE,
    )
    for match in pattern.finditer(text):
        spans.append((float(match.group(1)), float(match.group(2))))

    if spans:
        return spans

    tokens = re.findall(r"<\|\d+(?:\.\d+)?\|>", text)
    values = [parse_ts_token(token) for token in tokens]
    values = [v for v in values if v is not None]
    if len(values) < 2:
        return []

    return [(values[i], values[i + 1]) for i in range(0, len(values) - 1, 2)]


def emotion_f1_averages_from_class_counts(class_counts):
    """Compute macro and support-weighted F1 from per-emotion counts.

    Macro F1 is the unweighted mean of the per-class F1 values for emotions
    with gold support in the evaluated split. Weighted F1 uses each class's
    gold support as its weight. Both metrics use the original emotion labels;
    the optional fear/frustration equivalence is intentionally limited to its
    separate accuracy metric.
    """
    per_class_f1 = {}
    supported_f1_values = []
    weighted_f1_sum = 0.0
    total_support = 0

    for label, counts in (class_counts or {}).items():
        true_positive = int(counts.get("true_positive", 0) or 0)
        predicted = int(counts.get("predicted", 0) or 0)
        support = int(counts.get("support", 0) or 0)
        false_positive = max(0, predicted - true_positive)
        false_negative = max(0, support - true_positive)
        _, _, f1 = precision_recall_f1_from_counts(
            true_positive,
            false_positive,
            false_negative,
        )
        per_class_f1[label] = f1

        if support > 0:
            supported_f1_values.append(f1)
            weighted_f1_sum += support * f1
            total_support += support

    return {
        "macro_f1": (
            sum(supported_f1_values) / len(supported_f1_values)
            if supported_f1_values
            else 0.0
        ),
        "weighted_f1": (
            weighted_f1_sum / total_support
            if total_support > 0
            else 0.0
        ),
        "per_class_f1": per_class_f1,
        "total_support": total_support,
    }

def emotion_class_counts_from_segments(
    gold_segments,
    selected_pred_segments,
    matched_pairs,
):
    """Build per-class TP/prediction/support counts for multi-span emotion F1.

    This follows the existing gold-anchored emotion policy: all valid gold
    segments contribute support, only temporally selected predictions contribute
    predicted counts, and an exact label match within a matched pair contributes
    a true positive. Unmatched predictions remain excluded, matching the current
    multi-span emotion precision/recall/F1 definition.
    """
    counts = {}

    def bucket(label):
        label = normalize_emotion_label(label)
        if label in {"unknown", "other"}:
            return None
        if label not in counts:
            counts[label] = {
                "true_positive": 0,
                "predicted": 0,
                "support": 0,
            }
        return counts[label]

    gold_by_index = {segment["index"]: segment for segment in gold_segments}
    pred_by_index = {
        segment["index"]: segment
        for segment in selected_pred_segments
    }

    for segment in gold_segments:
        label_bucket = bucket(segment.get("emotion"))
        if label_bucket is not None:
            label_bucket["support"] += 1

    for segment in selected_pred_segments:
        label_bucket = bucket(segment.get("emotion"))
        if label_bucket is not None:
            label_bucket["predicted"] += 1

    for gold_idx, pred_idx in matched_pairs:
        gold_segment = gold_by_index.get(gold_idx)
        pred_segment = pred_by_index.get(pred_idx)
        if gold_segment is None or pred_segment is None:
            continue

        gold_label = normalize_emotion_label(gold_segment.get("emotion"))
        pred_label = normalize_emotion_label(pred_segment.get("emotion"))
        if gold_label == pred_label and gold_label not in {"unknown", "other"}:
            bucket(gold_label)["true_positive"] += 1

    return counts

def fear_frustration_merged_match(gold_emotion, pred_emotion):
    """Return True for an exact match or a fear/frustration interchange."""
    gold_emotion = normalize_emotion_label(gold_emotion)
    pred_emotion = normalize_emotion_label(pred_emotion)
    if gold_emotion == pred_emotion:
        return True
    return {
        gold_emotion,
        pred_emotion,
    } == {"fear", "frustration"}

def clean_span(span):
    """Convert a parsed span to floats; return None if it is unusable."""
    if span is None or len(span) != 2:
        return None

    try:
        start = float(span[0])
        end = float(span[1])
    except Exception:
        return None

    if not np.isfinite(start) or not np.isfinite(end):
        return None
    if end <= start:
        return None

    return (start, end)


def build_segments(emotions, spans):
    """Pair ordered emotion labels and spans without silently dropping extras.

    The returned list length is max(number of emotions, number of spans). A
    missing emotion becomes ``unknown`` and a missing/invalid span becomes None.
    This lets extra malformed output segments be penalized by segment precision.
    """
    emotions = list(emotions or [])
    spans = list(spans or [])
    n = max(len(emotions), len(spans))

    segments = []
    for i in range(n):
        emotion = (
            normalize_emotion_label(emotions[i])
            if i < len(emotions)
            else "unknown"
        )
        span = clean_span(spans[i]) if i < len(spans) else None
        segments.append({
            "index": i,
            "emotion": emotion,
            "span": span,
        })

    return segments


def span_overlap_and_iou(span_a, span_b):
    a_start, a_end = span_a
    b_start, b_end = span_b

    overlap = max(0.0, min(a_end, b_end) - max(a_start, b_start))
    union = max(a_end, b_end) - min(a_start, b_start)
    iou = overlap / union if union > 0 else 0.0
    return overlap, iou

def timestamp_overlap_metrics(
    gold_segments,
    pred_segments,
    matched_pairs,
    raw_gold_span_count,
    iou_threshold=TIMESTAMP_IOU_THRESHOLD,
):
    """Return gold-normalized temporal overlap metrics.

    Matching follows the evaluator's existing gold-anchored, monotonic,
    one-to-one policy. Mean temporal IoU is the sum of matched-pair IoUs divided
    by the number of gold spans, so every unmatched or invalid gold span adds a
    zero. IoU@threshold is the fraction of gold spans whose matched prediction
    reaches the requested IoU threshold. Emotion labels do not affect either
    metric.
    """
    gold_by_index = {segment["index"]: segment for segment in gold_segments}
    pred_by_index = {segment["index"]: segment for segment in pred_segments}

    iou_sum = 0.0
    hits_at_threshold = 0

    for gold_idx, pred_idx in matched_pairs:
        gold_span = gold_by_index[gold_idx].get("span")
        pred_span = pred_by_index[pred_idx].get("span")
        if gold_span is None or pred_span is None:
            continue

        _, iou = span_overlap_and_iou(gold_span, pred_span)
        iou_sum += float(iou)
        hits_at_threshold += int(iou >= float(iou_threshold))

    gold_count = int(raw_gold_span_count)
    return {
        "iou_sum": iou_sum,
        "hits_at_threshold": int(hits_at_threshold),
        "gold": gold_count,
        "mean_iou": iou_sum / gold_count if gold_count > 0 else 0.0,
        "iou_at_threshold": (
            hits_at_threshold / gold_count
            if gold_count > 0
            else 0.0
        ),
    }


def effective_span_tolerance(gold_span, nominal_tolerance):
    """Adaptive boundary tolerance for one gold segment.

    effective tolerance = min(
        nominal tolerance,
        max(one timestamp step, 25% of gold duration),
    )
    """
    gold_start, gold_end = gold_span
    duration = max(0.0, float(gold_end) - float(gold_start))
    duration_based = SPAN_TOLERANCE_MAX_FRACTION * duration
    return min(
        float(nominal_tolerance),
        max(float(SPAN_TOLERANCE_MIN_SEC), duration_based),
    )


def match_segments_by_time(gold_segments, pred_segments):
    """Gold-anchored, monotonic, one-to-one maximum-overlap matching.

    Matching is based only on timestamps, never emotion labels. A predicted
    segment is eligible for a gold segment only when their intersection has
    positive duration. Dynamic programming selects a chronological one-to-one
    assignment that maximizes the total duration of gold spans covered by the
    selected predictions.

    Tie-breaking is deterministic:
      1) larger total intersection duration
      2) more matched gold spans
      3) larger total IoU
      4) smaller total start/end boundary error

    Predicted segments that are not selected are intentionally excluded from
    the primary emotion, duration, and span metrics. They are returned through
    per-sample diagnostics as unmatched predictions so noisy, incompletely
    annotated audio does not create false penalties.

    Returns pairs of original segment indices: [(gold_idx, pred_idx), ...].
    """
    gold_entries = [
        (segment["index"], segment["span"])
        for segment in gold_segments
        if segment["span"] is not None
    ]
    pred_entries = [
        (segment["index"], segment["span"])
        for segment in pred_segments
        if segment["span"] is not None
    ]

    gold_entries.sort(key=lambda item: (item[1][0], item[1][1], item[0]))
    pred_entries.sort(key=lambda item: (item[1][0], item[1][1], item[0]))

    memo = {}

    def better(a, b):
        # total_overlap, num_matches, total_iou, total_boundary_error, pairs
        if abs(a[0] - b[0]) > 1e-12:
            return a if a[0] > b[0] else b
        if a[1] != b[1]:
            return a if a[1] > b[1] else b
        if abs(a[2] - b[2]) > 1e-12:
            return a if a[2] > b[2] else b
        if abs(a[3] - b[3]) > 1e-12:
            return a if a[3] < b[3] else b
        return a

    def solve(gold_pos, pred_pos):
        key = (gold_pos, pred_pos)
        if key in memo:
            return memo[key]

        if gold_pos >= len(gold_entries) or pred_pos >= len(pred_entries):
            result = (0.0, 0, 0.0, 0.0, ())
            memo[key] = result
            return result

        best = solve(gold_pos + 1, pred_pos)
        best = better(best, solve(gold_pos, pred_pos + 1))

        gold_idx, gold_span = gold_entries[gold_pos]
        pred_idx, pred_span = pred_entries[pred_pos]

        overlap, iou = span_overlap_and_iou(gold_span, pred_span)
        start_error = abs(pred_span[0] - gold_span[0])
        end_error = abs(pred_span[1] - gold_span[1])

        if overlap > 0.0:
            (
                next_overlap,
                next_matches,
                next_iou,
                next_boundary_error,
                next_pairs,
            ) = solve(
                gold_pos + 1,
                pred_pos + 1,
            )
            matched = (
                next_overlap + overlap,
                next_matches + 1,
                next_iou + iou,
                next_boundary_error + start_error + end_error,
                ((gold_idx, pred_idx),) + next_pairs,
            )
            best = better(best, matched)

        memo[key] = best
        return best

    return list(solve(0, 0)[4])


def frame_label_sets(segments, frame_step=0.25, max_time=30.0, is_gold=False):
    """Map each 0.25-second frame to the set of active emotion labels."""
    frame_step = float(frame_step)
    max_time = float(max_time)
    max_frames = int(np.ceil(max_time / frame_step))
    frame_to_labels = defaultdict(set)

    for segment in segments:
        span = segment.get("span")
        if span is None:
            continue

        start = max(0.0, min(float(span[0]), max_time))
        end = max(0.0, min(float(span[1]), max_time))
        if end <= start:
            continue

        emotion = normalize_emotion_label(segment.get("emotion"))
        if emotion == "unknown":
            if is_gold:
                # Evaluation gold is filtered before this point, but do not create
                # an artificial gold class if malformed data slips through.
                continue
            emotion = "__invalid_or_missing_emotion__"

        first_frame = max(0, int(np.floor(start / frame_step + 1e-9)))
        end_frame_exclusive = min(
            max_frames,
            int(np.ceil(end / frame_step - 1e-9)),
        )

        for frame_idx in range(first_frame, end_frame_exclusive):
            frame_to_labels[frame_idx].add(emotion)

    return frame_to_labels


def framewise_duration_counts(
    gold_segments,
    pred_segments,
    frame_step=0.25,
    max_time=30.0,
):
    """Framewise emotion-duration TP/FP/FN using label sets per frame."""
    gold_frames = frame_label_sets(
        gold_segments,
        frame_step=frame_step,
        max_time=max_time,
        is_gold=True,
    )
    pred_frames = frame_label_sets(
        pred_segments,
        frame_step=frame_step,
        max_time=max_time,
        is_gold=False,
    )

    tp = 0
    fp = 0
    fn = 0

    all_frame_indices = set(gold_frames) | set(pred_frames)
    for frame_idx in all_frame_indices:
        gold_labels = gold_frames.get(frame_idx, set())
        pred_labels = pred_frames.get(frame_idx, set())

        tp += len(gold_labels & pred_labels)
        fp += len(pred_labels - gold_labels)
        fn += len(gold_labels - pred_labels)

    return {"tp": tp, "fp": fp, "fn": fn}


def span_detection_counts(
    gold_segments,
    pred_segments,
    matched_pairs,
    nominal_tolerance,
    raw_gold_span_count,
    evaluated_pred_span_count,
):
    """Count correct spans after gold-anchored prediction selection."""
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
        "gold": int(raw_gold_span_count),
        "pred": int(evaluated_pred_span_count),
    }






def evaluation_metrics_for_sample(
    gold_emotions,
    gold_spans,
    pred_emotions,
    pred_spans,
    frame_step=0.25,
    max_time=30.0,
):
    """Compute emotion-only, single-span, or multi-span evaluation metrics.

    Samples with valid gold emotion labels but no gold timestamps are treated as
    ``emotion_only``. They contribute only emotion metrics; generated timestamps
    are retained for inspection but never enter temporal metrics.
    """
    gold_emotions = [
        normalize_emotion_label(emotion)
        for emotion in (gold_emotions or [])
    ]
    pred_emotions = [
        normalize_emotion_label(emotion)
        for emotion in (pred_emotions or [])
    ]
    gold_spans = list(gold_spans or [])
    pred_spans = list(pred_spans or [])

    if not gold_spans:
        gold_emotion = gold_emotions[0] if gold_emotions else "unknown"
        primary_prediction = pred_emotions[0] if pred_emotions else "unknown"
        return {
            "sample_type": "emotion_only",
            "matching_policy": "not_applicable_emotion_only",
            "gold_emotion": gold_emotion,
            "primary_pred_emotion": primary_prediction,
            "emotion_correct": int(primary_prediction == gold_emotion),
            "emotion_fear_frustration_merged_correct": int(
                fear_frustration_merged_match(gold_emotion, primary_prediction)
            ),
            # Forgiving diagnostic only: succeeds if the gold label appears
            # anywhere in a malformed/multi-label generation.
            "emotion_hit_correct": int(
                gold_emotion != "unknown" and gold_emotion in pred_emotions
            ),
        }

    gold_segments = build_segments(gold_emotions, gold_spans)
    pred_segments = build_segments(pred_emotions, pred_spans)
    matched_pairs = match_segments_by_time(gold_segments, pred_segments)

    selected_pred_indices = {
        pred_idx
        for _, pred_idx in matched_pairs
    }
    selected_pred_segments = [
        segment
        for segment in pred_segments
        if segment["index"] in selected_pred_indices
    ]
    unmatched_pred_segment_indices = [
        segment["index"]
        for segment in pred_segments
        if segment["index"] not in selected_pred_indices
    ]

    # Only the prediction selected by maximum temporal overlap for each gold
    # span contributes to the primary metrics. The selected prediction keeps
    # its original boundaries; it is never cropped to the gold interval.
    duration_counts = framewise_duration_counts(
        gold_segments,
        selected_pred_segments,
        frame_step=frame_step,
        max_time=max_time,
    )
    duration_precision, duration_recall, duration_f1 = precision_recall_f1_from_counts(
        duration_counts["tp"],
        duration_counts["fp"],
        duration_counts["fn"],
    )

    timestamp_metrics = timestamp_overlap_metrics(
        gold_segments=gold_segments,
        pred_segments=pred_segments,
        matched_pairs=matched_pairs,
        raw_gold_span_count=len(gold_spans),
    )

    span_metrics = {}
    for nominal_tolerance in SPAN_EVAL_TOLERANCES:
        counts = span_detection_counts(
            gold_segments=gold_segments,
            pred_segments=pred_segments,
            matched_pairs=matched_pairs,
            nominal_tolerance=nominal_tolerance,
            raw_gold_span_count=len(gold_spans),
            evaluated_pred_span_count=len(selected_pred_segments),
        )
        precision, recall, f1 = precision_recall_f1_from_counts(
            counts["correct"],
            counts["pred"] - counts["correct"],
            counts["gold"] - counts["correct"],
        )
        key = f"{nominal_tolerance:.2f}"
        span_metrics[key] = {
            **counts,
            "precision": precision,
            "recall": recall,
            "f1": f1,
        }

    is_single_span = len(gold_spans) == 1
    output = {
        "sample_type": "single_span" if is_single_span else "multi_span",
        "matching_policy": "gold_anchored_maximum_overlap",
        "matched_segment_pairs": matched_pairs,
        "selected_pred_segment_indices": sorted(selected_pred_indices),
        "unmatched_pred_segment_indices": unmatched_pred_segment_indices,
        "total_predicted_segments": len(pred_segments),
        "selected_predicted_segments": len(selected_pred_segments),
        "unmatched_predicted_segments": len(unmatched_pred_segment_indices),
        "duration_tp": duration_counts["tp"],
        "duration_fp": duration_counts["fp"],
        "duration_fn": duration_counts["fn"],
        "duration_precision": duration_precision,
        "duration_recall": duration_recall,
        "duration_f1": duration_f1,
        "timestamp_iou_sum": timestamp_metrics["iou_sum"],
        "timestamp_iou_hits_at_0.70": timestamp_metrics[
            "hits_at_threshold"
        ],
        "timestamp_iou_gold": timestamp_metrics["gold"],
        "timestamp_mean_iou": timestamp_metrics["mean_iou"],
        "timestamp_iou_at_0.70": timestamp_metrics[
            "iou_at_threshold"
        ],
        "span_metrics": span_metrics,
    }

    if is_single_span:
        gold_emotion = gold_emotions[0] if gold_emotions else "unknown"
        gold_span = gold_segments[0]["span"] if gold_segments else None
        matched_pred_idx = next(
            (
                pred_idx
                for gold_idx, pred_idx in matched_pairs
                if gold_idx == 0
            ),
            None,
        )
        primary_prediction = (
            pred_segments[matched_pred_idx]["emotion"]
            if matched_pred_idx is not None
            else "unknown"
        )
        emotion_correct = int(primary_prediction == gold_emotion)
        emotion_fear_frustration_merged_correct = int(
            fear_frustration_merged_match(
                gold_emotion,
                primary_prediction,
            )
        )

        # Hit accuracy is the forgiving single-span emotion metric. Standard
        # accuracy evaluates only the primary (maximum-overlap) prediction.
        # Hit accuracy instead succeeds when *any* predicted segment that
        # overlaps the gold span carries the correct emotion label.
        emotion_hit_correct = 0
        if gold_emotion != "unknown" and gold_span is not None:
            for pred_segment in pred_segments:
                pred_span = pred_segment.get("span")
                if (
                    pred_span is None
                    or pred_segment.get("emotion") != gold_emotion
                ):
                    continue
                overlap, _ = span_overlap_and_iou(gold_span, pred_span)
                if overlap > 0.0:
                    emotion_hit_correct = 1
                    break

        output.update({
            "gold_emotion": gold_emotion,
            "primary_pred_emotion": primary_prediction,
            "emotion_correct": emotion_correct,
            "emotion_fear_frustration_merged_correct": (
                emotion_fear_frustration_merged_correct
            ),
            "emotion_hit_correct": emotion_hit_correct,
        })
    else:
        gold_by_index = {segment["index"]: segment for segment in gold_segments}
        pred_by_index = {segment["index"]: segment for segment in pred_segments}

        emotion_tp = 0
        for gold_idx, pred_idx in matched_pairs:
            gold_emotion = gold_by_index[gold_idx]["emotion"]
            pred_emotion = pred_by_index[pred_idx]["emotion"]
            emotion_tp += int(
                gold_emotion != "unknown"
                and gold_emotion == pred_emotion
            )

        emotion_gold = len(gold_segments)
        # Unmatched predictions are reported separately but are not false
        # positives in the gold-anchored primary emotion metric.
        emotion_pred = len(selected_pred_segments)
        emotion_precision, emotion_recall, emotion_f1 = precision_recall_f1_from_counts(
            emotion_tp,
            emotion_pred - emotion_tp,
            emotion_gold - emotion_tp,
        )
        emotion_per_class_counts = emotion_class_counts_from_segments(
            gold_segments=gold_segments,
            selected_pred_segments=selected_pred_segments,
            matched_pairs=matched_pairs,
        )
        output.update({
            "emotion_tp": emotion_tp,
            "emotion_gold": emotion_gold,
            "emotion_pred": emotion_pred,
            "emotion_segment_precision": emotion_precision,
            "emotion_segment_recall": emotion_recall,
            "emotion_segment_f1": emotion_f1,
            "emotion_per_class_counts": emotion_per_class_counts,
        })

    return output

# ============================================================
# Record parsing
# ============================================================


def get_target_text(record: Dict[str, Any]) -> str:
    for key in ["final_target_text", "target_text", "pseudo_target", "text"]:
        value = record.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()

    for event in record.get("events", []):
        if not isinstance(event, dict):
            continue
        for key in ["final_target_text", "target_text", "pseudo_target", "text"]:
            value = event.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()

    return ""


def get_gold_spans(record: Dict[str, Any]) -> List[Tuple[float, float]]:
    target = get_target_text(record)
    spans = extract_timestamp_spans(target)
    if spans:
        return spans

    spans = []
    for event in record.get("events", []):
        if not isinstance(event, dict):
            continue
        start = event.get("start", event.get("start_sec"))
        end = event.get("end", event.get("end_sec"))
        if start is None or end is None:
            continue
        try:
            spans.append((float(start), float(end)))
        except Exception:
            continue
    return spans


def get_gold_emotions(record: Dict[str, Any]) -> List[str]:
    target = get_target_text(record)
    emotions = [e for e in extract_emotions_from_text(target) if e != "unknown"]
    if emotions:
        return emotions

    source_emotions = record.get("source_emotions")
    if isinstance(source_emotions, list):
        emotions = [normalize_emotion_label(e) for e in source_emotions]
        emotions = [e for e in emotions if e != "unknown"]
        if emotions:
            return emotions

    if record.get("emotion") is not None:
        emotion = normalize_emotion_label(record.get("emotion"))
        if emotion != "unknown":
            return [emotion]

    emotions = []
    for event in record.get("events", []):
        if isinstance(event, dict) and event.get("emotion") is not None:
            emotion = normalize_emotion_label(event.get("emotion"))
            if emotion != "unknown":
                emotions.append(emotion)
    return emotions


def keep_eval_sample(record: Dict[str, Any]) -> bool:
    """Keep any sample with at least one valid gold emotion.

    Gold timestamps are optional. Samples without them are evaluated through the
    emotion-only path instead of being rejected as ``invalid_gold``.
    """
    bad_emotions = {"unknown", "xxx", "oth", "other", None}
    gold_emotions = get_gold_emotions(record)
    if not gold_emotions or all(em in bad_emotions for em in gold_emotions):
        return False
    return True

# ============================================================
# Audio helpers and dataset
# ============================================================


def extract_audio(video_path: Path, wav_path: Path, sr: int = 16000) -> Path:
    video_path = Path(video_path)
    wav_path = Path(wav_path)
    wav_path.parent.mkdir(parents=True, exist_ok=True)
    if wav_path.exists():
        return wav_path
    subprocess.run(
        ["ffmpeg", "-y", "-i", str(video_path), "-ac", "1", "-ar", str(sr), str(wav_path)],
        check=True,
    )
    return wav_path


def load_audio(path: Path, sr: int = 16000, max_seconds: float = 30.0) -> np.ndarray:
    audio, _ = librosa.load(path, sr=sr, mono=True)
    audio = audio.astype(np.float32)
    max_len = int(sr * max_seconds)
    return audio[:max_len]


def resolve_media_path(record: Dict[str, Any], audio_root: Path, video_root: Path) -> Tuple[Optional[Path], Optional[str]]:
    audio_root = Path(audio_root)
    video_root = Path(video_root)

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
            path = Path(record[key])
            return (path if path.is_absolute() else audio_root / path), "audio"

    for key in video_fields:
        if record.get(key):
            path = Path(record[key])
            return (path if path.is_absolute() else video_root / path), "video"

    for event in record.get("events", []):
        if not isinstance(event, dict):
            continue
        for key in audio_fields:
            if event.get(key):
                path = Path(event[key])
                return (path if path.is_absolute() else audio_root / path), "audio"
        for key in video_fields:
            if event.get(key):
                path = Path(event[key])
                return (path if path.is_absolute() else video_root / path), "video"

    return None, None


class AudioJsonlEvalDataset(Dataset):
    def __init__(
        self,
        name: str,
        jsonl_path: str,
        audio_root: Optional[str] = None,
        video_root: Optional[str] = None,
        sr: int = 16000,
        max_seconds: float = 30.0,
        timestamp_step: float = 0.25,
        cache_dir: str = "./cached_eval_audio",
        max_samples: Optional[int] = None,
        skip_bad_samples: bool = True,
    ):
        self.name = name
        self.jsonl_path = Path(jsonl_path)
        self.audio_root = Path(audio_root) if audio_root else self.jsonl_path.parent
        self.video_root = Path(video_root) if video_root else self.jsonl_path.parent
        self.sr = sr
        self.max_seconds = max_seconds
        self.timestamp_step = timestamp_step
        self.cache_dir = Path(cache_dir)
        self.samples: List[Dict[str, Any]] = []
        self.skip_bad_samples = skip_bad_samples

        skipped = defaultdict(int)
        warned_missing_media = 0

        if not self.jsonl_path.exists():
            print(f"[WARN] [{self.name}] Eval JSONL does not exist: {self.jsonl_path}")
            return

        with self.jsonl_path.open("r", encoding="utf-8") as f:
            for line_idx, line in enumerate(f, start=1):
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                except Exception as exc:
                    skipped["bad_json"] += 1
                    print(f"[WARN] [{self.name}] Bad JSON at line {line_idx}: {exc}")
                    if not skip_bad_samples:
                        raise
                    continue

                try:
                    if not keep_eval_sample(record):
                        skipped["invalid_gold"] += 1
                        continue

                    media_path, media_type = resolve_media_path(record, self.audio_root, self.video_root)
                    if media_path is None:
                        skipped["missing_media_field"] += 1
                        continue

                    media_path = Path(media_path)
                    if not media_path.exists():
                        skipped["missing_media_file"] += 1
                        if warned_missing_media < 10:
                            print(f"[WARN] [{self.name}] Missing eval media file: {media_path}")
                            warned_missing_media += 1
                        continue

                    gold_text = get_target_text(record)
                    if not gold_text:
                        skipped["empty_gold_text"] += 1
                        continue

                    gold_text = normalize_emotions_in_text(gold_text)
                    gold_text = quantize_timestamps(gold_text, max_time=max_seconds, step=timestamp_step)

                    record_for_gold = dict(record)
                    record_for_gold["final_target_text"] = gold_text
                    gold_spans = get_gold_spans(record_for_gold)
                    gold_emotions = get_gold_emotions(record_for_gold)

                    self.samples.append(
                        {
                            "id": record.get("id", media_path.stem),
                            "dataset": record.get("dataset", name),
                            "dataset_name": name,
                            "record": record_for_gold,
                            "media_path": str(media_path),
                            "media_type": media_type,
                            "gold_text": gold_text,
                            "gold_emotions": gold_emotions,
                            "gold_emotion": gold_emotions[-1] if gold_emotions else "unknown",
                            "gold_spans": gold_spans,
                            "num_gold_spans": len(gold_spans),
                            "evaluation_mode": (
                                "emotion_only" if len(gold_spans) == 0 else "temporal"
                            ),
                        }
                    )

                    if max_samples is not None and len(self.samples) >= max_samples:
                        break
                except Exception as exc:
                    skipped["other_load_error"] += 1
                    print(f"[WARN] [{self.name}] Skipping eval line {line_idx} due to error: {repr(exc)}")
                    if not skip_bad_samples:
                        raise
                    continue

        print(f"[{self.name}] Loaded {len(self.samples)} eval samples.")
        if skipped:
            print(f"[{self.name}] Skipped eval samples: {dict(skipped)}")

    def __len__(self) -> int:
        return len(self.samples)

    def _get_audio_path(self, sample: Dict[str, Any]) -> Path:
        path = Path(sample["media_path"])
        if sample["media_type"] == "audio":
            return path
        safe_id = str(sample["id"]).replace("/", "_")
        wav_path = self.cache_dir / sample["dataset"] / f"{safe_id}.wav"
        return extract_audio(path, wav_path, sr=self.sr)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        sample = self.samples[idx]
        audio_path = self._get_audio_path(sample)
        audio = load_audio(audio_path, sr=self.sr, max_seconds=self.max_seconds)
        return {**sample, "audio": audio}


def load_eval_datasets(
    config_path: str,
    sr: int,
    max_seconds: float,
    timestamp_step: float,
    cache_dir: str,
    max_samples_per_dataset: Optional[int],
    skip_bad_samples: bool,
) -> List[AudioJsonlEvalDataset]:
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Eval config does not exist: {path}")
    with path.open("r", encoding="utf-8") as f:
        dataset_configs = json.load(f)
    if not isinstance(dataset_configs, list):
        raise ValueError(f"Eval config must be a list, got {type(dataset_configs).__name__}")

    datasets: List[AudioJsonlEvalDataset] = []
    for cfg_idx, cfg in enumerate(dataset_configs):
        if not isinstance(cfg, dict) or "name" not in cfg or "jsonl_path" not in cfg:
            print(f"[WARN] Bad eval config item {cfg_idx}; expected name/jsonl_path. Skipping: {cfg}")
            continue
        dataset = AudioJsonlEvalDataset(
            name=cfg["name"],
            jsonl_path=cfg["jsonl_path"],
            audio_root=cfg.get("audio_root"),
            video_root=cfg.get("video_root"),
            sr=sr,
            max_seconds=max_seconds,
            timestamp_step=timestamp_step,
            cache_dir=cache_dir,
            max_samples=max_samples_per_dataset,
            skip_bad_samples=skip_bad_samples,
        )
        if len(dataset) == 0:
            print(f"[WARN] Eval dataset {cfg['name']!r} loaded 0 valid samples; skipping.")
            continue
        datasets.append(dataset)
    return datasets


# ============================================================
# Prompt/generation helpers
# ============================================================


DEFAULT_SYSTEM_PROMPT = (
    "You are an affective audio expert in emotion recognition.\n\n"
    "Guidelines:\n"
    "- Focus only on the audio.\n"
    "- Infer tone and speech before emotion.\n"
    "- Describe tone using audible cues such as pitch, loudness, speaking rate, "
    "pauses, hesitation, tension, shakiness, breathiness, emphasis, sighing, "
    "confidence, uncertainty, or sarcasm when clearly supported.\n"
    "- Use the acoustic evidence to support the emotion label.\n"
    "- Do not invent details that are not supported by the audio.\n"
    "- Use timestamp tokens exactly as provided.\n"
    "- Follow the requested output format exactly."
)

DEFAULT_USER_PROMPT = (
    "Analyze the input audio and generate structured annotation(s) for emotion recognition.\n\n"
    "First determine each speaker segment's vocal tone and delivery from the audio, "
    "then output the final emotion label for that segment.\n\n"
    "For every detected segment, output exactly in this format:\n"
    "[speech] <speakerX>: \"transcript\" from <|0.00|>s to <|0.25|>s, "
    "[tone] tone description, [emotion] emotion label.\n\n"
    "Requirements:\n"
    "- Use valid timestamp tokens such as <|0.00|>, <|0.25|>, <|0.50|>, and so on.\n"
    "- Preserve the temporal order when there is more than one segment.\n"
    "- The emotion label must be the final affective interpretation of the audio."
)


class QwenAudioPromptBuilder:
    """Build the single structured evaluation prompt."""

    def __init__(
        self,
        processor: AutoProcessor,
        system_prompt: str,
        user_prompt: str,
        prompt_variant: str = "structured_speech_tone_timestamp_emotion",
    ):
        self.processor = processor
        self.system_prompt = system_prompt
        self.user_prompt = user_prompt
        self.prompt_variant = prompt_variant

    def build_prompt_only(self) -> List[Dict[str, Any]]:
        return [
            {"role": "system", "content": [{"type": "text", "text": self.system_prompt}]},
            {
                "role": "user",
                "content": [{"type": "audio"}, {"type": "text", "text": self.user_prompt}],
            },
        ]


@torch.no_grad()
def generate_predictions_batch(
    model: torch.nn.Module,
    processor: AutoProcessor,
    prompt_builder: QwenAudioPromptBuilder,
    audios: Sequence[np.ndarray],
    sr: int,
    max_new_tokens: int,
) -> List[str]:
    if not audios:
        return []

    prompt_text = processor.apply_chat_template(
        prompt_builder.build_prompt_only(),
        add_generation_prompt=True,
        tokenize=False,
    )
    texts = [prompt_text] * len(audios)
    inputs = processor(
        text=texts,
        audio=list(audios),
        sampling_rate=sr,
        return_tensors="pt",
        padding=True,
    )
    device = get_model_device(model)
    inputs = {k: v.to(device) if hasattr(v, "to") else v for k, v in inputs.items()}
    input_len = inputs["input_ids"].shape[1]

    output_ids = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=False,
    )
    gen_ids = output_ids[:, input_len:]
    return [
        prediction.strip()
        for prediction in processor.batch_decode(gen_ids, skip_special_tokens=False)
    ]


def generate_prediction(
    model: torch.nn.Module,
    processor: AutoProcessor,
    prompt_builder: QwenAudioPromptBuilder,
    audio: np.ndarray,
    sr: int,
    max_new_tokens: int,
) -> str:
    return generate_predictions_batch(
        model=model,
        processor=processor,
        prompt_builder=prompt_builder,
        audios=[audio],
        sr=sr,
        max_new_tokens=max_new_tokens,
    )[0]


def count_target_segments(text: str) -> int:
    if not text:
        return 1
    return max(
        1,
        len(re.findall(r"\[speech\]", text, flags=re.IGNORECASE)),
        len(re.findall(r"\[emotion\]", text, flags=re.IGNORECASE)),
        len(extract_timestamp_spans(text)),
    )


def scaled_max_new_tokens_for_target(
    base_max_new_tokens: int,
    target_text: str,
    cap: Optional[int],
    auto_scale: bool,
    tokens_per_segment: int,
) -> int:
    if not auto_scale:
        return int(base_max_new_tokens)
    n_segments = count_target_segments(target_text)
    scaled = max(int(base_max_new_tokens), n_segments * int(tokens_per_segment))
    if cap is not None:
        scaled = min(scaled, int(cap))
    return int(scaled)


# ============================================================
# Single-GPU helpers
# ============================================================


def setup_single_gpu(gpu_id: int) -> None:
    """Configure one process on one CUDA device.

    Launch this script with plain ``python``. Using torchrun or a multi-process
    Accelerate launch is rejected to prevent duplicate checkpoint evaluation.
    """
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if world_size > 1:
        raise RuntimeError(
            "This evaluator is single-GPU only. Run it with `python script.py`, "
            "not `torchrun` or `accelerate launch --num_processes > 1`."
        )

    if torch.cuda.is_available():
        if gpu_id < 0 or gpu_id >= torch.cuda.device_count():
            raise ValueError(
                f"Invalid --gpu_id={gpu_id}; visible CUDA device count is "
                f"{torch.cuda.device_count()}."
            )
        torch.cuda.set_device(gpu_id)
        print(f"Using single GPU: cuda:{gpu_id} ({torch.cuda.get_device_name(gpu_id)})")
    else:
        print("[WARN] CUDA is unavailable; evaluation will fall back to CPU.")


def is_distributed() -> bool:
    return False


def distributed_barrier() -> None:
    return None


def get_rank() -> int:
    return 0


def get_world_size() -> int:
    return 1


def get_local_rank() -> int:
    return 0


def gather_object_from_all_ranks(obj: Any) -> List[Any]:
    return [obj]


def get_model_device(model: torch.nn.Module) -> torch.device:
    try:
        return next(model.parameters()).device
    except StopIteration:
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def clear_gpu_cache() -> None:
    if torch.cuda.is_available():
        try:
            torch.cuda.empty_cache()
        except Exception as exc:
            print(f"[WARN] torch.cuda.empty_cache failed: {repr(exc)}")


def is_fatal_eval_exception(exc: Exception) -> bool:
    msg = str(exc).lower()
    fatal_terms = ["out of memory", "hip out of memory", "cuda out of memory"]
    return any(term in msg for term in fatal_terms)


# ============================================================
# Model/checkpoint loading
# ============================================================


def safe_name_for_file(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(name)).strip("_") or "item"


def parse_checkpoint_step(checkpoint: str) -> Optional[int]:
    text = str(checkpoint)
    patterns = [r"checkpoint[-_](\d+)", r"step[-_](\d+)"]
    for pattern in patterns:
        matches = re.findall(pattern, text, flags=re.IGNORECASE)
        if matches:
            return int(matches[-1])

    checkpoint_path = Path(checkpoint)
    metadata_path = checkpoint_path / "best_checkpoint_metrics.json"
    if metadata_path.exists():
        try:
            with metadata_path.open("r", encoding="utf-8") as f:
                metadata = json.load(f)
            step = metadata.get("step")
            if step is not None:
                return int(step)
        except Exception as exc:
            print(
                f"[WARN] Could not read checkpoint step from {metadata_path}: "
                f"{repr(exc)}"
            )

    return None


def checkpoint_display_name(checkpoint: str, index: int) -> str:
    lower = str(checkpoint).strip().lower()
    if lower in {"base", "none", "model_id"}:
        return "base_model"
    path = Path(checkpoint)
    if path.exists():
        parent = path.parent.name
        name = path.name
        if name.startswith("checkpoint-") and parent:
            return safe_name_for_file(f"{parent}_{name}")
        return safe_name_for_file(name)
    return safe_name_for_file(f"checkpoint_{index}_{checkpoint}")


def prepare_processor(source: str, model_id: str, max_seconds: float, timestamp_step: float) -> AutoProcessor:
    """Load processor from checkpoint when possible, else from base model.

    Checkpoint-* directories created by Trainer often do not contain processor
    files, so falling back to MODEL_ID and re-adding timestamp tokens is expected.
    """
    source_path = Path(source)
    candidates: List[str] = []
    if source_path.exists():
        candidates.append(str(source_path))
    candidates.append(model_id)

    last_error: Optional[Exception] = None
    processor = None
    for candidate in candidates:
        try:
            processor = AutoProcessor.from_pretrained(candidate)
            print(f"Loaded processor from: {candidate}")
            break
        except Exception as exc:
            last_error = exc
            continue
    if processor is None:
        raise RuntimeError(f"Could not load processor from checkpoint or model_id. Last error: {last_error}")

    timestamp_tokens = make_timestamp_tokens(max_time=max_seconds, step=timestamp_step)
    existing_vocab = processor.tokenizer.get_vocab()
    missing_tokens = [token for token in timestamp_tokens if token not in existing_vocab]
    if missing_tokens:
        processor.tokenizer.add_special_tokens({"additional_special_tokens": timestamp_tokens})
    if processor.tokenizer.pad_token is None:
        processor.tokenizer.pad_token = processor.tokenizer.eos_token
    # Required for correct batched generation with variable-length audio prompts.
    processor.tokenizer.padding_side = "left"
    return processor


def load_model_for_checkpoint(
    checkpoint: str,
    model_id: str,
    processor: AutoProcessor,
    bf16: bool,
    gpu_id: int,
) -> torch.nn.Module:
    checkpoint_lower = str(checkpoint).strip().lower()
    checkpoint_path = Path(checkpoint)

    dtype = torch.bfloat16 if bf16 else torch.float16
    device = torch.device(f"cuda:{gpu_id}" if torch.cuda.is_available() else "cpu")

    def load_pretrained(source: str) -> torch.nn.Module:
        model = Qwen2AudioForConditionalGeneration.from_pretrained(
            source,
            torch_dtype=dtype,
            low_cpu_mem_usage=True,
        )
        if model.get_input_embeddings().weight.shape[0] != len(processor.tokenizer):
            model.resize_token_embeddings(len(processor.tokenizer))
        model.config.use_cache = True
        return model

    if checkpoint_lower in {"base", "none", "model_id"}:
        model = load_pretrained(model_id)
    elif checkpoint_path.exists() and (checkpoint_path / "adapter_config.json").exists():
        if PeftModel is None:
            raise RuntimeError("This looks like a PEFT adapter checkpoint, but `peft.PeftModel` could not be imported.")
        base_model = load_pretrained(model_id)
        model = PeftModel.from_pretrained(base_model, str(checkpoint_path), is_trainable=False)
        model.config.use_cache = True
    elif checkpoint_path.exists():
        model = load_pretrained(str(checkpoint_path))
    else:
        model = load_pretrained(str(checkpoint))

    model.to(device)
    model.eval()
    return model


# ============================================================
# Evaluation
# ============================================================


def eval_metadata_without_audio(
    dataset: AudioJsonlEvalDataset,
    index: int,
) -> Dict[str, Any]:
    try:
        sample = dataset.samples[index]
        return {
            "id": sample.get("id", str(index)),
            "dataset": sample.get("dataset", dataset.name),
            "gold_text": sample.get("gold_text", ""),
            "gold_emotions": sample.get("gold_emotions") or [],
            "gold_spans": sample.get("gold_spans") or [],
        }
    except Exception:
        return {
            "id": str(index),
            "dataset": dataset.name,
            "gold_text": "",
            "gold_emotions": [],
            "gold_spans": [],
        }


def build_prediction_record(
    index: int,
    rank: int,
    dataset_name: str,
    prompt_variant: str,
    metadata: Dict[str, Any],
    pred_text: str,
    eval_error: Optional[str],
    args: argparse.Namespace,
) -> Dict[str, Any]:
    gold_emotions = metadata.get("gold_emotions") or []
    gold_spans = metadata.get("gold_spans") or []
    pred_emotions = extract_emotions_from_text(pred_text)
    pred_spans = extract_timestamp_spans(pred_text)

    sample_metrics = evaluation_metrics_for_sample(
        gold_emotions=gold_emotions,
        gold_spans=gold_spans,
        pred_emotions=pred_emotions,
        pred_spans=pred_spans,
        frame_step=args.duration_frame_step,
        max_time=args.max_seconds,
    )

    record: Dict[str, Any] = {
        "index": index,
        "rank": rank,
        "id": metadata.get("id", str(index)),
        "dataset": metadata.get("dataset", dataset_name),
        "dataset_name": dataset_name,
        "sample_type": sample_metrics["sample_type"],
        "prompt_variant": prompt_variant,
        "gold_emotions": gold_emotions,
        "pred_emotions": pred_emotions,
        "gold_spans": gold_spans,
        # Keep model-generated spans for inspection even for emotion-only rows.
        # They are deliberately not scored when no gold timestamps exist.
        "pred_spans": pred_spans,
        "matching_policy": sample_metrics["matching_policy"],
        "prediction": pred_text,
        "gold_text": metadata.get("gold_text", ""),
    }

    if sample_metrics["sample_type"] == "emotion_only":
        record["gold_emotion"] = sample_metrics["gold_emotion"]
        record["primary_pred_emotion"] = sample_metrics["primary_pred_emotion"]
        record["emotion_accuracy"] = bool(sample_metrics["emotion_correct"])
        record["emotion_accuracy_fear_frustration_merged"] = bool(
            sample_metrics["emotion_fear_frustration_merged_correct"]
        )
        record["emotion_hit_accuracy"] = bool(sample_metrics["emotion_hit_correct"])
    else:
        record.update({
            "matched_segment_pairs": sample_metrics["matched_segment_pairs"],
            "selected_pred_segment_indices": sample_metrics[
                "selected_pred_segment_indices"
            ],
            "unmatched_pred_segment_indices": sample_metrics[
                "unmatched_pred_segment_indices"
            ],
            "total_predicted_segments": sample_metrics["total_predicted_segments"],
            "selected_predicted_segments": sample_metrics[
                "selected_predicted_segments"
            ],
            "unmatched_predicted_segments": sample_metrics[
                "unmatched_predicted_segments"
            ],
            "duration_tp": sample_metrics["duration_tp"],
            "duration_fp": sample_metrics["duration_fp"],
            "duration_fn": sample_metrics["duration_fn"],
            "duration_precision": sample_metrics["duration_precision"],
            "duration_recall": sample_metrics["duration_recall"],
            "duration_f1": sample_metrics["duration_f1"],
            "timestamp_iou_sum": sample_metrics["timestamp_iou_sum"],
            "timestamp_iou_hits_at_0.70": sample_metrics[
                "timestamp_iou_hits_at_0.70"
            ],
            "timestamp_iou_gold": sample_metrics["timestamp_iou_gold"],
            "timestamp_mean_iou": sample_metrics["timestamp_mean_iou"],
            "timestamp_iou_at_0.70": sample_metrics["timestamp_iou_at_0.70"],
            "span_metrics": sample_metrics["span_metrics"],
        })

        if sample_metrics["sample_type"] == "single_span":
            record["gold_emotion"] = sample_metrics["gold_emotion"]
            record["primary_pred_emotion"] = sample_metrics["primary_pred_emotion"]
            record["emotion_accuracy"] = bool(sample_metrics["emotion_correct"])
            record["emotion_accuracy_fear_frustration_merged"] = bool(
                sample_metrics["emotion_fear_frustration_merged_correct"]
            )
            record["emotion_hit_accuracy"] = bool(sample_metrics["emotion_hit_correct"])
        else:
            record["emotion_segment_precision"] = sample_metrics[
                "emotion_segment_precision"
            ]
            record["emotion_segment_recall"] = sample_metrics["emotion_segment_recall"]
            record["emotion_segment_f1"] = sample_metrics["emotion_segment_f1"]
            record["emotion_tp"] = sample_metrics["emotion_tp"]
            record["emotion_gold"] = sample_metrics["emotion_gold"]
            record["emotion_pred"] = sample_metrics["emotion_pred"]
            record["emotion_per_class_counts"] = sample_metrics[
                "emotion_per_class_counts"
            ]

    # Generation/load errors remain in local JSON artifacts for debugging, but
    # they are intentionally not part of the W&B headline metric set.
    if eval_error is not None:
        record["eval_error"] = eval_error

    return record

def evaluate_one_dataset_batched(
    model: torch.nn.Module,
    processor: AutoProcessor,
    prompt_builder: QwenAudioPromptBuilder,
    dataset: AudioJsonlEvalDataset,
    args: argparse.Namespace,
) -> List[Dict[str, Any]]:
    """Evaluate one dataset on one GPU using the single structured prompt."""
    records: List[Dict[str, Any]] = []
    indices = list(range(len(dataset)))
    batch_size = max(1, int(args.batch_size))
    rank = 0

    for batch_start in range(0, len(indices), batch_size):
        batch_indices = indices[batch_start : batch_start + batch_size]
        valid_items: List[Tuple[int, Dict[str, Any], Dict[str, Any], int]] = []

        for index in batch_indices:
            metadata = eval_metadata_without_audio(dataset, index)
            try:
                example = dataset[index]
                metadata = {
                    "id": example["id"],
                    "dataset": example["dataset"],
                    "gold_text": example["gold_text"],
                    "gold_emotions": example.get("gold_emotions") or [],
                    "gold_spans": example.get("gold_spans") or [],
                }
                sample_max_new_tokens = scaled_max_new_tokens_for_target(
                    base_max_new_tokens=args.max_new_tokens,
                    target_text=metadata["gold_text"],
                    cap=args.max_new_tokens_cap,
                    auto_scale=args.auto_scale_max_new_tokens_for_concat,
                    tokens_per_segment=args.gen_tokens_per_target_segment,
                )
                valid_items.append((index, example, metadata, sample_max_new_tokens))
            except Exception as exc:
                if is_fatal_eval_exception(exc):
                    raise
                eval_error = repr(exc)
                print(
                    f"[WARN] [{dataset.name}] eval index {index} failed while loading "
                    f"and will count as an empty prediction: {eval_error}"
                )
                records.append(
                    build_prediction_record(
                        index=index,
                        rank=rank,
                        dataset_name=dataset.name,
                        prompt_variant=prompt_builder.prompt_variant,
                        metadata=metadata,
                        pred_text="",
                        eval_error=eval_error,
                        args=args,
                    )
                )

        if not valid_items:
            continue

        batch_max_new_tokens = max(item[3] for item in valid_items)
        try:
            predictions = generate_predictions_batch(
                model=model,
                processor=processor,
                prompt_builder=prompt_builder,
                audios=[item[1]["audio"] for item in valid_items],
                sr=args.sr,
                max_new_tokens=batch_max_new_tokens,
            )
            if len(predictions) != len(valid_items):
                raise RuntimeError(
                    f"Batch generation returned {len(predictions)} predictions for "
                    f"{len(valid_items)} inputs."
                )

            for (index, _example, metadata, _), pred_text in zip(
                valid_items, predictions
            ):
                records.append(
                    build_prediction_record(
                        index=index,
                        rank=rank,
                        dataset_name=dataset.name,
                        prompt_variant=prompt_builder.prompt_variant,
                        metadata=metadata,
                        pred_text=pred_text,
                        eval_error=None,
                        args=args,
                    )
                )
        except Exception as batch_exc:
            print(
                f"[WARN] [{dataset.name}] batch generation failed for "
                f"{len(valid_items)} samples; falling back to sample-by-sample: "
                f"{repr(batch_exc)}"
            )
            clear_gpu_cache()

            for index, example, metadata, sample_max_new_tokens in valid_items:
                pred_text = ""
                eval_error = None
                try:
                    pred_text = generate_prediction(
                        model=model,
                        processor=processor,
                        prompt_builder=prompt_builder,
                        audio=example["audio"],
                        sr=args.sr,
                        max_new_tokens=sample_max_new_tokens,
                    )
                except Exception as exc:
                    if is_fatal_eval_exception(exc):
                        raise
                    eval_error = repr(exc)
                    print(
                        f"[WARN] [{dataset.name}] eval index {index} failed "
                        f"and will count as an empty prediction: {eval_error}"
                    )

                records.append(
                    build_prediction_record(
                        index=index,
                        rank=rank,
                        dataset_name=dataset.name,
                        prompt_variant=prompt_builder.prompt_variant,
                        metadata=metadata,
                        pred_text=pred_text,
                        eval_error=eval_error,
                        args=args,
                    )
                )

        if args.empty_cache_during_eval:
            clear_gpu_cache()

    records.sort(key=lambda item: item.get("index", -1))
    return records


def summarize_records(
    dataset_name: str,
    checkpoint_name: str,
    checkpoint_path: str,
    checkpoint_step: Optional[int],
    records: List[Dict[str, Any]],
    pred_path: Path,
    duration_frame_step: float,
    max_time: float,
    prompt_variant: str,
) -> Dict[str, Any]:
    """Aggregate per-sample counts without mixing emotion-only rows into time metrics."""
    del duration_frame_step, max_time  # Metrics are already stored per record.

    def empty_class_counts() -> Dict[str, Dict[str, int]]:
        return {
            label: {"true_positive": 0, "predicted": 0, "support": 0}
            for label in EMOTION_AUXILIARY_LABELS
        }

    def empty_single_label_bucket() -> Dict[str, Any]:
        return {
            "samples": 0,
            "emotion_correct": 0,
            "emotion_fear_frustration_merged_correct": 0,
            "emotion_hit_correct": 0,
            "emotion_per_class_counts": empty_class_counts(),
        }

    single = {
        **empty_single_label_bucket(),
        "total_predicted_segments": 0,
        "selected_predicted_segments": 0,
        "unmatched_predicted_segments": 0,
        "duration_tp": 0,
        "duration_fp": 0,
        "duration_fn": 0,
        "timestamp_iou_sum": 0.0,
        "timestamp_iou_hits_at_0.70": 0,
        "timestamp_iou_gold": 0,
        "span": {
            f"{tolerance:.2f}": {"correct": 0, "gold": 0, "pred": 0}
            for tolerance in SPAN_EVAL_TOLERANCES
        },
    }
    multi = {
        "samples": 0,
        "emotion_tp": 0,
        "emotion_gold": 0,
        "emotion_pred": 0,
        "total_predicted_segments": 0,
        "selected_predicted_segments": 0,
        "unmatched_predicted_segments": 0,
        "duration_tp": 0,
        "duration_fp": 0,
        "duration_fn": 0,
        "timestamp_iou_sum": 0.0,
        "timestamp_iou_hits_at_0.70": 0,
        "timestamp_iou_gold": 0,
        "emotion_per_class_counts": empty_class_counts(),
        "span": {
            f"{tolerance:.2f}": {"correct": 0, "gold": 0, "pred": 0}
            for tolerance in SPAN_EVAL_TOLERANCES
        },
    }
    emotion_only = empty_single_label_bucket()

    def accumulate_single_label_emotion(target: Dict[str, Any], item: Dict[str, Any]) -> None:
        target["samples"] += 1
        target["emotion_correct"] += int(item.get("emotion_accuracy", False))
        target["emotion_fear_frustration_merged_correct"] += int(
            item.get("emotion_accuracy_fear_frustration_merged", False)
        )
        target["emotion_hit_correct"] += int(item.get("emotion_hit_accuracy", False))

        gold_emotion = normalize_emotion_label(item.get("gold_emotion"))
        pred_emotion = normalize_emotion_label(item.get("primary_pred_emotion"))
        for label in (gold_emotion, pred_emotion):
            if (
                label not in {"unknown", "other"}
                and label not in target["emotion_per_class_counts"]
            ):
                target["emotion_per_class_counts"][label] = {
                    "true_positive": 0,
                    "predicted": 0,
                    "support": 0,
                }

        if gold_emotion in target["emotion_per_class_counts"]:
            target["emotion_per_class_counts"][gold_emotion]["support"] += 1
        if pred_emotion in target["emotion_per_class_counts"]:
            target["emotion_per_class_counts"][pred_emotion]["predicted"] += 1
        if (
            gold_emotion == pred_emotion
            and gold_emotion in target["emotion_per_class_counts"]
        ):
            target["emotion_per_class_counts"][gold_emotion]["true_positive"] += 1

    eval_errors = 0

    for item in records:
        if item.get("eval_error"):
            eval_errors += 1

        sample_type = item.get("sample_type")
        if sample_type == "emotion_only":
            accumulate_single_label_emotion(emotion_only, item)
            continue

        target = single if sample_type == "single_span" else multi
        target["samples"] += 1
        target["duration_tp"] += int(item.get("duration_tp", 0) or 0)
        target["duration_fp"] += int(item.get("duration_fp", 0) or 0)
        target["duration_fn"] += int(item.get("duration_fn", 0) or 0)
        target["timestamp_iou_sum"] += float(item.get("timestamp_iou_sum", 0.0) or 0.0)
        target["timestamp_iou_hits_at_0.70"] += int(
            item.get("timestamp_iou_hits_at_0.70", 0) or 0
        )
        target["timestamp_iou_gold"] += int(item.get("timestamp_iou_gold", 0) or 0)
        target["total_predicted_segments"] += int(
            item.get("total_predicted_segments", 0) or 0
        )
        target["selected_predicted_segments"] += int(
            item.get("selected_predicted_segments", 0) or 0
        )
        target["unmatched_predicted_segments"] += int(
            item.get("unmatched_predicted_segments", 0) or 0
        )

        for tolerance_key, counts in item.get("span_metrics", {}).items():
            if tolerance_key not in target["span"]:
                target["span"][tolerance_key] = {"correct": 0, "gold": 0, "pred": 0}
            target["span"][tolerance_key]["correct"] += int(counts.get("correct", 0) or 0)
            target["span"][tolerance_key]["gold"] += int(counts.get("gold", 0) or 0)
            target["span"][tolerance_key]["pred"] += int(counts.get("pred", 0) or 0)

        if sample_type == "single_span":
            # samples was already incremented above, so accumulate only emotion
            # fields here rather than using accumulate_single_label_emotion().
            single["emotion_correct"] += int(item.get("emotion_accuracy", False))
            single["emotion_fear_frustration_merged_correct"] += int(
                item.get("emotion_accuracy_fear_frustration_merged", False)
            )
            single["emotion_hit_correct"] += int(item.get("emotion_hit_accuracy", False))
            gold_emotion = normalize_emotion_label(item.get("gold_emotion"))
            pred_emotion = normalize_emotion_label(item.get("primary_pred_emotion"))
            for label in (gold_emotion, pred_emotion):
                if (
                    label not in {"unknown", "other"}
                    and label not in single["emotion_per_class_counts"]
                ):
                    single["emotion_per_class_counts"][label] = {
                        "true_positive": 0,
                        "predicted": 0,
                        "support": 0,
                    }
            if gold_emotion in single["emotion_per_class_counts"]:
                single["emotion_per_class_counts"][gold_emotion]["support"] += 1
            if pred_emotion in single["emotion_per_class_counts"]:
                single["emotion_per_class_counts"][pred_emotion]["predicted"] += 1
            if (
                gold_emotion == pred_emotion
                and gold_emotion in single["emotion_per_class_counts"]
            ):
                single["emotion_per_class_counts"][gold_emotion]["true_positive"] += 1
        else:
            multi["emotion_tp"] += int(item.get("emotion_tp", 0) or 0)
            multi["emotion_gold"] += int(item.get("emotion_gold", 0) or 0)
            multi["emotion_pred"] += int(item.get("emotion_pred", 0) or 0)
            for label, counts in item.get("emotion_per_class_counts", {}).items():
                if label not in multi["emotion_per_class_counts"]:
                    multi["emotion_per_class_counts"][label] = {
                        "true_positive": 0,
                        "predicted": 0,
                        "support": 0,
                    }
                for count_key in ("true_positive", "predicted", "support"):
                    multi["emotion_per_class_counts"][label][count_key] += int(
                        counts.get(count_key, 0) or 0
                    )

    temporal_samples = single["samples"] + multi["samples"]
    total_predicted_segments = (
        single["total_predicted_segments"] + multi["total_predicted_segments"]
    )
    selected_predicted_segments = (
        single["selected_predicted_segments"] + multi["selected_predicted_segments"]
    )
    unmatched_predicted_segments = (
        single["unmatched_predicted_segments"] + multi["unmatched_predicted_segments"]
    )
    timestamp_iou_sum = single["timestamp_iou_sum"] + multi["timestamp_iou_sum"]
    timestamp_iou_hits_at_070 = (
        single["timestamp_iou_hits_at_0.70"] + multi["timestamp_iou_hits_at_0.70"]
    )
    timestamp_iou_gold = single["timestamp_iou_gold"] + multi["timestamp_iou_gold"]

    if temporal_samples and emotion_only["samples"]:
        matching_policy = "mixed_temporal_and_emotion_only"
    elif temporal_samples:
        matching_policy = "gold_anchored_maximum_overlap"
    else:
        matching_policy = "not_applicable_emotion_only"

    summary: Dict[str, Any] = {
        "checkpoint": checkpoint_name,
        "checkpoint_path": checkpoint_path,
        "checkpoint_step": checkpoint_step,
        "prompt_variant": prompt_variant,
        "dataset": dataset_name,
        "matching_policy": matching_policy,
        "num_samples": len(records),
        "num_successful_generations": len(records) - eval_errors,
        "eval_errors": eval_errors,
        "single_span_num_samples": single["samples"],
        "multi_span_num_samples": multi["samples"],
        "emotion_only_num_samples": emotion_only["samples"],
        "temporal_num_samples": temporal_samples,
        "predictions_path": str(pred_path),
    }

    # Overall temporal summaries exclude emotion-only rows entirely.
    if temporal_samples > 0:
        summary.update({
            "total_predicted_segments": total_predicted_segments,
            "selected_predicted_segments": selected_predicted_segments,
            "unmatched_predicted_segments": unmatched_predicted_segments,
            "unmatched_prediction_rate": (
                unmatched_predicted_segments / total_predicted_segments
                if total_predicted_segments > 0
                else 0.0
            ),
            "timestamp_mean_iou": (
                timestamp_iou_sum / timestamp_iou_gold
                if timestamp_iou_gold > 0
                else 0.0
            ),
            "timestamp_iou_at_0.70": (
                timestamp_iou_hits_at_070 / timestamp_iou_gold
                if timestamp_iou_gold > 0
                else 0.0
            ),
        })

    if emotion_only["samples"] > 0:
        summary["emotion_only_emotion_accuracy"] = (
            emotion_only["emotion_correct"] / emotion_only["samples"]
        )
        summary["emotion_only_emotion_accuracy_fear_frustration_merged"] = (
            emotion_only["emotion_fear_frustration_merged_correct"]
            / emotion_only["samples"]
        )
        summary["emotion_only_emotion_fear_frustration_merged_correct"] = emotion_only[
            "emotion_fear_frustration_merged_correct"
        ]
        summary["emotion_only_emotion_hit_accuracy"] = (
            emotion_only["emotion_hit_correct"] / emotion_only["samples"]
        )
        summary["emotion_only_emotion_per_class_counts"] = emotion_only[
            "emotion_per_class_counts"
        ]
        emotion_only_f1 = emotion_f1_averages_from_class_counts(
            emotion_only["emotion_per_class_counts"]
        )
        summary["emotion_only_emotion_macro_f1"] = emotion_only_f1["macro_f1"]
        summary["emotion_only_emotion_weighted_f1"] = emotion_only_f1["weighted_f1"]

    if single["samples"] > 0:
        summary["single_span_total_predicted_segments"] = single[
            "total_predicted_segments"
        ]
        summary["single_span_selected_predicted_segments"] = single[
            "selected_predicted_segments"
        ]
        summary["single_span_unmatched_predicted_segments"] = single[
            "unmatched_predicted_segments"
        ]
        summary["single_span_unmatched_prediction_rate"] = (
            single["unmatched_predicted_segments"] / single["total_predicted_segments"]
            if single["total_predicted_segments"] > 0
            else 0.0
        )
        summary["single_span_emotion_accuracy"] = (
            single["emotion_correct"] / single["samples"]
        )
        summary["single_span_emotion_accuracy_fear_frustration_merged"] = (
            single["emotion_fear_frustration_merged_correct"] / single["samples"]
        )
        summary["single_span_emotion_fear_frustration_merged_correct"] = single[
            "emotion_fear_frustration_merged_correct"
        ]
        summary["single_span_emotion_hit_accuracy"] = (
            single["emotion_hit_correct"] / single["samples"]
        )
        summary["single_span_emotion_per_class_counts"] = single[
            "emotion_per_class_counts"
        ]
        single_emotion_f1 = emotion_f1_averages_from_class_counts(
            single["emotion_per_class_counts"]
        )
        summary["single_span_emotion_macro_f1"] = single_emotion_f1["macro_f1"]
        summary["single_span_emotion_weighted_f1"] = single_emotion_f1[
            "weighted_f1"
        ]

        precision, recall, f1 = precision_recall_f1_from_counts(
            single["duration_tp"], single["duration_fp"], single["duration_fn"]
        )
        summary["single_span_duration_precision"] = precision
        summary["single_span_duration_recall"] = recall
        summary["single_span_duration_f1"] = f1
        summary["single_span_timestamp_mean_iou"] = (
            single["timestamp_iou_sum"] / single["timestamp_iou_gold"]
            if single["timestamp_iou_gold"] > 0
            else 0.0
        )
        summary["single_span_timestamp_iou_at_0.70"] = (
            single["timestamp_iou_hits_at_0.70"] / single["timestamp_iou_gold"]
            if single["timestamp_iou_gold"] > 0
            else 0.0
        )

        for tolerance_key, counts in single["span"].items():
            precision, recall, f1 = precision_recall_f1_from_counts(
                counts["correct"],
                counts["pred"] - counts["correct"],
                counts["gold"] - counts["correct"],
            )
            summary[f"single_span_span_precision_at_{tolerance_key}"] = precision
            summary[f"single_span_span_recall_at_{tolerance_key}"] = recall
            summary[f"single_span_span_f1_at_{tolerance_key}"] = f1

    if multi["samples"] > 0:
        summary["multi_span_total_predicted_segments"] = multi[
            "total_predicted_segments"
        ]
        summary["multi_span_selected_predicted_segments"] = multi[
            "selected_predicted_segments"
        ]
        summary["multi_span_unmatched_predicted_segments"] = multi[
            "unmatched_predicted_segments"
        ]
        summary["multi_span_unmatched_prediction_rate"] = (
            multi["unmatched_predicted_segments"] / multi["total_predicted_segments"]
            if multi["total_predicted_segments"] > 0
            else 0.0
        )
        precision, recall, f1 = precision_recall_f1_from_counts(
            multi["emotion_tp"],
            multi["emotion_pred"] - multi["emotion_tp"],
            multi["emotion_gold"] - multi["emotion_tp"],
        )
        summary["multi_span_emotion_segment_precision"] = precision
        summary["multi_span_emotion_segment_recall"] = recall
        summary["multi_span_emotion_segment_f1"] = f1
        summary["multi_span_emotion_per_class_counts"] = multi[
            "emotion_per_class_counts"
        ]
        multi_emotion_f1 = emotion_f1_averages_from_class_counts(
            multi["emotion_per_class_counts"]
        )
        summary["multi_span_emotion_macro_f1"] = multi_emotion_f1["macro_f1"]
        summary["multi_span_emotion_weighted_f1"] = multi_emotion_f1["weighted_f1"]

        precision, recall, f1 = precision_recall_f1_from_counts(
            multi["duration_tp"], multi["duration_fp"], multi["duration_fn"]
        )
        summary["multi_span_duration_precision"] = precision
        summary["multi_span_duration_recall"] = recall
        summary["multi_span_duration_f1"] = f1
        summary["multi_span_timestamp_mean_iou"] = (
            multi["timestamp_iou_sum"] / multi["timestamp_iou_gold"]
            if multi["timestamp_iou_gold"] > 0
            else 0.0
        )
        summary["multi_span_timestamp_iou_at_0.70"] = (
            multi["timestamp_iou_hits_at_0.70"] / multi["timestamp_iou_gold"]
            if multi["timestamp_iou_gold"] > 0
            else 0.0
        )

        for tolerance_key, counts in multi["span"].items():
            precision, recall, f1 = precision_recall_f1_from_counts(
                counts["correct"],
                counts["pred"] - counts["correct"],
                counts["gold"] - counts["correct"],
            )
            summary[f"multi_span_span_precision_at_{tolerance_key}"] = precision
            summary[f"multi_span_span_recall_at_{tolerance_key}"] = recall
            summary[f"multi_span_span_f1_at_{tolerance_key}"] = f1

    return summary

def aggregate_single_span_emotion_classification(
    all_summaries,
    step,
    scope_name,
):
    """Pool single-label emotion counts across timestamped and label-only data.

    This aggregate includes both ``single_span`` examples and ``emotion_only``
    examples. Multi-span segment classification remains separate.
    """
    totals = {
        label: {
            "true_positive": 0,
            "predicted": 0,
            "support": 0,
        }
        for label in EMOTION_AUXILIARY_LABELS
    }
    contributing_datasets = 0
    fear_frustration_merged_correct = 0

    for summary in all_summaries:
        has_single_label = (
            int(summary.get("single_span_num_samples", 0) or 0) > 0
            or int(summary.get("emotion_only_num_samples", 0) or 0) > 0
        )
        if has_single_label:
            contributing_datasets += 1

        fear_frustration_merged_correct += int(
            summary.get("single_span_emotion_fear_frustration_merged_correct", 0) or 0
        )
        fear_frustration_merged_correct += int(
            summary.get("emotion_only_emotion_fear_frustration_merged_correct", 0) or 0
        )

        for count_key in (
            "single_span_emotion_per_class_counts",
            "emotion_only_emotion_per_class_counts",
        ):
            dataset_counts = summary.get(count_key, {})
            for label, counts in dataset_counts.items():
                if label not in totals:
                    totals[label] = {
                        "true_positive": 0,
                        "predicted": 0,
                        "support": 0,
                    }
                totals[label]["true_positive"] += int(
                    counts.get("true_positive", 0) or 0
                )
                totals[label]["predicted"] += int(
                    counts.get("predicted", 0) or 0
                )
                totals[label]["support"] += int(
                    counts.get("support", 0) or 0
                )

    per_emotion = {}
    observed_precisions = []
    observed_recalls = []
    observed_f1_values = []
    weighted_f1_sum = 0.0
    total_true_positive = 0
    total_support = 0

    output_labels = sorted(
        label
        for label, counts in totals.items()
        if label in EMOTION_AUXILIARY_LABELS or counts["support"] > 0
    )

    for label in output_labels:
        true_positive = totals[label]["true_positive"]
        predicted = totals[label]["predicted"]
        support = totals[label]["support"]
        false_positive = max(0, predicted - true_positive)
        false_negative = max(0, support - true_positive)

        precision = true_positive / predicted if predicted > 0 else 0.0
        recall = true_positive / support if support > 0 else 0.0
        _, _, f1 = precision_recall_f1_from_counts(
            true_positive,
            false_positive,
            false_negative,
        )

        per_emotion[label] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": support,
            "true_positive": true_positive,
            "false_positive": false_positive,
            "false_negative": false_negative,
            "predicted": predicted,
        }

        if support > 0:
            observed_precisions.append(precision)
            observed_recalls.append(recall)
            observed_f1_values.append(f1)
            weighted_f1_sum += support * f1
            total_true_positive += true_positive
            total_support += support

    return {
        "scope": scope_name,
        "step": int(step),
        "num_contributing_datasets": contributing_datasets,
        "total_support": total_support,
        "accuracy": total_true_positive / total_support if total_support > 0 else 0.0,
        "fear_frustration_merged_accuracy": (
            fear_frustration_merged_correct / total_support
            if total_support > 0
            else 0.0
        ),
        "macro_precision": (
            sum(observed_precisions) / len(observed_precisions)
            if observed_precisions
            else 0.0
        ),
        "macro_recall": (
            sum(observed_recalls) / len(observed_recalls)
            if observed_recalls
            else 0.0
        ),
        "macro_f1": (
            sum(observed_f1_values) / len(observed_f1_values)
            if observed_f1_values
            else 0.0
        ),
        "weighted_f1": (
            weighted_f1_sum / total_support
            if total_support > 0
            else 0.0
        ),
        "per_emotion": per_emotion,
    }

def evaluate_checkpoint(
    checkpoint: str,
    checkpoint_index: int,
    datasets: List[AudioJsonlEvalDataset],
    args: argparse.Namespace,
) -> List[Dict[str, Any]]:
    rank = get_rank()
    world_size = get_world_size()
    ckpt_name = checkpoint_display_name(checkpoint, checkpoint_index)
    ckpt_step = parse_checkpoint_step(checkpoint)

    if rank == 0:
        print("\n" + "=" * 100)
        print(f"Evaluating checkpoint {checkpoint_index + 1}: {checkpoint}")
        print(f"checkpoint_name={ckpt_name}; checkpoint_step={ckpt_step}; world_size={world_size}")
        print("=" * 100)

    processor = prepare_processor(checkpoint, args.model_id, args.max_seconds, args.timestamp_step)
    model = load_model_for_checkpoint(
        checkpoint=checkpoint,
        model_id=args.model_id,
        processor=processor,
        bf16=args.bf16,
        gpu_id=args.gpu_id,
    )
    prompt_builder = QwenAudioPromptBuilder(
        processor=processor,
        system_prompt=args.system_prompt,
        user_prompt=args.user_prompt,
    )
    if rank == 0:
        print(f"Prompt variant: {prompt_builder.prompt_variant}")

    ckpt_out_dir = Path(args.output_dir) / ckpt_name
    pred_dir = ckpt_out_dir / "predictions"
    summary_dir = ckpt_out_dir / "summaries"
    if rank == 0:
        pred_dir.mkdir(parents=True, exist_ok=True)
        summary_dir.mkdir(parents=True, exist_ok=True)

    distributed_barrier()

    all_summaries: List[Dict[str, Any]] = []

    for dataset in datasets:
        if rank == 0:
            print("\n" + "#" * 80)
            print(f"Evaluating dataset: {dataset.name} ({len(dataset)} loaded samples)")
            print("#" * 80)

        records = evaluate_one_dataset_batched(
            model=model,
            processor=processor,
            prompt_builder=prompt_builder,
            dataset=dataset,
            args=args,
        )
        records.sort(key=lambda item: item.get("index", -1))

        safe_dataset = safe_name_for_file(dataset.name)
        pred_path = pred_dir / f"{safe_dataset}.jsonl"
        with pred_path.open("w", encoding="utf-8") as f:
            for item in records:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")

        printed = 0
        for item in records:
            if printed >= args.print_first:
                break
            if item.get("eval_error"):
                continue
            print("\n" + "-" * 80)
            print(f"[{dataset.name}] sample {item['index']}: {item['id']} (rank {item['rank']})")
            print("SAMPLE TYPE:", item.get("sample_type"))
            print("PROMPT VARIANT:", item.get("prompt_variant"))
            print("GOLD EMOTIONS:", item.get("gold_emotions"))
            print("PRED EMOTIONS:", item.get("pred_emotions"))

            if item.get("sample_type") in {"single_span", "emotion_only"}:
                print("EMOTION ACCURACY:", item.get("emotion_accuracy"))
                print(
                    "EMOTION ACCURACY (FEAR=FRUSTRATION):",
                    item.get("emotion_accuracy_fear_frustration_merged"),
                )
                print("EMOTION HIT ACCURACY:", item.get("emotion_hit_accuracy"))
            else:
                print("EMOTION SEGMENT PRECISION:", item.get("emotion_segment_precision"))
                print("EMOTION SEGMENT RECALL:", item.get("emotion_segment_recall"))
                print("EMOTION SEGMENT F1:", item.get("emotion_segment_f1"))

            if item.get("sample_type") != "emotion_only":
                print(
                    "DURATION P/R/F1:",
                    item.get("duration_precision"),
                    item.get("duration_recall"),
                    item.get("duration_f1"),
                )
                print("TIMESTAMP MEAN IOU:", item.get("timestamp_mean_iou"))
                print("TIMESTAMP IOU@0.70:", item.get("timestamp_iou_at_0.70"))
                print("SPAN METRICS:", item.get("span_metrics"))
                print("GOLD SPANS:", item.get("gold_spans"))
                print("PRED SPANS:", item.get("pred_spans"))
                print("MATCHED SEGMENT PAIRS:", item.get("matched_segment_pairs"))
                print(
                    "SELECTED/UNMATCHED PREDICTED SEGMENTS:",
                    item.get("selected_pred_segment_indices"),
                    item.get("unmatched_pred_segment_indices"),
                )
            else:
                print("PRED SPANS (not scored):", item.get("pred_spans"))

            print("PRED TEXT:", item.get("prediction"))
            print("GOLD TEXT:", item.get("gold_text"))
            printed += 1

        summary = summarize_records(
            dataset_name=dataset.name,
            checkpoint_name=ckpt_name,
            checkpoint_path=str(checkpoint),
            checkpoint_step=ckpt_step,
            records=records,
            pred_path=pred_path,
            duration_frame_step=args.duration_frame_step,
            max_time=args.max_seconds,
            prompt_variant=prompt_builder.prompt_variant,
        )
        summary_path = summary_dir / f"{safe_dataset}_summary.json"
        with summary_path.open("w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)

        print("\nSUMMARY")
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        concise_keys = (
            "num_samples",
            "emotion_only_num_samples",
            "emotion_only_emotion_accuracy",
            "emotion_only_emotion_accuracy_fear_frustration_merged",
            "emotion_only_emotion_macro_f1",
            "emotion_only_emotion_weighted_f1",
            "timestamp_mean_iou",
            "timestamp_iou_at_0.70",
            "single_span_emotion_accuracy",
            "single_span_emotion_accuracy_fear_frustration_merged",
            "single_span_emotion_macro_f1",
            "single_span_emotion_weighted_f1",
            "single_span_duration_f1",
            "single_span_span_f1_at_0.25",
            "single_span_span_f1_at_0.50",
            "multi_span_emotion_segment_f1",
            "multi_span_emotion_macro_f1",
            "multi_span_emotion_weighted_f1",
            "multi_span_duration_f1",
            "multi_span_span_f1_at_0.25",
            "multi_span_span_f1_at_0.50",
        )
        concise_summary = {key: summary[key] for key in concise_keys if key in summary}
        print(
            f"[eval-summary] {dataset.name}: "
            + json.dumps(concise_summary, ensure_ascii=False)
        )
        all_summaries.append(summary)

    if rank == 0:
        all_path = summary_dir / "all_datasets_summary.json"
        with all_path.open("w", encoding="utf-8") as f:
            json.dump(all_summaries, f, indent=2, ensure_ascii=False)

        pooled_single_label_emotion = aggregate_single_span_emotion_classification(
            all_summaries=all_summaries,
            step=ckpt_step if ckpt_step is not None else checkpoint_index,
            scope_name=args.aggregate_log_prefix,
        )
        pooled_single_label_emotion.update({
            "checkpoint": ckpt_name,
            "checkpoint_path": str(checkpoint),
            "checkpoint_step": ckpt_step,
        })
        pooled_path = summary_dir / "single_label_emotion_per_class.json"
        pooled_single_label_emotion["summary_path"] = str(pooled_path)
        with pooled_path.open("w", encoding="utf-8") as f:
            json.dump(pooled_single_label_emotion, f, indent=2, ensure_ascii=False)

        print(
            "[pooled-single-label] "
            f"{args.aggregate_log_prefix}: "
            + json.dumps(
                {
                    "accuracy": pooled_single_label_emotion["accuracy"],
                    "macro_precision": pooled_single_label_emotion["macro_precision"],
                    "macro_recall": pooled_single_label_emotion["macro_recall"],
                    "macro_f1": pooled_single_label_emotion["macro_f1"],
                    "weighted_f1": pooled_single_label_emotion["weighted_f1"],
                    "fear_frustration_merged_accuracy": pooled_single_label_emotion[
                        "fear_frustration_merged_accuracy"
                    ],
                    "total_support": pooled_single_label_emotion["total_support"],
                },
                ensure_ascii=False,
            )
        )

    del model
    clear_gpu_cache()
    distributed_barrier()
    return all_summaries

# ============================================================
# W&B logging
# ============================================================


def init_wandb_run(args: argparse.Namespace):
    """Create one shared W&B run for the entire checkpoint sweep."""
    if get_rank() != 0 or not args.wandb:
        return None
    try:
        import wandb
    except Exception as exc:
        print(f"[WARN] wandb import failed; continuing without W&B: {repr(exc)}")
        return None

    run = wandb.init(
        project=args.wandb_project,
        entity=args.wandb_entity,
        group=args.wandb_group,
        name=args.wandb_run_name,
        job_type="checkpoint_eval_sweep",
        config={
            "model_id": args.model_id,
            "eval_config": args.eval_config,
            "max_samples_per_dataset": args.max_samples_per_dataset,
            "max_new_tokens": args.max_new_tokens,
            "max_new_tokens_cap": args.max_new_tokens_cap,
            "duration_frame_step": args.duration_frame_step,
            "span_tolerance_025": SPAN_TOLERANCE_025,
            "span_tolerance_050": SPAN_TOLERANCE_050,
            "span_tolerance_max_fraction": SPAN_TOLERANCE_MAX_FRACTION,
            "span_tolerance_min_sec": SPAN_TOLERANCE_MIN_SEC,
            "timestamp_iou_threshold": TIMESTAMP_IOU_THRESHOLD,
            "aggregate_log_prefix": args.aggregate_log_prefix,
            "log_per_emotion_metrics": args.log_per_emotion_metrics,
            "sr": args.sr,
            "max_seconds": args.max_seconds,
            "timestamp_step": args.timestamp_step,
            "bf16": args.bf16,
            "batch_size": args.batch_size,
            "gpu_id": args.gpu_id,
            "system_prompt": args.system_prompt,
            "user_prompt": args.user_prompt,
        },
    )

    # Keep W&B's internal _step monotonic while exposing the actual training
    # checkpoint step as the x-axis for every dataset metric.
    run.define_metric("checkpoint/train_step")
    run.define_metric("*", step_metric="checkpoint/train_step")
    return run


def log_summaries_to_wandb(
    wandb_run: Any,
    summaries: List[Dict[str, Any]],
    checkpoint: str,
    checkpoint_index: int,
    aggregate_log_prefix: str = "all_single_span_eval",
    log_per_emotion_metrics: bool = True,
) -> None:
    if get_rank() != 0 or wandb_run is None:
        return

    checkpoint_step = parse_checkpoint_step(checkpoint)
    train_step = checkpoint_step if checkpoint_step is not None else checkpoint_index

    log_data: Dict[str, Any] = {
        "checkpoint/index": checkpoint_index,
        "checkpoint/train_step": train_step,
    }

    # Keep W&B focused on headline task metrics. Generation error counters and
    # low-level diagnostics remain available in the local prediction/summary JSON.
    metric_keys = [
        "emotion_only_emotion_accuracy",
        "emotion_only_emotion_accuracy_fear_frustration_merged",
        "emotion_only_emotion_hit_accuracy",
        "emotion_only_emotion_macro_f1",
        "emotion_only_emotion_weighted_f1",
        "timestamp_mean_iou",
        "timestamp_iou_at_0.70",
        "single_span_emotion_accuracy",
        "single_span_emotion_accuracy_fear_frustration_merged",
        "single_span_emotion_hit_accuracy",
        "single_span_emotion_macro_f1",
        "single_span_emotion_weighted_f1",
        "single_span_duration_f1",
        "single_span_span_f1_at_0.25",
        "single_span_span_f1_at_0.50",
        "multi_span_emotion_segment_f1",
        "multi_span_emotion_macro_f1",
        "multi_span_emotion_weighted_f1",
        "multi_span_duration_f1",
        "multi_span_span_f1_at_0.25",
        "multi_span_span_f1_at_0.50",
    ]

    for summary in summaries:
        prefix = summary["dataset"]
        for key in metric_keys:
            value = summary.get(key)
            if value is not None:
                log_data[f"{prefix}/{key}"] = value

        # Sample counts are useful dashboard context without cluttering it with
        # generation/error diagnostics.
        log_data[f"{prefix}/num_samples"] = summary.get("num_samples", 0)
        log_data[f"{prefix}/single_span_num_samples"] = summary.get(
            "single_span_num_samples", 0
        )
        log_data[f"{prefix}/multi_span_num_samples"] = summary.get(
            "multi_span_num_samples", 0
        )
        log_data[f"{prefix}/emotion_only_num_samples"] = summary.get(
            "emotion_only_num_samples", 0
        )

    pooled = aggregate_single_span_emotion_classification(
        all_summaries=summaries,
        step=train_step,
        scope_name=aggregate_log_prefix,
    )
    pooled_prefix = safe_name_for_file(aggregate_log_prefix)
    log_data[f"{pooled_prefix}/emotion/accuracy"] = pooled["accuracy"]
    log_data[f"{pooled_prefix}/emotion/macro_precision"] = pooled["macro_precision"]
    log_data[f"{pooled_prefix}/emotion/macro_recall"] = pooled["macro_recall"]
    log_data[f"{pooled_prefix}/emotion/macro_f1"] = pooled["macro_f1"]
    log_data[f"{pooled_prefix}/emotion/weighted_f1"] = pooled["weighted_f1"]
    log_data[
        f"{pooled_prefix}/emotion/fear_frustration_merged_accuracy"
    ] = pooled["fear_frustration_merged_accuracy"]
    log_data[f"{pooled_prefix}/emotion/total_support"] = pooled["total_support"]

    if log_per_emotion_metrics:
        for label, class_metrics in pooled["per_emotion"].items():
            label_key = safe_name_for_file(label)
            class_prefix = f"{pooled_prefix}/emotion/{label_key}"
            log_data[f"{class_prefix}/precision"] = class_metrics["precision"]
            log_data[f"{class_prefix}/recall"] = class_metrics["recall"]
            log_data[f"{class_prefix}/support"] = class_metrics["support"]

    wandb_run.log(log_data)


# ============================================================
# CLI
# ============================================================


def parse_checkpoint_list(values: Optional[List[str]]) -> List[str]:
    if values:
        out: List[str] = []
        for value in values:
            out.extend([part.strip() for part in value.split(",") if part.strip()])
        return out
    env_value = os.environ.get("CHECKPOINTS", "")
    return [part.strip() for part in env_value.split(",") if part.strip()]


def build_arg_parser() -> argparse.ArgumentParser:
    work = Path(os.environ.get("WORK", ".")).expanduser()
    parser = argparse.ArgumentParser(description="Standalone Qwen2-Audio JSONL checkpoint evaluation.")
    parser.add_argument("--model_id", default=os.environ.get("MODEL_ID", "Qwen/Qwen2-Audio-7B-Instruct"))
    parser.add_argument("--checkpoints", nargs="*", default=None, help="Checkpoint/adapter dirs, HF model ids, or 'base'. Can also use CHECKPOINTS env comma-list.")
    parser.add_argument("--eval_config", default=os.environ.get("EVAL_CONFIG", str(work / "code" / "emote" / "eval_datasets.json")))
    parser.add_argument("--output_dir", default=os.environ.get("EVAL_OUTPUT_DIR", str(work / "checkpoint_eval_outputs")))
    parser.add_argument("--cache_eval_audio_dir", default=os.environ.get("CACHE_EVAL_AUDIO_DIR", str(work / "cached_eval_audio")))
    parser.add_argument("--gpu_id", type=int, default=env_int("GPU_ID", 0), help="Single visible CUDA device index. With CUDA_VISIBLE_DEVICES set, this is usually 0.")

    parser.add_argument("--sr", type=int, default=env_int("SR", 16000))
    parser.add_argument("--max_seconds", type=float, default=env_float("MAX_SECONDS", 30.0))
    parser.add_argument("--timestamp_step", type=float, default=env_float("TIMESTAMP_STEP", 0.25))
    parser.add_argument("--duration_frame_step", type=float, default=env_float("DURATION_FRAME_STEP", 0.25))
    parser.add_argument("--max_samples_per_dataset", type=int, default=env_optional_int("EVAL_MAX_SAMPLES_PER_DATASET", None))
    parser.add_argument("--batch_size", type=int, default=env_int("EVAL_BATCH_SIZE", 6), help="Number of audio samples generated together on the single GPU.")
    # max_samples_per_dataset = None
    parser.add_argument("--skip_bad_eval_samples", action=argparse.BooleanOptionalAction, default=env_bool("SKIP_BAD_EVAL_SAMPLES", True))

    parser.add_argument("--max_new_tokens", type=int, default=env_int("EVAL_MAX_NEW_TOKENS", 120))
    parser.add_argument("--max_new_tokens_cap", type=int, default=env_int("EVAL_MAX_NEW_TOKENS_CAP", 512))
    parser.add_argument("--auto_scale_max_new_tokens_for_concat", action=argparse.BooleanOptionalAction, default=env_bool("AUTO_SCALE_MAX_NEW_TOKENS_FOR_CONCAT", True))
    parser.add_argument("--gen_tokens_per_target_segment", type=int, default=env_int("GEN_TOKENS_PER_TARGET_SEGMENT", 90))
    parser.add_argument("--print_first", type=int, default=env_int("EVAL_PRINT_FIRST", 3))
    parser.add_argument("--empty_cache_during_eval", action=argparse.BooleanOptionalAction, default=env_bool("EMPTY_CACHE_DURING_EVAL", True))


    parser.add_argument("--bf16", action=argparse.BooleanOptionalAction, default=env_bool("BF16", True))


    parser.add_argument(
        "--system_prompt",
        default=os.environ.get("SYSTEM_PROMPT", DEFAULT_SYSTEM_PROMPT),
    )
    parser.add_argument(
        "--user_prompt",
        default=os.environ.get("USER_PROMPT", DEFAULT_USER_PROMPT),
    )

    parser.add_argument("--wandb", action=argparse.BooleanOptionalAction, default=env_bool("WANDB", True))
    parser.add_argument("--wandb_project", default=os.environ.get("WANDB_PROJECT", "qwen2_audio_sft_lumi"))
    parser.add_argument("--wandb_entity", default=os.environ.get("WANDB_ENTITY"))
    parser.add_argument("--wandb_group", default=os.environ.get("WANDB_GROUP", "checkpoint_eval"))
    parser.add_argument("--wandb_run_name", default=os.environ.get("WANDB_RUN_NAME", "checkpoint_eval"))
    parser.add_argument(
        "--aggregate_log_prefix",
        default=os.environ.get("EVAL_AGGREGATE_LOG_PREFIX", "all_single_span_eval"),
        help="Prefix for pooled single-label emotion metrics (single-span + emotion-only).",
    )
    parser.add_argument(
        "--log_per_emotion_metrics",
        action=argparse.BooleanOptionalAction,
        default=env_bool("LOG_PER_EMOTION_METRICS", True),
        help="Log pooled per-emotion precision/recall/support to W&B.",
    )
    return parser


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()
    if args.batch_size < 1:
        raise SystemExit("--batch_size must be at least 1")
    setup_single_gpu(args.gpu_id)

    default_checkpoints = [
"/scratch/project_465002706/abdelram/checkpoints/Emo-Chrono-lora-emov_new-proj_ordered-overlap-0.4mask-cont-cont/checkpoint-12000",
"/scratch/project_465002706/abdelram/checkpoints/Emo-Chrono-lora-emov_new-proj_ordered-overlap-0.4mask-warm5-single10-cont-cont/checkpoint-11000",
"/scratch/project_465002706/abdelram/checkpoints/Emo-Chrono-lora-emov_new-proj_ordered-overlap-0.4mask-warm10-cont-cont/checkpoint-11000",
"/scratch/project_465002706/abdelram/checkpoints/Emo-Chrono-lora-emov_new-proj_ordered-overlap-deafult-final-cont-cont/checkpoint-12000",
  ]
    checkpoints = parse_checkpoint_list(args.checkpoints) or default_checkpoints
    if not checkpoints:
        raise SystemExit("No checkpoints provided. Pass --checkpoints ... or set CHECKPOINTS=/path/ckpt1,/path/ckpt2")

    rank = get_rank()
    if rank == 0:
        Path(args.output_dir).mkdir(parents=True, exist_ok=True)
        Path(args.cache_eval_audio_dir).mkdir(parents=True, exist_ok=True)
        print("=" * 100)
        print("Standalone checkpoint evaluation")
        print(f"SCRIPT_VERSION: {SCRIPT_VERSION}")
        print("=" * 100)
        print(f"MODEL_ID: {args.model_id}")
        print(f"GPU_ID: {args.gpu_id}")
        print(f"CHECKPOINTS: {checkpoints}")
        print(f"EVAL_CONFIG: {args.eval_config}")
        print(f"OUTPUT_DIR: {args.output_dir}")
        print(f"CACHE_EVAL_AUDIO_DIR: {args.cache_eval_audio_dir}")
        print(f"MAX_SAMPLES_PER_DATASET: {args.max_samples_per_dataset}")
        print(f"BATCH_SIZE: {args.batch_size}")
        print("PROMPT: structured speech + timestamp + tone + emotion")
        print(f"WANDB: {args.wandb}; project={args.wandb_project}; group={args.wandb_group}")
        print(f"AGGREGATE_LOG_PREFIX: {args.aggregate_log_prefix}; LOG_PER_EMOTION_METRICS: {args.log_per_emotion_metrics}")
        print(f"torch.cuda.is_available(): {torch.cuda.is_available()}")
        print(f"torch.cuda.device_count(): {torch.cuda.device_count()}")
        print(f"rank/world_size: {rank}/{get_world_size()}")
        print("=" * 100)

    datasets = load_eval_datasets(
        config_path=args.eval_config,
        sr=args.sr,
        max_seconds=args.max_seconds,
        timestamp_step=args.timestamp_step,
        cache_dir=args.cache_eval_audio_dir,
        max_samples_per_dataset=args.max_samples_per_dataset,
        skip_bad_samples=args.skip_bad_eval_samples,
    )
    if not datasets:
        raise SystemExit("No valid eval datasets were loaded.")

    all_checkpoint_summaries: Dict[str, List[Dict[str, Any]]] = {}
    wandb_run = init_wandb_run(args)

    for checkpoint_index, checkpoint in enumerate(checkpoints):
        summaries = evaluate_checkpoint(checkpoint, checkpoint_index, datasets, args)
        if rank == 0:
            log_summaries_to_wandb(
                wandb_run,
                summaries,
                checkpoint,
                checkpoint_index,
                aggregate_log_prefix=args.aggregate_log_prefix,
                log_per_emotion_metrics=args.log_per_emotion_metrics,
            )
            all_checkpoint_summaries[
                checkpoint_display_name(checkpoint, checkpoint_index)
            ] = summaries

    if rank == 0 and wandb_run is not None:
        wandb_run.finish()

    if rank == 0:
        aggregate_path = Path(args.output_dir) / "all_checkpoint_summaries.json"
        with aggregate_path.open("w", encoding="utf-8") as f:
            json.dump(all_checkpoint_summaries, f, indent=2, ensure_ascii=False)
        print(f"\nSaved aggregate checkpoint summaries to: {aggregate_path}")

    distributed_barrier()


if __name__ == "__main__":
    main()
