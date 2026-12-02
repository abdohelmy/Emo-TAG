"""Annotations for audio emotion training."""

import math
import re
from collections import defaultdict
import numpy as np
from emote.metrics import clean_span, precision_recall_f1_from_counts, span_overlap_and_iou
from .config import (
    AUTO_SCALE_MAX_NEW_TOKENS_FOR_CONCAT,
    EMOTION_MAP,
    GEN_TOKENS_PER_TARGET_SEGMENT,
    SPAN_EVAL_TOLERANCES,
    SPAN_TOLERANCE_MAX_FRACTION,
    SPAN_TOLERANCE_MIN_SEC,
    TARGET_MODE,
    TARGET_TEXT_FIELD,
    TIMESTAMP_IOU_THRESHOLD,
)

def normalize_emotion_label(label):
    if label is None:
        return "unknown"

    key = str(label).strip().lower()
    key = key.strip(".")
    return EMOTION_MAP.get(key, key)

def extract_emotions_from_text(text):
    """Return all [emotion] labels in order.

    This is important for concatenated utterances, where a single target can
    contain multiple ordered affective events:
        [speech] ..., [tone] ..., [emotion] neutral.
        [speech] ..., [tone] ..., [emotion] anger.
    """
    if not text:
        return []

    matches = re.findall(
        r"\[emotion\]\s*([A-Za-z0-9_+-]+)",
        text,
        flags=re.IGNORECASE,
    )

    return [normalize_emotion_label(m) for m in matches]

def extract_emotion_from_text(text):
    """Backward-compatible single-label helper: return the last emotion."""
    emotions = extract_emotions_from_text(text)
    if not emotions:
        return "unknown"
    return emotions[-1]


def normalize_sentiment_label(label):
    if label is None:
        return None
    value = str(label).strip().lower().strip(".,")
    return value or None

def extract_sentiments_from_text(text):
    """Return all [sentiment] labels in target order."""
    if not text:
        return []

    matches = re.findall(
        r"\[sentiment\]\s*([A-Za-z0-9_+-]+)",
        text,
        flags=re.IGNORECASE,
    )
    return [
        sentiment
        for sentiment in (normalize_sentiment_label(match) for match in matches)
        if sentiment is not None
    ]

def find_sentiment_label_char_spans(text):
    """Return character spans for every sentiment label in target order."""
    if not text:
        return []

    matches = re.finditer(
        r"\[sentiment\]\s*([A-Za-z0-9_+-]+)",
        text,
        flags=re.IGNORECASE,
    )
    return [match.span(1) for match in matches]

def find_emotion_label_char_spans(text):
    """Return character spans for every emotion label in target order.

    This handles single and concatenated targets, e.g. one, two, three, or four
    spans/segments. Each returned span covers only the label text after an
    [emotion] marker, not the marker itself.
    """
    if not text:
        return []

    matches = re.finditer(
        r"\[emotion\]\s*([A-Za-z0-9_+-]+)",
        text,
        flags=re.IGNORECASE,
    )
    return [m.span(1) for m in matches]

def _trim_char_span(text, start, end, strip_chars=" \t\r\n,"):
    """Trim delimiters while preserving absolute character offsets."""
    while start < end and text[start] in strip_chars:
        start += 1
    while end > start and text[end - 1] in strip_chars:
        end -= 1
    return start, end

def find_speech_token_char_spans(text):
    """Return transcript-only spans from each structured [speech] section."""
    if not text:
        return []

    spans = []
    section_pattern = re.compile(
        r"\[speech\](.*?)(?=(?:\s*\[speech\])|\Z)",
        flags=re.IGNORECASE | re.DOTALL,
    )

    for section_match in section_pattern.finditer(text):
        section_start, section_end = section_match.span(1)
        section_text = text[section_start:section_end]
        quoted = re.search(r'"([^"]*)"', section_text, flags=re.DOTALL)

        if quoted is not None:
            start = section_start + quoted.start(1)
            end = section_start + quoted.end(1)
        else:
            cutoffs = [
                match.start()
                for pattern in (
                    r"\bfrom\s*<\|",
                    r"\[tone\]",
                    r"\[sentiment\]",
                    r"\[emotion\]",
                )
                for match in [re.search(pattern, section_text, flags=re.IGNORECASE)]
                if match is not None
            ]
            fallback_end = min(cutoffs) if cutoffs else len(section_text)
            colon = section_text.find(":")
            fallback_start = colon + 1 if 0 <= colon < fallback_end else 0
            start = section_start + fallback_start
            end = section_start + fallback_end

        start, end = _trim_char_span(text, start, end)
        if end > start:
            spans.append((start, end))

    return spans

def find_tone_token_char_spans(text):
    """Return tone-description spans without timestamps or structural text."""
    if not text:
        return []

    spans = []
    section_pattern = re.compile(
        r"\[tone\](.*?)(?=(?:\s*\[(?:emotion|speech|tone)\])|\Z)",
        flags=re.IGNORECASE | re.DOTALL,
    )

    for section_match in section_pattern.finditer(text):
        section_start, section_end = section_match.span(1)
        section_text = text[section_start:section_end]
        quoted = re.search(r'"([^"]*)"', section_text, flags=re.DOTALL)

        if quoted is not None:
            start = section_start + quoted.start(1)
            end = section_start + quoted.end(1)
        else:
            timestamp_clause = re.search(
                r"\bfrom\s*<\|",
                section_text,
                flags=re.IGNORECASE,
            )
            fallback_end = (
                timestamp_clause.start()
                if timestamp_clause is not None
                else len(section_text)
            )
            colon = section_text.find(":")
            fallback_start = colon + 1 if 0 <= colon < fallback_end else 0
            start = section_start + fallback_start
            end = section_start + fallback_end

        start, end = _trim_char_span(text, start, end)
        if end > start:
            spans.append((start, end))

    return spans

def find_timestamp_start_end_char_spans(text):
    """Return character spans for start and end timestamp tokens in order.

    Primary format:
        from <|0.00|>s to <|1.25|>s

    Fallback:
        pair consecutive timestamp tokens as start/end.
    """
    if not text:
        return [], []

    start_spans = []
    end_spans = []

    pattern = re.compile(
        r"from\s*(<\|\d+(?:\.\d+)?\|>)\s*s?\s*to\s*(<\|\d+(?:\.\d+)?\|>)\s*s?",
        flags=re.IGNORECASE,
    )

    for match in pattern.finditer(text):
        start_spans.append(match.span(1))
        end_spans.append(match.span(2))

    if start_spans or end_spans:
        return start_spans, end_spans

    token_matches = list(re.finditer(r"<\|\d+(?:\.\d+)?\|>", text))
    for index in range(0, len(token_matches) - 1, 2):
        start_spans.append(token_matches[index].span())
        end_spans.append(token_matches[index + 1].span())

    return start_spans, end_spans

def normalize_emotions_in_text(text):
    if not text:
        return text

    def repl(m):
        return f"[emotion] {normalize_emotion_label(m.group(1))}"

    return re.sub(
        r"\[emotion\]\s*([A-Za-z0-9_+-]+)",
        repl,
        text,
        flags=re.IGNORECASE,
    )

def extract_target_segments_for_modes(text):
    """Extract ordered speech/tone/timestamp/sentiment/emotion target pieces."""
    if not text:
        return []

    def tagged_annotation(marker, body):
        body = re.sub(r"\s+", " ", body or "").strip()
        body = body.rstrip(".,")
        return f"[{marker}] {body}" if body else None

    global_emotions = extract_emotions_from_text(text)
    global_sentiments = extract_sentiments_from_text(text)
    segments = []

    # Tone-only targets start each segment with [tone]. Parse them separately
    # from full targets, where [speech] comes first and [tone] follows timestamps.
    if "[tone]" in text.lower() and "[speech]" not in text.lower():
        tone_pattern = re.compile(
            r"\s*\[tone\]\s*(?P<tone>.*?)\s+"
            r"from\s*(?P<start><\|\d+(?:\.\d+)?\|>)\s*s?\s*"
            r"to\s*(?P<end><\|\d+(?:\.\d+)?\|>)\s*s?"
            r"(?P<tail>.*?)"
            r"(?=(?:\s*\[tone\])|\Z)",
            flags=re.IGNORECASE | re.DOTALL,
        )
        for i, match in enumerate(tone_pattern.finditer(text)):
            tail = match.group("tail") or ""
            local_emotions = extract_emotions_from_text(tail)
            emotion = (
                local_emotions[0]
                if local_emotions
                else (global_emotions[i] if i < len(global_emotions) else "unknown")
            )
            local_sentiments = extract_sentiments_from_text(tail)
            sentiment = (
                local_sentiments[0]
                if local_sentiments
                else (global_sentiments[i] if i < len(global_sentiments) else None)
            )
            tone_text = tagged_annotation("tone", match.group("tone"))
            if not tone_text:
                continue
            segments.append({
                "speech": None,
                "tone": tone_text,
                "sentiment": sentiment,
                "start_token": match.group("start"),
                "end_token": match.group("end"),
                "emotion": normalize_emotion_label(emotion),
            })

        if segments:
            return segments

    pattern = re.compile(
        r"\s*(?P<speech_marker>\[speech\]\s*)?"
        r"(?P<speech>.*?)"
        r"from\s*(?P<start><\|\d+(?:\.\d+)?\|>)\s*s?\s*"
        r"to\s*(?P<end><\|\d+(?:\.\d+)?\|>)\s*s?"
        r"(?P<tail>.*?)"
        r"(?=(?:\s*\[speech\])|\Z)",
        flags=re.IGNORECASE | re.DOTALL,
    )

    for i, match in enumerate(pattern.finditer(text)):
        tail = match.group("tail") or ""
        local_emotions = extract_emotions_from_text(tail)
        emotion = (
            local_emotions[0]
            if local_emotions
            else (global_emotions[i] if i < len(global_emotions) else "unknown")
        )
        local_sentiments = extract_sentiments_from_text(tail)
        sentiment = (
            local_sentiments[0]
            if local_sentiments
            else (global_sentiments[i] if i < len(global_sentiments) else None)
        )

        speech_text = None
        if match.group("speech_marker"):
            speech_body = (match.group("speech") or "").strip()
            speech_body = re.sub(r"\s+", " ", speech_body)
            speech_text = f"[speech] {speech_body}".strip()

        tone_match = re.search(
            r"\[tone\]\s*(?P<tone>.*?)"
            r"(?=\s*\[sentiment\]|\s*\[emotion\]|\Z)",
            tail,
            flags=re.IGNORECASE | re.DOTALL,
        )
        tone_text = (
            tagged_annotation("tone", tone_match.group("tone"))
            if tone_match
            else None
        )

        segments.append({
            "speech": speech_text,
            "tone": tone_text,
            "sentiment": sentiment,
            "start_token": match.group("start"),
            "end_token": match.group("end"),
            "emotion": normalize_emotion_label(emotion),
        })

    if segments:
        return segments

    # Fallback for malformed targets that still contain timestamp pairs/emotions.
    spans = extract_timestamp_spans(text)
    emotions = extract_emotions_from_text(text)
    sentiments = extract_sentiments_from_text(text)
    for i, span in enumerate(spans):
        try:
            start = float(span[0])
            end = float(span[1])
        except Exception:
            continue
        if not np.isfinite(start) or not np.isfinite(end) or end <= start:
            continue
        emotion = emotions[i] if i < len(emotions) else "unknown"
        sentiment = sentiments[i] if i < len(sentiments) else None
        segments.append({
            "speech": None,
            "tone": None,
            "sentiment": sentiment,
            "start_token": f"<|{start:.2f}|>",
            "end_token": f"<|{end:.2f}|>",
            "emotion": normalize_emotion_label(emotion),
        })

    return segments

def build_speech_timestamp_emotion_target_text(text):
    """Convert a full target into [speech] + timestamp + [emotion] format."""
    parts = []
    for segment in extract_target_segments_for_modes(text):
        start_token = segment["start_token"]
        end_token = segment["end_token"]
        emotion = segment["emotion"]
        speech = segment.get("speech")

        if speech:
            parts.append(
                f"{speech} from {start_token}s to {end_token}s, "
                f"[emotion] {emotion}."
            )
        else:
            parts.append(
                f"from {start_token}s to {end_token}s, "
                f"[emotion] {emotion}."
            )

    return "\n".join(parts)

def build_speech_timestamp_sentiment_emotion_target_text(text):
    """Convert a full target into speech + timestamp + sentiment + emotion format."""
    segments = extract_target_segments_for_modes(text)
    if not segments or any(
        not segment.get("speech") or not segment.get("sentiment")
        for segment in segments
    ):
        return ""

    parts = []
    for segment in segments:
        speech = segment.get("speech")
        sentiment = segment.get("sentiment")
        parts.append(
            f"{speech} from {segment['start_token']}s to {segment['end_token']}s, "
            f"[sentiment] {sentiment}, [emotion] {segment['emotion']}."
        )

    return "\n".join(parts)

def build_speech_timestamp_tone_emotion_target_text(text):
    """Convert a full target into speech + timestamp + tone + emotion format."""
    segments = extract_target_segments_for_modes(text)
    if not segments or any(
        not segment.get("speech") or not segment.get("tone")
        for segment in segments
    ):
        return ""

    parts = []
    for segment in segments:
        parts.append(
            f"{segment['speech']} from {segment['start_token']}s to "
            f"{segment['end_token']}s, {segment['tone']}, "
            f"[emotion] {segment['emotion']}."
        )

    return "\n".join(parts)

def build_tone_timestamp_emotion_target_text(text):
    """Convert a full target into [tone] + timestamp + [emotion] format."""
    parts = []
    for segment in extract_target_segments_for_modes(text):
        tone = segment.get("tone")
        if not tone:
            continue
        parts.append(
            f"{tone} from {segment['start_token']}s to {segment['end_token']}s, "
            f"[emotion] {segment['emotion']}."
        )

    return "\n".join(parts)

def build_timestamp_emotion_target_text(text):
    """Convert a full target into timestamp + [emotion] format."""
    parts = []
    for segment in extract_target_segments_for_modes(text):
        parts.append(
            f"from {segment['start_token']}s to {segment['end_token']}s, "
            f"[emotion] {segment['emotion']}."
        )

    return "\n".join(parts)

def build_speech_emotion_target_text(text):
    """Convert a full target into [speech] + [emotion] format."""
    parts = []
    for segment in extract_target_segments_for_modes(text):
        speech = segment.get("speech")
        if not speech:
            continue
        parts.append(f"{speech}, [emotion] {segment['emotion']}.")

    if parts:
        return "\n".join(parts)

    # Accept sources that are already in speech-then-emotion form.
    pattern = re.compile(
        r"\[speech\]\s*(?P<speech>.*?)\s*,?\s*"
        r"\[emotion\]\s*(?P<emotion>[A-Za-z0-9_+-]+)\.?"
        r"(?=\s*(?:\[speech\]|\Z))",
        flags=re.IGNORECASE | re.DOTALL,
    )
    for match in pattern.finditer(text):
        speech = re.sub(r"\s+", " ", match.group("speech")).strip()
        emotion = normalize_emotion_label(match.group("emotion"))
        if speech:
            parts.append(f"[speech] {speech}, [emotion] {emotion}.")

    return "\n".join(parts)

def prepare_target_text(target, max_time=30.0, step=0.25, target_mode=TARGET_MODE):
    """Normalize and convert a source target into one of the supported SFT formats."""
    if not target:
        return ""

    target = normalize_emotions_in_text(target)
    if target_mode == "speech_timestamp_emotion":
        target = quantize_timestamps(
            target,
            max_time=max_time,
            step=step,
        )
        target = build_speech_timestamp_emotion_target_text(target)
    elif target_mode == "speech_timestamp_sentiment_emotion":
        target = quantize_timestamps(
            target,
            max_time=max_time,
            step=step,
        )
        target = build_speech_timestamp_sentiment_emotion_target_text(target)
    elif target_mode == "speech_timestamp_tone_emotion":
        target = quantize_timestamps(
            target,
            max_time=max_time,
            step=step,
        )
        target = build_speech_timestamp_tone_emotion_target_text(target)
    elif target_mode == "tone_timestamp_emotion":
        target = quantize_timestamps(
            target,
            max_time=max_time,
            step=step,
        )
        target = build_tone_timestamp_emotion_target_text(target)
    elif target_mode == "timestamp_emotion":
        target = quantize_timestamps(
            target,
            max_time=max_time,
            step=step,
        )
        target = build_timestamp_emotion_target_text(target)
    elif target_mode == "speech_emotion":
        target = build_speech_emotion_target_text(target)
    else:
        raise ValueError(f"Unsupported TARGET_MODE: {target_mode!r}")

    return target.strip()

def get_target_text(record, target_text_field=TARGET_TEXT_FIELD):
    """
    Return the selected target text used for training/evaluation.

    TARGET_TEXT_FIELD=auto preserves the previous fallback order.
    TARGET_TEXT_FIELD=target_text uses only record/event target_text.
    TARGET_TEXT_FIELD=alternative_original_timeline_target uses only that field.
    """
    if target_text_field and target_text_field != "auto":
        value = record.get(target_text_field)
        if isinstance(value, str) and value.strip():
            return value.strip()

        for e in record.get("events", []):
            if not isinstance(e, dict):
                continue
            value = e.get(target_text_field)
            if isinstance(value, str) and value.strip():
                return value.strip()

        return ""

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

def get_prepared_or_selected_target_text(record):
    """Use prepared final_target_text when loaders have already built it."""
    value = record.get("final_target_text")
    if isinstance(value, str) and value.strip():
        return value.strip()
    return get_target_text(record)

def get_gold_emotions(record):
    """Return all gold emotion labels in target order.

    For normal single-utterance rows this returns one label.
    For concatenated rows it returns one label per segment, e.g.
        ["neutral", "anger", "sadness"]
    Fallbacks support records that store source_emotions or event-level emotions.
    """
    target = get_prepared_or_selected_target_text(record)
    emotions = extract_emotions_from_text(target)
    emotions = [e for e in emotions if e != "unknown"]

    if emotions:
        return emotions

    source_emotions = record.get("source_emotions")
    if isinstance(source_emotions, list):
        emotions = [normalize_emotion_label(e) for e in source_emotions]
        emotions = [e for e in emotions if e != "unknown"]
        if emotions:
            return emotions

    if record.get("emotion") is not None:
        em = normalize_emotion_label(record.get("emotion"))
        if em != "unknown":
            return [em]

    events = record.get("events", [])
    emotions = []
    for e in events:
        if isinstance(e, dict) and e.get("emotion") is not None:
            em = normalize_emotion_label(e.get("emotion"))
            if em != "unknown":
                emotions.append(em)

    return emotions

def get_gold_emotion(record):
    """Backward-compatible single-label helper: return the last gold emotion."""
    emotions = get_gold_emotions(record)
    if emotions:
        return emotions[-1]
    return "unknown"

def keep_sample(record):
    bad_consistency = {"inconsistent", "unclear"}
    bad_emotions = {"unknown", "xxx", "oth", "other", None}

    values = []
    values.append(record.get("emotion_tone_consistency"))

    for e in record.get("events", []):
        if not isinstance(e, dict):
            continue

        values.append(e.get("emotion_tone_consistency"))

        tv = e.get("tone_validation")
        if isinstance(tv, dict):
            values.append(tv.get("emotion_tone_consistency"))

    for v in values:
        if v is not None and str(v).strip().lower() in bad_consistency:
            return False

    if "emotion" in record:
        em = normalize_emotion_label(record["emotion"])
        if em in bad_emotions:
            return False

    for e in record.get("events", []):
        if not isinstance(e, dict):
            continue

        em = normalize_emotion_label(e.get("emotion"))
        if em in bad_emotions:
            return False

    target_emotions = extract_emotions_from_text(get_target_text(record))
    if not target_emotions or any(em in bad_emotions for em in target_emotions):
        return False

    return True

def keep_eval_sample(record):
    """Evaluation requires at least one valid gold emotion.

    Gold timestamps are optional. Rows without timestamps are evaluated as
    emotion-only examples and are excluded from temporal metric denominators.
    """
    bad_emotions = {"unknown", "xxx", "oth", "other", None}
    gold_emotions = get_gold_emotions(record)
    if not gold_emotions or all(em in bad_emotions for em in gold_emotions):
        return False
    return True

def make_timestamp_tokens(max_time=30.0, step=0.25):
    return [f"<|{i * step:.2f}|>" for i in range(int(max_time / step) + 1)]

def round_timestamp_half_up(timestamp, step):
    """Round a non-negative timestamp to the nearest bin, with ties upward."""
    if step <= 0.0:
        raise ValueError(f"Timestamp step must be positive, got {step}.")

    return math.floor((timestamp / step) + 0.5) * step

def quantize_timestamps(text, max_time=30.0, step=0.25):
    if not text:
        return text

    def repl(m):
        t = float(m.group(1))
        t = max(0.0, min(t, max_time))
        q = round_timestamp_half_up(t, step)
        q = max(0.0, min(q, max_time))
        return f"<|{q:.2f}|>"

    return re.sub(r"<\|(\d+(?:\.\d+)?)\|>", repl, text)

def shift_timestamp_tokens(text, shift_sec, max_time=30.0, step=0.25):
    if not text:
        return text

    def repl(m):
        t = float(m.group(1))
        t = t + shift_sec
        t = max(0.0, min(t, max_time))
        q = round_timestamp_half_up(t, step)
        q = max(0.0, min(q, max_time))
        return f"<|{q:.2f}|>"

    return re.sub(r"<\|(\d+(?:\.\d+)?)\|>", repl, text)

def parse_ts_token(token):
    m = re.match(r"<\|(\d+(?:\.\d+)?)\|>", token)

    if not m:
        return None

    return float(m.group(1))

def extract_timestamp_spans(text):
    """
    Primary expected format:
        from <|0.00|>s to <|1.25|>s

    Fallback:
        pair consecutive timestamp tokens in order.
    """
    if not text:
        return []

    spans = []

    pattern = re.compile(
        r"from\s*<\|(\d+(?:\.\d+)?)\|>\s*s?\s*to\s*<\|(\d+(?:\.\d+)?)\|>\s*s?",
        flags=re.IGNORECASE,
    )

    for m in pattern.finditer(text):
        start = float(m.group(1))
        end = float(m.group(2))
        spans.append((start, end))

    if spans:
        return spans

    tokens = re.findall(r"<\|\d+(?:\.\d+)?\|>", text)
    values = [parse_ts_token(t) for t in tokens]
    values = [v for v in values if v is not None]

    if len(values) < 2:
        return []

    fallback_spans = []

    for i in range(0, len(values) - 1, 2):
        start = values[i]
        end = values[i + 1]
        fallback_spans.append((start, end))

    return fallback_spans

def get_gold_spans(record):
    """
    Prefer timestamps from target text.

    For your MELD example, this correctly returns:
        [(0.00, 0.50)]

    instead of falling back to:
        start=0.0, end=0.504
    """
    target = get_prepared_or_selected_target_text(record)
    spans = extract_timestamp_spans(target)

    if spans:
        return spans

    spans = []

    for e in record.get("events", []):
        if not isinstance(e, dict):
            continue

        start = e.get("start")
        end = e.get("end")

        if start is None:
            start = e.get("start_sec")
        if end is None:
            end = e.get("end_sec")

        if start is None or end is None:
            continue

        try:
            spans.append((float(start), float(end)))
        except Exception:
            continue

    return spans


def emotion_f1_averages_from_class_counts(class_counts):
    """Compute macro and support-weighted F1 from per-emotion counts."""
    supported_f1_values = []
    weighted_f1_sum = 0.0
    total_support = 0

    for counts in (class_counts or {}).values():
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
        "total_support": total_support,
    }

def fear_frustration_merged_match(gold_emotion, pred_emotion):
    """Return True for an exact match or a fear/frustration interchange."""
    gold_emotion = normalize_emotion_label(gold_emotion)
    pred_emotion = normalize_emotion_label(pred_emotion)
    if gold_emotion == pred_emotion:
        return True
    return {gold_emotion, pred_emotion} == {"fear", "frustration"}

def emotion_class_counts_from_segments(
    gold_segments,
    selected_pred_segments,
    matched_pairs,
):
    """Build per-class TP/prediction/support counts for temporally matched spans."""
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

def emotion_class_counts_from_ordered_labels(gold_emotions, pred_emotions):
    """Build per-class counts when timestamps are intentionally absent."""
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

    gold_emotions = [normalize_emotion_label(v) for v in (gold_emotions or [])]
    pred_emotions = [normalize_emotion_label(v) for v in (pred_emotions or [])]

    for label in gold_emotions:
        b = bucket(label)
        if b is not None:
            b["support"] += 1

    for label in pred_emotions:
        b = bucket(label)
        if b is not None:
            b["predicted"] += 1

    for gold_label, pred_label in zip(gold_emotions, pred_emotions):
        if gold_label == pred_label and gold_label not in {"unknown", "other"}:
            bucket(gold_label)["true_positive"] += 1

    return counts

def timestamp_overlap_metrics(
    gold_segments,
    pred_segments,
    matched_pairs,
    raw_gold_span_count,
    iou_threshold=TIMESTAMP_IOU_THRESHOLD,
):
    """Return gold-normalized mean temporal IoU and IoU@threshold."""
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

    A predicted segment is eligible only when it has positive temporal overlap
    with a gold segment. Dynamic programming maximizes total overlap, then number
    of matches, total IoU, and finally minimizes boundary error.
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
            ) = solve(gold_pos + 1, pred_pos + 1)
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
                # Skip malformed gold labels rather than counting them as a new class.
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
    """Compute emotion metrics in both ablations and temporal metrics when possible."""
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

    # When timestamps are deliberately removed from the training/output format,
    # emotion evaluation remains valid but temporal metrics are not applicable.
    if TARGET_MODE == "speech_emotion":
        is_single_label = len(gold_emotions) <= 1
        sample_type = (
            "emotion_only"
            if len(gold_spans) == 0 and is_single_label
            else ("single_span" if is_single_label else "multi_span")
        )
        output = {
            "sample_type": sample_type,
            "temporal_evaluation": False,
            "matching_policy": "ordered_emotion_only_no_timestamp_output",
            "matched_segment_pairs": [],
            "selected_pred_segment_indices": [],
            "unmatched_pred_segment_indices": [],
            "total_predicted_segments": len(pred_emotions),
            "selected_predicted_segments": len(pred_emotions),
            "unmatched_predicted_segments": 0,
            "duration_tp": 0,
            "duration_fp": 0,
            "duration_fn": 0,
            "duration_precision": 0.0,
            "duration_recall": 0.0,
            "duration_f1": 0.0,
            "timestamp_iou_sum": 0.0,
            "timestamp_iou_hits_at_0.70": 0,
            "timestamp_iou_gold": 0,
            "timestamp_mean_iou": 0.0,
            "timestamp_iou_at_0.70": 0.0,
            "span_metrics": {},
        }

        if is_single_label:
            gold_emotion = gold_emotions[0] if gold_emotions else "unknown"
            primary_prediction = pred_emotions[0] if pred_emotions else "unknown"
            output.update({
                "gold_emotion": gold_emotion,
                "primary_pred_emotion": primary_prediction,
                "emotion_correct": int(primary_prediction == gold_emotion),
                "emotion_fear_frustration_merged_correct": int(
                    fear_frustration_merged_match(
                        gold_emotion,
                        primary_prediction,
                    )
                ),
                "emotion_hit_correct": int(
                    gold_emotion != "unknown"
                    and gold_emotion in pred_emotions
                ),
            })
        else:
            emotion_tp = sum(
                int(gold == pred and gold != "unknown")
                for gold, pred in zip(gold_emotions, pred_emotions)
            )
            emotion_gold = len(gold_emotions)
            emotion_pred = len(pred_emotions)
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
                "emotion_per_class_counts": emotion_class_counts_from_ordered_labels(
                    gold_emotions,
                    pred_emotions,
                ),
            })
        return output

    # Label-only evaluation rows remain valid even when the model is trained to
    # emit timestamps. Generated timestamps are ignored because no gold time exists.
    if len(gold_spans) == 0:
        gold_emotion = gold_emotions[0] if gold_emotions else "unknown"
        primary_prediction = pred_emotions[0] if pred_emotions else "unknown"
        return {
            "sample_type": "emotion_only",
            "temporal_evaluation": False,
            "matching_policy": "not_applicable_emotion_only",
            "matched_segment_pairs": [],
            "selected_pred_segment_indices": [],
            "unmatched_pred_segment_indices": [],
            "total_predicted_segments": len(pred_emotions),
            "selected_predicted_segments": len(pred_emotions),
            "unmatched_predicted_segments": 0,
            "duration_tp": 0,
            "duration_fp": 0,
            "duration_fn": 0,
            "duration_precision": 0.0,
            "duration_recall": 0.0,
            "duration_f1": 0.0,
            "timestamp_iou_sum": 0.0,
            "timestamp_iou_hits_at_0.70": 0,
            "timestamp_iou_gold": 0,
            "timestamp_mean_iou": 0.0,
            "timestamp_iou_at_0.70": 0.0,
            "span_metrics": {},
            "gold_emotion": gold_emotion,
            "primary_pred_emotion": primary_prediction,
            "emotion_correct": int(primary_prediction == gold_emotion),
            "emotion_fear_frustration_merged_correct": int(
                fear_frustration_merged_match(
                    gold_emotion,
                    primary_prediction,
                )
            ),
            "emotion_hit_correct": int(
                gold_emotion != "unknown"
                and gold_emotion in pred_emotions
            ),
        }

    gold_segments = build_segments(gold_emotions, gold_spans)
    pred_segments = build_segments(pred_emotions, pred_spans)
    matched_pairs = match_segments_by_time(gold_segments, pred_segments)

    selected_pred_indices = {pred_idx for _, pred_idx in matched_pairs}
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
        "temporal_evaluation": True,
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
        "timestamp_iou_hits_at_0.70": timestamp_metrics["hits_at_threshold"],
        "timestamp_iou_gold": timestamp_metrics["gold"],
        "timestamp_mean_iou": timestamp_metrics["mean_iou"],
        "timestamp_iou_at_0.70": timestamp_metrics["iou_at_threshold"],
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
            "emotion_correct": int(primary_prediction == gold_emotion),
            "emotion_fear_frustration_merged_correct": int(
                fear_frustration_merged_match(
                    gold_emotion,
                    primary_prediction,
                )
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
        emotion_pred = len(selected_pred_segments)
        emotion_precision, emotion_recall, emotion_f1 = precision_recall_f1_from_counts(
            emotion_tp,
            emotion_pred - emotion_tp,
            emotion_gold - emotion_tp,
        )
        output.update({
            "emotion_tp": emotion_tp,
            "emotion_gold": emotion_gold,
            "emotion_pred": emotion_pred,
            "emotion_segment_precision": emotion_precision,
            "emotion_segment_recall": emotion_recall,
            "emotion_segment_f1": emotion_f1,
            "emotion_per_class_counts": emotion_class_counts_from_segments(
                gold_segments,
                selected_pred_segments,
                matched_pairs,
            ),
        })

    return output

def eval_metadata_without_audio(dataset, index):
    """Read gold metadata without loading audio, used when generation fails."""
    try:
        if hasattr(dataset, "samples"):
            sample = dataset.samples[index]
            return {
                "id": sample.get("id", str(index)),
                "dataset": sample.get("dataset", getattr(dataset, "name", "eval")),
                "gold_text": sample.get("gold_text", ""),
                "gold_emotions": sample.get("gold_emotions") or [
                    sample.get("gold_emotion", "unknown")
                ],
                "gold_spans": sample.get("gold_spans") or [],
            }

        if hasattr(dataset, "indices") and hasattr(dataset, "train_dataset"):
            source_idx = dataset.indices[index]
            sample = dataset.train_dataset.samples[source_idx]
            gold_text = sample.get("final_target_text", "")
            record = {"final_target_text": gold_text}
            return {
                "id": sample.get("id", str(index)),
                "dataset": sample.get("dataset", getattr(dataset, "name", "eval")),
                "gold_text": gold_text,
                "gold_emotions": get_gold_emotions(record),
                "gold_spans": get_gold_spans(record),
            }
    except Exception:
        pass

    return {
        "id": str(index),
        "dataset": getattr(dataset, "name", "eval"),
        "gold_text": "",
        "gold_emotions": [],
        "gold_spans": [],
    }

def count_target_segments(text):
    """Estimate the number of output segments in a gold/predicted target."""
    if not text:
        return 1

    return max(
        1,
        len(re.findall(r"\[speech\]", text, flags=re.IGNORECASE)),
        len(re.findall(r"\[emotion\]", text, flags=re.IGNORECASE)),
        len(extract_timestamp_spans(text)),
    )

def scaled_max_new_tokens_for_target(
    base_max_new_tokens,
    target_text=None,
    cap=None,
    tokenizer=None,
):
    """Give generation enough room for the complete gold-format response."""
    if not AUTO_SCALE_MAX_NEW_TOKENS_FOR_CONCAT:
        return base_max_new_tokens

    n_segments = count_target_segments(target_text)
    scaled = max(base_max_new_tokens, n_segments * GEN_TOKENS_PER_TARGET_SEGMENT)
    if tokenizer is not None and target_text:
        target_token_count = len(
            tokenizer(target_text, add_special_tokens=False)["input_ids"]
        )
        scaled = max(scaled, target_token_count + 16)

    if cap is not None:
        scaled = min(scaled, cap)

    return int(scaled)
