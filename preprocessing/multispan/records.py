"""Match speaker metadata to source clips and retime their annotations."""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from preprocessing.common.io import iter_records
from preprocessing.iemocap.sessions import record_partition

TIMESTAMP_RE = re.compile(r"<\|([0-9]+(?:\.[0-9]+)?)\|>s")
EMOTION_RE = re.compile(r"\[emotion\]\s*([^.,\]\n]+)", re.IGNORECASE)
TONE_RE = re.compile(
    r"\[tone\]\s*(.*?)(?=\s*,?\s*\[emotion\]|$)",
    re.IGNORECASE | re.DOTALL,
)
SPEAKER_TAG_RE = re.compile(r"<speaker\d+>", re.IGNORECASE)
SPEAKER_WITH_COLON_RE = re.compile(r"<speaker\d+>:", re.IGNORECASE)

# Accepted spellings for the EmoV-DB dataset name.
EMOV_DB_DATASET_NAMES = {"EMOV_DB", "EMOVDB", "EMOV-DB"}

SPEAKER_ID_FIELD_CANDIDATES = (
    "speaker_name",
    "speaker_id",
    "speaker",
    "Speaker",
    "speaker_code",
    "speaker_label",
    "actor",
    "actor_name",
    "participant_id",
    "person_id",
)


def record_lookup_keys(rec: dict[str, Any]) -> list[str]:
    """MELD utterance numbers repeat across dialogues, so never use them alone."""
    keys: list[str] = []

    for key in ("id", "utt_id", "sample_id", "record_id"):
        val = rec.get(key)
        if isinstance(val, (str, int, float)) and str(val).strip():
            keys.append(str(val).strip())

    dataset = str(rec.get("dataset", "")).strip()
    split = str(rec.get("split", "")).strip()
    dialogue_id = rec.get("dialogue_id")
    utterance_id = rec.get("utterance_id")
    if dialogue_id is not None and utterance_id is not None:
        d = str(dialogue_id).strip()
        u = str(utterance_id).strip()
        if dataset and split:
            keys.append(f"{dataset}:{split}:dia{d}:utt{u}")
        if dataset:
            keys.append(f"{dataset}:dia{d}:utt{u}")
        keys.append(f"dia{d}:utt{u}")

    for key in ("audio_path", "original_audio_path", "filename", "file_name"):
        val = rec.get(key)
        if isinstance(val, (str, int, float)) and str(val).strip():
            s = str(val).strip()
            keys.append(s)
            keys.append(Path(s).name)
            keys.append(Path(s).stem)

    return list(dict.fromkeys(keys))


def load_speaker_name_map(path: str | Path) -> dict[str, str]:
    """Ignore ambiguous metadata keys, such as a filename shared by two splits."""
    rows = iter_records(path)
    mapping: dict[str, str] = {}
    ambiguous = set()

    for row in rows:
        speaker_name = row.get("speaker_name")
        if not isinstance(speaker_name, (str, int, float)) or not str(speaker_name).strip():
            continue

        name = str(speaker_name).strip()
        for key in record_lookup_keys(row):
            if key in mapping and mapping[key] != name:
                ambiguous.add(key)
            mapping[key] = name

    return {k: v for k, v in mapping.items() if k not in ambiguous}


def attach_speaker_names(
    records: Sequence[dict[str, Any]],
    speaker_name_map: dict[str, str],
    overwrite: bool = False,
) -> int:
    """Attach speaker_name from metadata. Returns number of updated rows."""
    updated = 0
    for rec in records:
        existing = rec.get("speaker_name")
        has_existing = isinstance(existing, (str, int, float)) and str(existing).strip()
        if has_existing and not overwrite:
            continue

        matched_name = None
        for key in record_lookup_keys(rec):
            if key in speaker_name_map:
                matched_name = speaker_name_map[key]
                break

        if matched_name:
            rec["speaker_name"] = matched_name
            updated += 1

    return updated


def strip_terminal_punctuation(text: str) -> str:
    return text.strip().strip(" \t\n\r.,")


def normalize_speaker_proxy_value(value: Any) -> str:
    return " ".join(str(value).casefold().split())


def extract_emotion(rec: dict[str, Any]) -> str:
    for key in ("emotion", "label", "emotion_label", "gold_emotion"):
        val = rec.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip().lower()

    text = rec.get("target_text") or rec.get("alternative_original_timeline_target") or ""
    if isinstance(text, str):
        m = EMOTION_RE.search(text)
        if m:
            return m.group(1).strip().lower()

    return "unknown"


def shift_timestamps(text: str, offset_sec: float) -> str:
    def repl(m: re.Match[str]) -> str:
        shifted = float(m.group(1)) + offset_sec
        return f"<|{shifted:.2f}|>s"

    return TIMESTAMP_RE.sub(repl, text)


def extract_original_speaker_tag(target_text: str) -> str:
    m = SPEAKER_TAG_RE.search(target_text)
    return m.group(0).lower() if m else "<speaker1>"


def extract_tone(rec, target_text):
    match = TONE_RE.search(target_text)
    if match and strip_terminal_punctuation(match[1]):
        return strip_terminal_punctuation(match[1])
    for key in ("tone", "qwen_extracted_tone", "acoustic_tone", "vocal_tone"):
        value = rec.get(key)
        if isinstance(value, str) and value.strip():
            return strip_terminal_punctuation(value)
    return ""


def extract_speech_text(rec, target_text):
    match = re.search(r'\[speech\].*?["“](.*?)["”]', target_text, re.IGNORECASE | re.DOTALL)
    if match and match[1].strip():
        return match[1].strip()
    for key in ("speech", "utterance", "text", "transcript", "sentence", "qwen_extracted_speech"):
        value = rec.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return ""


def infer_iemocap_speaker_identity(rec: dict[str, Any], speaker_scope: str = "sex") -> str | None:
    """In Ses01F_impro01_M000 the final M identifies the active speaker."""
    candidates = [
        str(rec.get("id", "")),
        str(rec.get("utt_id", "")),
        str(rec.get("audio_path", "")),
        str(rec.get("original_audio_path", "")),
        str(rec.get("vad_continuous_audio_path", "")),
        str(rec.get("speech_only_audio_path", "")),
    ]

    for value in candidates:
        if not value or value == "None":
            continue
        stem = Path(value).stem

        matches = re.findall(r"_([FM])\d+", stem)
        if matches:
            sex = matches[-1]
            if speaker_scope == "session":
                sm = re.search(r"(Ses\d{2})", stem)
                session = sm.group(1) if sm else "UNKNOWN_SESSION"
                return f"IEMOCAP:{session}:{sex}"
            if speaker_scope == "dialogue":
                dm = re.search(r"(Ses\d{2}[FM]_[A-Za-z]+\d+)", stem)
                dialogue = dm.group(1) if dm else "UNKNOWN_DIALOGUE"
                return f"IEMOCAP:{dialogue}:{sex}"
            return f"IEMOCAP:{sex}"

        sm = re.search(r"Ses\d{2}([FM])", stem)
        if sm:
            sex = sm.group(1)
            return f"IEMOCAP:{sex}"

    speaker_code = str(rec.get("speaker_code", "") or rec.get("speaker", "")).strip().upper()
    if speaker_code in {"F", "M"}:
        return f"IEMOCAP:{speaker_code}"

    return None


def infer_speaker_identity(rec: dict[str, Any], iemocap_speaker_scope: str = "sex") -> str:
    """Map a speaker to the same tag throughout one example."""
    dataset = str(rec.get("dataset", "UNKNOWN")).strip() or "UNKNOWN"
    dataset_upper = dataset.upper()

    if dataset_upper == "IEMOCAP":
        inferred = infer_iemocap_speaker_identity(rec, speaker_scope=iemocap_speaker_scope)
        if inferred:
            return inferred

    if dataset_upper in EMOV_DB_DATASET_NAMES:
        actor = rec.get("actor")
        if isinstance(actor, (str, int, float)) and str(actor).strip():
            return f"{dataset}:actor:{normalize_speaker_proxy_value(actor)}"

    for key in SPEAKER_ID_FIELD_CANDIDATES:
        val = rec.get(key)
        if isinstance(val, (str, int, float)) and str(val).strip():
            return f"{dataset}:{key}:{normalize_speaker_proxy_value(val)}"

    return f"{dataset}:source_id:{str(rec.get('id', id(rec)))}"


def build_structured_target_segment(
    rec: dict[str, Any],
    target_text: str,
    offset_sec: float,
    speaker_tag: str,
) -> str:
    speech = extract_speech_text(rec, target_text)
    timestamps = TIMESTAMP_RE.findall(target_text)
    tone = extract_tone(rec, target_text)
    emotion = strip_terminal_punctuation(extract_emotion(rec)) or "unknown"

    if len(timestamps) < 2:
        shifted = shift_timestamps(target_text, offset_sec)
        shifted = SPEAKER_WITH_COLON_RE.sub(f"{speaker_tag}:", shifted)
        return shifted

    start_sec, end_sec = map(float, timestamps[:2])
    start = f"<|{start_sec + offset_sec:.2f}|>s"
    end = f"<|{end_sec + offset_sec:.2f}|>s"

    return (
        f'[speech] {speaker_tag}: "{speech}" from {start} to {end}, '
        f"[tone] {strip_terminal_punctuation(tone)}, "
        f"[emotion] {emotion}."
    )


def record_split(rec, dataset):
    if dataset.upper() == "IEMOCAP":
        split = record_partition(rec)
    else:
        split = rec.get("split") or (rec.get("event") or {}).get("split")
    return str(split or "unspecified").strip().lower()


def group_records(records, split=None, datasets=None):
    groups = defaultdict(list)
    for record in records:
        dataset = str(record.get("dataset") or "UNKNOWN").strip()
        partition = record_split(record, dataset)
        if datasets and dataset not in datasets:
            continue
        if split and partition != split:
            continue
        groups[dataset, partition].append(record)
    if not groups:
        raise ValueError("No matching records in the input file")
    return groups
