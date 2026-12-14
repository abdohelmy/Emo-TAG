"""Mix waveforms and shift each target by its actual start sample."""

import math
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

from preprocessing.common.io import load_wav_mono

from .records import (
    SPEAKER_WITH_COLON_RE,
    build_structured_target_segment,
    extract_original_speaker_tag,
    infer_speaker_identity,
    shift_timestamps,
)


def resolve_audio_path(audio_path, input_dir, audio_root=None):
    path = Path(audio_path).expanduser()
    if path.is_absolute():
        candidates = [path]
    elif audio_root:
        candidates = [audio_root / path]
    else:
        candidates = [input_dir / path, Path.cwd() / path]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"Missing audio {path}, tried {candidates}")


def sample_overlaps(rng, durations, overlap_range):
    low, high = overlap_range
    overlaps = []
    for left, right in zip(durations, durations[1:]):
        limit = min(high, left, right)
        if limit < low:
            raise ValueError(f"Adjacent clips are too short for {low}s of overlap")
        overlaps.append(low if limit == low else rng.uniform(low, limit))
    return overlaps


def compose(
    records,
    sample_rate,
    overlaps,
    gaps,
    *,
    speaker_scope="sex",
    renumber=True,
    structured=False,
    alternative=False,
):
    """Use one sample clock for resampling, mixing and timestamp offsets."""
    if len(overlaps) + len(gaps) != len(records) - 1 or (overlaps and gaps):
        raise ValueError("Provide either an overlap or a gap for every boundary")

    speakers = {}
    targets, alternatives = [], []
    parts = []
    end = 0
    for i, record in enumerate(records):
        wav, sr = load_wav_mono(record["_path"])
        if sr != sample_rate:
            divisor = math.gcd(sr, sample_rate)
            wav = resample_poly(wav, sample_rate // divisor, sr // divisor).astype(np.float32)
        start = end
        if i and overlaps:
            length = round(overlaps[i - 1] * sample_rate)
            if not 0 <= length <= min(len(parts[-1][1]), len(wav)):
                raise ValueError("Overlap exceeds adjacent clip duration")
            start -= length
        elif i and gaps:
            gap = gaps[i - 1]
            parts.append((start, gap))
            start += len(gap)
        parts.append((start, wav))
        end = start + len(wav)

        if renumber:
            identity = infer_speaker_identity(record, speaker_scope)
            number = speakers.setdefault(identity, len(speakers) + 1)
            tag = f"<speaker{number}>"
        else:
            tag = extract_original_speaker_tag(record["target_text"])

        for field, destination in (
            ("target_text", targets),
            ("alternative_original_timeline_target", alternatives),
        ):
            if destination is alternatives and not alternative:
                continue
            text = (record.get(field) or "").strip()
            if not text:
                continue
            if structured:
                text = build_structured_target_segment(record, text, start / sample_rate, tag)
            else:
                text = shift_timestamps(text, start / sample_rate)
                if renumber:
                    text = SPEAKER_WITH_COLON_RE.sub(f"{tag}:", text)
            destination.append(text)

    waveform = np.zeros(end, dtype=np.float32)
    for start, wav in parts:
        waveform[start : start + len(wav)] += wav
    np.clip(waveform, -1.0, 1.0, out=waveform)
    return waveform, " ".join(targets), " ".join(alternatives) or None
