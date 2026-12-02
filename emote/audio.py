"""Audio for audio emotion training."""

import random
import subprocess
from pathlib import Path
import numpy as np
import librosa
from .annotations import (
    shift_timestamp_tokens,
)
from .config import (
    AUDIO_PATH_MODE,
    TIMESTAMP_STEP,
)

def extract_audio(video_path, wav_path, sr=16000):
    video_path = Path(video_path)
    wav_path = Path(wav_path)
    wav_path.parent.mkdir(parents=True, exist_ok=True)

    if wav_path.exists():
        return wav_path

    subprocess.run(
        [
            "ffmpeg", "-y",
            "-i", str(video_path),
            "-ac", "1",
            "-ar", str(sr),
            str(wav_path),
        ],
        check=True,
    )

    return wav_path

def load_audio(path, sr=16000, max_seconds=30.0):
    audio, _ = librosa.load(path, sr=sr, mono=True)
    audio = audio.astype(np.float32)

    max_len = int(sr * max_seconds)
    return audio[:max_len]

def make_pad_audio(duration_sec, sr=16000, mode="silence", noise_std=0.003):
    n = int(round(duration_sec * sr))

    if n <= 0:
        return np.zeros(0, dtype=np.float32)

    if mode == "noise":
        return np.random.normal(
            loc=0.0,
            scale=noise_std,
            size=n,
        ).astype(np.float32)

    return np.zeros(n, dtype=np.float32)

def add_random_start_end_padding(
    audio,
    final_target_text,
    sr=16000,
    max_seconds=30.0,
    pad_min=0.5,
    pad_max=2.0,
    pad_modes=("silence", "noise"),
    noise_std=0.003,
):
    audio = np.asarray(audio, dtype=np.float32)

    # Limit padding to the space below MAX_SECONDS so audio still matches
    # the target timestamps.
    max_len = int(sr * max_seconds)
    if len(audio) >= max_len:
        return audio[:max_len], final_target_text

    available_sec = max(0.0, (max_len - len(audio)) / float(sr))
    if available_sec <= 1.0 / float(sr):
        return audio, final_target_text

    if available_sec >= 2.0 * pad_min:
        start_upper = min(pad_max, available_sec - pad_min)
        start_pad_sec = random.uniform(pad_min, max(pad_min, start_upper))

        remaining_after_start = max(0.0, available_sec - start_pad_sec)
        end_upper = min(pad_max, remaining_after_start)
        if end_upper >= pad_min:
            end_pad_sec = random.uniform(pad_min, end_upper)
        else:
            end_pad_sec = random.uniform(0.0, end_upper) if end_upper > 0 else 0.0
    else:
        # There is too little room for the usual padding. Split the available
        # space between both edges to avoid truncating speech.
        total_pad_sec = random.uniform(0.0, available_sec)
        start_pad_sec = random.uniform(0.0, total_pad_sec)
        end_pad_sec = max(0.0, total_pad_sec - start_pad_sec)

    start_mode = random.choice(pad_modes)
    end_mode = random.choice(pad_modes)

    start_pad = make_pad_audio(
        start_pad_sec,
        sr=sr,
        mode=start_mode,
        noise_std=noise_std,
    )

    end_pad = make_pad_audio(
        end_pad_sec,
        sr=sr,
        mode=end_mode,
        noise_std=noise_std,
    )

    augmented_audio = np.concatenate(
        [start_pad, audio, end_pad],
        axis=0,
    ).astype(np.float32)

    if len(augmented_audio) > max_len:
        # Account for rounding to whole audio samples.
        augmented_audio = augmented_audio[:max_len]

    shifted_target = shift_timestamp_tokens(
        final_target_text,
        shift_sec=start_pad_sec,
        max_time=max_seconds,
        step=TIMESTAMP_STEP,
    )

    return augmented_audio, shifted_target

def resolve_media_path(
    record,
    audio_root,
    video_root,
    audio_path_mode=AUDIO_PATH_MODE,
):
    """
    Chooses the audio/video file for training/evaluation.

    AUDIO_PATH_MODE=json_audio_path preserves the existing JSON path logic.
    AUDIO_PATH_MODE=original_audio_path uses the original JSON audio fields first.
    """
    audio_root = Path(audio_root)
    video_root = Path(video_root)
#BANG
    target_audio_fields = [
        "audio_path_used_for_target",
        "audio_path",
        "original_audio_path",
        "trimmed_wav",
        "wide_whisper_audio_path",
    ]
    original_audio_fields = [
        "original_audio_path",
        "source_wav",
    ]

    if audio_path_mode == "original_audio_path":
        audio_fields = original_audio_fields + target_audio_fields
    else:
        # Existing JSON path logic from the original script.
        audio_fields = target_audio_fields + original_audio_fields

    video_fields = [
        "video_path",
        "source_video",
        "media_path",
    ]

    def resolve_existing(value, root):
        p = Path(value)
        candidate = p if p.is_absolute() else root / p
        return candidate if candidate.exists() else None

    for key in audio_fields:
        if record.get(key):
            candidate = resolve_existing(record[key], audio_root)
            if candidate is not None:
                return candidate, "audio"

    for key in video_fields:
        if record.get(key):
            candidate = resolve_existing(record[key], video_root)
            if candidate is not None:
                return candidate, "video"

    events = record.get("events", [])

    for e in events:
        if not isinstance(e, dict):
            continue

        for key in audio_fields:
            if e.get(key):
                candidate = resolve_existing(e[key], audio_root)
                if candidate is not None:
                    return candidate, "audio"

        for key in video_fields:
            if e.get(key):
                candidate = resolve_existing(e[key], video_root)
                if candidate is not None:
                    return candidate, "video"

    return None, None
