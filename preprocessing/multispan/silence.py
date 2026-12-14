"""Sample quiet gaps from cleaning logs or generate silence and low-level noise."""

from __future__ import annotations

import math
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from preprocessing.common.io import iter_records

from .audio import resolve_audio_path
from .records import record_split


def _nested_value(rec: dict[str, Any], key: str) -> Any:
    value = rec.get(key)
    if value not in (None, ""):
        return value
    event = rec.get("event")
    if isinstance(event, dict):
        return event.get(key)
    return None


def _as_finite_float(value: Any) -> float | None:
    try:
        x = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(x):
        return None
    return x


def _collect_explicit_silence_intervals(
    obj: Any, path: str = "root"
) -> list[tuple[float, float, str]]:
    """Skip unclassified VAD gaps, which can include breaths or crosstalk."""
    found: list[tuple[float, float, str]] = []

    if isinstance(obj, dict):
        cls = str(obj.get("class", "")).strip().lower()
        if cls == "silence":
            start = _as_finite_float(obj.get("start"))
            end = _as_finite_float(obj.get("end"))
            if start is not None and end is not None and end > start:
                found.append((start, end, path))

        classification = obj.get("classification")
        if (
            isinstance(classification, dict)
            and str(classification.get("class", "")).strip().lower() == "silence"
        ):
            start = _as_finite_float(obj.get("gap_start"))
            end = _as_finite_float(obj.get("gap_end"))
            if start is None:
                start = _as_finite_float(classification.get("start"))
            if end is None:
                end = _as_finite_float(classification.get("end"))
            if start is not None and end is not None and end > start:
                found.append((start, end, f"{path}.classification"))

        for key, value in obj.items():
            if isinstance(value, (dict, list)):
                found.extend(_collect_explicit_silence_intervals(value, f"{path}.{key}"))

    elif isinstance(obj, list):
        for i, value in enumerate(obj):
            if isinstance(value, (dict, list)):
                found.extend(_collect_explicit_silence_intervals(value, f"{path}[{i}]"))

    return found


def _choose_silence_source_path(rec: dict[str, Any], dataset: str) -> str | None:
    """Choose the waveform whose coordinate system matches the debugging intervals."""
    dataset_upper = dataset.upper()
    if dataset_upper == "IEMOCAP":
        keys = ("window_audio_path",)
    else:
        keys = ("original_audio_path", "window_audio_path")

    for key in keys:
        value = _nested_value(rec, key)
        if isinstance(value, (str, Path)) and str(value).strip():
            return str(value).strip()
    return None


def load_real_silence_pools(
    debug_json_paths: list[Path],
    datasets: list[str],
    audio_root: Path | None,
    min_duration_sec: float,
) -> dict[tuple[str, str], list[dict[str, Any]]]:
    """Build dataset/split silence pools from explicit silence classifications."""
    pools: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    seen = set()

    names = {name.casefold(): name for name in datasets}
    default = datasets[0] if len(datasets) == 1 else ""
    for debug_path in debug_json_paths:
        for rec in iter_records(debug_path):
            name = str(_nested_value(rec, "dataset") or default)
            dataset = names.get(name.casefold())
            if not dataset:
                continue
            split = record_split(rec, dataset)
            source_value = _choose_silence_source_path(rec, dataset)
            if not source_value:
                continue

            try:
                source_path = resolve_audio_path(
                    source_value,
                    input_dir=debug_path.parent,
                    audio_root=audio_root,
                )
                info = sf.info(str(source_path))
                source_duration = float(info.frames) / float(info.samplerate)
            except (OSError, RuntimeError, ValueError):
                continue

            for start, end, debug_location in _collect_explicit_silence_intervals(rec):
                start = max(0.0, start)
                end = min(source_duration, end)
                if end - start + 1e-9 < min_duration_sec:
                    continue

                dedupe_key = (dataset, split, source_path.resolve(), round(start, 4), round(end, 4))
                if dedupe_key in seen:
                    continue
                seen.add(dedupe_key)

                candidate = {
                    "dataset": dataset,
                    "split": split,
                    "source_id": str(_nested_value(rec, "id") or ""),
                    "source_audio_path": str(source_path),
                    "silence_start_sec": float(start),
                    "silence_end_sec": float(end),
                    "silence_available_sec": float(end - start),
                    "debug_json_path": str(debug_path),
                    "debug_location": debug_location,
                }
                pools[(dataset, split)].append(candidate)

    return pools


def read_audio_segment_mono(
    path: Path,
    start_sec: float,
    end_sec: float,
    target_sr: int,
) -> tuple[np.ndarray, int, float, float]:
    """Read and resample only the requested real-silence segment."""
    with sf.SoundFile(str(path), "r") as f:
        source_sr = int(f.samplerate)
        start_frame = max(0, int(round(start_sec * source_sr)))
        end_frame = min(len(f), int(round(end_sec * source_sr)))
        if end_frame <= start_frame:
            raise ValueError(f"Empty audio segment requested from {path}: {start_sec}..{end_sec}")
        f.seek(start_frame)
        wav = f.read(end_frame - start_frame, dtype="float32", always_2d=True).mean(axis=1)

    actual_start = start_frame / float(source_sr)
    actual_end = end_frame / float(source_sr)

    if source_sr != target_sr:
        g = math.gcd(source_sr, target_sr)
        wav = resample_poly(wav, target_sr // g, source_sr // g).astype(np.float32)

    return wav.astype(np.float32, copy=False), target_sr, actual_start, actual_end


def _linear_amplitude_to_dbfs(value: float, floor_dbfs: float = -120.0) -> float:
    """Convert a normalized linear amplitude to dBFS."""
    if not math.isfinite(value) or value <= 0.0:
        return floor_dbfs
    return max(floor_dbfs, 20.0 * math.log10(value))


def validate_silence_waveform(
    wav: np.ndarray,
    sample_rate: int,
    max_rms_dbfs: float = -35,
    max_peak_dbfs: float = -18,
    frame_ms: float = 20,
    active_frame_dbfs: float = -30,
    max_active_frame_ratio: float = 0.05,
) -> tuple[bool, dict[str, Any]]:
    """Reject crops with high energy, loud peaks or too many active frames."""
    wav = np.asarray(wav, dtype=np.float32).reshape(-1)
    if wav.size == 0 or sample_rate <= 0:
        return False, {"reason": "empty_waveform"}
    if not np.all(np.isfinite(wav)):
        return False, {"reason": "non_finite_samples"}

    abs_wav = np.abs(wav.astype(np.float64, copy=False))
    overall_rms = float(np.sqrt(np.mean(np.square(wav, dtype=np.float64))))
    peak = float(np.max(abs_wav))
    overall_rms_dbfs = _linear_amplitude_to_dbfs(overall_rms)
    peak_dbfs = _linear_amplitude_to_dbfs(peak)

    frame_length = max(1, int(round(sample_rate * frame_ms / 1000.0)))
    num_frames = int(math.ceil(len(wav) / frame_length))
    padded_length = num_frames * frame_length
    if padded_length != len(wav):
        framed_source = np.pad(wav, (0, padded_length - len(wav)))
    else:
        framed_source = wav

    frames = framed_source.reshape(num_frames, frame_length).astype(np.float64, copy=False)
    frame_rms = np.sqrt(np.mean(np.square(frames), axis=1))
    frame_dbfs = np.array([_linear_amplitude_to_dbfs(float(x)) for x in frame_rms])
    active_frame_count = int(np.count_nonzero(frame_dbfs > active_frame_dbfs))
    active_frame_ratio = active_frame_count / float(num_frames)

    passed_rms = overall_rms_dbfs <= max_rms_dbfs
    passed_peak = peak_dbfs <= max_peak_dbfs
    passed_active_frames = active_frame_ratio <= max_active_frame_ratio
    accepted = passed_rms and passed_peak and passed_active_frames

    metrics: dict[str, Any] = {
        "accepted": accepted,
        "overall_rms_dbfs": round(overall_rms_dbfs, 4),
        "peak_dbfs": round(peak_dbfs, 4),
        "active_frame_ratio": round(active_frame_ratio, 6),
        "active_frame_count": active_frame_count,
        "num_frames": num_frames,
        "frame_ms": frame_ms,
        "thresholds": {
            "max_rms_dbfs": max_rms_dbfs,
            "max_peak_dbfs": max_peak_dbfs,
            "active_frame_dbfs": active_frame_dbfs,
            "max_active_frame_ratio": max_active_frame_ratio,
        },
    }
    if not accepted:
        failed = []
        if not passed_rms:
            failed.append("rms")
        if not passed_peak:
            failed.append("peak")
        if not passed_active_frames:
            failed.append("active_frames")
        metrics["reason"] = "failed_" + "_and_".join(failed)

    return accepted, metrics


def _sample_verified_silence_component(
    rng: random.Random,
    candidate: dict[str, Any],
    requested_sec: float,
    target_sr: int,
) -> tuple[np.ndarray, dict[str, Any], dict[str, Any]]:
    """Sample one fixed-duration crop from one silence interval and verify it."""
    available = float(candidate["silence_available_sec"])
    if requested_sec <= 0:
        raise ValueError("requested_sec must be > 0")
    requested_samples = max(1, int(round(requested_sec * target_sr)))
    requested_sec = requested_samples / float(target_sr)
    available_samples = int(math.floor(available * target_sr + 1e-9))
    if available_samples < requested_samples:
        raise ValueError(
            f"Silence interval is too short: available={available:.6f}s, "
            f"requested={requested_sec:.6f}s"
        )

    interval_start = float(candidate["silence_start_sec"])
    interval_end = float(candidate["silence_end_sec"])
    latest_start = max(interval_start, interval_end - requested_sec)
    crop_start = (
        interval_start
        if latest_start <= interval_start
        else rng.uniform(interval_start, latest_start)
    )
    crop_end = crop_start + requested_sec

    wav, sr, actual_start, actual_end = read_audio_segment_mono(
        Path(str(candidate["source_audio_path"])),
        crop_start,
        crop_end,
        target_sr=target_sr,
    )
    if len(wav) == 0:
        raise ValueError("Sampled an empty silence waveform")

    if len(wav) < requested_samples:
        missing = requested_samples - len(wav)
        if missing > 2:
            raise ValueError(
                f"Resampled crop is too short by {missing} samples for requested duration"
            )
        wav = np.pad(wav, (0, missing), mode="edge")
    elif len(wav) > requested_samples:
        wav = wav[:requested_samples]

    accepted, silence_validation = validate_silence_waveform(wav, sr)
    silence_validation["enabled"] = True
    if not accepted:
        raise ValueError(f"waveform silence verification rejected crop: {silence_validation}")

    actual_duration = len(wav) / float(sr)
    metadata = {
        "dataset": candidate["dataset"],
        "split": candidate["split"],
        "source_id": candidate["source_id"],
        "source_audio_path": candidate["source_audio_path"],
        "source_silence_start_sec": round(float(candidate["silence_start_sec"]), 6),
        "source_silence_end_sec": round(float(candidate["silence_end_sec"]), 6),
        "crop_start_sec": round(actual_start, 6),
        "crop_end_sec": round(actual_end, 6),
        "requested_duration_sec": round(float(requested_sec), 6),
        "duration_sec": round(actual_duration, 6),
        "debug_json_path": candidate["debug_json_path"],
        "debug_location": candidate["debug_location"],
        "silence_validation": silence_validation,
    }
    return wav.astype(np.float32, copy=False), metadata, silence_validation


def _silence_components_are_similar(
    first_validation: dict[str, Any],
    second_validation: dict[str, Any],
    max_rms_diff_db: float,
    max_peak_diff_db: float,
    similarity_floor_dbfs: float,
) -> tuple[bool, dict[str, Any]]:
    """Compare two verified silence crops using their noise level and peak level."""
    first_rms = max(float(first_validation["overall_rms_dbfs"]), similarity_floor_dbfs)
    second_rms = max(float(second_validation["overall_rms_dbfs"]), similarity_floor_dbfs)
    first_peak = max(float(first_validation["peak_dbfs"]), similarity_floor_dbfs)
    second_peak = max(float(second_validation["peak_dbfs"]), similarity_floor_dbfs)

    rms_diff = abs(first_rms - second_rms)
    peak_diff = abs(first_peak - second_peak)
    accepted = rms_diff <= max_rms_diff_db and peak_diff <= max_peak_diff_db
    return accepted, {
        "accepted": accepted,
        "rms_diff_db": round(rms_diff, 4),
        "peak_diff_db": round(peak_diff, 4),
        "similarity_floor_dbfs": similarity_floor_dbfs,
        "thresholds": {
            "max_rms_diff_db": max_rms_diff_db,
            "max_peak_diff_db": max_peak_diff_db,
        },
    }


def sample_random_noise_or_silence_gaps(
    rng: random.Random,
    num_boundaries: int,
    gap_sec_range: tuple[float, float],
    target_sr: int,
    noise_probability: float,
    noise_dbfs_range: tuple[float, float],
) -> tuple[list[np.ndarray], list[float], list[dict[str, Any]]]:
    """Use a separate seed per gap so the generated noise can be reproduced."""
    if num_boundaries <= 0:
        return [], [], []
    if target_sr <= 0:
        raise ValueError("target_sr must be > 0")
    if not 0.0 <= noise_probability <= 1.0:
        raise ValueError("noise_probability must be between 0 and 1")

    gap_lo, gap_hi = gap_sec_range
    noise_lo, noise_hi = noise_dbfs_range
    if noise_lo > noise_hi:
        raise ValueError("noise_dbfs_range must satisfy min_dbfs <= max_dbfs")
    if noise_hi > 0:
        raise ValueError("noise_dbfs_range values must be <= 0 dBFS")

    gap_wavs: list[np.ndarray] = []
    gap_secs: list[float] = []
    gap_metadata: list[dict[str, Any]] = []

    for boundary_idx in range(num_boundaries):
        requested_sec = gap_lo if abs(gap_hi - gap_lo) < 1e-12 else rng.uniform(gap_lo, gap_hi)
        num_samples = max(1, int(round(requested_sec * target_sr)))
        actual_sec = num_samples / float(target_sr)

        if rng.random() < noise_probability:
            target_rms_dbfs = (
                noise_lo if abs(noise_hi - noise_lo) < 1e-12 else rng.uniform(noise_lo, noise_hi)
            )
            target_rms = 10.0 ** (target_rms_dbfs / 20.0)

            noise_seed = rng.getrandbits(64)
            noise_rng = np.random.default_rng(noise_seed)
            wav = noise_rng.standard_normal(num_samples).astype(np.float32)
            current_rms = float(np.sqrt(np.mean(np.square(wav, dtype=np.float64))))
            if current_rms <= 0.0 or not math.isfinite(current_rms):
                raise RuntimeError("Could not generate a valid low-level noise gap")
            wav = (wav * (target_rms / current_rms)).astype(np.float32, copy=False)
            wav = np.clip(wav, -1.0, 1.0).astype(np.float32, copy=False)

            measured_rms = float(np.sqrt(np.mean(np.square(wav, dtype=np.float64))))
            measured_rms_dbfs = _linear_amplitude_to_dbfs(measured_rms)
            metadata = {
                "boundary_index": boundary_idx,
                "assembly_mode": "synthetic_low_level_noise",
                "gap_type": "low_level_noise",
                "requested_duration_sec": round(float(requested_sec), 6),
                "duration_sec": round(actual_sec, 6),
                "target_rms_dbfs": round(float(target_rms_dbfs), 4),
                "measured_rms_dbfs": round(float(measured_rms_dbfs), 4),
                "noise_distribution": "gaussian",
                "noise_seed": int(noise_seed),
            }
        else:
            wav = np.zeros(num_samples, dtype=np.float32)
            metadata = {
                "boundary_index": boundary_idx,
                "assembly_mode": "synthetic_silence",
                "gap_type": "silence",
                "requested_duration_sec": round(float(requested_sec), 6),
                "duration_sec": round(actual_sec, 6),
            }

        gap_wavs.append(wav)
        gap_secs.append(actual_sec)
        gap_metadata.append(metadata)

    return gap_wavs, gap_secs, gap_metadata


def _verified_gap(rng, pool, samples, sr, *, max_tries=100, allow_two_parts=True):
    """Try a single crop first, then combine two crops of similar loudness."""

    def capacity(candidate):
        return math.floor(candidate["silence_available_sec"] * sr + 1e-9)

    def crop(candidate, length):
        return _sample_verified_silence_component(rng, candidate, length / sr, sr)

    candidates = [item for item in pool if capacity(item) >= samples]
    rng.shuffle(candidates)
    for candidate in candidates[:max_tries]:
        try:
            wav, meta, validation = crop(candidate, samples)
        except (ValueError, RuntimeError, OSError):
            continue
        return wav, {
            **meta,
            "assembly_mode": "single",
            "components": [meta],
            "component_count": 1,
            "silence_validation": validation,
        }

    minimum = max(1, math.ceil(0.1 * sr))
    if not allow_two_parts or samples < 2 * minimum:
        raise ValueError("No verified silence interval is long enough")
    for _ in range(max_tries):
        first = rng.choice(pool)
        second = rng.choice([c for c in pool if c is not first]) if len(pool) > 1 else first
        lo, hi = max(minimum, samples - capacity(second)), min(samples - minimum, capacity(first))
        if hi < lo:
            continue
        split = rng.randint(lo, hi)
        try:
            left, left_meta, v1 = crop(first, split)
            right, right_meta, v2 = crop(second, samples - split)
        except (ValueError, RuntimeError, OSError):
            continue
        similar, comparison = _silence_components_are_similar(v1, v2, 6, 9, -80)
        if not similar:
            continue
        wav = np.concatenate([left, right])
        accepted, validation = validate_silence_waveform(wav, sr)
        if accepted:
            validation["enabled"] = True
            return wav, {
                "assembly_mode": "two_part",
                "component_count": 2,
                "components": [left_meta, right_meta],
                "duration_sec": round(samples / sr, 6),
                "requested_duration_sec": round(samples / sr, 6),
                "component_similarity": comparison,
                "silence_validation": validation,
            }
    raise ValueError("No suitable pair of verified silence intervals")


def sample_real_silence_gaps(rng, pool, count, gap_range, sr, allow_two_parts=True):
    low, high = gap_range
    gaps, metadata = [], []
    for i in range(count):
        duration = low if low == high else rng.uniform(low, high)
        samples = max(1, round(duration * sr))
        wav, details = _verified_gap(rng, pool, samples, sr, allow_two_parts=allow_two_parts)
        gaps.append(wav)
        metadata.append({"boundary_index": i, **details})
    return gaps, [len(wav) / sr for wav in gaps], metadata
