from pathlib import Path
import argparse
import json
import re
import subprocess
import math

import soundfile as sf
import torch


# ============================================================
# Generic helpers
# ============================================================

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


def escape_text_for_target(text: str):
    text = "" if text is None else str(text)
    text = text.replace("\\", "\\\\")
    text = text.replace('"', '\\"')
    return text


def merge_intervals(intervals, gap_sec=0.10):
    if not intervals:
        return []

    intervals = sorted(intervals, key=lambda x: x["start"])
    merged = [dict(intervals[0])]

    for seg in intervals[1:]:
        prev = merged[-1]

        if safe_float(seg["start"]) - safe_float(prev["end"]) <= gap_sec:
            prev["end"] = round(
                max(safe_float(prev["end"]), safe_float(seg["end"])),
                3,
            )
        else:
            merged.append(dict(seg))

    return merged


# ============================================================
# IEMOCAP parsing
# ============================================================

def parse_iemocap_emoeval_file(path: Path):
    """
    Parses lines like:
    [6.2901 - 8.2357] Ses01F_impro01_F000 neu [2.5000, 2.5000, 2.5000]
    """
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
            speaker_code = utt_id.split("_")[-1][0] if "_" in utt_id else ""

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
    """
    Parses lines like:
    Ses01F_impro01_F000 [6.2901-8.2357]: Excuse me.
    """
    trans = {}

    if not path.exists():
        return trans

    pattern = re.compile(
        r"^(?P<utt_id>\S+)\s+\[[^\]]+\]\s*:\s*(?P<text>.*)$"
    )

    with path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            m = pattern.match(line)

            if m:
                trans[m.group("utt_id")] = m.group("text").strip()

    return trans


def collect_iemocap_session5_items(iemocap_root: Path):
    """
    Collect only Session5, since Session5 is your IEMOCAP test set.

    Expected structure:
    IEMOCAP_full_release/
      Session5/
        dialog/
          EmoEvaluation/
          transcriptions/
          wav/
    """
    session_dir = iemocap_root / "Session5"
    session = "Session5"

    emoeval_dir = session_dir / "dialog" / "EmoEvaluation"
    trans_dir = session_dir / "dialog" / "transcriptions"
    wav_dir = session_dir / "dialog" / "wav"

    if not emoeval_dir.exists():
        raise FileNotFoundError(f"Missing EmoEvaluation dir: {emoeval_dir}")

    all_items = []

    for emoeval_file in sorted(emoeval_dir.glob("*.txt")):
        dialogue_id = emoeval_file.stem

        dialogue_wav = wav_dir / f"{dialogue_id}.wav"
        trans_path = trans_dir / f"{dialogue_id}.txt"

        trans = parse_iemocap_transcription_file(trans_path)
        items = parse_iemocap_emoeval_file(emoeval_file)

        for item in items:
            item["session"] = session
            item["dialogue_wav"] = str(dialogue_wav)
            item["transcription_file"] = str(trans_path)
            item["utterance"] = trans.get(item["utt_id"], "")

        all_items.extend(items)

    all_items = sorted(
        all_items,
        key=lambda x: (
            x["session"],
            x["dialogue_id"],
            x["start"],
            x["utt_id"],
        ),
    )

    return all_items


# ============================================================
# Audio helpers
# ============================================================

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

    if end_sec <= start_sec:
        return False

    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(source_wav),
        "-ss",
        f"{start_sec:.3f}",
        "-to",
        f"{end_sec:.3f}",
        "-ac",
        "1",
        "-ar",
        str(sr),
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
    except Exception:
        return False


def load_wav_mono(wav_path: Path):
    y, sr = sf.read(wav_path, dtype="float32")

    if y.ndim > 1:
        y = y.mean(axis=1)

    return y, sr


# ============================================================
# Silero VAD
# ============================================================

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
    min_speech_duration_ms: int = 80,
    speech_pad_ms: int = 120,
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
        if seg["end"] > seg["start"]
    ]


def fallback_full_audio_timestamps(duration_sec: float):
    duration_sec = max(0.0, safe_float(duration_sec, 0.0))

    return [
        {
            "start": 0.0,
            "end": round(duration_sec, 3),
        }
    ]


# ============================================================
# Target formatting
# ============================================================

def build_iemocap_test_target_text(
    utterance: str,
    timestamps,
    emotion: str,
    speaker: str = "speaker1",
):
    utterance = escape_text_for_target(utterance)
    emotion = "" if emotion is None else str(emotion).strip()

    if timestamps:
        start = safe_float(timestamps[0]["start"], 0.0)
        end = safe_float(timestamps[-1]["end"], start)
    else:
        start = 0.0
        end = 0.0

    return (
        f'[speech] <{speaker}>: "{utterance}" '
        f'from <|{start:.2f}|>s to <|{end:.2f}|>s, '
        f'[emotion] {emotion}.'
    )


# ============================================================
# Main Session5 VAD-only test pipeline
# ============================================================

def build_iemocap_session5_test_vad_only_jsonl(
    iemocap_root: Path,
    output_root: Path,

    sr: int = 16000,

    vad_threshold: float = 0.25,
    min_speech_duration_ms: int = 80,
    speech_pad_ms: int = 120,
    merge_vad_gap_sec: float = 0.10,

    overwrite_audio: bool = False,
    max_samples: int | None = None,
):
    output_root = Path(output_root)
    output_wav_dir = output_root / "utterance_wav"
    output_jsonl = output_root / "iemocap_test.jsonl"

    output_root.mkdir(parents=True, exist_ok=True)
    output_wav_dir.mkdir(parents=True, exist_ok=True)

    items = collect_iemocap_session5_items(iemocap_root)

    if max_samples is not None:
        items = items[:max_samples]

    vad_model, get_speech_timestamps, read_audio = load_silero_vad()

    stats = {
        "num_items": len(items),
        "num_written": 0,

        "num_dialogue_wav_exists": 0,
        "num_dialogue_wav_missing": 0,

        "num_cut_ok": 0,
        "num_cut_failed": 0,

        "num_vad_found_speech": 0,
        "num_vad_empty_fallback_full_audio": 0,

        "num_audio_load_failed_fallback_annotation_duration": 0,
        "num_invalid_annotation_duration_fallback_zero": 0,
    }

    with output_jsonl.open("w", encoding="utf-8") as f:
        for item in items:
            utt_id = item["utt_id"]
            sample_id = make_safe_id(utt_id)

            dialogue_wav = Path(item["dialogue_wav"])

            ann_start = safe_float(item["start"], 0.0)
            ann_end = safe_float(item["end"], ann_start)
            ann_duration = max(0.0, ann_end - ann_start)

            if ann_duration <= 0:
                stats["num_invalid_annotation_duration_fallback_zero"] += 1

            out_wav = output_wav_dir / f"{sample_id}.wav"
            audio_path = out_wav.relative_to(output_root)

            timestamps = None
            audio_duration = ann_duration

            if not dialogue_wav.exists():
                stats["num_dialogue_wav_missing"] += 1

                # Never skip test samples.
                timestamps = fallback_full_audio_timestamps(ann_duration)

            else:
                stats["num_dialogue_wav_exists"] += 1

                cut_ok = cut_wav_segment(
                    source_wav=dialogue_wav,
                    out_wav=out_wav,
                    start_sec=ann_start,
                    end_sec=ann_end,
                    sr=sr,
                    overwrite=overwrite_audio,
                )

                if not cut_ok:
                    stats["num_cut_failed"] += 1

                    # Never skip test samples.
                    timestamps = fallback_full_audio_timestamps(ann_duration)

                else:
                    stats["num_cut_ok"] += 1

                    try:
                        y, loaded_sr = load_wav_mono(out_wav)

                        if loaded_sr != sr:
                            raise ValueError(f"Expected {sr} Hz but got {loaded_sr}")

                        audio_duration = len(y) / sr

                        vad_segments = get_speech_timestamps_silero(
                            wav_path=out_wav,
                            model=vad_model,
                            get_speech_timestamps=get_speech_timestamps,
                            read_audio=read_audio,
                            sr=sr,
                            threshold=vad_threshold,
                            min_speech_duration_ms=min_speech_duration_ms,
                            speech_pad_ms=speech_pad_ms,
                        )

                        vad_segments = merge_intervals(
                            vad_segments,
                            gap_sec=merge_vad_gap_sec,
                        )

                        if vad_segments:
                            timestamps = vad_segments
                            stats["num_vad_found_speech"] += 1
                        else:
                            # Never skip test samples.
                            timestamps = fallback_full_audio_timestamps(audio_duration)
                            stats["num_vad_empty_fallback_full_audio"] += 1

                    except Exception:
                        stats["num_audio_load_failed_fallback_annotation_duration"] += 1

                        # Never skip test samples.
                        timestamps = fallback_full_audio_timestamps(ann_duration)

            target_text = build_iemocap_test_target_text(
                utterance=item.get("utterance", ""),
                timestamps=timestamps,
                emotion=item.get("emotion", ""),
                speaker="speaker1",
            )

            record = {
                "id": sample_id,
                "audio_path": str(audio_path),
                "utterance": item.get("utterance", ""),
                "timestamps": timestamps,
                "emotion": item.get("emotion", ""),
                "final_target_text": target_text,
            }

            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            stats["num_written"] += 1

            if stats["num_written"] % 100 == 0:
                print(f"[OK] Written {stats['num_written']} / {len(items)} records")

    print(f"Saved JSONL: {output_jsonl}")
    print(json.dumps(stats, indent=2, ensure_ascii=False))

    return output_jsonl, stats


# ============================================================
# CLI
# ============================================================

def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--iemocap_root",
        type=str,
        required=False,
        help="Path to IEMOCAP_full_release.",
    )

    parser.add_argument(
        "--output_root",
        type=str,
        required=False,
        help="Output directory.",
    )

    parser.add_argument("--sr", type=int, default=16000)

    parser.add_argument("--vad_threshold", type=float, default=0.25)
    parser.add_argument("--min_speech_duration_ms", type=int, default=80)
    parser.add_argument("--speech_pad_ms", type=int, default=120)
    parser.add_argument("--merge_vad_gap_sec", type=float, default=0.10)

    parser.add_argument("--overwrite_audio", action="store_true")
    parser.add_argument("--max_samples", type=int, default=None)

    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    build_iemocap_session5_test_vad_only_jsonl(
        iemocap_root=Path("./IEMOCAP/IEMOCAP_full_release"),
        output_root=Path("./iemocap_test"),

        sr=args.sr,

        vad_threshold=args.vad_threshold,
        min_speech_duration_ms=args.min_speech_duration_ms,
        speech_pad_ms=args.speech_pad_ms,
        merge_vad_gap_sec=args.merge_vad_gap_sec,

        overwrite_audio=args.overwrite_audio,
        max_samples=args.max_samples,
    )