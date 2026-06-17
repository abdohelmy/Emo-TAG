from pathlib import Path
from collections import defaultdict
import argparse
import json
import re
import subprocess
import math

import pandas as pd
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


def normalize_name(x: str) -> str:
    return re.sub(r"\s+", " ", str(x).strip())


def escape_text_for_target(text: str) -> str:
    """
    Keep target_text valid when utterance contains double quotes.
    """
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
            prev["end"] = round(max(safe_float(prev["end"]), safe_float(seg["end"])), 3)
        else:
            merged.append(dict(seg))

    return merged


# ============================================================
# MELD metadata parsing
# ============================================================

def read_meld_csv(csv_path: Path, split_name: str = "test"):
    df = pd.read_csv(csv_path)
    df.columns = [str(c).strip() for c in df.columns]

    def pick_col(candidates, required=True):
        for c in candidates:
            if c in df.columns:
                return c
        if required:
            raise ValueError(f"Missing required column. Tried: {candidates}")
        return None

    dialogue_col = pick_col(["Dialogue_ID", "Old_Dialogue_ID"])
    utterance_id_col = pick_col(["Utterance_ID", "Old_Utterance_ID"])
    speaker_col = pick_col(["Speaker", "Actor", "Actor_Name", "Speaker_Name"], required=False)
    utterance_col = pick_col(["Utterance", "Text"], required=False)
    emotion_col = pick_col(["Emotion", "Label", "emotion", "label"], required=False)
    sentiment_col = pick_col(["Sentiment"], required=False)

    items = []

    for idx, row in df.iterrows():
        dialogue_id = row[dialogue_col]
        utterance_id = row[utterance_id_col]

        utterance = ""
        if utterance_col is not None and pd.notna(row[utterance_col]):
            utterance = str(row[utterance_col]).strip()

        emotion = ""
        if emotion_col is not None and pd.notna(row[emotion_col]):
            emotion = str(row[emotion_col]).strip()

        speaker_name = ""
        if speaker_col is not None and pd.notna(row[speaker_col]):
            speaker_name = normalize_name(row[speaker_col])

        sentiment = None
        if sentiment_col is not None and pd.notna(row[sentiment_col]):
            sentiment = str(row[sentiment_col]).strip()

        items.append({
            "split": split_name,
            "row_index": int(idx),
            "dialogue_id": int(dialogue_id),
            "utterance_id": int(utterance_id),
            "speaker_name": speaker_name,
            "utterance": utterance,
            "emotion": emotion,
            "sentiment": sentiment,
            "source_csv": str(csv_path),
        })

    return items


# ============================================================
# Media lookup
# ============================================================

def build_media_stem_index(media_root: Path):
    exts = {".wav", ".mp3", ".flac", ".m4a", ".mp4", ".avi", ".mov", ".mkv"}
    index = defaultdict(list)

    for p in media_root.rglob("*"):
        if p.is_file() and p.suffix.lower() in exts:
            index[p.stem.lower()].append(p)

    return dict(index)


def find_meld_media_path(item, media_index):
    d = item["dialogue_id"]
    u = item["utterance_id"]

    candidate_stems = [
        f"dia{d}_utt{u}",
        f"dia{d}_utt{u:04d}",
        f"dialogue_{d}_utt_{u}",
        f"dialogue{d}_utt{u}",
        f"{d}_{u}",
    ]

    for stem in candidate_stems:
        paths = media_index.get(stem.lower(), [])
        if paths:
            paths = sorted(
                paths,
                key=lambda p: (
                    p.suffix.lower() not in {".wav", ".flac", ".mp3", ".m4a"},
                    str(p),
                ),
            )
            return paths[0]

    return None


# ============================================================
# Audio extraction / loading
# ============================================================

def extract_audio_to_wav(
    source_media: Path,
    out_wav: Path,
    sr: int = 16000,
    overwrite: bool = False,
):
    out_wav.parent.mkdir(parents=True, exist_ok=True)

    if out_wav.exists() and not overwrite:
        return True

    cmd = [
        "ffmpeg", "-y",
        "-i", str(source_media),
        "-ac", "1",
        "-ar", str(sr),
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
        if seg["end"] > seg["start"]
    ]


# ============================================================
# Target formatting
# ============================================================

def build_test_target_text(utterance: str, timestamps, emotion: str):
    """
    Final format:
    [speech] <speaker1>: "..." from <|start|>s to <|end|>s, [emotion] emotion.

    If there are multiple VAD regions, the target still uses the overall speech span,
    because the utterance text is one full utterance.
    """
    utterance = escape_text_for_target(utterance)
    emotion = "" if emotion is None else str(emotion).strip()

    if timestamps:
        start = safe_float(timestamps[0]["start"], 0.0)
        end = safe_float(timestamps[-1]["end"], start)
    else:
        start = 0.0
        end = 0.0

    return (
        f'[speech] <speaker1>: "{utterance}" '
        f'from <|{start:.2f}|>s to <|{end:.2f}|>s, '
        f'[emotion] {emotion}.'
    )


def make_keep_all_fallback_timestamps(audio_duration: float):
    audio_duration = max(0.0, safe_float(audio_duration, 0.0))
    return [
        {
            "start": 0.0,
            "end": round(audio_duration, 3),
        }
    ]


# ============================================================
# Main test-data pipeline
# ============================================================

def build_meld_test_vad_only_jsonl(
    test_csv_path: Path,
    test_media_root: Path,
    output_root: Path,
    sr: int = 16000,

    vad_threshold: float = 0.35,
    min_speech_duration_ms: int = 120,
    speech_pad_ms: int = 60,
    merge_vad_gap_sec: float = 0.10,

    overwrite_audio: bool = False,
    max_samples: int | None = None,
):
    output_root = Path(output_root)
    output_wav_dir = output_root / "source_wav"
    output_jsonl = output_root / "MELD_test.jsonl"

    output_root.mkdir(parents=True, exist_ok=True)
    output_wav_dir.mkdir(parents=True, exist_ok=True)

    items = read_meld_csv(test_csv_path, split_name="test")

    if max_samples is not None:
        items = items[:max_samples]

    media_index = build_media_stem_index(test_media_root)

    vad_model, get_speech_timestamps, read_audio = load_silero_vad()

    stats = {
        "num_rows": len(items),
        "num_written": 0,
        "num_found_media": 0,
        "num_missing_media": 0,
        "num_audio_ok": 0,
        "num_audio_failed": 0,
        "num_vad_found_speech": 0,
        "num_vad_empty_fallback_full_audio": 0,
        "num_missing_media_fallback_zero": 0,
    }

    with output_jsonl.open("w", encoding="utf-8") as f:
        for idx, item in enumerate(items):
            sample_id = make_safe_id(
                f"meld_test_dia{item['dialogue_id']}_utt{item['utterance_id']}"
            )

            media_path = find_meld_media_path(item, media_index)

            source_wav_path = output_wav_dir / f"{sample_id}.wav"
            audio_path = source_wav_path.relative_to(output_root)

            timestamps = []
            audio_duration = 0.0

            if media_path is None:
                stats["num_missing_media"] += 1
                stats["num_missing_media_fallback_zero"] += 1
                timestamps = [{"start": 0.0, "end": 0.0}]

            else:
                stats["num_found_media"] += 1

                ok = extract_audio_to_wav(
                    source_media=media_path,
                    out_wav=source_wav_path,
                    sr=sr,
                    overwrite=overwrite_audio,
                )

                if not ok:
                    stats["num_audio_failed"] += 1
                    timestamps = [{"start": 0.0, "end": 0.0}]

                else:
                    try:
                        y_full, loaded_sr = load_wav_mono(source_wav_path)

                        if loaded_sr != sr:
                            raise ValueError(f"Expected {sr} Hz but got {loaded_sr}")

                        audio_duration = len(y_full) / sr
                        stats["num_audio_ok"] += 1

                        vad_segments = get_speech_timestamps_silero(
                            wav_path=source_wav_path,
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

                        if len(vad_segments) > 0:
                            timestamps = vad_segments
                            stats["num_vad_found_speech"] += 1
                        else:
                            # Important: never skip test samples.
                            # If VAD fails, keep the sample and use full audio.
                            timestamps = make_keep_all_fallback_timestamps(audio_duration)
                            stats["num_vad_empty_fallback_full_audio"] += 1

                    except Exception:
                        stats["num_audio_failed"] += 1
                        timestamps = [{"start": 0.0, "end": 0.0}]

            target_text = build_test_target_text(
                utterance=item["utterance"],
                timestamps=timestamps,
                emotion=item["emotion"],
            )

            # Strict compact final output:
            # only utterance text, timestamps, emotion, and target_text.
            record = {
                "id": sample_id,
                "audio_path": str(audio_path),
                "utterance": item["utterance"],
                "timestamps": timestamps,
                "emotion": item["emotion"],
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
        "--test_csv_path",
        type=str,
        required=False,
        help="Path to MELD test_sent_emo.csv or equivalent test CSV.",
    )
    parser.add_argument(
        "--test_media_root",
        type=str,
        required=False,
        help="Root directory containing test media clips.",
    )
    parser.add_argument(
        "--output_root",
        type=str,
        required=False,
        help="Output directory.",
    )

    parser.add_argument("--sr", type=int, default=16000)

    parser.add_argument("--vad_threshold", type=float, default=0.35)
    parser.add_argument("--min_speech_duration_ms", type=int, default=120)
    parser.add_argument("--speech_pad_ms", type=int, default=60)
    parser.add_argument("--merge_vad_gap_sec", type=float, default=0.10)

    parser.add_argument("--overwrite_audio", action="store_true")
    parser.add_argument("--max_samples", type=int, default=None)

    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    build_meld_test_vad_only_jsonl(
        test_csv_path=Path("/home/es.aau.dk/yi43jj/emo/AffectGPT/AffectGPT/my_affectgpt/emo_datasets/MELD/MELD.Raw/test_sent_emo.csv"),
        test_media_root=Path("/home/es.aau.dk/yi43jj/emo/AffectGPT/AffectGPT/my_affectgpt/emo_datasets/MELD/MELD.Raw/output_repeated_splits_test"),
        output_root=Path("./meld_test"),
        sr=args.sr,
        vad_threshold=args.vad_threshold,
        min_speech_duration_ms=args.min_speech_duration_ms,
        speech_pad_ms=args.speech_pad_ms,
        merge_vad_gap_sec=args.merge_vad_gap_sec,
        overwrite_audio=args.overwrite_audio,
        max_samples=args.max_samples,
    )