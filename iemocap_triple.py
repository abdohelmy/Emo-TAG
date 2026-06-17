from pathlib import Path
import json
import random
import re

import numpy as np
import soundfile as sf


# =========================
# Helpers
# =========================

def make_safe_id(x: str) -> str:
    x = str(x)
    x = Path(x).stem
    x = re.sub(r"[^a-zA-Z0-9_\-]+", "_", x)
    return x


def load_jsonl(path: Path):
    records = []

    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))

    return records


def resolve_audio_path(record, base_dir: Path | None = None):
    event = record["events"][0] if record.get("events") else {}

    candidates = [
        record.get("audio_path"),
        record.get("trimmed_wav"),
        event.get("trimmed_wav"),
        record.get("original_audio_path"),
        event.get("source_wav"),
    ]

    for c in candidates:
        if not c:
            continue

        paths_to_try = [Path(c)]

        if base_dir is not None:
            paths_to_try.append(base_dir / c)

        for p in paths_to_try:
            if p.exists():
                return p

    return None


def read_audio_mono(audio_path: Path, target_sr: int):
    y, sr = sf.read(audio_path, dtype="float32")

    if y.ndim > 1:
        y = y.mean(axis=1)

    if sr != target_sr:
        raise ValueError(
            f"Expected sample rate {target_sr}, got {sr} for {audio_path}"
        )

    return y.astype(np.float32)


def get_original_speaker_key(event):
    session = event.get("session", "unknown_session")
    speaker_code = event.get("speaker_code", event.get("speaker", "unknown_speaker"))
    return f"{session}_{speaker_code}"


def make_speaker_mapping(events):
    speaker_keys = []

    for e in events:
        key = get_original_speaker_key(e)

        if key not in speaker_keys:
            speaker_keys.append(key)

    return {
        key: f"speaker{i + 1}"
        for i, key in enumerate(speaker_keys)
    }


def build_target_text(events):
    parts = []

    for e in sorted(events, key=lambda x: x["start"]):
        tone = str(e.get("tone", "unclear vocal tone")).strip()
        tone = re.sub(r"^\[tone\]\s*:?\s*", "", tone, flags=re.IGNORECASE).strip()

        text = (
            f'[speech] <{e["speaker"]}>: "{e["utterance"]}" '
            f'from <|{e["start"]:.2f}|>s to <|{e["end"]:.2f}|>s, '
            f'[tone] {tone}, '
            f'[emotion] {e["emotion"]}.'
        )
        parts.append(text)

    return " ".join(parts)


# =========================
# Main concatenation
# =========================

def concatenate_all_utterances_per_session(
    input_jsonl: Path,
    output_jsonl: Path,
    output_audio_dir: Path,
    base_dir: Path | None = None,

    sr: int = 16000,
    silence_sec: float = 0.3,
    num_utterances_per_sample: int = 3,
    seed: int = 42,

    keep_leftovers: bool = False,
):
    random.seed(seed)

    output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    output_audio_dir.mkdir(parents=True, exist_ok=True)

    records = load_jsonl(input_jsonl)

    by_session = {}

    for record in records:
        if not record.get("events"):
            continue

        event = record["events"][0]
        if event.get("emotion") == "xxx" or event.get("emotion") == "oth":
            continue
        session = event.get("session", "unknown_session")

        by_session.setdefault(session, []).append(record)

    silence = np.zeros(int(silence_sec * sr), dtype=np.float32)

    written = 0
    skipped_sessions = 0
    skipped_missing_audio = 0
    skipped_bad_audio = 0
    leftover_count = 0

    with output_jsonl.open("w", encoding="utf-8") as fout:
        for session, session_records in sorted(by_session.items()):
            if len(session_records) < num_utterances_per_sample and not keep_leftovers:
                print(f"[SKIP] {session}: fewer than {num_utterances_per_sample} utterances")
                skipped_sessions += 1
                continue

            session_records_shuffled = session_records[:]
            random.shuffle(session_records_shuffled)

            groups = []

            for i in range(0, len(session_records_shuffled), num_utterances_per_sample):
                group = session_records_shuffled[i:i + num_utterances_per_sample]

                if len(group) < num_utterances_per_sample:
                    leftover_count += len(group)

                    if keep_leftovers:
                        groups.append(group)

                    continue

                groups.append(group)

            for sample_idx, chosen in enumerate(groups):
                chosen_events = [r["events"][0] for r in chosen]
                speaker_map = make_speaker_mapping(chosen_events)

                all_audio = []
                new_events = []
                current_time = 0.0
                source_record_ids = []

                failed = False

                for i, record in enumerate(chosen):
                    event = record["events"][0]

                    audio_path = resolve_audio_path(
                        record,
                        base_dir=base_dir,
                    )

                    if audio_path is None:
                        print(f"[SKIP] Missing audio for record: {record.get('id')}")
                        skipped_missing_audio += 1
                        failed = True
                        break

                    try:
                        y = read_audio_mono(audio_path, target_sr=sr)
                    except Exception as ex:
                        print(f"[SKIP] Bad audio {audio_path}: {ex}")
                        skipped_bad_audio += 1
                        failed = True
                        break

                    duration = len(y) / sr
                    start = current_time
                    end = current_time + duration

                    speaker_key = get_original_speaker_key(event)
                    speaker = speaker_map[speaker_key]

                    new_event = {
                        "type": "speech_emotion",
                        "dataset": event.get("dataset", "IEMOCAP"),
                        "session": event.get("session"),
                        "dialogue_id": event.get("dialogue_id"),
                        "utterance_id": event.get("utterance_id"),
                        "source_record_id": record.get("id"),

                        "speaker": speaker,
                        "original_speaker_key": speaker_key,
                        "speaker_code": event.get("speaker_code"),

                        "utterance": event.get("utterance", ""),
                        "tone": event.get("best_tone_output", "unclear vocal tone"),
                        "emotion": event.get("emotion"),
                        "valence": event.get("valence"),
                        "activation": event.get("activation"),
                        "dominance": event.get("dominance"),

                        "start": round(start, 3),
                        "end": round(end, 3),

                        "source_audio_path": str(audio_path),
                    }

                    new_events.append(new_event)
                    source_record_ids.append(record["id"])

                    all_audio.append(y)

                    if i < len(chosen) - 1:
                        all_audio.append(silence)
                        current_time = end + silence_sec
                    else:
                        current_time = end

                if failed:
                    continue

                sample_id = (
                    f"{session}_group{sample_idx:05d}_"
                    f"{'_'.join(source_record_ids)}"
                )
                sample_id = make_safe_id(sample_id)

                sample_audio = np.concatenate(all_audio).astype(np.float32)
                sample_audio_path = output_audio_dir / f"{sample_id}.wav"

                sf.write(sample_audio_path, sample_audio, sr)

                concatenated_target_text = build_target_text(new_events)

                record_out = {
                    "id": sample_id,
                    "dataset": "IEMOCAP",
                    "split": f"grouped{len(chosen)}_by_session",
                    "session": session,
                    "num_segments": len(chosen),
                    "audio_path": str(sample_audio_path),
                    "source_record_ids": source_record_ids,
                    "speaker_mapping": speaker_map,
                    "silence_sec": silence_sec,
                    "events": new_events,
                    "target_text": concatenated_target_text,
                    "concatenated_target_text": concatenated_target_text,
                    "instruction": (
                        "Transcribe the timestamped speech, vocal tone, and emotion labels "
                        "in the audio."
                    ),
                }

                fout.write(json.dumps(record_out, ensure_ascii=False) + "\n")
                written += 1

                if written % 25 == 0:
                    print(f"[OK] Written {written} samples")

    print(f"Saved JSONL: {output_jsonl}")
    print(f"Saved audio to: {output_audio_dir}")
    print(f"Written samples: {written}")
    print(f"Skipped sessions: {skipped_sessions}")
    print(f"Skipped missing audio: {skipped_missing_audio}")
    print(f"Skipped bad audio: {skipped_bad_audio}")
    print(f"Leftover utterances not used: {leftover_count if not keep_leftovers else 0}")


if __name__ == "__main__":
    concatenate_all_utterances_per_session(
        input_jsonl=Path(
            "/home/es.aau.dk/yi43jj/emo/AffectGPT/AffectGPT/my_affectgpt/emo_datasets/iemocap_insertion_rejection_final/iemocap_train_fixed.jsonl"
        ),
        output_jsonl=Path(
            "/home/es.aau.dk/yi43jj/emo/AffectGPT/AffectGPT/my_affectgpt/emo_datasets/iemocap_triple/iemocap_triple_train2.jsonl"
        ),
        output_audio_dir=Path(
            "/home/es.aau.dk/yi43jj/emo/AffectGPT/AffectGPT/my_affectgpt/emo_datasets/iemocap_triple/audio"
        ),
        base_dir=Path("/home/es.aau.dk/yi43jj/emo/AffectGPT/AffectGPT/my_affectgpt/emo_datasets"),
        sr=16000,
        silence_sec=0.3,
        num_utterances_per_sample=3,
        seed=42,
        keep_leftovers=True,
    )