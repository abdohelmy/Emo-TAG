"""Add tone descriptions to cleaned IEMOCAP utterances and write training targets."""

import json
from pathlib import Path

import torch

from emote.tone import (
    disabled_acoustic_features,
    extract_speech_tone_from_flamingo_raw_with_qwen,
    generate_flamingo_tone,
    is_wrong_tone_output,
    load_flamingo_next,
    load_tone_extractor_llm,
    strip_tone_prefix,
)

# Target formatting


def build_target_text(event, timestamp_mode: str = "final_audio"):
    tone = strip_tone_prefix(event["tone"])

    if timestamp_mode == "original_window_audio":
        start = event["speech_start_window_audio"]
        end = event["speech_end_window_audio"]
    else:
        start = event["speech_start_final_audio"]
        end = event["speech_end_final_audio"]

    text = (
        f'[speech] <{event["speaker"]}>: "{event["utterance"]}" '
        f'from <|{start:.2f}|>s to <|{end:.2f}|>s, '
        f'[tone] {tone}, '
        f'[emotion] {event["emotion"]}.'
    )

    return text


# Main tone annotation pipeline

def read_jsonl(path: Path):
    rows = []
    if path is None or not Path(path).exists():
        return rows
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def load_jsonl_by_id(path: Path):
    out = {}
    for row in read_jsonl(path):
        row_id = row.get("id")
        if row_id is not None:
            out[str(row_id)] = row
    return out


def ensure_event_from_record(record: dict):
    """Reconstruct the event from top-level fields for older audio manifests."""
    event = dict(record.get("event") or {})
    if event:
        return event

    sample_id = record.get("id", "")
    return {
        "type": "speech_emotion",
        "dataset": record.get("dataset", "IEMOCAP"),
        "split": record.get("split", "all"),
        "id": sample_id,
        "speaker": record.get("speaker", "speaker1"),
        "speaker_code": record.get("speaker_code", ""),
        "utterance": record.get("utterance", ""),
        "emotion": record.get("emotion", ""),
        "tone": "[tone]: pending tone annotation",
        "speech_start_final_audio": record.get("speech_start_final_audio", 0.0),
        "speech_end_final_audio": record.get("speech_end_final_audio", record.get("duration", 0.0)),
        "speech_start_window_audio": record.get("speech_start_window_audio", 0.0),
        "speech_end_window_audio": record.get("speech_end_window_audio", record.get("duration", 0.0)),
        "cleaning_mode": record.get("cleaning_mode", "unknown"),
        "trimmed_wav": record.get("audio_path", ""),
        "window_audio_path": record.get("window_audio_path", ""),
    }


def annotate_iemocap_tones(
    audio_ready_jsonl: Path,
    output_root: Path,
    split: str = "all",
    audio_debug_jsonl: Path | None = None,
    max_samples: int | None = None,

    # Flamingo tone description
    use_flamingo: bool = True,
    flamingo_model_id: str = "nvidia/audio-flamingo-next-think-hf",
    generate_source_window_flamingo_audit: bool = True,

    # Qwen extraction from Flamingo
    use_tone_extractor_llm: bool = True,
    tone_extractor_model_id: str = "Qwen/Qwen3-14B",
    qwen_max_new_tokens: int = 512,

    # output names
    final_jsonl_name: str | None = None,
    final_debug_jsonl_name: str | None = None,
    wrong_tone_jsonl_name: str | None = None,
):
    """Extract tone from cleaned IEMOCAP clips and write targets with the gold transcript."""
    output_root.mkdir(parents=True, exist_ok=True)

    if final_jsonl_name is None:
        final_jsonl_name = f"iemocap_{split}_GOLD_tone.jsonl"
    if final_debug_jsonl_name is None:
        final_debug_jsonl_name = f"iemocap_{split}_GOLD_debug.jsonl"
    if wrong_tone_jsonl_name is None:
        wrong_tone_jsonl_name = f"iemocap_{split}_GOLD_wrong_tone.jsonl"

    output_jsonl = output_root / final_jsonl_name
    output_debug_jsonl = output_root / final_debug_jsonl_name
    output_wrong_tone_jsonl = output_root / wrong_tone_jsonl_name

    records = read_jsonl(audio_ready_jsonl)
    if max_samples is not None:
        records = records[:max_samples]

    if len(records) == 0:
        print(f"[WARN] No audio-ready records found in: {audio_ready_jsonl}")
        return

    if audio_debug_jsonl is None:
        guessed = Path(str(audio_ready_jsonl).replace("_audio_ready_for_tone.jsonl", "_audio_cleaning_debug.jsonl"))
        audio_debug_jsonl = guessed if guessed.exists() else None

    audio_debug_by_id = load_jsonl_by_id(audio_debug_jsonl) if audio_debug_jsonl else {}

    stats = {
        "num_input": len(records),
        "num_flamingo_failed": 0,
        "num_qwen_failed": 0,
        "num_skipped_wrong_tone": 0,
        "num_written": 0,
    }

    # First pass: Flamingo only.
    if use_flamingo:
        print("Loading Flamingo...")
        flamingo_model, flamingo_processor = load_flamingo_next(model_id=flamingo_model_id)
    else:
        flamingo_model, flamingo_processor = None, None

    pending_qwen_records = []

    for i, record in enumerate(records):
        sample_id = str(record.get("id", f"sample_{i}"))
        event = ensure_event_from_record(record)

        final_audio_path = Path(record.get("audio_path") or event.get("trimmed_wav") or "")
        source_wav_path = Path(record.get("window_audio_path") or event.get("window_audio_path") or "")

        if not final_audio_path.exists():
            print(f"[SKIP] Missing final audio for tone annotation: {final_audio_path}")
            continue

        if use_flamingo:
            try:
                tone_trimmed_flamingo, flamingo_raw_trimmed = generate_flamingo_tone(
                    audio_path=final_audio_path,
                    model=flamingo_model,
                    processor=flamingo_processor,
                )
                tone_trimmed_flamingo = strip_tone_prefix(tone_trimmed_flamingo)
            except Exception as ex:
                print(f"[WARN] Flamingo final-audio failed for {sample_id}: {ex}")
                stats["num_flamingo_failed"] += 1
                tone_trimmed_flamingo = "unclear vocal tone"
                flamingo_raw_trimmed = ""

            if generate_source_window_flamingo_audit and source_wav_path.exists():
                try:
                    tone_original_flamingo_cleaned, flamingo_raw_original = generate_flamingo_tone(
                        audio_path=source_wav_path,
                        model=flamingo_model,
                        processor=flamingo_processor,
                    )
                    tone_original_flamingo_cleaned = strip_tone_prefix(tone_original_flamingo_cleaned)
                except Exception as ex:
                    print(f"[WARN] Flamingo source/window-audio failed for {sample_id}: {ex}")
                    tone_original_flamingo_cleaned = "not generated"
                    flamingo_raw_original = ""
            else:
                tone_original_flamingo_cleaned = "not generated"
                flamingo_raw_original = ""
        else:
            tone_trimmed_flamingo = strip_tone_prefix(event.get("tone", "unclear vocal tone"))
            flamingo_raw_trimmed = ""
            tone_original_flamingo_cleaned = "not generated"
            flamingo_raw_original = ""

        # Parselmouth is disabled here.
        acoustic_features, acoustic_summary = disabled_acoustic_features()

        pending_qwen_records.append({
            "record": record,
            "event": event,
            "sample_id": sample_id,
            "final_audio_path": str(final_audio_path),
            "source_wav_path": str(source_wav_path),
            "flamingo_raw_trimmed": flamingo_raw_trimmed,
            "tone_trimmed_flamingo": tone_trimmed_flamingo,
            "flamingo_raw_original": flamingo_raw_original,
            "tone_original_flamingo_cleaned": tone_original_flamingo_cleaned,
            "acoustic_features": acoustic_features,
            "acoustic_summary": acoustic_summary,
        })

        if (i + 1) % 25 == 0:
            print(f"[OK] Flamingo processed {i + 1}/{len(records)} records")

    if flamingo_model is not None:
        print("Offloading Flamingo before loading Qwen...")
        del flamingo_model
        flamingo_model = None

    if flamingo_processor is not None:
        del flamingo_processor
        flamingo_processor = None

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()

    # Second pass: Qwen only.
    if use_tone_extractor_llm:
        print("Loading Qwen tone extractor LLM...")
        model_llm, tokenizer_llm = load_tone_extractor_llm(model_id=tone_extractor_model_id)
    else:
        model_llm, tokenizer_llm = None, None

    with output_jsonl.open("w", encoding="utf-8") as f, \
         output_debug_jsonl.open("w", encoding="utf-8") as fdebug, \
         output_wrong_tone_jsonl.open("w", encoding="utf-8") as fwrong:

        for pending in pending_qwen_records:
            record = dict(pending["record"])
            event = dict(pending["event"])
            sample_id = pending["sample_id"]

            if use_tone_extractor_llm:
                try:
                    qwen_extraction = extract_speech_tone_from_flamingo_raw_with_qwen(
                        flamingo_raw=pending["flamingo_raw_trimmed"],
                        emotion=event.get("emotion", record.get("emotion", "")),
                        model=model_llm,
                        tokenizer=tokenizer_llm,
                        max_new_tokens=qwen_max_new_tokens,
                    )
                except Exception as ex:
                    print(f"[WARN] Qwen Flamingo speech/tone extraction failed for {sample_id}: {ex}")
                    stats["num_qwen_failed"] += 1
                    qwen_extraction = {
                        "speech": "",
                        "tone": "",
                        "ok": False,
                        "reason": "exception",
                        "error": str(ex),
                        "qwen_raw": "",
                    }
            else:
                qwen_extraction = {
                    "speech": "",
                    "tone": "",
                    "ok": False,
                    "reason": "disabled",
                    "qwen_raw": "",
                }

            extracted_speech_from_flamingo = qwen_extraction.get("speech", "")
            extracted_tone_from_flamingo = qwen_extraction.get("tone", "")

            if is_wrong_tone_output(extracted_tone_from_flamingo):
                stats["num_skipped_wrong_tone"] += 1

                wrong_rec = {
                    "id": sample_id,
                    "dataset": record.get("dataset", "IEMOCAP"),
                    "split": record.get("split", split),
                    "session": event.get("session"),
                    "dialogue_id": event.get("dialogue_id"),
                    "utterance_id": event.get("utterance_id"),
                    "utterance": event.get("utterance", record.get("utterance")),
                    "emotion": event.get("emotion", record.get("emotion")),
                    "audio_path": pending["final_audio_path"],
                    "flamingo_raw_trimmed": pending.get("flamingo_raw_trimmed", ""),
                    "qwen_speech_tone_extraction": qwen_extraction,
                    "reason": "qwen_extracted_wrong_tone",
                }

                fwrong.write(json.dumps(wrong_rec, ensure_ascii=False) + "\n")
                continue

            if qwen_extraction.get("ok") and extracted_tone_from_flamingo:
                final_tone = f"[tone]: {strip_tone_prefix(extracted_tone_from_flamingo)}"
            elif pending.get("tone_trimmed_flamingo"):
                final_tone = f"[tone]: {strip_tone_prefix(pending['tone_trimmed_flamingo'])}"
            else:
                final_tone = "[tone]: unclear vocal tone"

            event["tone"] = final_tone
            event["tone_annotation_status"] = "done"

            event["tone_trimmed_flamingo"] = pending["tone_trimmed_flamingo"]
            event["flamingo_raw_trimmed"] = pending["flamingo_raw_trimmed"]
            event["tone_original_flamingo_cleaned"] = pending["tone_original_flamingo_cleaned"]
            event["flamingo_raw_original"] = pending["flamingo_raw_original"]
            event["tone_original_llm_extracted"] = "not generated"

            # Parselmouth disabled placeholders.
            event["parselmouth_features"] = pending["acoustic_features"]
            event["parselmouth_acoustic_summary"] = pending["acoustic_summary"]
            event["tone_llm_fused_with_acoustics"] = "not used"
            event["llm_fused_raw"] = ""

            event["text"] = build_target_text(event, timestamp_mode="final_audio")

            if event.get("cleaning_mode") in {
                "continuous_crop",
                "annotation_fast_path_boundary_trimmed",
            }:
                event["alternative_text_original_clip_timestamps"] = build_target_text(
                    event,
                    timestamp_mode="original_window_audio",
                )
            else:
                event["alternative_text_original_clip_timestamps"] = None

            # Acoustic tone disabled.
            acoustic_tone = ""
            acoustic_tone_raw = ""

            qwen_acoustic_tone_extraction = {
                "tone": "",
                "ok": False,
                "reason": "parselmouth_disabled",
                "qwen_raw": "",
            }

            final_record = {
                "id": sample_id,
                "dataset": record.get("dataset", "IEMOCAP"),
                "split": record.get("split", split),
                "audio_path": pending["final_audio_path"],
                "target_text": event["text"],
                "alternative_original_timeline_target": event["alternative_text_original_clip_timestamps"],
                "qwen_extracted_speech": extracted_speech_from_flamingo,
                "qwen_extracted_tone": strip_tone_prefix(extracted_tone_from_flamingo),
                "acoustic_tone": strip_tone_prefix(acoustic_tone),
            }

            debug_record = dict(audio_debug_by_id.get(sample_id, {}))
            debug_record.update({
                "id": sample_id,
                "dataset": record.get("dataset", "IEMOCAP"),
                "split": record.get("split", split),
                "audio_path": pending["final_audio_path"],
                "window_audio_path": str(record.get("window_audio_path") or event.get("window_audio_path", "")),
                "event": event,
                "target_text": event["text"],
                "alternative_original_timeline_target": event["alternative_text_original_clip_timestamps"],
                "flamingo_raw_trimmed": pending["flamingo_raw_trimmed"],
                "tone_trimmed_flamingo": pending["tone_trimmed_flamingo"],
                "flamingo_raw_original": pending["flamingo_raw_original"],
                "tone_original_flamingo_cleaned": pending["tone_original_flamingo_cleaned"],
                "qwen_speech_tone_extraction": qwen_extraction,
                "qwen_acoustic_tone_extraction": qwen_acoustic_tone_extraction,
                "acoustic_features": pending["acoustic_features"],
                "acoustic_summary": pending["acoustic_summary"],
                "acoustic_tone": strip_tone_prefix(acoustic_tone),
                "acoustic_tone_raw": acoustic_tone_raw,
                "tone_annotation_status": "done",
            })

            f.write(json.dumps(final_record, ensure_ascii=False) + "\n")
            fdebug.write(json.dumps(debug_record, ensure_ascii=False) + "\n")
            stats["num_written"] += 1

            if stats["num_written"] % 25 == 0:
                print(f"[OK] Written {stats['num_written']} final tone-annotated records")

    if model_llm is not None:
        del model_llm
        model_llm = None

    if tokenizer_llm is not None:
        del tokenizer_llm
        tokenizer_llm = None

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()

    print(f"Saved final JSONL: {output_jsonl}")
    print(f"Saved tone/debug JSONL: {output_debug_jsonl}")
    print(f"Saved wrong-tone skipped JSONL: {output_wrong_tone_jsonl}")
    print(f"Input audio-ready records: {stats['num_input']}")
    print(f"Written final records: {stats['num_written']}")
    print(f"Flamingo failures: {stats['num_flamingo_failed']}")
    print(f"Qwen failures: {stats['num_qwen_failed']}")
    print(f"Skipped wrong tone: {stats['num_skipped_wrong_tone']}")


if __name__ == "__main__":
    output_root = Path("iemocap_final_Gold")
    split = "train"

    annotate_iemocap_tones(
        audio_ready_jsonl=output_root / f"iemocap_{split}_audio_ready_for_tone.jsonl",
        audio_debug_jsonl=output_root / f"iemocap_{split}_audio_cleaning_debug.jsonl",
        output_root=output_root,
        split=split,
        max_samples=None,

        use_flamingo=True,
        flamingo_model_id="nvidia/audio-flamingo-next-think-hf",
        generate_source_window_flamingo_audit=False,

        use_tone_extractor_llm=True,
        tone_extractor_model_id="Qwen/Qwen3-14B",
        qwen_max_new_tokens=2048,
    )
