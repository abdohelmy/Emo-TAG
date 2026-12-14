"""Annotate cleaned MELD clips with tone descriptions and timestamps on both timelines."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import parselmouth
import torch

from preprocessing.common.acoustics import jitter_and_shimmer
from preprocessing.common.io import iter_records, safe_float
from preprocessing.common.tone import (
    extract_meld_tones,
    generate_flamingo_tone,
    is_wrong_tone_output,
    load_flamingo_next,
    load_tone_extractor_llm,
    strip_tone_prefix,
)


def summarize_level(value, low_thr, high_thr, low_text, mid_text, high_text):
    if value < low_thr:
        return low_text
    if value > high_thr:
        return high_text
    return mid_text


def extract_parselmouth_features(
    wav_path: Path,
    pitch_floor: float = 75.0,
    pitch_ceiling: float = 500.0,
):
    snd = parselmouth.Sound(str(wav_path))
    duration = safe_float(snd.get_total_duration(), 0.0)

    pitch = snd.to_pitch(
        pitch_floor=pitch_floor,
        pitch_ceiling=pitch_ceiling,
    )
    pitch_values = pitch.selected_array["frequency"]
    pitch_values = pitch_values[pitch_values > 0]

    if len(pitch_values) > 0:
        pitch_mean = safe_float(np.mean(pitch_values), 0.0)
        pitch_std = safe_float(np.std(pitch_values), 0.0)
        pitch_min = safe_float(np.min(pitch_values), 0.0)
        pitch_max = safe_float(np.max(pitch_values), 0.0)
        pitch_range = pitch_max - pitch_min
    else:
        pitch_mean = pitch_std = pitch_min = pitch_max = pitch_range = 0.0

    intensity_obj = snd.to_intensity()
    intensity_values = intensity_obj.values[0]
    intensity_values = intensity_values[np.isfinite(intensity_values)]

    if len(intensity_values) > 0:
        intensity_mean = safe_float(np.mean(intensity_values), 0.0)
        intensity_std = safe_float(np.std(intensity_values), 0.0)
        intensity_min = safe_float(np.min(intensity_values), 0.0)
        intensity_max = safe_float(np.max(intensity_values), 0.0)
        intensity_range = intensity_max - intensity_min
    else:
        intensity_mean = intensity_std = intensity_min = intensity_max = intensity_range = 0.0

    jitter, shimmer = jitter_and_shimmer(snd, pitch_floor, pitch_ceiling)
    jitter_local = safe_float(jitter)
    shimmer_local = safe_float(shimmer)

    try:
        harmonicity = snd.to_harmonicity_cc()
        hnr_mean = safe_float(parselmouth.praat.call(harmonicity, "Get mean", 0, 0), 0.0)
    except Exception:
        hnr_mean = 0.0

    features = {
        "duration_sec": round(duration, 3),
        "pitch_mean_hz": round(pitch_mean, 3),
        "pitch_std_hz": round(pitch_std, 3),
        "pitch_min_hz": round(pitch_min, 3),
        "pitch_max_hz": round(pitch_max, 3),
        "pitch_range_hz": round(pitch_range, 3),
        "intensity_mean_db": round(intensity_mean, 3),
        "intensity_std_db": round(intensity_std, 3),
        "intensity_min_db": round(intensity_min, 3),
        "intensity_max_db": round(intensity_max, 3),
        "intensity_range_db": round(intensity_range, 3),
        "jitter_local": round(jitter_local, 6),
        "shimmer_local": round(shimmer_local, 6),
        "hnr_mean_db": round(hnr_mean, 3),
    }

    summary_parts = []

    if pitch_mean > 0:
        summary_parts.append(
            f"average pitch {pitch_mean:.1f} Hz with variation {pitch_std:.1f} Hz and range {pitch_range:.1f} Hz"
        )
        summary_parts.append(
            summarize_level(
                pitch_range,
                40.0,
                120.0,
                "relatively narrow pitch range",
                "moderate pitch variation",
                "wide pitch variation",
            )
        )
    else:
        summary_parts.append("pitch could not be reliably estimated")

    if intensity_mean > 0:
        summary_parts.append(
            f"average intensity {intensity_mean:.1f} dB with variation {intensity_std:.1f} dB"
        )
        summary_parts.append(
            summarize_level(
                intensity_range,
                8.0,
                20.0,
                "fairly steady loudness",
                "moderate loudness variation",
                "strong loudness variation",
            )
        )
    else:
        summary_parts.append("intensity could not be reliably estimated")

    summary_parts.append(
        summarize_level(
            jitter_local,
            0.01,
            0.03,
            "stable phonation",
            "some irregular pitch perturbation",
            "high pitch perturbation",
        )
    )

    summary_parts.append(
        summarize_level(
            shimmer_local,
            0.03,
            0.08,
            "stable amplitude",
            "some amplitude instability",
            "high amplitude instability",
        )
    )

    summary_parts.append(
        summarize_level(
            hnr_mean,
            10.0,
            20.0,
            "rather noisy or breathy voice quality",
            "moderately clear voice quality",
            "clear harmonic voice quality",
        )
    )

    acoustic_summary = "; ".join(summary_parts)
    return features, acoustic_summary


def build_target_text(record, tone, *, original=False):
    if original:
        start = safe_float(record.get("speech_start_original_audio"))
        end = safe_float(record.get("speech_end_original_audio"))
    else:
        start = safe_float(record.get("start"))
        end = round(safe_float(record.get("end", record.get("final_audio_duration"))), 3)
    return (
        f'[speech] <speaker1>: "{record["utterance"]}" '
        f"from <|{start:.2f}|>s to <|{end:.2f}|>s, "
        f"[tone] {strip_tone_prefix(tone)}, "
        f"[emotion] {record['emotion']}."
    )


def write_skipped_record(fskip, record, reason, extra=None):
    out = {
        "id": record.get("id"),
        "dataset": record.get("dataset", "MELD"),
        "split": record.get("split"),
        "dialogue_id": record.get("dialogue_id"),
        "utterance_id": record.get("utterance_id"),
        "speaker_name": record.get("speaker_name"),
        "utterance": record.get("utterance"),
        "emotion": record.get("emotion"),
        "sentiment": record.get("sentiment"),
        "source_csv": record.get("source_csv"),
        "skip_reason": reason,
    }
    if extra is not None:
        out["debug"] = extra
    fskip.write(json.dumps(out, ensure_ascii=False) + "\n")


def annotate_meld_tone_from_final_audio(
    input_jsonl: Path,
    output_root: Path | None = None,
    use_flamingo: bool = True,
    flamingo_model_id: str = "nvidia/audio-flamingo-next-think-hf",
    use_tone_extractor_llm: bool = True,
    tone_extractor_model_id: str = "Qwen/Qwen3-14B",
    flamingo_max_new_tokens: int = 4096,
    qwen_max_new_tokens: int = 4000,
    qwen_batch_size: int = 1,
    run_original_audio_flamingo: bool = True,
    enable_timing: bool = False,
    timing_log_every: int = 25,
    split: str | None = None,
):
    """Run Flamingo on the cleaned clips, release it, then use Qwen to extract tone."""
    if qwen_batch_size < 1 or timing_log_every < 1:
        raise ValueError("Batch size and timing interval must be positive")
    start = perf_counter()
    input_jsonl = Path(input_jsonl)
    if output_root is None:
        output_root = input_jsonl.parent
    else:
        output_root = Path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)

    output_jsonl = output_root / "meld_hybrid_pause_aware_audio_timeline.jsonl"
    skipped_jsonl = output_root / "meld_tone_annotation_skipped.jsonl"
    wrong_tone_jsonl = output_root / "meld_hybrid_pause_aware_wrong_tone_skipped.jsonl"
    debug_jsonl = output_root / "meld_tone_annotation_debug.jsonl"

    records = list(iter_records(input_jsonl))
    if split and any(row.get("split") not in (None, split) for row in records):
        raise ValueError(f"{input_jsonl} contains records outside the requested {split} split")
    print(f"Loaded pending audio records: {len(records)}")

    flamingo_model, flamingo_processor = None, None

    stats = {
        "num_flamingo_failed": 0,
        "num_skipped_wrong_tone": 0,
        "num_written": 0,
    }

    with (
        output_jsonl.open("w", encoding="utf-8") as f,
        skipped_jsonl.open("w", encoding="utf-8") as fskip,
        wrong_tone_jsonl.open("w", encoding="utf-8") as fwrong,
        debug_jsonl.open("w", encoding="utf-8") as fdebug,
    ):
        pending = []

        if use_flamingo:
            print("Loading Flamingo...")
            flamingo_model, flamingo_processor = load_flamingo_next(
                model_id=flamingo_model_id,
            )

        for idx, record in enumerate(records):
            sample_id = record["id"]
            final_audio_path = Path(record["audio_path"])
            source_wav_path = Path(record.get("original_audio_path") or "")

            try:
                acoustic_features, acoustic_summary = extract_parselmouth_features(final_audio_path)
            except Exception as ex:
                print(f"[WARN] Parselmouth feature extraction failed for {sample_id}: {ex}")
                acoustic_features = {}
                acoustic_summary = "acoustic features unavailable"

            if use_flamingo:
                try:
                    tone_trimmed_flamingo, flamingo_raw_trimmed = generate_flamingo_tone(
                        audio_path=final_audio_path,
                        model=flamingo_model,
                        processor=flamingo_processor,
                        max_new_tokens=flamingo_max_new_tokens,
                    )
                except Exception as ex:
                    print(f"[WARN] Flamingo final-audio failed for {sample_id}: {ex}")
                    stats["num_flamingo_failed"] += 1
                    tone_trimmed_flamingo = "unclear vocal tone"
                    flamingo_raw_trimmed = ""

                if not run_original_audio_flamingo:
                    tone_original_flamingo_cleaned, flamingo_raw_original = "not generated", ""
                elif source_wav_path.is_file():
                    try:
                        tone_original_flamingo_cleaned, flamingo_raw_original = (
                            generate_flamingo_tone(
                                audio_path=source_wav_path,
                                model=flamingo_model,
                                processor=flamingo_processor,
                                max_new_tokens=flamingo_max_new_tokens,
                            )
                        )
                    except Exception as ex:
                        print(f"[WARN] Flamingo original-audio failed for {sample_id}: {ex}")
                        tone_original_flamingo_cleaned = "unclear vocal tone"
                        flamingo_raw_original = ""
                else:
                    tone_original_flamingo_cleaned = "original audio unavailable"
                    flamingo_raw_original = ""

            else:
                tone_trimmed_flamingo = tone_original_flamingo_cleaned = "not generated"
                flamingo_raw_trimmed = flamingo_raw_original = ""

            pending.append(
                {
                    **record,
                    "index": idx,
                    "tone_trimmed_flamingo": tone_trimmed_flamingo,
                    "flamingo_raw_trimmed": flamingo_raw_trimmed,
                    "tone_original_flamingo_cleaned": tone_original_flamingo_cleaned,
                    "flamingo_raw_original": flamingo_raw_original,
                    "parselmouth_features": acoustic_features,
                    "parselmouth_acoustic_summary": acoustic_summary,
                }
            )
            if enable_timing and (idx + 1) % timing_log_every == 0:
                print(f"Processed {idx + 1} clips in {perf_counter() - start:.2f}s")

        del flamingo_model, flamingo_processor
        if use_flamingo and torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()

        run_qwen = use_flamingo and use_tone_extractor_llm and bool(pending)
        qwen_start = perf_counter()
        if run_qwen:
            model_llm, tokenizer_llm = load_tone_extractor_llm(model_id=tone_extractor_model_id)

        for offset in range(0, len(pending), qwen_batch_size):
            batch = pending[offset : offset + qwen_batch_size]
            if run_qwen:
                items = [(row["flamingo_raw_trimmed"], row.get("emotion")) for row in batch]
                results = extract_meld_tones(items, model_llm, tokenizer_llm, qwen_max_new_tokens)
            else:
                reason = "disabled" if use_flamingo else "flamingo_disabled"
                results = [
                    dict(speech="", tone="", ok=False, reason=reason, qwen_raw="") for _ in batch
                ]

            for record, extraction in zip(batch, results, strict=True):
                speech, tone = extraction["speech"], extraction["tone"]
                if is_wrong_tone_output(tone):
                    stats["num_skipped_wrong_tone"] += 1
                    details = {
                        key: record.get(key)
                        for key in (
                            "audio_path",
                            "original_audio_path",
                            "media_path",
                            "utterance",
                            "tone_trimmed_flamingo",
                            "flamingo_raw_trimmed",
                            "tone_original_flamingo_cleaned",
                            "flamingo_raw_original",
                            "parselmouth_features",
                            "parselmouth_acoustic_summary",
                            "cleaning_mode",
                        )
                    }
                    details.update(
                        reason="qwen_extracted_wrong_tone",
                        target_emotion=record.get("emotion"),
                        qwen_extraction=extraction,
                        qwen_extracted_speech=speech,
                        qwen_extracted_tone=tone,
                        speech_timestamps_final=record.get("speech_timestamps_final", []),
                    )
                    for stream in (fskip, fwrong):
                        write_skipped_record(stream, record, details["reason"], details)
                    continue

                delivery = tone if extraction["ok"] and tone else record["tone_trimmed_flamingo"]
                final_tone = f"[tone]: {delivery}" if use_flamingo else "not generated"
                continuous = str(record.get("cleaning_mode", "")).startswith(
                    ("continuous_crop", "full_utterance_accept")
                )
                fields = {
                    "target_text": build_target_text(record, final_tone),
                    "alternative_original_timeline_target": (
                        build_target_text(record, final_tone, original=True) if continuous else None
                    ),
                    "qwen_extracted_speech": speech,
                    "qwen_extracted_tone": tone,
                }
                output_record = {
                    "id": record["id"],
                    "dataset": record.get("dataset", "MELD"),
                    "split": record.get("split") or split,
                    "audio_path": str(Path(record["audio_path"])),
                    "instruction": "Describe the timestamped speech, vocal tone, and affective event in the audio.",
                    **fields,
                }
                debug_record = {
                    **record,
                    **fields,
                    "tone": final_tone,
                    "tone_trimmed_llm_extracted": final_tone,
                    "tone_llm_fused_with_acoustics": final_tone,
                    "llm_fused_raw": "",
                    "qwen_speech_tone_extraction": extraction,
                }
                f.write(json.dumps(output_record, ensure_ascii=False) + "\n")
                fdebug.write(json.dumps(debug_record, ensure_ascii=False) + "\n")
                stats["num_written"] += 1
                if stats["num_written"] % 25 == 0:
                    print(f"Written {stats['num_written']} MELD records")
            if (
                enable_timing
                and run_qwen
                and (offset // qwen_batch_size + 1) % timing_log_every == 0
            ):
                print(
                    f"Qwen processed {offset + len(batch)} clips in {perf_counter() - qwen_start:.2f}s"
                )

        if run_qwen:
            del model_llm, tokenizer_llm
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.ipc_collect()

    if enable_timing:
        print(
            f"Audio processing {qwen_start - start:.2f}s, extraction and writing {perf_counter() - qwen_start:.2f}s"
        )
    print(f"Saved final training JSONL: {output_jsonl}")
    print(f"Saved skipped JSONL: {skipped_jsonl}")
    print(f"Saved wrong-tone skipped JSONL: {wrong_tone_jsonl}")
    print(f"Saved debug JSONL: {debug_jsonl}")
    print(f"Written: {stats['num_written']}")
    print(f"Flamingo failures: {stats['num_flamingo_failed']}")
    print(f"Skipped wrong tone: {stats['num_skipped_wrong_tone']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("train", "dev", "test"), default="train")
    parser.add_argument("--input", type=Path)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--qwen-batch-size", type=int, default=1)
    parser.add_argument(
        "--skip-original-audio",
        action="store_true",
        help="Skip the second Flamingo pass on untrimmed audio",
    )
    parser.add_argument("--timing", action="store_true")
    parser.add_argument("--timing-log-every", type=int, default=25)
    args = parser.parse_args()
    annotate_meld_tone_from_final_audio(
        input_jsonl=args.input
        or Path(f"meld_{args.split}_final_GOLD/meld_final_audio_for_tone_annotation.jsonl"),
        output_root=args.output_root or Path(f"MELD_GOLD_{args.split}_final_tone"),
        split=args.split,
        flamingo_max_new_tokens=2048,
        qwen_max_new_tokens=2048,
        qwen_batch_size=args.qwen_batch_size,
        run_original_audio_flamingo=not args.skip_original_audio,
        enable_timing=args.timing,
        timing_log_every=args.timing_log_every,
    )
