#     with output_jsonl.open("w", encoding="utf-8") as f, \
#          output_debug_jsonl.open("w", encoding="utf-8") as fdebug, \
#          output_wrong_tone_jsonl.open("w", encoding="utf-8") as fwrong:
from pathlib import Path
import json
import re
import math

import numpy as np
import torch

from transformers import AutoProcessor, AutoTokenizer, AutoModelForCausalLM


# Generic helpers


def strip_tone_prefix(tone: str) -> str:
    tone = re.sub(r"^\[tone\]\s*:?", "", str(tone), flags=re.IGNORECASE).strip()
    tone = re.sub(r"^tone\s*:?", "", tone, flags=re.IGNORECASE).strip()
    return tone


# Acoustic features disabled

def disabled_acoustic_features():
    """
    Parselmouth/acoustic low-level feature extraction is disabled for now.

    We keep this placeholder so:
    - the final JSON schema remains stable
    - debug files still have acoustic_features/acoustic_summary fields
    - no Parselmouth dependency is required
    """
    acoustic_features = {
        "mode": "disabled",
        "valid": False,
        "reason": "parselmouth_disabled",
        "parts": [],
    }
    acoustic_summary = ""
    return acoustic_features, acoustic_summary


# Flamingo Next Think

def load_flamingo_next(
    model_id: str = "nvidia/audio-flamingo-next-think-hf",
    dtype=torch.bfloat16,
):
    from transformers import AutoModel, AutoProcessor

    processor = AutoProcessor.from_pretrained(model_id)

    model = AutoModel.from_pretrained(
        model_id,
        torch_dtype=dtype,
        device_map="auto",
    )

    model.eval()
    return model, processor


def extract_final_answer(text: str) -> str:
    text = text.strip()

    text = re.sub(
        r"<think>.*?</think>",
        "",
        text,
        flags=re.DOTALL,
    ).strip()

    patterns = [
        r"Final answer\s*:\s*(.*)",
        r"Final\s*:\s*(.*)",
        r"Answer\s*:\s*(.*)",
        r"Output\s*:\s*(.*)",
    ]

    for p in patterns:
        m = re.search(p, text, flags=re.IGNORECASE | re.DOTALL)
        if m:
            text = m.group(1).strip()
            break

    return " ".join(text.split())


def clean_tone_description(text: str) -> str:
    text = extract_final_answer(text)

    text = re.sub(r"^\[tone\]\s*:?", "", text, flags=re.IGNORECASE).strip()
    text = re.sub(r"^tone\s*:?", "", text, flags=re.IGNORECASE).strip()

    text = re.sub(
        r"from\s*<\|?[\d.]+\|?>s?\s*to\s*<\|?[\d.]+\|?>s?",
        "",
        text,
    )
    text = re.sub(r"<\|[\d.]+\|>s?", "", text)

    text = text.strip(" .,\n\t")

    if not text:
        text = "unclear vocal tone"

    return text


@torch.inference_mode()
def generate_flamingo_tone(
    audio_path: Path,
    model,
    processor,
    max_new_tokens: int = 4096,
):
    prompt = (
        "Reason step by step with timestamps before answering. "
        "Listen to the speech and extract the spoken words and vocal tone. "
        "Do not infer the emotion label. "
        "For the tone be descreptive, mention emotional cues such as pitch, loudness, speaking rate, pauses, tension, laughter, pace, delivery,"
        "sighing, uncertainty, crying, shouting, whispering, or breathiness if audible. "
        "Focus on how the words are spoken, not just what is spoken. "
        "Be descriptive but do not add details not supported by the audio. "
    )

    conversation = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": prompt},
                {"type": "audio", "path": str(audio_path)},
            ],
        }
    ]

    batch = processor.apply_chat_template(
        conversation,
        tokenize=True,
        return_dict=True,
    ).to(model.device)

    if "input_features" in batch:
        batch["input_features"] = batch["input_features"].to(model.dtype)

    generated = model.generate(
        **batch,
        max_new_tokens=max_new_tokens,
        repetition_penalty=1.2,
    )

    prompt_len = batch["input_ids"].shape[1]
    completion = generated[:, prompt_len:]

    output = processor.batch_decode(
        completion,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )[0]

    tone = clean_tone_description(output)
    return tone, output


# Qwen tone extractor

def load_tone_extractor_llm(
    model_id: str = "Qwen/Qwen3-14B",
    dtype=torch.bfloat16,
):
    tokenizer = AutoTokenizer.from_pretrained(model_id)

    model_llm = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=dtype,
        device_map="cuda" if torch.cuda.is_available() else "auto",
    ).eval()

    return model_llm, tokenizer


def _extract_first_json_object(text: str):
    """
    Extract the first valid JSON object from a model output.
    Handles outputs with extra text, markdown fences, or Qwen thinking text.
    """
    text = str(text or "").strip()

    text = re.sub(r"^```(?:json)?", "", text.strip(), flags=re.IGNORECASE).strip()
    text = re.sub(r"```$", "", text.strip()).strip()

    decoder = json.JSONDecoder()

    for i, ch in enumerate(text):
        if ch != "{":
            continue
        try:
            obj, _ = decoder.raw_decode(text[i:])
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            continue

    return None


def _normalize_extracted_field(x) -> str:
    if x is None:
        return ""
    x = str(x).strip()
    x = re.sub(r"\s+", " ", x)
    return x.strip()


def is_wrong_tone_output(tone: str) -> bool:
    """
    True only when the Qwen extractor explicitly outputs wrong tone.
    This is intentionally strict so normal descriptions containing the words
    wrong/tone are not skipped accidentally.
    """
    x = strip_tone_prefix(str(tone or "")).strip().lower()
    x = re.sub(r"[\s\.!,;:]+$", "", x).strip()
    return x == "wrong tone"


@torch.inference_mode()
def extract_speech_tone_from_flamingo_raw_with_qwen(
    flamingo_raw: str,
    emotion: str,
    model,
    tokenizer,
    max_new_tokens: int = 256,
):
    flamingo_raw = str(flamingo_raw or "").strip()
    emotion = str(emotion or "").strip()

    if not flamingo_raw:
        return {
            "speech": "",
            "tone": "",
            "ok": False,
            "reason": "empty_flamingo_raw",
            "qwen_raw": "",
        }

    system_prompt = (
        "You are an affective and emotionally aware extraction model. "
        "Do not invent missing tone or speech."
    )

    user_prompt = f"""
Extract the spoken speech and vocal tone from below.

Return ONLY valid JSON with exactly these keys:
{{
  "speech": "...",
  "tone": "..."
}}

Rules:
- Use the full text, including any <think> trace.
- The speech is the transcript/spoken words if present.
- The speech is usually scattered in segments between quotation marks; concatenate quoted speech spans without repetition.
- Focus on the main speaker only, ignore background laughter or other speakers if present.
- The tone should summarize the vocal/acoustic delivery, not the semantic content.
- The tone description should be one or two concise sentences, strictly around 10 to 30 words in total.
- Focus on the emotional and acoustic cues, including pitch, loudness, pace, pauses, tension, laughter, sighing, crying, shouting, whispering, breathiness, hesitation, trembling, or vocal strain, if present.
- Do not add unnecessary explanation or preamble.
- Do not add details that are not supported by the text.
- If the tone is clearly inconsistent with the given emotion, output "wrong tone" as the tone.

Emotion:
{emotion}

Text:
{flamingo_raw}
""".strip()

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]

    try:
        text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=True,
        )
    except TypeError:
        text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )

    model_inputs = tokenizer(
        [text],
        return_tensors="pt",
    )

    model_inputs = {
        k: v.to(model.device)
        for k, v in model_inputs.items()
    }

    generated_ids = model.generate(
        **model_inputs,
        max_new_tokens=max_new_tokens,
        do_sample=True,
        temperature=0.6,
        top_p=0.95,
        top_k=20,
    )

    completion_ids = [
        output_ids[len(input_ids):]
        for input_ids, output_ids in zip(model_inputs["input_ids"], generated_ids)
    ]

    qwen_raw = tokenizer.batch_decode(
        completion_ids,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )[0].strip()

    obj = _extract_first_json_object(qwen_raw)

    if not isinstance(obj, dict):
        return {
            "speech": "",
            "tone": "",
            "ok": False,
            "reason": "qwen_output_not_valid_json",
            "qwen_raw": qwen_raw,
        }

    speech = _normalize_extracted_field(obj.get("speech", ""))
    tone = _normalize_extracted_field(obj.get("tone", ""))

    return {
        "speech": speech,
        "tone": tone,
        "ok": True,
        "reason": "ok",
        "qwen_raw": qwen_raw,
    }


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
    """
    Prefer the full event written by script 1. This fallback is only here so the
    tone script can still run on older/minimal records if needed.
    """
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
    """
    Script 2 responsibility only:
    - read audio-ready records from script 1
    - run Flamingo on the final cleaned audio
    - optionally run Flamingo on source/window audio for audit
    - offload Flamingo
    - run Qwen to extract the final target-text tone
    - keep acoustic_tone field empty because Parselmouth is disabled
    - write the final training JSONL and tone/debug JSONLs
    """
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
    OUTPUT_ROOT = Path("/home/es.aau.dk/yi43jj/emo/AffectGPT/AffectGPT/my_affectgpt/emo_datasets/iemocap_final_Gold")
    SPLIT = "train"

    annotate_iemocap_tones(
        audio_ready_jsonl="/home/es.aau.dk/yi43jj/emo/AffectGPT/AffectGPT/my_affectgpt/emo_datasets/iemocap_final_Gold/iemocap_train_audio_ready_for_tone.jsonl",
        audio_debug_jsonl="/home/es.aau.dk/yi43jj/emo/AffectGPT/AffectGPT/my_affectgpt/emo_datasets/iemocap_final_Gold/iemocap_train_audio_cleaning_debug.jsonl",
        output_root=OUTPUT_ROOT,
        split="train",
        max_samples=None,

        use_flamingo=True,
        flamingo_model_id="nvidia/audio-flamingo-next-think-hf",
        generate_source_window_flamingo_audit=False,

        use_tone_extractor_llm=True,
        tone_extractor_model_id="Qwen/Qwen3-14B",
        qwen_max_new_tokens=2048,
    )