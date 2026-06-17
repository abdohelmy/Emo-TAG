
from pathlib import Path
import json
import re

import torch
import soundfile as sf

from transformers import AutoTokenizer, AutoModelForCausalLM


# =========================
# Generic helpers
# =========================

def make_safe_id(x: str) -> str:
    x = str(x)
    x = Path(x).stem
    x = re.sub(r"[^a-zA-Z0-9_\-]+", "_", x)
    return x


def strip_tone_prefix(tone: str) -> str:
    tone = re.sub(r"^\[tone\]\s*:?", "", str(tone), flags=re.IGNORECASE).strip()
    tone = re.sub(r"^tone\s*:?", "", tone, flags=re.IGNORECASE).strip()
    return tone


def read_jsonl(path: Path):
    records = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def get_audio_duration(audio_path: Path):
    try:
        info = sf.info(str(audio_path))
        return float(info.frames) / float(info.samplerate)
    except Exception:
        return None


# =========================
# Flamingo Next Think
# =========================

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

    text = text.strip(" .,\n\t")

    if not text:
        text = "unclear vocal tone"

    return text


def clean_full_target_text(text: str) -> str:
    """
    Clean Qwen output when the expected output is a full multi-event target text,
    not a single tone phrase.
    """
    text = extract_final_answer(text)
    text = str(text).strip()

    # Remove common markdown fences if Qwen wraps the answer.
    text = re.sub(r"^```(?:text|json|python)?\s*", "", text, flags=re.IGNORECASE).strip()
    text = re.sub(r"\s*```$", "", text).strip()

    return text


def count_speech_entries(text: str) -> int:
    return len(re.findall(r"\[speech\]", str(text), flags=re.IGNORECASE))


def build_event_context(events):
    lines = []

    for e in events:
        speaker = e.get("speaker", "speaker_unknown")
        utterance = e.get("utterance", "")
        start = float(e.get("start", 0.0))
        end = float(e.get("end", 0.0))

        lines.append(
            f'<{speaker}> [speech]: "{utterance}" '
            f'from <|{start:.2f}|>s to <|{end:.2f}|>s'
        )

    return "\n".join(lines)


@torch.inference_mode()
def generate_flamingo_tone(
    audio_path: Path,
    model,
    processor,
    max_new_tokens: int = 8192,
):
    prompt = (
        "Reason step by step with timestamps before answering each segment. "
        "For each segment, first say what the speakers said, then describe each speaker's vocal tone."
        "The segments are not related. "
        "Focus on the audio and do not infer or mention the emotion label. "
        "Mention audible affective cues such as pitch, loudness, speaking rate, pauses, tension, laughter, "
        "sighing, crying, shouting, whispering, breathiness, or uncertainty if audible. "
        "For each speaker, follow the following format: "
        "<speaker> [speech]: transcript,  [tone]: description."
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


# =========================
# Optional Qwen tone cleaner
# =========================

def load_tone_extractor_llm(
    model_id: str = "Qwen/Qwen2.5-14B-Instruct",
    dtype=torch.bfloat16,
):
    tokenizer = AutoTokenizer.from_pretrained(model_id)

    model_llm = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=dtype,
        device_map="auto",
    ).eval()

    return model_llm, tokenizer


@torch.inference_mode()
def extract_tone_with_llm(
    text: str,
    model_llm,
    formatting,
    tokenizer,
    max_new_tokens: int = 1024,
):
    prompt = f"""
You are a tone and emotion recognition expert.

Task:
Extract the full tone description of each segment in the input text and fill the [tone] <fill tone> slots in the required format.

Rules:
- Return the in the required format.
- Keep every [speech], timestamp, speaker tags, and [emotion] exactly unchanged.
- Replace each [tone] <fill tone> with vocal-tone description extracted from the input, be descreptive mention affective cues such as pitch, loudness, speaking rate, pauses, tension, laughter, sighing, crying, shouting, whispering, breathiness, or uncertainty if present.
- Do not add new speech.
- Do not infer or change emotion labels.
- Do not add extra explanations before or after the formatted output.
- Do not add details not present in the input text.

Required final format:
{formatting}

Input:
{text}

Output:
""".strip()

    messages = [{"role": "user", "content": prompt}]

    formatted_prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )

    inputs = tokenizer(
        formatted_prompt,
        return_tensors="pt",
    ).to(model_llm.device)

    output = model_llm.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=False,
    )

    completion = output[:, inputs["input_ids"].shape[1]:]

    decoded = tokenizer.decode(
        completion[0],
        skip_special_tokens=True,
    )
    return clean_full_target_text(decoded)


# =========================
# Target formatting
# =========================

def build_target_text_from_events(events):
    parts = []

    for event in events:
        tone = strip_tone_prefix(event.get("tone", "unclear vocal tone"))

        speaker = event.get("speaker", "speaker_unknown")
        utterance = event.get("utterance", "")
        start = float(event.get("start", 0.0))
        end = float(event.get("end", 0.0))
        emotion = event.get("emotion", "unknown")

        parts.append(
            f'[speech] <{speaker}>: "{utterance}" '
            f'from <|{start:.2f}|>s to <|{end:.2f}|>s, '
            f'[tone] {tone}, '
            f'[emotion] {emotion}.'
        )

    return "\n".join(parts)


def build_blank_tone_formatting_from_events(events):
    """
    Build the required Qwen output format with speech, timestamps, and emotions fixed,
    but with blank tone slots.

    This prevents Qwen from copying old event-level tones from the existing target text.
    """
    parts = []

    for event in events:
        speaker = event.get("speaker", "speaker_unknown")
        utterance = event.get("utterance", "")
        start = float(event.get("start", 0.0))
        end = float(event.get("end", 0.0))
        emotion = event.get("emotion", "unknown")

        parts.append(
            f'[speech] <{speaker}>: "{utterance}" '
            f'from <|{start:.2f}|>s to <|{end:.2f}|>s, '
            f'[tone] <fill tone>, '
            f'[emotion] {emotion}.'
        )

    return "\n".join(parts)


def should_skip_record(record, skip_emotions=None):
    if skip_emotions is None:
        skip_emotions = {"xxx", "oth", "unknown", "other"}

    for event in record.get("events", []):
        emotion = str(event.get("emotion", "")).strip().lower()
        if emotion in skip_emotions:
            return True

    return False


# =========================
# Main pipeline
# =========================

def enrich_concatenated_meld_records(
    input_jsonl: Path,
    output_jsonl: Path,
    audio_root: Path | None = None,

    use_flamingo: bool = True,
    flamingo_model_id: str = "nvidia/audio-flamingo-next-think-hf",

    use_tone_extractor_llm: bool = False,
    tone_extractor_model_id: str = "Qwen/Qwen2.5-14B-Instruct",

    skip_emotions=None,
    max_samples: int | None = None,

    overwrite_existing_tone: bool = True,
):
    output_jsonl.parent.mkdir(parents=True, exist_ok=True)

    print(f"Loading records from: {input_jsonl}")
    records = read_jsonl(input_jsonl)

    if max_samples is not None:
        records = records[:max_samples]

    print(f"Total records: {len(records)}")

    if use_flamingo:
        flamingo_model, flamingo_processor = load_flamingo_next(
            model_id=flamingo_model_id,
        )
    else:
        flamingo_model, flamingo_processor = None, None

    if use_tone_extractor_llm:
        model_llm, tokenizer_llm = load_tone_extractor_llm(
            model_id=tone_extractor_model_id,
        )
    else:
        model_llm, tokenizer_llm = None, None

    num_written = 0
    num_missing_audio = 0
    num_skipped_emotion = 0
    num_flamingo_failed = 0

    with output_jsonl.open("w", encoding="utf-8") as f:
        for idx, record in enumerate(records):
            record_id = record.get("id", f"record_{idx:06d}")

            if should_skip_record(record, skip_emotions=skip_emotions):
                num_skipped_emotion += 1
                continue

            audio_path = Path(record["audio_path"])

            if audio_root is not None and not audio_path.is_absolute():
                audio_path = audio_root / audio_path

            if not audio_path.exists():
                print(f"[SKIP] Missing audio: {audio_path}")
                num_missing_audio += 1
                continue

            duration = get_audio_duration(audio_path)

            events = record.get("events", [])
            if not events:
                print(f"[SKIP] No events in record: {record_id}")
                continue

            # Use a blank-tone template for Qwen, not the existing target text,
            # because the existing target text may contain old event-level tones.
            formatting = build_blank_tone_formatting_from_events(events)
            record["blank_tone_formatting"] = formatting

            need_tone = overwrite_existing_tone or any(
                not e.get("tone") for e in events
            )

            if use_flamingo and need_tone:
                try:
                    flamingo_cleaned, flamingo_raw = generate_flamingo_tone(
                        audio_path=audio_path,
                        model=flamingo_model,
                        processor=flamingo_processor,
                    )

                    if use_tone_extractor_llm and flamingo_raw.strip():
                        final_tone_output = extract_tone_with_llm(
                            text=flamingo_raw,
                            formatting=formatting,
                            model_llm=model_llm,
                            tokenizer=tokenizer_llm,
                        )
                    else:
                        final_tone_output = flamingo_cleaned

                except Exception as ex:
                    print(f"[WARN] Flamingo failed for {record_id}: {ex}")
                    num_flamingo_failed += 1
                    flamingo_cleaned = "unclear vocal tone"
                    flamingo_raw = ""
                    final_tone_output = "unclear vocal tone"
            else:
                flamingo_cleaned = record.get("tone_flamingo_cleaned", "not generated")
                flamingo_raw = record.get("flamingo_raw", "")
                final_tone_output = "not generated"

            # Store global Flamingo/Qwen output only at record level.
            # Do not copy it into each event, because it may contain multiple segments.
            record["tone_flamingo_cleaned"] = flamingo_cleaned
            record["flamingo_raw"] = flamingo_raw
            record["tone_final_output"] = final_tone_output

            for event in events:
                event["source_audio"] = str(audio_path)

                if duration is not None:
                    event["audio_duration"] = round(duration, 3)

            record["audio_path"] = str(audio_path)
            record["events"] = events
            record["num_segments"] = len(events)
            record["event_tones_are_not_updated"] = True

            # Keep the old target for audit, then store the Qwen-cleaned formatted
            # concatenated target text as the final training target only if it is complete.
            record["target_text_before_tone_enrichment"] = (
                record.get("target_text")
                or record.get("concatenated_target_text")
                or build_target_text_from_events(events)
            )

            expected_segments = len(events)
            actual_segments = count_speech_entries(final_tone_output)

            record["tone_enrichment_expected_segments"] = expected_segments
            record["tone_enrichment_actual_segments"] = actual_segments

            if (
                final_tone_output
                and final_tone_output not in {"not generated", "unclear vocal tone"}
                and actual_segments == expected_segments
            ):
                record["target_text"] = final_tone_output
                # record["concatenated_target_text"] = final_tone_output
                record["tone_enrichment_status"] = "success"
            else:
                record["target_text"] = record["target_text_before_tone_enrichment"]
                record["concatenated_target_text"] = record["target_text_before_tone_enrichment"]

                if final_tone_output in {"not generated", "unclear vocal tone"}:
                    record["tone_enrichment_status"] = "failed_no_valid_tone_output"
                elif actual_segments != expected_segments:
                    record["tone_enrichment_status"] = "failed_segment_count_mismatch"
                else:
                    record["tone_enrichment_status"] = "failed_unknown"

            record["instruction"] = (
                "Describe the timestamped speech, vocal tone, "
                "and affective events in the audio."
            )

            if duration is not None:
                record["audio_duration"] = round(duration, 3)

            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            num_written += 1

            if num_written % 25 == 0:
                print(f"[OK] Written {num_written} records")

    print(f"Saved JSONL: {output_jsonl}")
    print(f"Written: {num_written}")
    print(f"Missing audio: {num_missing_audio}")
    print(f"Skipped because of emotion: {num_skipped_emotion}")
    print(f"Flamingo failures: {num_flamingo_failed}")


if __name__ == "__main__":
    enrich_concatenated_meld_records(
        input_jsonl=Path(
            "/home/es.aau.dk/yi43jj/emo/AffectGPT/AffectGPT/my_affectgpt/emo_datasets/MELD_triple/MELD_triple_train2.jsonl"
        ),

        output_jsonl=Path(
            "/home/es.aau.dk/yi43jj/emo/AffectGPT/AffectGPT/my_affectgpt/emo_datasets/MELD_triple/meld_triple_train_final.jsonl"
        ),

        # Use this only if audio_path inside JSONL is relative.
        audio_root=None,

        use_flamingo=True,
        flamingo_model_id="nvidia/audio-flamingo-next-think-hf",

        use_tone_extractor_llm=True,
        tone_extractor_model_id="Qwen/Qwen2.5-14B-Instruct",

        skip_emotions={"xxx", "oth", "unknown", "other"},

        max_samples=None,

        overwrite_existing_tone=True,
    )