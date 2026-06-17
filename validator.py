from pathlib import Path
import json
import re

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM


def strip_tone_prefix(tone: str) -> str:
    tone = str(tone)
    tone = re.sub(r"^\[tone\]\s*:?", "", tone, flags=re.IGNORECASE).strip()
    tone = re.sub(r"^tone\s*:?", "", tone, flags=re.IGNORECASE).strip()
    tone = re.sub(r"^\[[^\]]+\]\s*:?", "", tone).strip()
    return tone


def load_llm(
    model_id: str = "Qwen/Qwen2.5-14B-Instruct",
    dtype=torch.bfloat16,
):
    tokenizer = AutoTokenizer.from_pretrained(model_id)

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=dtype,
        device_map="cuda",
    ).eval()

    return model, tokenizer


@torch.inference_mode()
def validate_and_select_tone(
    sample_id: str,
    utterance: str,
    emotion: str,
    tone_trimmed_flamingo: str,
    tone_original_flamingo_cleaned: str,
    tone_original_llm_extracted: str,
    model,
    tokenizer,
    max_new_tokens: int = 300,
):
    prompt = f"""
You are a strict vocal tone validator.

Task:
Choose the best vocal tone description for the current utterance, or reject all candidates.

Rules:
- Focus only on vocal delivery: pitch, loudness, pace, hesitation, tension, breathiness, laughter, sighing, intonation, stability, articulation.
- Do NOT prefer a candidate just because it matches the gold emotion.
- Do NOT infer anything not stated in the candidates.
- Prefer utterance-local, specific, acoustic descriptions.
- Use "merged" only if multiple candidates share compatible acoustic details and you can combine them without adding new information.

Consistency labels:
- consistent
- partially_consistent
- inconsistent
- unclear

If all candidates are bad:
- best_source = "none"
- final_tone = ""
- needs_reprocessing = true

Return only valid JSON:
{{
  "id": "{sample_id}",
  "emotion_tone_consistency": "consistent | partially_consistent | inconsistent | unclear",
  "best_source": "tone_trimmed_flamingo | tone_original_flamingo_cleaned | tone_original_llm_extracted | merged | none",
  "final_tone": "plain acoustic vocal tone description only",
  "needs_reprocessing": false,
  "reason": "brief explanation"
}}

Sample ID:
{sample_id}

Utterance:
{utterance}

Gold emotion:
{emotion}

Candidate 1 - tone_trimmed_flamingo:
{tone_trimmed_flamingo}

Candidate 2 - tone_original_flamingo_cleaned:
{tone_original_flamingo_cleaned}

Candidate 3 - tone_original_llm_extracted:
{tone_original_llm_extracted}
"""

    messages = [{"role": "user", "content": prompt}]

    formatted_prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )

    inputs = tokenizer(
        formatted_prompt,
        return_tensors="pt",
    ).to(model.device)

    output = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=False,
    )

    completion = output[:, inputs["input_ids"].shape[1]:]

    decoded = tokenizer.decode(
        completion[0],
        skip_special_tokens=True,
    ).strip()

    try:
        start = decoded.find("{")
        end = decoded.rfind("}") + 1
        parsed = json.loads(decoded[start:end])
    except Exception:
        parsed = {
            "id": sample_id,
            "emotion_tone_consistency": "unclear",
            "best_source": "none",
            "final_tone": "",
            "needs_reprocessing": True,
            "reason": "Validator failed to return valid JSON.",
            "raw_validator_output": decoded,
        }

    parsed["id"] = sample_id

    best_source = parsed.get("best_source", "none")

    if best_source == "none":
        parsed["needs_reprocessing"] = True
        parsed["final_tone"] = ""
    else:
        final_tone = strip_tone_prefix(parsed.get("final_tone", ""))

        if not final_tone:
            final_tone = strip_tone_prefix(tone_original_llm_extracted)

        if not final_tone:
            parsed["best_source"] = "none"
            parsed["needs_reprocessing"] = True
            parsed["final_tone"] = ""
        else:
            parsed["final_tone"] = final_tone
            parsed["needs_reprocessing"] = bool(parsed.get("needs_reprocessing", False))

    return parsed


def rebuild_event_text(event):
    tone = strip_tone_prefix(event["tone"])

    return (
        f'[speech] <{event["speaker"]}>: "{event["utterance"]}" '
        f'from <|{event["start"]:.2f}|>s to <|{event["end"]:.2f}|>s, '
        f'[tone] {tone}, '
        f'[emotion] {event["emotion"]}.'
    )


def validate_jsonl_tones(
    input_jsonl: Path,
    output_jsonl: Path,
    model_id: str = "Qwen/Qwen2.5-14B-Instruct",
    max_samples: int | None = None,
):
    output_jsonl.parent.mkdir(parents=True, exist_ok=True)

    retry_ids_path = output_jsonl.with_name(output_jsonl.stem + "_retry_ids.txt")
    retry_jsonl_path = output_jsonl.with_name(output_jsonl.stem + "_retry_records.jsonl")

    model, tokenizer = load_llm(model_id=model_id)

    written = 0
    retry_ids = []

    with input_jsonl.open("r", encoding="utf-8") as fin, \
         output_jsonl.open("w", encoding="utf-8") as fout, \
         retry_jsonl_path.open("w", encoding="utf-8") as fretry:

        for idx, line in enumerate(fin):
            if max_samples is not None and idx >= max_samples:
                break

            record = json.loads(line)
            record_id = record.get("id", f"record_{idx}")

            new_events = []
            record_needs_reprocessing = False

            for event_idx, event in enumerate(record.get("events", [])):
                event_id = event.get("id", record_id)
                sample_id = f"{record_id}__event{event_idx}"

                validation = validate_and_select_tone(
                    sample_id=sample_id,
                    utterance=event.get("utterance", ""),
                    emotion=event.get("emotion", ""),
                    tone_trimmed_flamingo=event.get("tone_trimmed_flamingo", ""),
                    tone_original_flamingo_cleaned=event.get(
                        "tone_original_flamingo_cleaned",
                        "",
                    ),
                    tone_original_llm_extracted=event.get(
                        "tone_original_llm_extracted",
                        "",
                    ),
                    model=model,
                    tokenizer=tokenizer,
                )

                event["tone_validation"] = validation
                event["emotion_tone_consistency"] = validation.get(
                    "emotion_tone_consistency",
                    "unclear",
                )
                event["best_tone_source"] = validation.get("best_source", "none")
                event["needs_reprocessing"] = validation.get(
                    "needs_reprocessing",
                    True,
                )
                event["reprocessing_id"] = sample_id

                if event["needs_reprocessing"] or event["best_tone_source"] == "none":
                    event["final_validated_tone"] = ""
                    event["tone"] = "unclear vocal tone"
                    event["text"] = None
                    record_needs_reprocessing = True
                    retry_ids.append(sample_id)
                else:
                    final_tone = validation["final_tone"]
                    event["final_validated_tone"] = final_tone
                    event["tone"] = final_tone
                    event["text"] = rebuild_event_text(event)

                new_events.append(event)

            record["events"] = new_events
            record["tone_validation_model"] = model_id
            record["needs_reprocessing"] = record_needs_reprocessing

            record["reprocessing_ids"] = [
                e["reprocessing_id"]
                for e in new_events
                if e.get("needs_reprocessing", False)
            ]

            valid_texts = [
                e["text"]
                for e in new_events
                if e.get("text") is not None
            ]

            if valid_texts:
                record["target_text"] = " ".join(valid_texts)
            else:
                record["target_text"] = None

            fout.write(json.dumps(record, ensure_ascii=False) + "\n")

            if record_needs_reprocessing:
                fretry.write(json.dumps(record, ensure_ascii=False) + "\n")

            written += 1

            if written % 25 == 0:
                print(f"[OK] validated {written} records")

    with retry_ids_path.open("w", encoding="utf-8") as f:
        for rid in retry_ids:
            f.write(rid + "\n")

    print(f"Saved validated JSONL to: {output_jsonl}")
    print(f"Saved retry IDs to: {retry_ids_path}")
    print(f"Saved retry records to: {retry_jsonl_path}")
    print(f"Total written: {written}")
    print(f"Needs reprocessing: {len(retry_ids)}")


if __name__ == "__main__":
    validate_jsonl_tones(
        input_jsonl=Path(
            "/home/es.aau.dk/yi43jj/emo/AffectGPT/AffectGPT/my_affectgpt/emo_datasets/Atimestamped_emotions/meld_train_utterance_audio_timeline.jsonl"
        ),
        output_jsonl=Path(
            "/home/es.aau.dk/yi43jj/emo/AffectGPT/AffectGPT/my_affectgpt/emo_datasets/Atimestamped_emotions/MELD_TS_val.jsonl"
        ),
        model_id="Qwen/Qwen2.5-14B-Instruct",

        # Set to None for full file.
        max_samples=None,
    )