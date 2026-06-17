import argparse
import copy
import json
import re
from pathlib import Path

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM


# ============================================================
# Config
# ============================================================

MODEL_ID = "Qwen/Qwen2.5-14B-Instruct"

MAX_NEW_TOKENS = 1024
TEMPERATURE = 0.0
DO_SAMPLE = False

UPDATE_EVENT_TONES = True


# ============================================================
# IO helpers
# ============================================================

def load_records(path):
    path = Path(path)

    text = path.read_text(encoding="utf-8").strip()

    if not text:
        return []

    # First try JSON list/object
    try:
        obj = json.loads(text)
        if isinstance(obj, list):
            return obj
        if isinstance(obj, dict):
            return [obj]
    except json.JSONDecodeError:
        pass

    # Fallback: JSONL, one object per line
    records = []
    with path.open("r", encoding="utf-8") as f:
        for line_idx, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue

            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as e:
                raise ValueError(
                    f"Invalid JSONL at line {line_idx}: {e}\n"
                    f"Line starts with: {line[:300]}"
                )

    return records


def save_jsonl(records, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


# ============================================================
# Text parsing helpers
# ============================================================

def safe_str(x, default=""):
    if x is None:
        return default
    return str(x)


def clean_tone(tone):
    tone = safe_str(tone).strip()

    # Remove accidental labels like "[frustrated]:" at the start
    tone = re.sub(r"^\s*\[[^\]]+\]\s*:?\s*", "", tone).strip()

    # Remove trailing punctuation duplication
    tone = re.sub(r"\s+", " ", tone).strip()

    return tone


def extract_tones_from_formatted_text(text):
    """
    Extracts tone spans from:
    [speech] ... [tone] xxx, [emotion] yyy.

    Works for both target_text and concatenated_target_text.
    """
    text = safe_str(text)

    pattern = re.compile(
        r"\[tone\]\s*(.*?)(?=,\s*\[emotion\]|\s*\[emotion\])",
        flags=re.IGNORECASE | re.DOTALL,
    )

    tones = []
    for m in pattern.finditer(text):
        tones.append(clean_tone(m.group(1)))

    return tones


def build_segment_text(event, tone):
    speaker = safe_str(event.get("speaker", "")).strip()
    utterance = safe_str(event.get("utterance", "")).strip()
    emotion = safe_str(event.get("emotion", "")).strip()

    start = float(event.get("start", 0.0))
    end = float(event.get("end", 0.0))

    tone = clean_tone(tone)

    return (
        f'[speech] <{speaker}>: "{utterance}" '
        f"from <|{start:.2f}|>s to <|{end:.2f}|>s, "
        f"[tone] {tone}, [emotion] {emotion}."
    )


def build_target_text_from_events(events):
    return " ".join(
        build_segment_text(event, event.get("tone", ""))
        for event in events
    )

# ============================================================
# Qwen prompt
# ============================================================
def build_tone_selection_prompt(
    event,
    segment_index,
    target_text_tone,
    concatenated_target_text_tone,
    flamingo_raw="",
    tone_flamingo_cleaned="",
):
    speaker = safe_str(event.get("speaker", ""))
    utterance = safe_str(event.get("utterance", ""))
    emotion = safe_str(event.get("emotion", ""))
    start = event.get("start", "")
    end = event.get("end", "")

    prompt = f"""
You are refining vocal-tone annotations for an emotion-recognition dataset.

Your job:
Compare two candidate tone descriptions for ONE speech segment and return the best final tone.
Ground truth constraints:
- The utterance is ground truth. Do not rewrite it.
- The emotion label is ground truth. Do not change it.
- The speaker and timestamps are ground truth. Do not change them.
- Only refine the tone description.
Segment:
- segment_index: {segment_index}
- speaker: {speaker}
- timestamp: {start} to {end}
- ground_truth_utterance: {json.dumps(utterance, ensure_ascii=False)}
- ground_truth_emotion: {json.dumps(emotion, ensure_ascii=False)}
Candidate tone A from target_text:
{json.dumps(target_text_tone, ensure_ascii=False)}

Candidate tone B from concatenated_target_text:
{json.dumps(concatenated_target_text_tone, ensure_ascii=False)}
Rules:
1. Choose the tone that best matches the ground-truth utterance and ground-truth emotion.
2. You may merge A and B only if both contain useful, non-conflicting information.
3. Do not infer a different emotion.
4. Do not include the emotion label as a tone label.
5. Do not output labels like "[frustrated]:" or "[sad]:".
6. Prefer acoustic/prosodic description: pace, pitch, volume, pauses, intensity, steadiness, hesitation, sharpness, trailing cadence.
7, Do not add new information that is not supported by either candidate tone.
Required JSON format:
{{
  "best_source": "A" or "B" or "merged",
  "tone": "...",
  "reason": "short explanation"
}}
""".strip()

    return prompt

# ============================================================
# Qwen generation
# ============================================================

def load_qwen(model_id=MODEL_ID):
    tokenizer = AutoTokenizer.from_pretrained(
        model_id,
        trust_remote_code=True,
    )

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )

    model.eval()
    return tokenizer, model


def generate_json_with_qwen(tokenizer, model, prompt):
    messages = [
        {
            "role": "system",
            "content": (
                "You are a careful affective annotation refinement model. "
                "You only return valid JSON."
            ),
        },
        {
            "role": "user",
            "content": prompt,
        },
    ]

    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )

    inputs = tokenizer(
        text,
        return_tensors="pt",
    ).to(model.device)

    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=DO_SAMPLE,
            temperature=TEMPERATURE if DO_SAMPLE else None,
            pad_token_id=tokenizer.eos_token_id,
        )

    generated_ids = output_ids[0][inputs["input_ids"].shape[-1]:]
    generated_text = tokenizer.decode(
        generated_ids,
        skip_special_tokens=True,
    ).strip()

    return parse_json_response(generated_text)


def parse_json_response(text):
    text = safe_str(text).strip()

    # Direct JSON
    try:
        return json.loads(text)
    except Exception:
        pass

    # Extract JSON object if model adds extra text
    m = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if m:
        try:
            return json.loads(m.group(0))
        except Exception:
            pass

    return {
        "best_source": "parse_failed",
        "tone": "",
        "reason": f"Could not parse model output: {text}",
    }


# ============================================================
# Main refinement logic
# ============================================================

def refine_row_with_qwen(row, tokenizer, model):
    row = copy.deepcopy(row)

    events = row.get("events", [])
    if not isinstance(events, list):
        row["qwen_tone_refinement_status"] = "failed_no_events"
        return row

    target_text_tones = extract_tones_from_formatted_text(
        row.get("target_text", "")
    )

    concatenated_target_text_tones = extract_tones_from_formatted_text(
        row.get("concatenated_target_text", "")
    )

    flamingo_raw = row.get("flamingo_raw", "")
    tone_flamingo_cleaned = row.get("tone_flamingo_cleaned", "")

    decisions = []
    refined_events = copy.deepcopy(events)

    for i, event in enumerate(events):
        target_tone = target_text_tones[i] if i < len(target_text_tones) else ""
        concat_tone = (
            concatenated_target_text_tones[i]
            if i < len(concatenated_target_text_tones)
            else ""
        )

        prompt = build_tone_selection_prompt(
            event=event,
            segment_index=i,
            target_text_tone=target_tone,
            concatenated_target_text_tone=concat_tone,
            flamingo_raw=flamingo_raw,
            tone_flamingo_cleaned=tone_flamingo_cleaned,
        )

        result = generate_json_with_qwen(
            tokenizer=tokenizer,
            model=model,
            prompt=prompt,
        )

        selected_tone = clean_tone(result.get("tone", ""))

        # Fallback if Qwen fails
        if not selected_tone:
            selected_tone = clean_tone(concat_tone or target_tone)

        refined_events[i]["tone"] = selected_tone

        decisions.append(
            {
                "segment_index": i,
                "source_record_id": event.get("source_record_id"),
                "utterance_id": event.get("utterance_id"),
                "speaker": event.get("speaker"),
                "ground_truth_utterance": event.get("utterance"),
                "ground_truth_emotion": event.get("emotion"),
                "candidate_tone_from_target_text": target_tone,
                "candidate_tone_from_concatenated_target_text": concat_tone,
                "qwen_best_source": result.get("best_source", ""),
                "qwen_selected_tone": selected_tone,
                "qwen_reason": result.get("reason", ""),
            }
        )

    refined_target_text = build_target_text_from_events(refined_events)

    row["qwen_tone_decisions"] = decisions
    row["qwen_refined_target_text"] = refined_target_text
    row["target_text_before_qwen_tone_refinement"] = row.get("target_text", "")
    row["concatenated_target_text_before_qwen_tone_refinement"] = row.get(
        "concatenated_target_text", ""
    )

    row["qwen_tone_refinement_expected_segments"] = len(events)
    row["qwen_tone_refinement_target_text_tones"] = len(target_text_tones)
    row["qwen_tone_refinement_concatenated_tones"] = len(concatenated_target_text_tones)

    if UPDATE_EVENT_TONES:
        row["events"] = refined_events
        row["target_text"] = refined_target_text
        row["tone_final_output"] = refined_target_text
        row["event_tones_are_not_updated"] = False

    row["qwen_tone_refinement_status"] = "success"

    return row


def refine_records(input_path, output_path, model_id=MODEL_ID):
    records = load_records(input_path)

    tokenizer, model = load_qwen(model_id)

    refined = []
    for idx, row in enumerate(records):
        print(f"Processing row {idx + 1}/{len(records)}: {row.get('id', '')}")
        refined_row = refine_row_with_qwen(row, tokenizer, model)
        refined.append(refined_row)

    save_jsonl(refined, output_path)

    print(f"Saved refined records to: {output_path}")


# ============================================================
# CLI
# ============================================================

def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--input",
        type=str,
        required=False,
        help="Input JSON or JSONL file.",
    )

    parser.add_argument(
        "--output",
        type=str,
        required=False,
        help="Output JSONL file.",
    )

    parser.add_argument(
        "--model_id",
        type=str,
        default=MODEL_ID,
    )

    args = parser.parse_args()

    refine_records(
        input_path="/home/es.aau.dk/yi43jj/emo/AffectGPT/AffectGPT/my_affectgpt/emo_datasets/iemocap_triple/iemocap_triple_train_final.jsonl",
        output_path="/home/es.aau.dk/yi43jj/emo/AffectGPT/AffectGPT/my_affectgpt/emo_datasets/MELD_triple/iemocap_triple_train_final_refined.jsonl",
        model_id=args.model_id,
    )


if __name__ == "__main__":
    main()