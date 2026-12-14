"""Audio Flamingo generation and Qwen extraction for speech and tone annotations."""

import json
import re
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def strip_tone_prefix(tone: str) -> str:
    tone = re.sub(r"^\[tone\]\s*:?", "", str(tone), flags=re.IGNORECASE).strip()
    tone = re.sub(r"^tone\s*:?", "", tone, flags=re.IGNORECASE).strip()
    return tone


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


def disabled_acoustic_features():
    """Keep the same output fields for corpora that skip acoustic measurements."""
    acoustic_features = {
        "mode": "disabled",
        "valid": False,
        "reason": "parselmouth_disabled",
        "parts": [],
    }
    acoustic_summary = ""
    return acoustic_features, acoustic_summary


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
    text = strip_tone_prefix(extract_final_answer(text))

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
    """Reject only an explicit “wrong tone” response, ignoring case and trailing punctuation."""
    x = strip_tone_prefix(str(tone or "")).strip().lower()
    x = re.sub(r"[\s\.!,;:]+$", "", x).strip()
    return x == "wrong tone"


def _format_extraction_prompt(tokenizer, flamingo_raw, emotion, *, meld=False):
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

    # Preserve the extra line before the rules in the original MELD prompt.
    if meld:
        user_prompt = user_prompt.replace("\n\nRules:", "\n\n\nRules:", 1)
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]

    try:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=True,
        )
    except TypeError:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )


def _failed_extraction(reason, raw=""):
    return {"speech": "", "tone": "", "ok": False, "reason": reason, "qwen_raw": raw}


def _parse_extraction(qwen_raw):
    qwen_raw = qwen_raw.strip()
    obj = _extract_first_json_object(qwen_raw)
    if obj is None:
        return _failed_extraction("qwen_output_not_valid_json", qwen_raw)
    return {
        "speech": _normalize_extracted_field(obj.get("speech")),
        "tone": _normalize_extracted_field(obj.get("tone")),
        "ok": True,
        "reason": "ok",
        "qwen_raw": qwen_raw,
    }


@torch.inference_mode()
def _generate_extractions(prompts, model, tokenizer, max_new_tokens):
    if len(prompts) == 1:
        model_inputs = tokenizer(prompts, return_tensors="pt")
    else:
        side, pad = tokenizer.padding_side, tokenizer.pad_token
        try:
            tokenizer.padding_side = "left"
            if tokenizer.pad_token_id is None:
                tokenizer.pad_token = tokenizer.eos_token
            model_inputs = tokenizer(prompts, return_tensors="pt", padding=True)
        finally:
            tokenizer.padding_side, tokenizer.pad_token = side, pad
    model_inputs = {k: v.to(model.device) for k, v in model_inputs.items()}

    generated_ids = model.generate(
        **model_inputs,
        max_new_tokens=max_new_tokens,
        do_sample=True,
        temperature=0.6,
        top_p=0.95,
        top_k=20,
    )

    # All rows start generating after the full padded prompt width.
    completions = generated_ids[:, model_inputs["input_ids"].shape[1] :]
    decoded = tokenizer.batch_decode(
        completions, skip_special_tokens=True, clean_up_tokenization_spaces=False
    )
    if len(decoded) != len(prompts):
        raise ValueError("Qwen returned an unexpected number of completions")
    return [_parse_extraction(text) for text in decoded]


def extract_speech_tone_from_flamingo_raw_with_qwen(
    flamingo_raw: str,
    emotion: str,
    model,
    tokenizer,
    max_new_tokens: int = 256,
):
    raw = str(flamingo_raw or "").strip()
    if not raw:
        return _failed_extraction("empty_flamingo_raw")
    prompt = _format_extraction_prompt(tokenizer, raw, str(emotion or "").strip())
    return _generate_extractions([prompt], model, tokenizer, max_new_tokens)[0]


def extract_meld_tones(items, model, tokenizer, max_new_tokens):
    """Keep the original row order, including empty inputs and failed generations."""
    results = [_failed_extraction("empty_flamingo_raw") for _ in items]
    prompts = {}
    for i, (raw, emotion) in enumerate(items):
        raw = str(raw or "").strip()
        if not raw:
            continue
        try:
            prompts[i] = _format_extraction_prompt(
                tokenizer, raw, str(emotion or "").strip(), meld=True
            )
        except Exception as exc:
            results[i] = {**_failed_extraction("exception"), "error": str(exc)}

    if len(prompts) > 1:
        try:
            outputs = _generate_extractions(
                list(prompts.values()), model, tokenizer, max_new_tokens
            )
            for i, output in zip(prompts, outputs):
                results[i] = output
            return results
        except Exception as exc:
            print(f"Qwen batch failed, retrying individually ({exc})")

    for i, prompt in prompts.items():
        try:
            results[i] = _generate_extractions([prompt], model, tokenizer, max_new_tokens)[0]
        except Exception as exc:
            results[i] = {**_failed_extraction("exception"), "error": str(exc)}
    return results
