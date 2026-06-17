from pathlib import Path
import json
import re
import math

import numpy as np
import torch
import parselmouth

from transformers import AutoTokenizer, AutoModelForCausalLM


# =========================
# Small shared helpers
# =========================

def strip_tone_prefix(tone: str) -> str:
    tone = re.sub(r"^\[tone\]\s*:?", "", str(tone), flags=re.IGNORECASE).strip()
    tone = re.sub(r"^tone\s*:?", "", tone, flags=re.IGNORECASE).strip()
    return tone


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

# =========================
# Praat / Parselmouth features for final audio
# =========================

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

    try:
        point_process = parselmouth.praat.call(
            snd, "To PointProcess (periodic, cc)", pitch_floor, pitch_ceiling
        )
        jitter_local = safe_float(
            parselmouth.praat.call(
                point_process,
                "Get jitter (local)",
                0, 0, pitch_floor, pitch_ceiling, 1.3
            ),
            0.0,
        )
        shimmer_local = safe_float(
            parselmouth.praat.call(
                [snd, point_process],
                "Get shimmer (local)",
                0, 0, pitch_floor, pitch_ceiling, 1.3, 1.6
            ),
            0.0,
        )
    except Exception:
        jitter_local = 0.0
        shimmer_local = 0.0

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


# =========================
# Qwen tone extractor
# =========================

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

    # Qwen3 supports enable_thinking=True in recent Transformers versions.
    # The fallback keeps the script compatible with older tokenizer wrappers.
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


@torch.inference_mode()
def extract_tone_with_llm_and_acoustics(
    flamingo_raw_text: str,
    acoustic_summary: str,
    acoustic_features: dict,
    model_llm,
    tokenizer,
    max_new_tokens: int = 100,
):
#     prompt = f"""
# You are a tone extractor.

# Your task is to extract the speaker's vocal tone from:
# 1. a free-text audio description produced by another model
# 2. low-level acoustic features from Praat/parselmouth

# Rules:
# - Focus only on vocal delivery and prosody.
# - Do not infer or mention emotion labels.
# - Stay faithful to the evidence.
# - If the free-text model and acoustic features differ, prefer the overlap between them.
# - Mention cues like pitch, loudness, speaking rate, tension, breathiness, shakiness, noisiness, pauses, or instability only if supported.
# - Output only one concise phrase in the format: [tone]: description.

# Flamingo raw description:
# {flamingo_raw_text}

# Acoustic summary:
# {acoustic_summary}

# Acoustic features:
# {json.dumps(acoustic_features, ensure_ascii=False)}

# Output:
# """

#     messages = [{"role": "user", "content": prompt}]

#     formatted_prompt = tokenizer.apply_chat_template(
#         messages,
#         tokenize=False,
#         add_generation_prompt=True,
#     )

#     inputs = tokenizer(
#         formatted_prompt,
#         return_tensors="pt",
#     ).to(model_llm.device)

#     output = model_llm.generate(
#         **inputs,
#         max_new_tokens=max_new_tokens,
#         do_sample=False,
#     )

#     completion = output[:, inputs["input_ids"].shape[1]:]
#     decoded = tokenizer.decode(completion[0], skip_special_tokens=True)

#     tone = clean_tone_description(decoded)
#     if not tone.lower().startswith("[tone]"):
#         tone = f"[tone]: {tone}"
    tone = acoustic_summary
    decoded = acoustic_summary
    return tone, decoded


# =========================
# Target formatting
# =========================

def build_original_timeline_target_text(event):
    """
    Alternative/audit target using timestamps relative to the original MELD clip.

    This is mainly useful for continuous_crop cases, because the continuous crop
    preserves the original source span. It is NOT the main training target.
    """
    tone = strip_tone_prefix(event["tone"])

    start = safe_float(event["speech_start_original_audio"], 0.0)
    end = safe_float(event["speech_end_original_audio"], 0.0)

    text = (
        f'[speech] <speaker1>: "{event["utterance"]}" '
        f'from <|{start:.2f}|>s to <|{end:.2f}|>s, '
        f'[tone] {tone}, '
        f'[emotion] {event["emotion"]}.'
    )
    return text


def build_cut_audio_target_text(event):
    """
    Main target using timestamps relative to the final cropped/rebuilt audio.

    This should match record["audio_path"].
    Use this for both:
        - continuous_crop
        - rebuild_chunks
    """
    tone = strip_tone_prefix(event["tone"])

    start = safe_float(event["start"], 0.0)
    end = safe_float(event["end"], 0.0)

    text = (
        f'[speech] <speaker1>: "{event["utterance"]}" '
        f'from <|{start:.2f}|>s to <|{end:.2f}|>s, '
        f'[tone] {tone}, '
        f'[emotion] {event["emotion"]}.'
    )
    return text




# =========================
# Main MELD tone-annotation pipeline
# =========================

def read_jsonl(path: Path):
    records = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            records.append(json.loads(line))
    return records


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


def build_event_from_pending_record(record: dict, final_tone: str):
    return {
        "type": "speech_emotion",
        "speaker": "speaker1",
        "utterance": record["utterance"],
        "emotion": record["emotion"],
        "tone": final_tone,
        "start": safe_float(record.get("start", 0.0), 0.0),
        "end": round(safe_float(record.get("end", record.get("final_audio_duration", 0.0)), 0.0), 3),
        "speech_start_original_audio": safe_float(record.get("speech_start_original_audio", 0.0), 0.0),
        "speech_end_original_audio": safe_float(record.get("speech_end_original_audio", 0.0), 0.0),
    }


def annotate_meld_tone_from_final_audio(
    input_jsonl: Path,
    output_root: Path | None = None,

    use_flamingo: bool = True,
    flamingo_model_id: str = "nvidia/audio-flamingo-next-think-hf",
    use_tone_extractor_llm: bool = True,
    tone_extractor_model_id: str = "Qwen/Qwen3-14B",

    flamingo_max_new_tokens: int = 4096,
    qwen_max_new_tokens: int = 4000,
):
    """
    Script 2: read final audio records from script 1, run tone annotation, and
    write the final training JSONL.

    The Qwen extraction still happens only after Flamingo is offloaded, matching
    the original memory-saving design.
    """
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

    records = read_jsonl(input_jsonl)
    print(f"Loaded pending audio records: {len(records)}")

    flamingo_model, flamingo_processor = None, None
    model_llm, tokenizer_llm = None, None

    stats = {
        "num_input": len(records),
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
        pending_qwen_records = []

        if use_flamingo:
            print("Loading Flamingo...")
            flamingo_model, flamingo_processor = load_flamingo_next(
                model_id=flamingo_model_id,
            )

        for idx, record in enumerate(records):
            sample_id = record["id"]
            final_audio_path = Path(record["audio_path"])
            source_wav_path = Path(record.get("original_audio_path", ""))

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

                if source_wav_path.exists():
                    try:
                        tone_original_flamingo_cleaned, flamingo_raw_original = generate_flamingo_tone(
                            audio_path=source_wav_path,
                            model=flamingo_model,
                            processor=flamingo_processor,
                            max_new_tokens=flamingo_max_new_tokens,
                        )
                    except Exception as ex:
                        print(f"[WARN] Flamingo original-audio failed for {sample_id}: {ex}")
                        tone_original_flamingo_cleaned = "unclear vocal tone"
                        flamingo_raw_original = ""
                else:
                    tone_original_flamingo_cleaned = "original audio unavailable"
                    flamingo_raw_original = ""

                qwen_extraction = {
                    "speech": "",
                    "tone": "",
                    "ok": False,
                    "reason": "deferred_until_after_flamingo_offload" if use_tone_extractor_llm else "disabled",
                    "qwen_raw": "",
                }
                extracted_speech_from_flamingo = ""
                extracted_tone_from_flamingo = ""
                tone_trimmed_llm_extracted = f"[tone]: {tone_trimmed_flamingo}"
                tone_llm_fused_with_acoustics = tone_trimmed_llm_extracted
                llm_fused_raw = ""
                final_tone = tone_trimmed_llm_extracted

            else:
                tone_trimmed_flamingo = "not generated"
                flamingo_raw_trimmed = ""
                tone_original_flamingo_cleaned = "not generated"
                flamingo_raw_original = ""
                tone_trimmed_llm_extracted = "not generated"
                tone_llm_fused_with_acoustics = "not generated"
                llm_fused_raw = ""
                qwen_extraction = {
                    "speech": "",
                    "tone": "",
                    "ok": False,
                    "reason": "flamingo_disabled",
                    "qwen_raw": "",
                }
                extracted_speech_from_flamingo = ""
                extracted_tone_from_flamingo = ""
                final_tone = "not generated"

            event = build_event_from_pending_record(record, final_tone)
            target_text = build_cut_audio_target_text(event)
            cleaning_mode = str(record.get("cleaning_mode", ""))

            if cleaning_mode.startswith("continuous_crop") or cleaning_mode.startswith("full_utterance_accept"):
                alternative_original_timeline_target = build_original_timeline_target_text(event)
            else:
                alternative_original_timeline_target = None

            output_record = {
                "id": sample_id,
                "dataset": record.get("dataset", "MELD"),
                "split": record.get("split"),
                "audio_path": str(final_audio_path),
                "target_text": target_text,
                "alternative_original_timeline_target": alternative_original_timeline_target,
                "instruction": (
                    "Describe the timestamped speech, vocal tone, "
                    "and affective event in the audio."
                ),
                "qwen_extracted_speech": extracted_speech_from_flamingo,
                "qwen_extracted_tone": extracted_tone_from_flamingo,
            }

            debug_record = {
                **record,
                "index": idx,
                "target_text": target_text,
                "alternative_original_timeline_target": alternative_original_timeline_target,
                "tone": final_tone,
                "tone_trimmed_flamingo": tone_trimmed_flamingo,
                "flamingo_raw_trimmed": flamingo_raw_trimmed,
                "tone_original_flamingo_cleaned": tone_original_flamingo_cleaned,
                "flamingo_raw_original": flamingo_raw_original,
                "tone_trimmed_llm_extracted": tone_trimmed_llm_extracted,
                "tone_llm_fused_with_acoustics": tone_llm_fused_with_acoustics,
                "llm_fused_raw": llm_fused_raw,
                "qwen_extracted_speech": extracted_speech_from_flamingo,
                "qwen_extracted_tone": extracted_tone_from_flamingo,
                "qwen_speech_tone_extraction": qwen_extraction,
                "parselmouth_features": acoustic_features,
                "parselmouth_acoustic_summary": acoustic_summary,
            }

            if use_tone_extractor_llm and use_flamingo:
                pending_qwen_records.append({
                    "record": record,
                    "event": event,
                    "output_record": output_record,
                    "debug_record": debug_record,
                    "flamingo_raw_trimmed": flamingo_raw_trimmed,
                    "tone_trimmed_flamingo": tone_trimmed_flamingo,
                    "tone_original_flamingo_cleaned": tone_original_flamingo_cleaned,
                    "flamingo_raw_original": flamingo_raw_original,
                    "acoustic_features": acoustic_features,
                    "acoustic_summary": acoustic_summary,
                })
            else:
                f.write(json.dumps(output_record, ensure_ascii=False) + "\n")
                fdebug.write(json.dumps(debug_record, ensure_ascii=False) + "\n")
                stats["num_written"] += 1

                if stats["num_written"] % 25 == 0:
                    print(f"[OK] Written {stats['num_written']} MELD records")

        if use_tone_extractor_llm and use_flamingo:
            print(f"Deferred Qwen extraction records: {len(pending_qwen_records)}")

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

            print("Loading tone extractor LLM after Flamingo offload...")
            model_llm, tokenizer_llm = load_tone_extractor_llm(
                model_id=tone_extractor_model_id,
            )

            for pending in pending_qwen_records:
                record = pending["record"]
                sample_id = record["id"]
                event = pending["event"]
                output_record = pending["output_record"]
                debug_record = pending["debug_record"]
                flamingo_raw_trimmed = pending["flamingo_raw_trimmed"]
                tone_trimmed_flamingo = pending["tone_trimmed_flamingo"]

                if flamingo_raw_trimmed.strip():
                    try:
                        qwen_extraction = extract_speech_tone_from_flamingo_raw_with_qwen(
                            flamingo_raw=flamingo_raw_trimmed,
                            emotion=record.get("emotion", ""),
                            model=model_llm,
                            tokenizer=tokenizer_llm,
                            max_new_tokens=qwen_max_new_tokens,
                        )
                    except Exception as ex:
                        print(f"[WARN] Qwen speech/tone extractor failed for {sample_id}: {ex}")
                        qwen_extraction = {
                            "speech": "",
                            "tone": "",
                            "ok": False,
                            "reason": "exception",
                            "qwen_raw": "",
                        }
                else:
                    qwen_extraction = {
                        "speech": "",
                        "tone": "",
                        "ok": False,
                        "reason": "empty_flamingo_raw",
                        "qwen_raw": "",
                    }

                extracted_speech_from_flamingo = qwen_extraction.get("speech", "")
                extracted_tone_from_flamingo = qwen_extraction.get("tone", "")

                if qwen_extraction.get("ok") and extracted_tone_from_flamingo:
                    final_tone = f"[tone]: {extracted_tone_from_flamingo}"
                else:
                    final_tone = f"[tone]: {tone_trimmed_flamingo}"

                if is_wrong_tone_output(extracted_tone_from_flamingo):
                    stats["num_skipped_wrong_tone"] += 1
                    wrong_tone_debug = {
                        "reason": "qwen_extracted_wrong_tone",
                        "audio_path": record.get("audio_path"),
                        "original_audio_path": record.get("original_audio_path"),
                        "media_path": record.get("media_path"),
                        "target_emotion": record.get("emotion"),
                        "utterance": record.get("utterance"),
                        "qwen_extraction": qwen_extraction,
                        "qwen_extracted_speech": extracted_speech_from_flamingo,
                        "qwen_extracted_tone": extracted_tone_from_flamingo,
                        "tone_trimmed_flamingo": tone_trimmed_flamingo,
                        "flamingo_raw_trimmed": flamingo_raw_trimmed,
                        "tone_original_flamingo_cleaned": pending["tone_original_flamingo_cleaned"],
                        "flamingo_raw_original": pending["flamingo_raw_original"],
                        "parselmouth_features": pending["acoustic_features"],
                        "parselmouth_acoustic_summary": pending["acoustic_summary"],
                        "cleaning_mode": record.get("cleaning_mode"),
                        "speech_timestamps_final": record.get("speech_timestamps_final", []),
                    }
                    write_skipped_record(fskip, record, "qwen_extracted_wrong_tone", wrong_tone_debug)
                    write_skipped_record(fwrong, record, "qwen_extracted_wrong_tone", wrong_tone_debug)
                    continue

                event["tone"] = final_tone
                target_text = build_cut_audio_target_text(event)
                cleaning_mode = str(record.get("cleaning_mode", ""))

                if cleaning_mode.startswith("continuous_crop") or cleaning_mode.startswith("full_utterance_accept"):
                    alternative_original_timeline_target = build_original_timeline_target_text(event)
                else:
                    alternative_original_timeline_target = None

                output_record["target_text"] = target_text
                output_record["alternative_original_timeline_target"] = alternative_original_timeline_target
                output_record["qwen_extracted_speech"] = extracted_speech_from_flamingo
                output_record["qwen_extracted_tone"] = extracted_tone_from_flamingo

                debug_record["target_text"] = target_text
                debug_record["alternative_original_timeline_target"] = alternative_original_timeline_target
                debug_record["tone"] = final_tone
                debug_record["tone_trimmed_llm_extracted"] = final_tone
                debug_record["tone_llm_fused_with_acoustics"] = final_tone
                debug_record["qwen_extracted_speech"] = extracted_speech_from_flamingo
                debug_record["qwen_extracted_tone"] = extracted_tone_from_flamingo
                debug_record["qwen_speech_tone_extraction"] = qwen_extraction

                f.write(json.dumps(output_record, ensure_ascii=False) + "\n")
                fdebug.write(json.dumps(debug_record, ensure_ascii=False) + "\n")
                stats["num_written"] += 1

                if stats["num_written"] % 25 == 0:
                    print(f"[OK] Written {stats['num_written']} MELD records")

            if model_llm is not None:
                del model_llm
                model_llm = None
            if tokenizer_llm is not None:
                del tokenizer_llm
                tokenizer_llm = None
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.ipc_collect()

    print(f"Saved final training JSONL: {output_jsonl}")
    print(f"Saved skipped JSONL: {skipped_jsonl}")
    print(f"Saved wrong-tone skipped JSONL: {wrong_tone_jsonl}")
    print(f"Saved debug JSONL: {debug_jsonl}")
    print(f"Written: {stats['num_written']}")
    print(f"Flamingo failures: {stats['num_flamingo_failed']}")
    print(f"Skipped wrong tone: {stats['num_skipped_wrong_tone']}")


if __name__ == "__main__":
    annotate_meld_tone_from_final_audio(
        input_jsonl=Path("/home/es.aau.dk/yi43jj/emo/AffectGPT/AffectGPT/my_affectgpt/emo_datasets/meld_train_final_GOLD/meld_final_audio_for_tone_annotation.jsonl"),
        output_root=Path("./MELD_GOLD_train_final_tone"),

        use_flamingo=True,
        flamingo_model_id="nvidia/audio-flamingo-next-think-hf",
        use_tone_extractor_llm=True,
        tone_extractor_model_id="Qwen/Qwen3-14B",

        flamingo_max_new_tokens=2048,
        qwen_max_new_tokens=2048,
    )
