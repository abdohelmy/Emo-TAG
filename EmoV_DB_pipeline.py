
from pathlib import Path
import json
import re
import math
import subprocess
import gc
from collections import Counter

import numpy as np
import soundfile as sf
import torch

from transformers import AutoProcessor, AutoTokenizer, AutoModelForCausalLM


AUDIO_EXTS = {".wav", ".flac", ".mp3", ".m4a", ".ogg", ".aac"}


# =========================
# Generic helpers
# =========================

def json_dumps(x):
    return json.dumps(x, ensure_ascii=False)


def make_safe_id(x: str) -> str:
    x = str(x)
    x = Path(x).stem
    x = re.sub(r"[^a-zA-Z0-9_\-]+", "_", x)
    x = re.sub(r"_+", "_", x).strip("_")
    return x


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


def safe_number(x, default=0.0):
    return safe_float(x, default=default)


def amp_to_db(x, eps: float = 1e-10):
    return 20.0 * np.log10(max(float(x), eps))


def is_bad_emotion_label(label: str) -> bool:
    if label is None:
        return True

    x = str(label).strip().lower()
    bad = {
        "",
        "xxx",
        "unknown",
        "unk",
        "oth",
        "other",
        "undefined",
        "und",
        "nan",
        "none",
    }
    return x in bad


def normalize_text(text: str) -> str:
    text = str(text or "").lower()
    text = re.sub(r"[^a-z0-9\s']", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def tokenize_text(text: str):
    text = normalize_text(text)
    return [] if not text else text.split()


def lcs_length(a, b):
    """
    Longest common subsequence length over token sequences.

    This is better than set overlap for transcript comparison because it rewards
    the same words appearing in roughly the same order, while still tolerating
    small insertions/deletions.
    """
    if not a or not b:
        return 0

    # Rolling-row dynamic programming to keep memory small.
    prev = [0] * (len(b) + 1)

    for tok_a in a:
        curr = [0] * (len(b) + 1)
        for j, tok_b in enumerate(b, start=1):
            if tok_a == tok_b:
                curr[j] = prev[j - 1] + 1
            else:
                curr[j] = max(prev[j], curr[j - 1])
        prev = curr

    return prev[-1]


def counter_diff_tokens(tokens_a, tokens_b, max_items: int = 30):
    """
    Return tokens that appear more often in A than in B. Used only for debug.
    """
    diff = Counter(tokens_a) - Counter(tokens_b)
    out = []

    for tok, count in diff.most_common(max_items):
        if count <= 1:
            out.append(tok)
        else:
            out.append(f"{tok}x{count}")

    return out


def compare_qwen_speech_with_whisper(
    qwen_speech: str,
    whisper_speech: str,
    min_recall: float = 0.75,
    require_non_empty: bool = True,
):
    """
    Compare Qwen-extracted speech against Whisper speech.

    Interpretation:
    - Qwen speech is the hypothesis because it comes from Flamingo raw text.
    - Whisper speech is the reference because the user wants the final speech
      extracted with Whisper.
    - recall = LCS(qwen_tokens, whisper_tokens) / len(whisper_tokens)

    Low recall means Qwen/Flamingo missed a meaningful part of what Whisper
    heard. This is useful when the tone description should correspond to the
    full spoken utterance, not only a partial transcript.

    Precision and F1 are still returned for debugging, but recall is the metric
    used for pass/fail.
    """
    qwen_speech = str(qwen_speech or "").strip()
    whisper_speech = str(whisper_speech or "").strip()

    qwen_tokens = tokenize_text(qwen_speech)
    whisper_tokens = tokenize_text(whisper_speech)

    result = {
        "qwen_speech": qwen_speech,
        "whisper_speech": whisper_speech,
        "qwen_tokens": qwen_tokens,
        "whisper_tokens": whisper_tokens,
        "qwen_num_tokens": len(qwen_tokens),
        "whisper_num_tokens": len(whisper_tokens),
        "lcs_num_tokens": 0,
        "precision": 0.0,
        "recall": 0.0,
        "f1": 0.0,
        "filter_metric": "recall",
        "min_recall": float(min_recall),
        "passed": False,
        "reason": "not_computed",
        "qwen_extra_tokens_vs_whisper": [],
        "whisper_extra_tokens_vs_qwen": [],
    }

    if not qwen_tokens and not whisper_tokens:
        result["reason"] = "both_empty"
        result["passed"] = not require_non_empty
        return result

    if not qwen_tokens:
        result["reason"] = "empty_qwen_speech"
        result["passed"] = not require_non_empty
        result["whisper_extra_tokens_vs_qwen"] = counter_diff_tokens(whisper_tokens, qwen_tokens)
        return result

    if not whisper_tokens:
        result["reason"] = "empty_whisper_speech"
        result["passed"] = not require_non_empty
        result["qwen_extra_tokens_vs_whisper"] = counter_diff_tokens(qwen_tokens, whisper_tokens)
        return result

    lcs = lcs_length(qwen_tokens, whisper_tokens)
    precision = lcs / max(1, len(qwen_tokens))
    recall = lcs / max(1, len(whisper_tokens))
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    result.update({
        "lcs_num_tokens": int(lcs),
        "precision": round(float(precision), 4),
        "recall": round(float(recall), 4),
        "f1": round(float(f1), 4),
        "qwen_extra_tokens_vs_whisper": counter_diff_tokens(qwen_tokens, whisper_tokens),
        "whisper_extra_tokens_vs_qwen": counter_diff_tokens(whisper_tokens, qwen_tokens),
    })

    if recall < min_recall:
        result["reason"] = "low_qwen_vs_whisper_recall"
        result["passed"] = False
    else:
        result["reason"] = "ok"
        result["passed"] = True

    return result


def merge_intervals(intervals, gap_sec=0.10):
    if len(intervals) == 0:
        return []

    intervals = sorted(intervals, key=lambda x: x["start"])
    merged = [dict(intervals[0])]

    for seg in intervals[1:]:
        prev = merged[-1]
        if seg["start"] - prev["end"] <= gap_sec:
            prev["end"] = max(prev["end"], seg["end"])
            prev.setdefault("merged_from", []).append({
                "start": seg["start"],
                "end": seg["end"],
            })
        else:
            merged.append(dict(seg))

    return merged


def interval_overlap(a_start, a_end, b_start, b_end):
    return max(0.0, min(a_end, b_end) - max(a_start, b_start))


def interval_duration(intervals):
    return round(sum(max(0.0, x["end"] - x["start"]) for x in intervals), 3)


def pad_word_intervals(word_intervals, audio_duration, left_pad_sec=0.01, right_pad_sec=0.03):
    """
    Pads word-level alignment spans slightly to avoid cutting phoneme boundaries.
    Kept for schema/function compatibility with the IEMOCAP utilities.
    """
    padded = []

    for w in word_intervals:
        start = max(0.0, safe_float(w.get("start"), 0.0) - left_pad_sec)
        end = min(audio_duration, safe_float(w.get("end"), 0.0) + right_pad_sec)

        if end <= start:
            continue

        padded.append({
            "word": w.get("word", ""),
            "start": round(start, 3),
            "end": round(end, 3),
        })

    return padded


def cleanup_torch_models(*objs):
    for obj in objs:
        try:
            del obj
        except Exception:
            pass

    gc.collect()

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()


# =========================
# Acoustic features disabled
# =========================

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


# =========================
# EmoV_DB discovery
# =========================

def parse_emovdb_folder(folder_name: str):
    """
    Expected folder format:
        Actor_emotion

    Example:
        Bea_amused
        Josh_neutral

    Assumes actor names do not contain underscores.
    """
    folder_name = str(folder_name).strip()
    parts = folder_name.split("_")

    if len(parts) != 2:
        raise ValueError(
            f"Invalid folder format: {folder_name}. Expected exactly Actor_emotion."
        )

    actor, emotion = parts
    return actor.strip(), emotion.strip().lower()


def discover_emovdb_audio_files(dataset_root: Path):
    dataset_root = Path(dataset_root)
    records = []

    for audio_path in sorted(dataset_root.rglob("*")):
        if not audio_path.is_file():
            continue

        if audio_path.suffix.lower() not in AUDIO_EXTS:
            continue

        folder = audio_path.parent.name

        try:
            actor, emotion = parse_emovdb_folder(folder)
            parse_error = None
        except Exception as ex:
            actor = None
            emotion = None
            parse_error = str(ex)

        sample_id = make_safe_id(f"{folder}_{audio_path.stem}")

        records.append({
            "id": sample_id,
            "actor": actor,
            "emotion": emotion,
            "source_audio": str(audio_path),
            "folder": folder,
            "file_name": audio_path.name,
            "parse_error": parse_error,
        })

    return records


# =========================
# Audio helpers
# =========================

def convert_audio_to_wav(
    input_path: Path,
    output_wav_path: Path,
    sr: int = 16000,
    overwrite: bool = False,
):
    input_path = Path(input_path)
    output_wav_path = Path(output_wav_path)
    output_wav_path.parent.mkdir(parents=True, exist_ok=True)

    if output_wav_path.exists() and not overwrite:
        return True

    cmd = [
        "ffmpeg", "-y",
        "-i", str(input_path),
        "-vn",
        "-ac", "1",
        "-ar", str(sr),
        str(output_wav_path),
    ]

    try:
        subprocess.run(
            cmd,
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        return output_wav_path.exists()
    except subprocess.CalledProcessError:
        return False


def load_wav_mono(wav_path: Path):
    y, sr = sf.read(wav_path, dtype="float32")

    if y.ndim > 1:
        y = y.mean(axis=1)

    return y, sr


def get_audio_stats(wav_path: Path):
    y, sr = load_wav_mono(wav_path)
    duration = len(y) / sr if sr > 0 else 0.0

    return {
        "duration": round(duration, 3),
        "sample_rate": sr,
        "num_samples": int(len(y)),
    }


# =========================
# Optional Whisper fallback
# =========================

def load_whisper_asr(model_name: str = "large-v3", device: str | None = None):
    import whisper

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    return whisper.load_model(model_name, device=device)


def transcribe_audio_whisper(
    wav_path: Path,
    whisper_model,
    language: str = "en",
):
    if whisper_model is None:
        return "", {}

    try:
        result = whisper_model.transcribe(
            str(wav_path),
            language=language,
            task="transcribe",
            fp16=torch.cuda.is_available(),
            verbose=False,
        )

        text = result.get("text", "")
        return text.strip(), result

    except Exception as ex:
        print(f"[WARN] Whisper failed on {wav_path}: {ex}")
        return "", {}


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


def extract_quoted_speech(text: str):
    """
    Fallback only for EmoV_DB, because it has no ground-truth utterance text.
    The model prompts remain exactly the IEMOCAP prompts above.
    """
    text = str(text or "")

    patterns = [
        r'"([^"]+)"',
        r"'([^']+)'",
        r"“([^”]+)”",
        r"‘([^’]+)’",
    ]

    matches = []

    for p in patterns:
        matches.extend(re.findall(p, text, flags=re.DOTALL))

    matches = [
        " ".join(m.strip().split())
        for m in matches
        if m and m.strip()
    ]

    if not matches:
        return ""

    # Prefer the longest quoted span as a fallback transcript.
    return max(matches, key=len)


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


# =========================
# Target formatting
# =========================

def build_target_text(event):
    speech = str(event.get("utterance", "")).strip()
    tone = strip_tone_prefix(event.get("tone", ""))

    if not speech:
        speech = "unclear speech"

    if not tone:
        tone = "unclear vocal tone"

    start = safe_float(event.get("start", event.get("speech_start_final_audio", 0.0)))
    end = safe_float(event.get("end", event.get("speech_end_final_audio", 0.0)))

    return (
        f'[speech] <{event["speaker"]}>: "{speech}" '
        f'from <|{start:.2f}|>s to <|{end:.2f}|>s, '
        f'[tone] {tone}, '
        f'[emotion] {event["emotion"]}.'
    )


# =========================
# Main EmoV_DB pipeline
# =========================

def build_emovdb_audio_timeline(
    dataset_root: Path,
    output_root: Path,

    split: str = "all",
    sr: int = 16000,
    max_samples: int | None = None,

    # Optional Whisper fallback only. Final tone/speech extraction comes from Qwen over Flamingo raw.
    use_whisper: bool = True,
    whisper_model_name: str = "large-v3",
    whisper_language: str = "en",

    # Flamingo tone description
    use_flamingo: bool = True,
    flamingo_model_id: str = "nvidia/audio-flamingo-next-think-hf",
    flamingo_max_new_tokens: int = 4096,
    generate_source_window_flamingo_audit: bool = False,

    # Qwen extraction from Flamingo
    use_tone_extractor_llm: bool = True,
    tone_extractor_model_id: str = "Qwen/Qwen3-14B",
    qwen_max_new_tokens: int = 512,

    min_duration_sec: float = 0.4,

    overwrite_audio: bool = False,
    use_actor_as_speaker: bool = False,

    # output names
    final_jsonl_name: str | None = None,
    final_debug_jsonl_name: str | None = None,
    skipped_jsonl_name: str | None = None,
    wrong_tone_jsonl_name: str | None = None,
    low_recall_jsonl_name: str | None = None,

    # Compare Qwen/Flamingo speech against Whisper and skip bad speech samples.
    enable_qwen_whisper_recall_filter: bool = True,
    min_qwen_whisper_recall: float = 0.75,
    require_non_empty_speech_for_recall_filter: bool = True,

    # Since the user wants final speech from Whisper, this should normally stay True.
    use_whisper_as_final_speech: bool = True,
):
    """
    EmoV_DB version of the updated IEMOCAP tone pipeline.

    Responsibilities:
    - discover EmoV_DB audio files
    - convert audio to mono 16 kHz WAV
    - optionally run Whisper only as fallback speech
    - run Flamingo on the final audio using the exact IEMOCAP Flamingo prompt
    - optionally run Flamingo on source/window audio for audit
    - offload Whisper/Flamingo before loading Qwen
    - run Qwen3 with thinking using the exact IEMOCAP Qwen prompt
    - compare Qwen-extracted speech with Whisper speech using token-level recall
    - skip low-recall Qwen/Whisper speech samples into a separate JSONL
    - skip explicit Qwen "wrong tone" samples into a separate JSONL
    - keep Parselmouth/acoustic tone disabled with stable placeholder fields
    - write final training JSONL and debug JSONLs
    """
    dataset_root = Path(dataset_root)
    output_root = Path(output_root)

    output_root.mkdir(parents=True, exist_ok=True)

    output_audio_dir = output_root / "audio"
    output_audio_dir.mkdir(parents=True, exist_ok=True)

    if final_jsonl_name is None:
        final_jsonl_name = f"emovdb_{split}_hybrid_pause_aware_audio_timeline.jsonl"
    if final_debug_jsonl_name is None:
        final_debug_jsonl_name = f"emovdb_{split}_hybrid_pause_aware_tone_debug.jsonl"
    if skipped_jsonl_name is None:
        skipped_jsonl_name = f"emovdb_{split}_hybrid_pause_aware_pre_qwen_skipped.jsonl"
    if wrong_tone_jsonl_name is None:
        wrong_tone_jsonl_name = f"emovdb_{split}_hybrid_pause_aware_wrong_tone_skipped.jsonl"
    if low_recall_jsonl_name is None:
        low_recall_jsonl_name = f"emovdb_{split}_hybrid_pause_aware_low_recall_skipped.jsonl"

    output_jsonl = output_root / final_jsonl_name
    output_debug_jsonl = output_root / final_debug_jsonl_name
    output_skipped_jsonl = output_root / skipped_jsonl_name
    output_wrong_tone_jsonl = output_root / wrong_tone_jsonl_name
    output_low_recall_jsonl = output_root / low_recall_jsonl_name

    # Start fresh for this run.
    output_skipped_jsonl.write_text("", encoding="utf-8")
    output_wrong_tone_jsonl.write_text("", encoding="utf-8")
    output_low_recall_jsonl.write_text("", encoding="utf-8")

    if enable_qwen_whisper_recall_filter and not use_whisper:
        print("[WARN] Qwen/Whisper recall filter requested but use_whisper=False. Disabling recall filter.")
        enable_qwen_whisper_recall_filter = False

    records = discover_emovdb_audio_files(dataset_root)

    if max_samples is not None:
        records = records[:max_samples]

    print(f"Found {len(records)} audio files.")

    stats = {
        "num_input": len(records),
        "num_pre_qwen_skipped": 0,
        "num_flamingo_failed": 0,
        "num_qwen_failed": 0,
        "num_skipped_wrong_tone": 0,
        "num_skipped_low_recall": 0,
        "num_written": 0,
    }

    if use_whisper:
        print("Loading Whisper...")
        whisper_model = load_whisper_asr(model_name=whisper_model_name)
    else:
        whisper_model = None

    if use_flamingo:
        print("Loading Flamingo...")
        flamingo_model, flamingo_processor = load_flamingo_next(model_id=flamingo_model_id)
    else:
        flamingo_model, flamingo_processor = None, None

    pending_qwen_records = []

    # ------------------------------------------------------------
    # First pass: audio conversion, optional Whisper, Flamingo only.
    # ------------------------------------------------------------
    with output_skipped_jsonl.open("a", encoding="utf-8") as fskip:
        for idx, meta in enumerate(records):
            if meta.get("parse_error"):
                stats["num_pre_qwen_skipped"] += 1
                fskip.write(json_dumps({
                    "index": idx,
                    "reason": "folder_parse_error",
                    "parse_error": meta["parse_error"],
                    "metadata": meta,
                }) + "\n")
                continue

            if is_bad_emotion_label(meta.get("emotion")):
                stats["num_pre_qwen_skipped"] += 1
                fskip.write(json_dumps({
                    "id": meta.get("id"),
                    "index": idx,
                    "reason": "bad_emotion_label",
                    "metadata": meta,
                }) + "\n")
                continue

            sample_id = meta["id"]
            source_audio = Path(meta["source_audio"])
            wav_path = output_audio_dir / f"{sample_id}.wav"

            ok = convert_audio_to_wav(
                input_path=source_audio,
                output_wav_path=wav_path,
                sr=sr,
                overwrite=overwrite_audio,
            )

            if not ok:
                stats["num_pre_qwen_skipped"] += 1
                fskip.write(json_dumps({
                    "id": sample_id,
                    "index": idx,
                    "source_audio": str(source_audio),
                    "reason": "audio_conversion_failed",
                    "metadata": meta,
                }) + "\n")
                print(f"[SKIP] Audio conversion failed: {source_audio}")
                continue

            try:
                audio_stats = get_audio_stats(wav_path)
            except Exception as ex:
                stats["num_pre_qwen_skipped"] += 1
                fskip.write(json_dumps({
                    "id": sample_id,
                    "index": idx,
                    "source_audio": str(source_audio),
                    "audio_path": str(wav_path),
                    "reason": "audio_read_failed",
                    "error": str(ex),
                    "metadata": meta,
                }) + "\n")
                print(f"[SKIP] Audio read failed: {wav_path}")
                continue

            duration = float(audio_stats["duration"])

            if duration < min_duration_sec:
                stats["num_pre_qwen_skipped"] += 1
                fskip.write(json_dumps({
                    "id": sample_id,
                    "index": idx,
                    "source_audio": str(source_audio),
                    "audio_path": str(wav_path),
                    "reason": "clip_too_short",
                    "audio_stats": audio_stats,
                    "metadata": meta,
                }) + "\n")
                print(f"[SKIP] Too short: {sample_id}")
                continue

            whisper_text, whisper_raw = transcribe_audio_whisper(
                wav_path=wav_path,
                whisper_model=whisper_model,
                language=whisper_language,
            )

            if use_flamingo:
                try:
                    tone_trimmed_flamingo, flamingo_raw_trimmed = generate_flamingo_tone(
                        audio_path=wav_path,
                        model=flamingo_model,
                        processor=flamingo_processor,
                        max_new_tokens=flamingo_max_new_tokens,
                    )
                    tone_trimmed_flamingo = strip_tone_prefix(tone_trimmed_flamingo)
                except Exception as ex:
                    print(f"[WARN] Flamingo final-audio failed for {sample_id}: {ex}")
                    stats["num_flamingo_failed"] += 1
                    tone_trimmed_flamingo = "unclear vocal tone"
                    flamingo_raw_trimmed = ""

                # EmoV_DB has no separate trimmed/window timeline. This audit is therefore optional
                # and disabled by default to avoid running Flamingo twice on the same content.
                if generate_source_window_flamingo_audit and wav_path.exists():
                    try:
                        tone_original_flamingo_cleaned, flamingo_raw_original = generate_flamingo_tone(
                            audio_path=wav_path,
                            model=flamingo_model,
                            processor=flamingo_processor,
                            max_new_tokens=flamingo_max_new_tokens,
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
                tone_trimmed_flamingo = "unclear vocal tone"
                flamingo_raw_trimmed = ""
                tone_original_flamingo_cleaned = "not generated"
                flamingo_raw_original = ""

            acoustic_features, acoustic_summary = disabled_acoustic_features()

            speaker = meta["actor"] if use_actor_as_speaker else "speaker1"

            event = {
                "type": "speech_emotion",
                "dataset": "EmoV_DB",
                "split": split,
                "id": sample_id,
                "index": 0,

                "actor": meta["actor"],
                "speaker": speaker,

                # Finalized after Qwen extraction.
                "utterance": "",
                "tone": "[tone]: pending tone annotation",

                "emotion": meta["emotion"],

                "start": 0.0,
                "end": duration,

                # IEMOCAP-compatible timeline aliases.
                "speech_start_final_audio": 0.0,
                "speech_end_final_audio": duration,
                "speech_start_window_audio": 0.0,
                "speech_end_window_audio": duration,
                "cleaning_mode": "full_clip_no_trimming",
                "trimmed_wav": str(wav_path),
                "window_audio_path": str(wav_path),
            }

            pending_qwen_records.append({
                "record": {
                    "id": sample_id,
                    "index": idx,
                    "dataset": "EmoV_DB",
                    "split": split,
                    "num_segments": 1,
                    "actor": meta["actor"],
                    "emotion": meta["emotion"],
                    "audio_path": str(wav_path),
                    "original_audio_path": str(source_audio),
                    "source_audio": str(source_audio),
                    "start": 0.0,
                    "end": duration,
                    "whisper_text": whisper_text,
                    "whisper_language": (
                        whisper_raw.get("language")
                        if isinstance(whisper_raw, dict)
                        else None
                    ),
                    "audio_stats": audio_stats,
                    "events": [event],
                    "metadata": meta,
                },
                "event": event,
                "sample_id": sample_id,
                "final_audio_path": str(wav_path),
                "source_wav_path": str(wav_path),
                "flamingo_raw_trimmed": flamingo_raw_trimmed,
                "tone_trimmed_flamingo": tone_trimmed_flamingo,
                "flamingo_raw_original": flamingo_raw_original,
                "tone_original_flamingo_cleaned": tone_original_flamingo_cleaned,
                "acoustic_features": acoustic_features,
                "acoustic_summary": acoustic_summary,
                "whisper_text": whisper_text,
                "whisper_raw": whisper_raw,
                "metadata": meta,
                "audio_stats": audio_stats,
            })

            if len(pending_qwen_records) % 25 == 0:
                print(
                    f"[OK] Flamingo processed {len(pending_qwen_records)}/{len(records)} candidates | "
                    f"pre_qwen_skipped={stats['num_pre_qwen_skipped']}"
                )

    print("Offloading Whisper/Flamingo before loading Qwen...")
    cleanup_torch_models(
        whisper_model,
        flamingo_model,
        flamingo_processor,
    )
    whisper_model = None
    flamingo_model = None
    flamingo_processor = None

    # ------------------------------------------------------------
    # Second pass: Qwen only.
    # ------------------------------------------------------------
    if use_tone_extractor_llm:
        print("Loading Qwen tone extractor LLM...")
        model_llm, tokenizer_llm = load_tone_extractor_llm(model_id=tone_extractor_model_id)
    else:
        model_llm, tokenizer_llm = None, None

    with output_jsonl.open("w", encoding="utf-8") as f, \
         output_debug_jsonl.open("w", encoding="utf-8") as fdebug, \
         output_wrong_tone_jsonl.open("w", encoding="utf-8") as fwrong, \
         output_low_recall_jsonl.open("w", encoding="utf-8") as flowrec:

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

            whisper_speech = str(pending.get("whisper_text", "")).strip()
            quoted_flamingo_speech = extract_quoted_speech(pending.get("flamingo_raw_trimmed", ""))

            qwen_whisper_speech_comparison = compare_qwen_speech_with_whisper(
                qwen_speech=extracted_speech_from_flamingo,
                whisper_speech=whisper_speech,
                min_recall=min_qwen_whisper_recall,
                require_non_empty=require_non_empty_speech_for_recall_filter,
            )

            if is_wrong_tone_output(extracted_tone_from_flamingo):
                stats["num_skipped_wrong_tone"] += 1

                wrong_rec = {
                    "id": sample_id,
                    "dataset": record.get("dataset", "EmoV_DB"),
                    "split": record.get("split", split),
                    "actor": event.get("actor"),
                    "utterance": (
                        whisper_speech
                        or str(extracted_speech_from_flamingo or "").strip()
                        or quoted_flamingo_speech
                    ),
                    "emotion": event.get("emotion", record.get("emotion")),
                    "audio_path": pending["final_audio_path"],
                    "source_audio": record.get("source_audio"),
                    "flamingo_raw_trimmed": pending.get("flamingo_raw_trimmed", ""),
                    "qwen_speech_tone_extraction": qwen_extraction,
                    "qwen_whisper_speech_comparison": qwen_whisper_speech_comparison,
                    "reason": "qwen_extracted_wrong_tone",
                }

                fwrong.write(json.dumps(wrong_rec, ensure_ascii=False) + "\n")
                continue

            if enable_qwen_whisper_recall_filter and not qwen_whisper_speech_comparison.get("passed", False):
                stats["num_skipped_low_recall"] += 1

                low_recall_rec = {
                    "id": sample_id,
                    "dataset": record.get("dataset", "EmoV_DB"),
                    "split": record.get("split", split),
                    "actor": event.get("actor"),
                    "emotion": event.get("emotion", record.get("emotion")),
                    "audio_path": pending["final_audio_path"],
                    "source_audio": record.get("source_audio"),
                    "whisper_text": whisper_speech,
                    "qwen_extracted_speech": extracted_speech_from_flamingo,
                    "quoted_flamingo_speech": quoted_flamingo_speech,
                    "flamingo_raw_trimmed": pending.get("flamingo_raw_trimmed", ""),
                    "tone_trimmed_flamingo": pending.get("tone_trimmed_flamingo", ""),
                    "qwen_speech_tone_extraction": qwen_extraction,
                    "qwen_whisper_speech_comparison": qwen_whisper_speech_comparison,
                    "reason": qwen_whisper_speech_comparison.get("reason", "low_recall"),
                }

                flowrec.write(json.dumps(low_recall_rec, ensure_ascii=False) + "\n")
                continue

            # EmoV_DB has no gold utterance text. The final speech can now be forced
            # to Whisper while Qwen/Flamingo speech is used only as a quality check.
            if use_whisper_as_final_speech:
                final_speech = (
                    whisper_speech
                    or str(extracted_speech_from_flamingo or "").strip()
                    or quoted_flamingo_speech
                    or "unclear speech"
                )
                if whisper_speech:
                    final_speech_source = "whisper"
                elif str(extracted_speech_from_flamingo or "").strip():
                    final_speech_source = "qwen_from_flamingo"
                elif quoted_flamingo_speech:
                    final_speech_source = "quoted_flamingo"
                else:
                    final_speech_source = "placeholder"
            else:
                final_speech = (
                    str(extracted_speech_from_flamingo or "").strip()
                    or quoted_flamingo_speech
                    or whisper_speech
                    or "unclear speech"
                )
                if str(extracted_speech_from_flamingo or "").strip():
                    final_speech_source = "qwen_from_flamingo"
                elif quoted_flamingo_speech:
                    final_speech_source = "quoted_flamingo"
                elif whisper_speech:
                    final_speech_source = "whisper"
                else:
                    final_speech_source = "placeholder"

            if qwen_extraction.get("ok") and extracted_tone_from_flamingo:
                final_tone = f"[tone]: {strip_tone_prefix(extracted_tone_from_flamingo)}"
            elif pending.get("tone_trimmed_flamingo"):
                final_tone = f"[tone]: {strip_tone_prefix(pending['tone_trimmed_flamingo'])}"
            else:
                final_tone = "[tone]: unclear vocal tone"

            event["utterance"] = final_speech
            event["tone"] = final_tone
            event["tone_annotation_status"] = "done"

            event["tone_trimmed_flamingo"] = pending["tone_trimmed_flamingo"]
            event["flamingo_raw_trimmed"] = pending["flamingo_raw_trimmed"]
            event["tone_original_flamingo_cleaned"] = pending["tone_original_flamingo_cleaned"]
            event["flamingo_raw_original"] = pending["flamingo_raw_original"]
            event["tone_original_llm_extracted"] = "not generated"

            event["parselmouth_features"] = pending["acoustic_features"]
            event["parselmouth_acoustic_summary"] = pending["acoustic_summary"]
            event["tone_llm_fused_with_acoustics"] = "not used"
            event["llm_fused_raw"] = ""

            event["qwen_extracted_speech"] = extracted_speech_from_flamingo
            event["qwen_extracted_tone"] = strip_tone_prefix(extracted_tone_from_flamingo)
            event["whisper_text"] = pending.get("whisper_text", "")
            event["final_speech_source"] = final_speech_source
            event["qwen_whisper_speech_comparison"] = qwen_whisper_speech_comparison

            event["text"] = build_target_text(event)
            event["alternative_text_original_clip_timestamps"] = None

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
                "dataset": record.get("dataset", "EmoV_DB"),
                "split": record.get("split", split),
                "audio_path": pending["final_audio_path"],
                "target_text": event["text"],
                "alternative_original_timeline_target": event["alternative_text_original_clip_timestamps"],
                "qwen_extracted_speech": extracted_speech_from_flamingo,
                "qwen_extracted_tone": strip_tone_prefix(extracted_tone_from_flamingo),
                "qwen_whisper_speech_precision": qwen_whisper_speech_comparison.get("precision"),
                "qwen_whisper_speech_recall": qwen_whisper_speech_comparison.get("recall"),
                "qwen_whisper_speech_f1": qwen_whisper_speech_comparison.get("f1"),
                "qwen_whisper_speech_comparison": qwen_whisper_speech_comparison,
                "acoustic_tone": strip_tone_prefix(acoustic_tone),

                # EmoV_DB-specific metadata kept outside target_text.
                "actor": record.get("actor"),
                "emotion": record.get("emotion"),
                "source_audio": record.get("source_audio"),
                "whisper_text": pending.get("whisper_text", ""),
                "final_speech": final_speech,
                "final_speech_source": final_speech_source,
                "final_tone": strip_tone_prefix(final_tone),
            }

            debug_record = {
                "id": sample_id,
                "dataset": record.get("dataset", "EmoV_DB"),
                "split": record.get("split", split),
                "audio_path": pending["final_audio_path"],
                "source_audio": record.get("source_audio"),
                "window_audio_path": str(event.get("window_audio_path", "")),
                "actor": record.get("actor"),
                "emotion": record.get("emotion"),
                "audio_stats": pending.get("audio_stats", {}),
                "metadata": pending.get("metadata", {}),
                "event": event,
                "target_text": event["text"],
                "alternative_original_timeline_target": event["alternative_text_original_clip_timestamps"],
                "whisper_text": pending.get("whisper_text", ""),
                "whisper_language": record.get("whisper_language"),
                "flamingo_raw_trimmed": pending["flamingo_raw_trimmed"],
                "tone_trimmed_flamingo": pending["tone_trimmed_flamingo"],
                "flamingo_raw_original": pending["flamingo_raw_original"],
                "tone_original_flamingo_cleaned": pending["tone_original_flamingo_cleaned"],
                "qwen_speech_tone_extraction": qwen_extraction,
                "qwen_whisper_speech_comparison": qwen_whisper_speech_comparison,
                "final_speech_source": final_speech_source,
                "qwen_acoustic_tone_extraction": qwen_acoustic_tone_extraction,
                "acoustic_features": pending["acoustic_features"],
                "acoustic_summary": pending["acoustic_summary"],
                "acoustic_tone": strip_tone_prefix(acoustic_tone),
                "acoustic_tone_raw": acoustic_tone_raw,
                "tone_annotation_status": "done",
            }

            f.write(json.dumps(final_record, ensure_ascii=False) + "\n")
            fdebug.write(json.dumps(debug_record, ensure_ascii=False) + "\n")
            stats["num_written"] += 1

            if stats["num_written"] % 25 == 0:
                print(f"[OK] Written {stats['num_written']} final tone-annotated records")

    cleanup_torch_models(model_llm, tokenizer_llm)

    print("=" * 80)
    print("EmoV_DB pipeline complete.")
    print(f"Saved final JSONL: {output_jsonl}")
    print(f"Saved tone/debug JSONL: {output_debug_jsonl}")
    print(f"Saved pre-Qwen skipped JSONL: {output_skipped_jsonl}")
    print(f"Saved wrong-tone skipped JSONL: {output_wrong_tone_jsonl}")
    print(f"Saved low-recall skipped JSONL: {output_low_recall_jsonl}")
    print(f"Input records: {stats['num_input']}")
    print(f"Written final records: {stats['num_written']}")
    print(f"Pre-Qwen skipped: {stats['num_pre_qwen_skipped']}")
    print(f"Flamingo failures: {stats['num_flamingo_failed']}")
    print(f"Qwen failures: {stats['num_qwen_failed']}")
    print(f"Skipped wrong tone: {stats['num_skipped_wrong_tone']}")
    print(f"Skipped low Qwen/Whisper speech recall: {stats['num_skipped_low_recall']}")
    print("=" * 80)

    return output_jsonl, output_debug_jsonl, output_skipped_jsonl, output_wrong_tone_jsonl, output_low_recall_jsonl


# =========================
# Example usage
# =========================

if __name__ == "__main__":
    build_emovdb_audio_timeline(
        dataset_root=Path("./EmoV_DB"),
        output_root=Path("./emovdb_GOLD"),

        split="all",
        sr=16000,
        max_samples=None,

        use_whisper=True,
        whisper_model_name="large-v3",
        whisper_language="en",

        use_flamingo=True,
        flamingo_model_id="nvidia/audio-flamingo-next-think-hf",
        flamingo_max_new_tokens=2048,
        generate_source_window_flamingo_audit=False,

        use_tone_extractor_llm=True,
        tone_extractor_model_id="Qwen/Qwen3-14B",
        qwen_max_new_tokens=2048,

        # Speech quality filtering:
        # Qwen/Flamingo speech is compared against Whisper speech.
        # Samples below this recall are skipped into low_recall_jsonl.
        enable_qwen_whisper_recall_filter=True,
        min_qwen_whisper_recall=0.55,
        require_non_empty_speech_for_recall_filter=True,
        use_whisper_as_final_speech=True,

        min_duration_sec=0.4,
        overwrite_audio=False,
        use_actor_as_speaker=False,
    )
