from pathlib import Path
import json
import re
import subprocess
import math

import numpy as np
import soundfile as sf
import torch
import parselmouth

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


def intervals_overlap(a_start, a_end, b_start, b_end):
    return max(0.0, min(a_end, b_end) - max(a_start, b_start))


# =========================
# IEMOCAP parsing
# =========================

def parse_iemocap_emoeval_file(path: Path):
    """
    Parses lines like:
    [6.2901 - 8.2357]	Ses01F_impro01_F000	neu	[2.5000, 2.5000, 2.5000]
    """
    items = []

    pattern = re.compile(
        r"^\[(?P<start>[\d.]+)\s*-\s*(?P<end>[\d.]+)\]\s*"
        r"(?P<utt_id>\S+)\s+"
        r"(?P<emotion>\S+)\s+"
        r"\[(?P<valence>[-\d.]+),\s*(?P<activation>[-\d.]+),\s*(?P<dominance>[-\d.]+)\]"
    )

    with path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            m = pattern.match(line)
            if not m:
                continue

            d = m.groupdict()
            utt_id = d["utt_id"]
            emotion = d["emotion"]

            dialogue_id = "_".join(utt_id.split("_")[:-1])
            speaker_code = utt_id.split("_")[-1][0] if "_" in utt_id else None

            items.append({
                "utt_id": utt_id,
                "dialogue_id": dialogue_id,
                "speaker_code": speaker_code,
                "start": float(d["start"]),
                "end": float(d["end"]),
                "emotion": emotion,
                "valence": float(d["valence"]),
                "activation": float(d["activation"]),
                "dominance": float(d["dominance"]),
                "source_emoeval": str(path),
            })

    return items


def parse_iemocap_transcription_file(path: Path):
    """
    Parses lines like:
    Ses01F_impro01_F000 [6.2901-8.2357]: Excuse me.
    """
    trans = {}

    if not path.exists():
        return trans

    pattern = re.compile(r"^(?P<utt_id>\S+)\s+\[[^\]]+\]\s*:\s*(?P<text>.*)$")

    with path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            m = pattern.match(line)
            if m:
                trans[m.group("utt_id")] = m.group("text").strip()

    return trans


def collect_iemocap_items(iemocap_root: Path):
    all_items = []

    for session_dir in sorted(iemocap_root.glob("Session*")):
        session = session_dir.name

        emoeval_dir = session_dir / "dialog" / "EmoEvaluation"
        trans_dir = session_dir / "dialog" / "transcriptions"
        wav_dir = session_dir / "dialog" / "wav"

        if not emoeval_dir.exists():
            print(f"[WARN] Missing EmoEvaluation dir: {emoeval_dir}")
            continue

        for emoeval_file in sorted(emoeval_dir.glob("*.txt")):
            dialogue_id = emoeval_file.stem
            wav_path = wav_dir / f"{dialogue_id}.wav"
            trans_path = trans_dir / f"{dialogue_id}.txt"

            trans = parse_iemocap_transcription_file(trans_path)
            items = parse_iemocap_emoeval_file(emoeval_file)

            for item in items:
                item["session"] = session
                item["dialogue_wav"] = str(wav_path)
                item["transcription_file"] = str(trans_path)
                item["utterance"] = trans.get(item["utt_id"], "")

            all_items.extend(items)

    return all_items


# =========================
# Audio cutting
# =========================

def cut_wav_segment(
    source_wav: Path,
    out_wav: Path,
    start_sec: float,
    end_sec: float,
    sr: int = 16000,
    overwrite: bool = False,
):
    out_wav.parent.mkdir(parents=True, exist_ok=True)

    if out_wav.exists() and not overwrite:
        return True

    cmd = [
        "ffmpeg", "-y",
        "-i", str(source_wav),
        "-ss", f"{start_sec:.3f}",
        "-to", f"{end_sec:.3f}",
        "-ac", "1",
        "-ar", str(sr),
        str(out_wav),
    ]

    try:
        subprocess.run(
            cmd,
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        return out_wav.exists()
    except subprocess.CalledProcessError:
        return False


def cut_local_wav_segment(
    source_wav: Path,
    out_wav: Path,
    start_sec: float,
    end_sec: float,
    sr: int = 16000,
):
    out_wav.parent.mkdir(parents=True, exist_ok=True)

    try:
        y, file_sr = sf.read(source_wav, dtype="float32")
        if y.ndim > 1:
            y = y.mean(axis=1)

        if file_sr != sr:
            raise ValueError(f"Expected {sr} Hz but found {file_sr} Hz in {source_wav}")

        start_sample = max(0, int(round(start_sec * sr)))
        end_sample = min(len(y), int(round(end_sec * sr)))

        if end_sample <= start_sample:
            return False

        y_cut = y[start_sample:end_sample]
        sf.write(out_wav, y_cut, sr)
        return True
    except Exception:
        return False


# =========================
# Silero VAD
# =========================

def load_silero_vad():
    model, utils = torch.hub.load(
        repo_or_dir="snakers4/silero-vad",
        model="silero_vad",
        trust_repo=True,
    )

    (
        get_speech_timestamps,
        save_audio,
        read_audio,
        VADIterator,
        collect_chunks,
    ) = utils

    return model, get_speech_timestamps, read_audio


def get_speech_region_silero(
    wav_path: Path,
    model,
    get_speech_timestamps,
    read_audio,
    sr: int = 16000,
    threshold: float = 0.25,
    min_speech_duration_ms: int = 100,
    speech_pad_ms: int = 150,
):
    wav = read_audio(str(wav_path), sampling_rate=sr)

    speech_timestamps = get_speech_timestamps(
        wav,
        model,
        sampling_rate=sr,
        threshold=threshold,
        min_speech_duration_ms=min_speech_duration_ms,
        speech_pad_ms=speech_pad_ms,
    )

    if len(speech_timestamps) == 0:
        return None

    start_sample = speech_timestamps[0]["start"]
    end_sample = speech_timestamps[-1]["end"]

    y_speech = wav[start_sample:end_sample]

    if y_speech.numel() == 0:
        return None

    speech_timestamps_sec = [
        {
            "start": round(seg["start"] / sr, 3),
            "end": round(seg["end"] / sr, 3),
        }
        for seg in speech_timestamps
    ]

    return (
        y_speech.cpu().numpy().astype(np.float32),
        start_sample / sr,
        end_sample / sr,
        speech_timestamps_sec,
    )


# =========================
# Overlap repair
# =========================

def repair_or_flag_speech_overlaps(
    items,
    repair_overlap_sec_threshold=1.0,
    boundary_tolerance_sec=0.5,
    min_remaining_speech_sec=0.5,
):
    """
    Assumes each item already has:
      - speech_start_in_dialogue
      - speech_end_in_dialogue

    Repairs only short cross-speaker boundary overlaps:
      - left boundary: move start to other end
      - right boundary: move end to other start

    Middle overlaps or long overlaps are not repaired and cause skip.
    """
    by_dialogue = {}

    for item in items:
        key = (item["session"], item["dialogue_id"])
        by_dialogue.setdefault(key, []).append(item)

    for _, dialogue_items in by_dialogue.items():
        dialogue_items = sorted(
            dialogue_items,
            key=lambda x: x["speech_start_in_dialogue"]
        )

        for item in dialogue_items:
            repaired_start = item["speech_start_in_dialogue"]
            repaired_end = item["speech_end_in_dialogue"]

            repair_actions = []
            unrepaired = []
            should_skip = False

            for other in dialogue_items:
                if other["utt_id"] == item["utt_id"]:
                    continue

                if other["speaker_code"] == item["speaker_code"]:
                    continue

                b_start = other["speech_start_in_dialogue"]
                b_end = other["speech_end_in_dialogue"]

                overlap = intervals_overlap(repaired_start, repaired_end, b_start, b_end)

                if overlap <= 0:
                    continue

                overlap_record = {
                    "utt_id": other["utt_id"],
                    "speaker_code": other["speaker_code"],
                    "emotion": other["emotion"],
                    "speech_start_in_dialogue": round(b_start, 3),
                    "speech_end_in_dialogue": round(b_end, 3),
                    "overlap_sec": round(overlap, 3),
                }

                is_left_boundary_case = (b_start <= repaired_start < b_end)
                is_right_boundary_case = (b_start < repaired_end <= b_end)

                # Must be genuinely at one boundary, not a middle intrusion
                left_is_repairable = (
                    overlap < repair_overlap_sec_threshold
                    and is_left_boundary_case
                    and abs(b_end - repaired_start) <= max(overlap, boundary_tolerance_sec)
                )

                right_is_repairable = (
                    overlap < repair_overlap_sec_threshold
                    and is_right_boundary_case
                    and abs(b_start - repaired_end) <= max(overlap, boundary_tolerance_sec)
                )

                if left_is_repairable:
                    new_start = max(repaired_start, b_end)
                    if new_start < repaired_end:
                        repair_actions.append({
                            "type": "trim_start",
                            "caused_by": overlap_record,
                            "old_start": round(repaired_start, 3),
                            "new_start": round(new_start, 3),
                        })
                        repaired_start = new_start
                        continue

                if right_is_repairable:
                    new_end = min(repaired_end, b_start)
                    if repaired_start < new_end:
                        repair_actions.append({
                            "type": "trim_end",
                            "caused_by": overlap_record,
                            "old_end": round(repaired_end, 3),
                            "new_end": round(new_end, 3),
                        })
                        repaired_end = new_end
                        continue

                unrepaired.append(overlap_record)
                should_skip = True

            remaining = repaired_end - repaired_start
            if remaining < min_remaining_speech_sec:
                should_skip = True
                unrepaired.append({
                    "reason": "remaining_speech_too_short_after_repair",
                    "remaining_sec": round(max(0.0, remaining), 3),
                })

            item["repaired_speech_start_in_dialogue"] = round(repaired_start, 3)
            item["repaired_speech_end_in_dialogue"] = round(repaired_end, 3)
            item["repair_actions"] = repair_actions
            item["unrepaired_overlap_with"] = unrepaired
            item["should_skip_after_overlap_repair"] = should_skip

            if should_skip:
                item["overlap_repair_status"] = "skip"
            elif len(repair_actions) > 0:
                item["overlap_repair_status"] = "trimmed"
            else:
                item["overlap_repair_status"] = "unchanged"

    return items


def recompute_local_timestamps_after_repair(item, original_speech_timestamps):
    """
    Recomputes local timestamps relative to the repaired final audio.

    original_speech_timestamps are relative to original utterance audio.
    original_speech_start/end define the original trimmed-speech interval.
    """
    repaired_start_dialogue = item["repaired_speech_start_in_dialogue"]
    repaired_end_dialogue = item["repaired_speech_end_in_dialogue"]
    utterance_dialogue_start = item["start"]

    repaired_start_local_in_utterance = repaired_start_dialogue - utterance_dialogue_start
    repaired_end_local_in_utterance = repaired_end_dialogue - utterance_dialogue_start

    original_speech_start = item["original_speech_start"]
    original_speech_end = item["original_speech_end"]

    repaired_start_local_in_trimmed = repaired_start_local_in_utterance - original_speech_start
    repaired_end_local_in_trimmed = repaired_end_local_in_utterance - original_speech_start

    repaired_start_local_in_trimmed = max(0.0, repaired_start_local_in_trimmed)
    repaired_end_local_in_trimmed = min(
        original_speech_end - original_speech_start,
        repaired_end_local_in_trimmed,
    )

    repaired_duration = max(0.0, repaired_end_local_in_trimmed - repaired_start_local_in_trimmed)

    repaired_timestamps = []
    for seg in original_speech_timestamps:
        seg_start = safe_float(seg.get("start"), 0.0)
        seg_end = safe_float(seg.get("end"), 0.0)

        # Segment relative to original trimmed audio
        rel_start = seg_start - original_speech_start
        rel_end = seg_end - original_speech_start

        # Intersect with repaired window inside original trimmed audio
        inter_start = max(rel_start, repaired_start_local_in_trimmed)
        inter_end = min(rel_end, repaired_end_local_in_trimmed)

        if inter_end <= inter_start:
            continue

        # Shift so repaired audio starts at 0
        new_start = inter_start - repaired_start_local_in_trimmed
        new_end = inter_end - repaired_start_local_in_trimmed

        repaired_timestamps.append({
            "start": round(new_start, 3),
            "end": round(new_end, 3),
        })

    return {
        "repaired_start_local_in_utterance": round(repaired_start_local_in_utterance, 3),
        "repaired_end_local_in_utterance": round(repaired_end_local_in_utterance, 3),
        "repaired_start_local_in_trimmed": round(repaired_start_local_in_trimmed, 3),
        "repaired_end_local_in_trimmed": round(repaired_end_local_in_trimmed, 3),
        "repaired_duration": round(repaired_duration, 3),
        "repaired_speech_timestamps": repaired_timestamps,
    }


# =========================
# Praat / Parselmouth features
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

    pitch = snd.to_pitch(time_step=0.0, pitch_floor=pitch_floor, pitch_ceiling=pitch_ceiling)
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
        "Describe only the first speaker's vocal tone and delivery. "
        "Do not infer the emotion label. "
        "Mention audio cues such as pitch, loudness, speaking rate, pauses, tension, laughter, "
        "sighing, crying, shouting, whispering, breathiness, or uncertainty if audible. "
        "Final answer after thinking must be one phrase in the format "
        "[tone]: description."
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
    model_id: str = "Qwen/Qwen2.5-14B-Instruct",
    dtype=torch.bfloat16,
):
    tokenizer = AutoTokenizer.from_pretrained(model_id)

    model_llm = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=dtype,
        device_map="cuda",
    ).eval()

    return model_llm, tokenizer


@torch.inference_mode()
def extract_tone_with_llm(
    text: str,
    model_llm,
    tokenizer,
    max_new_tokens: int = 80,
):
    prompt = f"""
You are a tone extractor.
Extract the vocal tone description from the text.
If there are two speakers, focus on speaker_1.
Stay true to the text and do not infer any information that is not explicitly mentioned.
Be concise but descriptive.
Put the final output in the format [tone]: description.

Input:
{text}

Output:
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
    ).to(model_llm.device)

    output = model_llm.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=False,
    )

    completion = output[:, inputs["input_ids"].shape[1]:]
    decoded = tokenizer.decode(completion[0], skip_special_tokens=True)

    tone = clean_tone_description(decoded)
    if not tone.lower().startswith("[tone]"):
        tone = f"[tone]: {tone}"
    return tone


@torch.inference_mode()
def extract_tone_with_llm_and_acoustics(
    flamingo_raw_text: str,
    acoustic_summary: str,
    acoustic_features: dict,
    model_llm,
    tokenizer,
    max_new_tokens: int = 100,
):
    prompt = f"""
You are a tone extractor.

Your task is to extract the speaker's vocal tone from:
1. a free-text audio description produced by another model
2. low-level acoustic features from Praat/parselmouth

Rules:
- Focus only on vocal delivery and prosody.
- Do not infer or mention emotion labels.
- Stay faithful to the evidence.
- If the free-text model and acoustic features differ, prefer the overlap between them.
- Mention cues like pitch, loudness, speaking rate, tension, breathiness, shakiness, noisiness, pauses, or instability only if supported.
- Output only one concise phrase in the format: [tone]: description.

Flamingo raw description:
{flamingo_raw_text}

Acoustic summary:
{acoustic_summary}

Acoustic features:
{json.dumps(acoustic_features, ensure_ascii=False)}

Output:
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
    ).to(model_llm.device)

    output = model_llm.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=False,
    )

    completion = output[:, inputs["input_ids"].shape[1]:]
    decoded = tokenizer.decode(completion[0], skip_special_tokens=True)

    tone = clean_tone_description(decoded)
    if not tone.lower().startswith("[tone]"):
        tone = f"[tone]: {tone}"

    return tone, decoded


# =========================
# Target formatting
# =========================

def build_target_text(event):
    tone = strip_tone_prefix(event["tone"])

    text = (
        f'[speech] <{event["speaker"]}>: "{event["utterance"]}" '
        f'from <|{event["start"]:.2f}|>s to <|{event["end"]:.2f}|>s, '
        f'[tone] {tone}, '
        f'[emotion] {event["emotion"]}.'
    )
    return text


# =========================
# Pass 1: prepare utterances and VAD speech spans
# =========================

def prepare_iemocap_items_with_vad(
    items,
    output_utt_audio_dir: Path,
    output_trimmed_dir: Path,
    sr: int,
    vad_model,
    get_speech_timestamps,
    read_audio,
    vad_threshold: float,
    min_speech_duration_ms: int,
    speech_pad_ms: int,
    min_speech_sec: float,
    min_speech_ratio: float,
    overwrite_audio: bool,
):
    prepared_items = []

    stats = {
        "num_missing_wav": 0,
        "num_cut_failed": 0,
        "num_skipped_no_speech": 0,
        "num_skipped_short": 0,
        "num_skipped_bad_emotion": 0,
    }

    for idx, item in enumerate(items):
        if is_bad_emotion_label(item.get("emotion")):
            stats["num_skipped_bad_emotion"] += 1
            continue

        utt_id = item["utt_id"]
        sample_id = make_safe_id(utt_id)

        dialogue_wav = Path(item["dialogue_wav"])
        if not dialogue_wav.exists():
            print(f"[SKIP] Missing dialogue wav: {dialogue_wav}")
            stats["num_missing_wav"] += 1
            continue

        wav_path = output_utt_audio_dir / f"{sample_id}.wav"
        trimmed_wav_path = output_trimmed_dir / f"{sample_id}_speech.wav"

        ok = cut_wav_segment(
            source_wav=dialogue_wav,
            out_wav=wav_path,
            start_sec=item["start"],
            end_sec=item["end"],
            sr=sr,
            overwrite=overwrite_audio,
        )

        if not ok:
            print(f"[SKIP] Failed to cut utterance: {sample_id}")
            stats["num_cut_failed"] += 1
            continue

        try:
            y_original, _ = sf.read(wav_path, dtype="float32")
            if y_original.ndim > 1:
                y_original = y_original.mean(axis=1)
            original_duration = len(y_original) / sr
        except Exception as ex:
            print(f"[SKIP] Could not read WAV {wav_path}: {ex}")
            stats["num_cut_failed"] += 1
            continue

        if original_duration <= 0:
            print(f"[SKIP] Empty audio: {sample_id}")
            stats["num_cut_failed"] += 1
            continue

        speech_region = get_speech_region_silero(
            wav_path=wav_path,
            model=vad_model,
            get_speech_timestamps=get_speech_timestamps,
            read_audio=read_audio,
            sr=sr,
            threshold=vad_threshold,
            min_speech_duration_ms=min_speech_duration_ms,
            speech_pad_ms=speech_pad_ms,
        )

        if speech_region is None:
            print(f"[SKIP] No speech detected: {sample_id}")
            stats["num_skipped_no_speech"] += 1
            continue

        (
            y_speech,
            original_speech_start,
            original_speech_end,
            speech_timestamps_sec,
        ) = speech_region

        speech_duration = len(y_speech) / sr
        speech_ratio = speech_duration / max(original_duration, 1e-6)

        if speech_duration < min_speech_sec:
            print(f"[SKIP] Speech too short ({speech_duration:.2f}s): {sample_id}")
            stats["num_skipped_short"] += 1
            continue

        if speech_ratio < min_speech_ratio:
            print(f"[SKIP] Low speech ratio ({speech_ratio:.2f}): {sample_id}")
            stats["num_skipped_short"] += 1
            continue

        sf.write(trimmed_wav_path, y_speech, sr)

        new_item = dict(item)
        new_item["index"] = idx
        new_item["sample_id"] = sample_id
        new_item["source_wav"] = str(wav_path)
        new_item["trimmed_wav"] = str(trimmed_wav_path)

        new_item["original_duration"] = round(original_duration, 3)
        new_item["original_speech_start"] = round(original_speech_start, 3)
        new_item["original_speech_end"] = round(original_speech_end, 3)
        new_item["speech_timestamps_original"] = speech_timestamps_sec

        new_item["speech_duration"] = round(speech_duration, 3)
        new_item["speech_ratio"] = round(speech_ratio, 3)

        new_item["speech_start_in_dialogue"] = round(item["start"] + original_speech_start, 3)
        new_item["speech_end_in_dialogue"] = round(item["start"] + original_speech_end, 3)

        prepared_items.append(new_item)

        if len(prepared_items) % 100 == 0:
            print(f"[PASS 1] Prepared {len(prepared_items)} utterances")

    return prepared_items, stats


# =========================
# Main pipeline
# =========================

def build_iemocap_utterance_audio(
    iemocap_root: Path,
    output_root: Path,
    split: str = "all",
    sr: int = 16000,

    # Optional filtering
    allowed_emotions=None,
    max_samples: int | None = None,
    skip_bad_emotions: bool = True,

    # Overlap repair
    repair_boundary_overlaps: bool = True,
    repair_overlap_sec_threshold: float = 1.0,
    boundary_tolerance_sec: float = 0.12,

    # Skip after repair if still bad
    min_remaining_speech_sec_after_repair: float = 0.5,

    # VAD settings
    vad_threshold: float = 0.25,
    min_speech_duration_ms: int = 100,
    speech_pad_ms: int = 150,

    # Speech filtering
    min_speech_sec: float = 0.5,
    min_speech_ratio: float = 0.1,

    # Flamingo settings
    use_flamingo: bool = True,
    flamingo_model_id: str = "nvidia/audio-flamingo-next-think-hf",

    # Qwen settings
    use_tone_extractor_llm: bool = True,
    tone_extractor_model_id: str = "Qwen/Qwen2.5-14B-Instruct",

    overwrite_audio: bool = False,
):
    output_utt_audio_dir = output_root / "utterance_audio"
    output_trimmed_dir = output_root / "trimmed_speech"
    output_jsonl = output_root / f"iemocap_{split}_utterance_audio_timeline.jsonl"

    output_utt_audio_dir.mkdir(parents=True, exist_ok=True)
    output_trimmed_dir.mkdir(parents=True, exist_ok=True)

    print("Collecting IEMOCAP items...")
    items = collect_iemocap_items(iemocap_root)

    if skip_bad_emotions:
        items = [x for x in items if not is_bad_emotion_label(x.get("emotion"))]

    if allowed_emotions is not None:
        allowed_emotions = {str(x).strip().lower() for x in allowed_emotions}
        items = [x for x in items if str(x["emotion"]).strip().lower() in allowed_emotions]

    items = sorted(items, key=lambda x: (x["session"], x["dialogue_id"], x["start"]))

    if max_samples is not None:
        items = items[:max_samples]

    print(f"Collected utterances before VAD pass: {len(items)}")

    if len(items) == 0:
        print("[WARN] No items found.")
        return

    print("Loading Silero VAD...")
    vad_model, get_speech_timestamps, read_audio = load_silero_vad()

    print("Pass 1: cutting audio and computing VAD speech spans...")
    prepared_items, pass1_stats = prepare_iemocap_items_with_vad(
        items=items,
        output_utt_audio_dir=output_utt_audio_dir,
        output_trimmed_dir=output_trimmed_dir,
        sr=sr,
        vad_model=vad_model,
        get_speech_timestamps=get_speech_timestamps,
        read_audio=read_audio,
        vad_threshold=vad_threshold,
        min_speech_duration_ms=min_speech_duration_ms,
        speech_pad_ms=speech_pad_ms,
        min_speech_sec=min_speech_sec,
        min_speech_ratio=min_speech_ratio,
        overwrite_audio=overwrite_audio,
    )

    print(f"Utterances after VAD pass: {len(prepared_items)}")

    if len(prepared_items) == 0:
        print("[WARN] No valid utterances remain after pass 1.")
        return

    if repair_boundary_overlaps:
        print("Repairing or flagging speech overlaps using VAD speech intervals...")
        prepared_items = repair_or_flag_speech_overlaps(
            prepared_items,
            repair_overlap_sec_threshold=repair_overlap_sec_threshold,
            boundary_tolerance_sec=boundary_tolerance_sec,
            min_remaining_speech_sec=min_remaining_speech_sec_after_repair,
        )
    else:
        for item in prepared_items:
            item["repaired_speech_start_in_dialogue"] = item["speech_start_in_dialogue"]
            item["repaired_speech_end_in_dialogue"] = item["speech_end_in_dialogue"]
            item["repair_actions"] = []
            item["unrepaired_overlap_with"] = []
            item["should_skip_after_overlap_repair"] = False
            item["overlap_repair_status"] = "unchanged"

    if use_flamingo:
        print("Loading Flamingo...")
        flamingo_model, flamingo_processor = load_flamingo_next(
            model_id=flamingo_model_id,
        )
    else:
        flamingo_model, flamingo_processor = None, None

    if use_tone_extractor_llm:
        print("Loading tone extractor LLM...")
        model_llm, tokenizer_llm = load_tone_extractor_llm(
            model_id=tone_extractor_model_id,
        )
    else:
        model_llm, tokenizer_llm = None, None

    num_written = 0
    num_skipped_overlap = 0
    num_failed_repair_write = 0

    with output_jsonl.open("w", encoding="utf-8") as f:
        for item in prepared_items:
            sample_id = item["sample_id"]

            if item.get("should_skip_after_overlap_repair", False):
                print(f"[SKIP] Unrepairable overlap: {sample_id}")
                num_skipped_overlap += 1
                continue

            source_wav_path = Path(item["source_wav"])
            original_trimmed_wav_path = Path(item["trimmed_wav"])
            dialogue_wav = Path(item["dialogue_wav"])

            repair_map = recompute_local_timestamps_after_repair(
                item,
                item["speech_timestamps_original"],
            )

            repaired_trimmed_start = repair_map["repaired_start_local_in_trimmed"]
            repaired_trimmed_end = repair_map["repaired_end_local_in_trimmed"]
            repaired_duration = repair_map["repaired_duration"]
            repaired_speech_timestamps = repair_map["repaired_speech_timestamps"]

            if item.get("overlap_repair_status") == "trimmed":
                repaired_trimmed_wav_path = original_trimmed_wav_path.parent / f"{sample_id}_speech_repaired.wav"

                ok = cut_local_wav_segment(
                    source_wav=original_trimmed_wav_path,
                    out_wav=repaired_trimmed_wav_path,
                    start_sec=repaired_trimmed_start,
                    end_sec=repaired_trimmed_end,
                    sr=sr,
                )

                if not ok:
                    print(f"[SKIP] Failed to write repaired trimmed audio: {sample_id}")
                    num_failed_repair_write += 1
                    continue

                final_audio_path = repaired_trimmed_wav_path
            else:
                final_audio_path = original_trimmed_wav_path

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
                    )
                except Exception as ex:
                    print(f"[WARN] Flamingo trimmed failed for {sample_id}: {ex}")
                    tone_trimmed_flamingo = "unclear vocal tone"
                    flamingo_raw_trimmed = ""

                try:
                    tone_original_flamingo_cleaned, flamingo_raw_original = generate_flamingo_tone(
                        audio_path=source_wav_path,
                        model=flamingo_model,
                        processor=flamingo_processor,
                    )
                except Exception as ex:
                    print(f"[WARN] Flamingo original failed for {sample_id}: {ex}")
                    tone_original_flamingo_cleaned = "unclear vocal tone"
                    flamingo_raw_original = ""

                if use_tone_extractor_llm and flamingo_raw_original.strip():
                    try:
                        tone_original_llm_extracted = extract_tone_with_llm(
                            text=flamingo_raw_original,
                            model_llm=model_llm,
                            tokenizer=tokenizer_llm,
                        )
                    except Exception as ex:
                        print(f"[WARN] Tone extractor LLM failed for {sample_id}: {ex}")
                        tone_original_llm_extracted = f"[tone]: {tone_original_flamingo_cleaned}"
                else:
                    tone_original_llm_extracted = f"[tone]: {tone_original_flamingo_cleaned}"

                if use_tone_extractor_llm and flamingo_raw_original.strip():
                    try:
                        tone_llm_fused_with_acoustics, llm_fused_raw = extract_tone_with_llm_and_acoustics(
                            flamingo_raw_text=flamingo_raw_original,
                            acoustic_summary=acoustic_summary,
                            acoustic_features=acoustic_features,
                            model_llm=model_llm,
                            tokenizer=tokenizer_llm,
                        )
                    except Exception as ex:
                        print(f"[WARN] Acoustic-fused LLM failed for {sample_id}: {ex}")
                        tone_llm_fused_with_acoustics = tone_original_llm_extracted
                        llm_fused_raw = ""
                else:
                    tone_llm_fused_with_acoustics = tone_original_llm_extracted
                    llm_fused_raw = ""

                final_tone = tone_llm_fused_with_acoustics

            else:
                tone_trimmed_flamingo = "not generated"
                flamingo_raw_trimmed = ""

                tone_original_flamingo_cleaned = "not generated"
                flamingo_raw_original = ""

                tone_original_llm_extracted = "not generated"
                tone_llm_fused_with_acoustics = "not generated"
                llm_fused_raw = ""

                final_tone = "not generated"

            speaker = (
                "speaker1"
                if item["speaker_code"] in {"F", "M"}
                else "speaker_unknown"
            )

            event = {
                "type": "speech_emotion",
                "dataset": "IEMOCAP",
                "split": split,

                "id": sample_id,
                "index": item["index"],
                "session": item["session"],
                "dialogue_id": item["dialogue_id"],
                "utterance_id": item["utt_id"],

                "speaker": speaker,
                "speaker_code": item["speaker_code"],

                "utterance": item["utterance"],
                "emotion": item["emotion"],
                "valence": item["valence"],
                "activation": item["activation"],
                "dominance": item["dominance"],

                "tone": final_tone,

                "tone_trimmed_flamingo": tone_trimmed_flamingo,
                "flamingo_raw_trimmed": flamingo_raw_trimmed,

                "tone_original_flamingo_cleaned": tone_original_flamingo_cleaned,
                "flamingo_raw_original": flamingo_raw_original,

                "tone_original_llm_extracted": tone_original_llm_extracted,

                "parselmouth_features": acoustic_features,
                "parselmouth_acoustic_summary": acoustic_summary,

                "tone_llm_fused_with_acoustics": tone_llm_fused_with_acoustics,
                "llm_fused_raw": llm_fused_raw,

                # timestamps in final repaired audio
                "start": 0.0,
                "end": repaired_duration,

                # raw annotation timestamps in full dialogue
                "dialogue_start": round(item["start"], 3),
                "dialogue_end": round(item["end"], 3),

                # original utterance audio timeline
                "original_audio_start": 0.0,
                "original_audio_end": item["original_duration"],

                # original VAD speech span in utterance audio
                "original_speech_start": item["original_speech_start"],
                "original_speech_end": item["original_speech_end"],
                "speech_timestamps_original": item["speech_timestamps_original"],

                # original mapped speech interval in dialogue time
                "speech_start_in_dialogue": item["speech_start_in_dialogue"],
                "speech_end_in_dialogue": item["speech_end_in_dialogue"],

                # repaired mapped speech interval in dialogue time
                "repaired_speech_start_in_dialogue": item["repaired_speech_start_in_dialogue"],
                "repaired_speech_end_in_dialogue": item["repaired_speech_end_in_dialogue"],

                # repaired interval in utterance-local time
                "repaired_start_local_in_utterance": repair_map["repaired_start_local_in_utterance"],
                "repaired_end_local_in_utterance": repair_map["repaired_end_local_in_utterance"],

                # repaired interval in original trimmed-audio local time
                "repaired_start_local_in_trimmed": repair_map["repaired_start_local_in_trimmed"],
                "repaired_end_local_in_trimmed": repair_map["repaired_end_local_in_trimmed"],

                # recomputed local timestamps relative to final repaired audio
                "speech_timestamps_final": repaired_speech_timestamps,

                "speech_duration_original_trimmed": item["speech_duration"],
                "speech_duration_final": repaired_duration,
                "speech_ratio": item["speech_ratio"],

                # overlap repair metadata
                "overlap_repair_status": item.get("overlap_repair_status", "unchanged"),
                "repair_actions": item.get("repair_actions", []),
                "unrepaired_overlap_with": item.get("unrepaired_overlap_with", []),

                "dialogue_wav": str(dialogue_wav),
                "source_wav": str(source_wav_path),
                "trimmed_wav_original": str(original_trimmed_wav_path),
                "trimmed_wav": str(final_audio_path),
                "source_emoeval": item["source_emoeval"],
                "transcription_file": item["transcription_file"],
            }

            event["text"] = build_target_text(event)

            record = {
                "id": sample_id,
                "dataset": "IEMOCAP",
                "split": split,
                "num_segments": 1,

                "audio_path": str(final_audio_path),
                "original_audio_path": str(source_wav_path),
                "dialogue_wav": str(dialogue_wav),

                "events": [event],
                "target_text": event["text"],
                "instruction": (
                    "Describe the timestamped speech, vocal tone, "
                    "and affective event in the audio."
                ),
            }

            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            num_written += 1

            if num_written % 25 == 0:
                print(f"[PASS 2] Written {num_written} utterance records")

    print(f"Saved JSONL: {output_jsonl}")
    print(f"Saved utterance audio to: {output_utt_audio_dir}")
    print(f"Saved trimmed speech audio to: {output_trimmed_dir}")
    print(f"Written: {num_written}")
    print(f"Skipped unrepairable overlap: {num_skipped_overlap}")
    print(f"Failed repaired-audio writes: {num_failed_repair_write}")
    print(f"Missing dialogue wavs: {pass1_stats['num_missing_wav']}")
    print(f"Failed cuts/read failures: {pass1_stats['num_cut_failed']}")
    print(f"Skipped bad emotions: {pass1_stats['num_skipped_bad_emotion']}")
    print(f"Skipped no speech: {pass1_stats['num_skipped_no_speech']}")
    print(f"Skipped short/low-ratio speech: {pass1_stats['num_skipped_short']}")


if __name__ == "__main__":
    build_iemocap_utterance_audio(
        iemocap_root=Path("./IEMOCAP/IEMOCAP_full_release"),
        output_root=Path("./iemocap_audio_timeline_utterance_V2"),
        split="all",

        sr=16000,

        # Keep None to keep all valid labels except bad ones like xxx/unknown/oth
        allowed_emotions=None,
        max_samples=None,
        skip_bad_emotions=True,

        # Repair short boundary overlaps instead of skipping
        repair_boundary_overlaps=True,
        repair_overlap_sec_threshold=1.0,
        boundary_tolerance_sec=0.5,
        min_remaining_speech_sec_after_repair=1.0,

        # VAD
        vad_threshold=0.25,
        min_speech_duration_ms=100,
        speech_pad_ms=150,

        # Speech filtering before overlap repair
        min_speech_sec=0.5,
        min_speech_ratio=0.1,

        # Models
        use_flamingo=True,
        flamingo_model_id="nvidia/audio-flamingo-next-think-hf",

        use_tone_extractor_llm=True,
        tone_extractor_model_id="Qwen/Qwen2.5-14B-Instruct",

        overwrite_audio=False,
    )