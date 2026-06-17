import json
import re
import random
import subprocess
import string
from pathlib import Path

import numpy as np
import pandas as pd
import librosa
import torch
from torch.utils.data import Dataset as TorchDataset

from datasets import Dataset as HFDataset

from transformers import (
    AutoProcessor,
    Qwen2AudioForConditionalGeneration,
    BitsAndBytesConfig,
    TrainerCallback,
)

from peft import (
    LoraConfig,
    get_peft_model,
    prepare_model_for_kbit_training,
    PeftModel,
)

from trl import GRPOTrainer, GRPOConfig
from sentence_transformers import SentenceTransformer


# ============================================================
# Config
# ============================================================

BASE_MODEL_ID = "Qwen/Qwen2-Audio-7B-Instruct"

# This should be your SFT output directory.
# It should contain the saved processor/tokenizer and LoRA adapter.
SFT_CHECKPOINT_DIR = "./qwen2_audio_lora"

TRAIN_CONFIG = "./train_datasets.json"

OUTPUT_DIR = "./qwen2_audio_grpo"

SR = 16000
MAX_SECONDS = 30.0

USE_4BIT = False
BF16 = True

WANDB_PROJECT = "qwen2-audio-emotion"
WANDB_RUN_NAME = "qwen2-audio-grpo-after-sft"

# GRPO debug mode
MAX_TRAIN_SAMPLES = None  # set to 32 for quick debugging

# Random start/end padding
AUGMENT_EDGE_AUDIO = True

PAD_MIN_SECONDS = 0.5
PAD_MAX_SECONDS = 2.0
PAD_MODES = ("silence", "noise")
NOISE_STD = 0.003

# Reward weights
FORMAT_REWARD_WEIGHT = 0.15
TIMESTAMP_REWARD_WEIGHT = 0.20
EMOTION_REWARD_WEIGHT = 0.25
SPEECH_REWARD_WEIGHT = 0.20
TONE_REWARD_WEIGHT = 0.20

# Speech reward
MAX_ALLOWED_WER = 0.15

# Timestamp reward
TIMESTAMP_TOTAL_ERROR_TOLERANCE_SEC = 1.0

# Tone semantic encoder
TONE_ENCODER_MODEL = "sentence-transformers/all-mpnet-base-v2"


# ============================================================
# Emotion helpers
# ============================================================

EMOTION_MAP = {
    "neu": "neutral",
    "fru": "frustration",
    "ang": "anger",
    "sad": "sadness",
    "hap": "happiness",
    "exc": "excitement",
    "sur": "surprise",
    "fea": "fear",
    "dis": "disgust",
    "oth": "other",
    "xxx": "unknown",

    "1": "happiness",
    "2": "sadness",
    "3": "neutral",
    "4": "anger",
    "5": "surprise",
    "6": "disgust",
    "7": "fear",

    "neutral": "neutral",
    "frustration": "frustration",
    "anger": "anger",
    "angry": "anger",
    "sadness": "sadness",
    "sad": "sadness",
    "happiness": "happiness",
    "happy": "happiness",
    "joy": "joy",
    "excitement": "excitement",
    "surprise": "surprise",
    "fear": "fear",
    "disgust": "disgust",
}


def normalize_emotion_label(label):
    if label is None:
        return "unknown"
    key = str(label).strip().lower()
    return EMOTION_MAP.get(key, key)


def extract_emotion_from_text(text):
    matches = re.findall(
        r"\[emotion\]\s*([A-Za-z0-9_+-]+)",
        text,
        flags=re.IGNORECASE,
    )
    if not matches:
        return "unknown"
    return normalize_emotion_label(matches[-1])


def normalize_emotions_in_text(text):
    def repl(m):
        return f"[emotion] {normalize_emotion_label(m.group(1))}"

    return re.sub(
        r"\[emotion\]\s*([A-Za-z0-9_+-]+)",
        repl,
        text,
    )


def keep_sample(record):
    bad_consistency = {"inconsistent", "unclear"}
    bad_emotions = {"unknown", "xxx", "oth", None}

    values = []
    values.append(record.get("emotion_tone_consistency"))

    for e in record.get("events", []):
        values.append(e.get("emotion_tone_consistency"))

        tv = e.get("tone_validation")
        if isinstance(tv, dict):
            values.append(tv.get("emotion_tone_consistency"))

    for v in values:
        if v is not None and str(v).strip().lower() in bad_consistency:
            return False

    if "emotion" in record:
        em = normalize_emotion_label(record["emotion"])
        if em in bad_emotions:
            return False

    for e in record.get("events", []):
        em = normalize_emotion_label(e.get("emotion"))
        if em in bad_emotions:
            return False

    return True


# ============================================================
# Timestamp tokens
# ============================================================

def make_timestamp_tokens(max_time=30.0, step=0.25):
    return [f"<|{i * step:.2f}|>" for i in range(int(max_time / step) + 1)]


def quantize_timestamps(text, max_time=30.0, step=0.25):
    def repl(m):
        t = float(m.group(1))
        t = max(0.0, min(t, max_time))
        q = round(t / step) * step
        q = max(0.0, min(q, max_time))
        return f"<|{q:.2f}|>"

    return re.sub(r"<\|(\d+(?:\.\d+)?)\|>", repl, text)


def shift_timestamp_tokens(text, shift_sec, max_time=30.0, step=0.25):
    def repl(m):
        t = float(m.group(1))
        t = t + shift_sec
        t = max(0.0, min(t, max_time))
        q = round(t / step) * step
        q = max(0.0, min(q, max_time))
        return f"<|{q:.2f}|>"

    return re.sub(r"<\|(\d+(?:\.\d+)?)\|>", repl, text)


# ============================================================
# Audio helpers
# ============================================================

def extract_audio(video_path, wav_path, sr=16000):
    video_path = Path(video_path)
    wav_path = Path(wav_path)
    wav_path.parent.mkdir(parents=True, exist_ok=True)

    if wav_path.exists():
        return wav_path

    subprocess.run(
        [
            "ffmpeg", "-y",
            "-i", str(video_path),
            "-ac", "1",
            "-ar", str(sr),
            str(wav_path),
        ],
        check=True,
    )

    return wav_path


def load_audio(path, sr=16000, max_seconds=30.0):
    audio, _ = librosa.load(path, sr=sr, mono=True)
    audio = audio.astype(np.float32)

    max_len = int(sr * max_seconds)
    return audio[:max_len]


def make_pad_audio(duration_sec, sr=16000, mode="silence", noise_std=0.003):
    n = int(round(duration_sec * sr))

    if n <= 0:
        return np.zeros(0, dtype=np.float32)

    if mode == "noise":
        return np.random.normal(
            loc=0.0,
            scale=noise_std,
            size=n,
        ).astype(np.float32)

    return np.zeros(n, dtype=np.float32)


def add_random_start_end_padding(
    audio,
    target_text,
    sr=16000,
    max_seconds=30.0,
    pad_min=0.5,
    pad_max=2.0,
    pad_modes=("silence", "noise"),
    noise_std=0.003,
):
    audio = np.asarray(audio, dtype=np.float32)

    start_pad_sec = random.uniform(pad_min, pad_max)
    end_pad_sec = random.uniform(pad_min, pad_max)

    start_mode = random.choice(pad_modes)
    end_mode = random.choice(pad_modes)

    start_pad = make_pad_audio(
        start_pad_sec,
        sr=sr,
        mode=start_mode,
        noise_std=noise_std,
    )

    end_pad = make_pad_audio(
        end_pad_sec,
        sr=sr,
        mode=end_mode,
        noise_std=noise_std,
    )

    augmented_audio = np.concatenate(
        [start_pad, audio, end_pad],
        axis=0,
    ).astype(np.float32)

    max_len = int(sr * max_seconds)
    augmented_audio = augmented_audio[:max_len]

    shifted_target = shift_timestamp_tokens(
        target_text,
        shift_sec=start_pad_sec,
        max_time=max_seconds,
        step=0.25,
    )

    return augmented_audio, shifted_target


# ============================================================
# Parsing helpers
# ============================================================

def get_completion_text(completion):
    """
    Supports:
    - plain string completions
    - conversational completions: [{"role": "assistant", "content": "..."}]
    - content lists
    """
    if isinstance(completion, str):
        return completion

    if isinstance(completion, list) and len(completion) > 0:
        msg = completion[0]

        if isinstance(msg, dict):
            content = msg.get("content", "")

            if isinstance(content, str):
                return content

            if isinstance(content, list):
                parts = []
                for item in content:
                    if isinstance(item, dict) and item.get("type") == "text":
                        parts.append(str(item.get("text", "")))
                    elif isinstance(item, str):
                        parts.append(item)
                return " ".join(parts)

    return str(completion)


def extract_speech(text):
    patterns = [
        r"\[speech\]\s*[^:]*:\s*[\"“”'‘’](.*?)[\"“”'‘’]",
        r"\[speech\]\s*[\"“”'‘’](.*?)[\"“”'‘’]",
        r"\[speech\]\s*(.*?)\s+from\s+<\|",
    ]

    for pat in patterns:
        m = re.search(
            pat,
            text,
            flags=re.IGNORECASE | re.DOTALL,
        )
        if m:
            return re.sub(r"\s+", " ", m.group(1)).strip()

    return ""


def extract_timestamps(text):
    m = re.search(
        r"from\s+<\|(\d+(?:\.\d+)?)\|>s?\s+to\s+<\|(\d+(?:\.\d+)?)\|>s?",
        text,
        flags=re.IGNORECASE,
    )
    if m:
        return float(m.group(1)), float(m.group(2))

    # fallback: take first two timestamp tokens
    toks = re.findall(r"<\|(\d+(?:\.\d+)?)\|>", text)
    if len(toks) >= 2:
        return float(toks[0]), float(toks[1])

    return None, None


def extract_tone(text):
    m = re.search(
        r"\[tone\]\s*(.*?)(?:,\s*\[emotion\]|\s*\[emotion\]|$)",
        text,
        flags=re.IGNORECASE | re.DOTALL,
    )
    if not m:
        return ""

    tone = m.group(1)
    tone = re.sub(r"\s+", " ", tone)
    tone = tone.strip(" ,.")
    return tone


def parse_target_text(target_text):
    start, end = extract_timestamps(target_text)

    return {
        "gold_speech": extract_speech(target_text),
        "gold_tone": extract_tone(target_text),
        "gold_emotion": extract_emotion_from_text(target_text),
        "gold_start": start,
        "gold_end": end,
    }


# ============================================================
# WER helpers
# ============================================================

def normalize_text_for_wer(text):
    text = str(text).lower().strip()
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = re.sub(r"\s+", " ", text)
    return text


def word_edit_distance(a_words, b_words):
    n, m = len(a_words), len(b_words)

    dp = [[0] * (m + 1) for _ in range(n + 1)]

    for i in range(n + 1):
        dp[i][0] = i

    for j in range(m + 1):
        dp[0][j] = j

    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = 0 if a_words[i - 1] == b_words[j - 1] else 1

            dp[i][j] = min(
                dp[i - 1][j] + 1,
                dp[i][j - 1] + 1,
                dp[i - 1][j - 1] + cost,
            )

    return dp[n][m]


def word_error_rate(pred, gold):
    pred = normalize_text_for_wer(pred)
    gold = normalize_text_for_wer(gold)

    pred_words = pred.split()
    gold_words = gold.split()

    if len(gold_words) == 0:
        return None

    dist = word_edit_distance(pred_words, gold_words)
    return dist / max(len(gold_words), 1)


# ============================================================
# Prompt builder
# ============================================================

class QwenAudioPromptBuilder:
    def __init__(self):
        self.system_prompt = (
            "You are an affective audio annotation model for emotion recognition.\n\n"
            "Your task is to analyze the input audio, first infer the speaker’s vocal tone "
            "and delivery from audible evidence, and then produce the final emotion label.\n\n"
            "Guidelines:\n"
            "- Focus only on the audio.\n"
            "- Infer tone before emotion.\n"
            "- Describe tone using audible cues such as pitch, loudness, speaking rate, "
            "pauses, hesitation, tension, shakiness, breathiness, emphasis, sighing, "
            "confidence, uncertainty, or sarcasm when clearly supported.\n"
            "- Do not invent details that are not supported by the audio.\n"
            "- Use timestamp tokens exactly as provided.\n"
            "- Follow the requested output format exactly."
        )

        self.user_prompt = (
            "Analyze the input audio and generate one structured annotation for emotion recognition.\n\n"
            "First determine the speaker’s vocal tone and delivery from the audio, "
            "then output the final emotion label.\n\n"
            "Output exactly in this format:\n"
            "[speech] <speakerX>: \"transcript\" from <|0.00|>s to <|0.25|>s, "
            "[tone] tone description, [emotion] emotion label.\n\n"
            "Requirements:\n"
            "- Use valid timestamp tokens such as <|0.00|>, <|0.25|>, <|0.50|>, and so on.\n"
            "- The emotion label must be the final affective interpretation of the audio."
        )

    def build_prompt(self):
        return [
            {
                "role": "system",
                "content": [{"type": "text", "text": self.system_prompt}],
            },
            {
                "role": "user",
                "content": [
                    {"type": "audio"},
                    {"type": "text", "text": self.user_prompt},
                ],
            },
        ]


# ============================================================
# Dataset
# ============================================================

class AudioJsonlGrpoSourceDataset(TorchDataset):
    def __init__(
        self,
        config_path,
        prompt_builder,
        sr=16000,
        max_seconds=30.0,
        cache_dir="./cached_audio_grpo",
        augment_edge_audio=True,
    ):
        self.sr = sr
        self.max_seconds = max_seconds
        self.cache_dir = Path(cache_dir)
        self.augment_edge_audio = augment_edge_audio
        self.prompt_builder = prompt_builder
        self.samples = []

        with open(config_path, "r", encoding="utf-8") as f:
            dataset_configs = json.load(f)

        for cfg in dataset_configs:
            name = cfg["name"]
            jsonl_path = Path(cfg["jsonl_path"])
            audio_root = Path(cfg["audio_root"]) if cfg.get("audio_root") else jsonl_path.parent
            video_root = Path(cfg["video_root"]) if cfg.get("video_root") else jsonl_path.parent

            with jsonl_path.open("r", encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue

                    r = json.loads(line)

                    if not keep_sample(r):
                        continue

                    target = r.get("target_text")
                    if target is None:
                        continue

                    target = normalize_emotions_in_text(target)
                    target = quantize_timestamps(target)

                    media_path = None
                    media_type = None

                    if r.get("original_audio_path"):
                        media_path = audio_root / r["original_audio_path"]
                        media_type = "audio"
                    elif r.get("audio_path"):
                        media_path = audio_root / r["audio_path"]
                        media_type = "audio"
                    elif r.get("source_wav"):
                        media_path = audio_root / r["source_wav"]
                        media_type = "audio"
                    elif r.get("trimmed_wav"):
                        media_path = audio_root / r["trimmed_wav"]
                        media_type = "audio"
                    elif r.get("video_path"):
                        media_path = video_root / r["video_path"]
                        media_type = "video"
                    elif r.get("source_video"):
                        media_path = video_root / r["source_video"]
                        media_type = "video"

                    if media_path is None:
                        continue

                    parsed = parse_target_text(target)

                    self.samples.append({
                        "id": r.get("id", media_path.stem),
                        "dataset": r.get("dataset", name),
                        "media_path": str(media_path),
                        "media_type": media_type,
                        "target_text": target,
                        "gold_speech": parsed["gold_speech"],
                        "gold_tone": parsed["gold_tone"],
                        "gold_emotion": parsed["gold_emotion"],
                        "gold_start": parsed["gold_start"],
                        "gold_end": parsed["gold_end"],
                    })

        print(f"Loaded {len(self.samples)} GRPO source samples.")

    def __len__(self):
        return len(self.samples)

    def _get_audio_path(self, sample):
        path = Path(sample["media_path"])

        if sample["media_type"] == "audio":
            return path

        safe_id = str(sample["id"]).replace("/", "_")
        wav_path = self.cache_dir / sample["dataset"] / f"{safe_id}.wav"
        return extract_audio(path, wav_path, sr=self.sr)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        audio_path = self._get_audio_path(sample)

        audio = load_audio(
            audio_path,
            sr=self.sr,
            max_seconds=self.max_seconds,
        )

        target_text = sample["target_text"]

        if self.augment_edge_audio:
            audio, target_text = add_random_start_end_padding(
                audio=audio,
                target_text=target_text,
                sr=self.sr,
                max_seconds=self.max_seconds,
                pad_min=PAD_MIN_SECONDS,
                pad_max=PAD_MAX_SECONDS,
                pad_modes=PAD_MODES,
                noise_std=NOISE_STD,
            )

            parsed = parse_target_text(target_text)
        else:
            parsed = {
                "gold_speech": sample["gold_speech"],
                "gold_tone": sample["gold_tone"],
                "gold_emotion": sample["gold_emotion"],
                "gold_start": sample["gold_start"],
                "gold_end": sample["gold_end"],
            }

        return {
            "prompt": self.prompt_builder.build_prompt(),
            "audio": audio,

            # Metadata used by reward functions
            "id": sample["id"],
            "dataset": sample["dataset"],
            "target_text": target_text,
            "gold_speech": parsed["gold_speech"],
            "gold_tone": parsed["gold_tone"],
            "gold_emotion": parsed["gold_emotion"],
            "gold_start": parsed["gold_start"],
            "gold_end": parsed["gold_end"],
        }


def build_hf_grpo_dataset(torch_dataset, max_samples=None):
    rows = []

    n = len(torch_dataset)
    if max_samples is not None:
        n = min(n, max_samples)

    for i in range(n):
        ex = torch_dataset[i]

        # Store audio as a Python list for HF Dataset compatibility.
        # The processor will receive it as waveform values.
        audio = ex["audio"]
        if isinstance(audio, np.ndarray):
            audio = audio.astype(np.float32).tolist()

        rows.append({
            "prompt": ex["prompt"],
            "audio": audio,
            "id": ex["id"],
            "dataset": ex["dataset"],
            "target_text": ex["target_text"],
            "gold_speech": ex["gold_speech"],
            "gold_tone": ex["gold_tone"],
            "gold_emotion": ex["gold_emotion"],
            "gold_start": ex["gold_start"],
            "gold_end": ex["gold_end"],
        })

    return HFDataset.from_list(rows)


# ============================================================
# Reward functions
# ============================================================

def format_reward_func(completions, **kwargs):
    rewards = []

    for completion in completions:
        text = get_completion_text(completion)
        lower = text.lower()

        has_speech = "[speech]" in lower
        has_tone = "[tone]" in lower
        has_emotion = "[emotion]" in lower

        start, end = extract_timestamps(text)
        has_valid_time = (
            start is not None
            and end is not None
            and end > start
            and 0.0 <= start <= MAX_SECONDS
            and 0.0 <= end <= MAX_SECONDS
        )

        score = 0.0
        score += 0.25 if has_speech else 0.0
        score += 0.25 if has_tone else 0.0
        score += 0.25 if has_emotion else 0.0
        score += 0.25 if has_valid_time else 0.0

        rewards.append(float(score))

    return rewards


def timestamp_reward_func(completions, gold_start=None, gold_end=None, **kwargs):
    rewards = []

    for completion, gs, ge in zip(completions, gold_start, gold_end):
        text = get_completion_text(completion)
        ps, pe = extract_timestamps(text)

        if ps is None or pe is None or gs is None or ge is None:
            rewards.append(0.0)
            continue

        try:
            gs = float(gs)
            ge = float(ge)
        except Exception:
            rewards.append(0.0)
            continue

        if pe <= ps:
            rewards.append(0.0)
            continue

        total_err = abs(ps - gs) + abs(pe - ge)

        reward = max(
            0.0,
            1.0 - total_err / TIMESTAMP_TOTAL_ERROR_TOLERANCE_SEC,
        )

        rewards.append(float(reward))

    return rewards


def emotion_reward_func(completions, gold_emotion=None, **kwargs):
    rewards = []

    for completion, gold in zip(completions, gold_emotion):
        text = get_completion_text(completion)

        pred = extract_emotion_from_text(text)
        gold = normalize_emotion_label(gold)

        rewards.append(1.0 if pred == gold else 0.0)

    return rewards


def speech_reward_func(completions, gold_speech=None, **kwargs):
    rewards = []

    for completion, gold in zip(completions, gold_speech):
        if gold is None or str(gold).strip() == "":
            rewards.append(None)
            continue

        text = get_completion_text(completion)
        pred_speech = extract_speech(text)

        if pred_speech.strip() == "":
            rewards.append(0.0)
            continue

        wer = word_error_rate(pred_speech, str(gold))

        if wer is None:
            rewards.append(None)
            continue

        if wer <= MAX_ALLOWED_WER:
            reward = 1.0
        else:
            reward = max(
                0.0,
                1.0 - ((wer - MAX_ALLOWED_WER) / (1.0 - MAX_ALLOWED_WER)),
            )

        rewards.append(float(reward))

    return rewards


class ToneSemanticReward:
    def __init__(
        self,
        model_name=TONE_ENCODER_MODEL,
        device=None,
    ):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.encoder = SentenceTransformer(model_name, device=self.device)

    def __call__(self, completions, gold_tone=None, **kwargs):
        rewards = [None] * len(completions)

        pred_tones = []
        gold_tones = []
        valid_indices = []

        for i, completion in enumerate(completions):
            gold = gold_tone[i]

            if gold is None or str(gold).strip() == "":
                continue

            text = get_completion_text(completion)
            pred = extract_tone(text)

            if pred.strip() == "":
                rewards[i] = 0.0
                continue

            pred_tones.append(pred)
            gold_tones.append(str(gold))
            valid_indices.append(i)

        if len(valid_indices) == 0:
            return rewards

        with torch.no_grad():
            pred_emb = self.encoder.encode(
                pred_tones,
                convert_to_tensor=True,
                normalize_embeddings=True,
                show_progress_bar=False,
            )
            gold_emb = self.encoder.encode(
                gold_tones,
                convert_to_tensor=True,
                normalize_embeddings=True,
                show_progress_bar=False,
            )

            sims = (pred_emb * gold_emb).sum(dim=-1)

            # cosine [-1, 1] -> reward [0, 1]
            sims = ((sims + 1.0) / 2.0).detach().cpu().tolist()

        for idx, score in zip(valid_indices, sims):
            rewards[idx] = float(score)

        return rewards


# ============================================================
# Debug reward callback
# ============================================================

class RewardDebugCallback(TrainerCallback):
    def __init__(self, every_n_steps=50):
        self.every_n_steps = every_n_steps

    def on_step_end(self, args, state, control, **kwargs):
        if state.global_step > 0 and state.global_step % self.every_n_steps == 0:
            print(f"\n[debug] GRPO step {state.global_step}")
            print("[debug] Check wandb/logs for reward/format_reward_func/mean")
            print("[debug] Check reward/timestamp_reward_func/mean")
            print("[debug] Check reward/emotion_reward_func/mean")
            print("[debug] Check reward/speech_reward_func/mean")
            print("[debug] Check reward/ToneSemanticReward/mean if logged by your TRL version")


# ============================================================
# Model and processor loading
# ============================================================

def check_timestamp_tokens(processor):
    vocab = processor.tokenizer.get_vocab()
    required = ["<|0.00|>", "<|0.25|>", "<|1.00|>", "<|30.00|>"]
    missing = [tok for tok in required if tok not in vocab]

    if missing:
        raise ValueError(
            "Missing timestamp tokens in the SFT tokenizer. "
            f"Missing: {missing}. "
            "Make sure you load the processor from your SFT checkpoint directory."
        )

    print("Timestamp token check passed.")


def load_sft_model_and_processor(
    base_model_id=BASE_MODEL_ID,
    sft_checkpoint_dir=SFT_CHECKPOINT_DIR,
    use_4bit=False,
    bf16=True,
):
    processor = AutoProcessor.from_pretrained(sft_checkpoint_dir)

    if processor.tokenizer.pad_token is None:
        processor.tokenizer.pad_token = processor.tokenizer.eos_token

    # GRPO docs recommend left padding for processing_class/tokenizer.
    processor.tokenizer.padding_side = "left"

    check_timestamp_tokens(processor)

    quant_config = None
    if use_4bit:
        quant_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16 if bf16 else torch.float16,
            bnb_4bit_use_double_quant=True,
        )

    base_model = Qwen2AudioForConditionalGeneration.from_pretrained(
        base_model_id,
        device_map="auto",
        torch_dtype=torch.bfloat16 if bf16 else torch.float16,
        quantization_config=quant_config,
    )

    # Important: tokenizer was expanded during SFT.
    # Resize base model before loading the SFT LoRA adapter.
    base_model.resize_token_embeddings(len(processor.tokenizer))
    base_model.config.use_cache = False

    if use_4bit:
        base_model = prepare_model_for_kbit_training(base_model)

    # Load SFT LoRA adapter as trainable.
    model = PeftModel.from_pretrained(
        base_model,
        sft_checkpoint_dir,
        is_trainable=True,
    )

    model.print_trainable_parameters()

    return model, processor


# ============================================================
# Main
# ============================================================

def main():
    try:
        import wandb
        wandb.init(
            project=WANDB_PROJECT,
            name=WANDB_RUN_NAME,
        )
    except Exception:
        pass

    model, processor = load_sft_model_and_processor(
        base_model_id=BASE_MODEL_ID,
        sft_checkpoint_dir=SFT_CHECKPOINT_DIR,
        use_4bit=USE_4BIT,
        bf16=BF16,
    )

    prompt_builder = QwenAudioPromptBuilder()

    source_dataset = AudioJsonlGrpoSourceDataset(
        config_path=TRAIN_CONFIG,
        prompt_builder=prompt_builder,
        sr=SR,
        max_seconds=MAX_SECONDS,
        cache_dir="./cached_audio_grpo",
        augment_edge_audio=AUGMENT_EDGE_AUDIO,
    )

    train_dataset = build_hf_grpo_dataset(
        source_dataset,
        max_samples=MAX_TRAIN_SAMPLES,
    )

    print(train_dataset)
    print("Example keys:", train_dataset[0].keys())
    print("Example target:", train_dataset[0]["target_text"])

    tone_semantic_reward = ToneSemanticReward(
        model_name=TONE_ENCODER_MODEL,
    )

    grpo_args = GRPOConfig(
        output_dir=OUTPUT_DIR,
        run_name=WANDB_RUN_NAME,

        learning_rate=1e-6,
        num_train_epochs=1,

        # Start small. GRPO is much heavier than SFT because it generates
        # multiple completions per prompt.
        per_device_train_batch_size=1,
        gradient_accumulation_steps=8,

        num_generations=4,
        max_completion_length=180,

        logging_steps=5,
        save_steps=250,
        save_total_limit=2,

        bf16=BF16,
        fp16=not BF16,

        gradient_checkpointing=True,
        remove_unused_columns=False,

        report_to="wandb",

        # KL coefficient. Keep small after SFT.
        beta=0.01,

        # Better when mixing several reward components.
        scale_rewards="batch",

        reward_weights=[
            FORMAT_REWARD_WEIGHT,
            TIMESTAMP_REWARD_WEIGHT,
            EMOTION_REWARD_WEIGHT,
            SPEECH_REWARD_WEIGHT,
            TONE_REWARD_WEIGHT,
        ],
    )

    trainer = GRPOTrainer(
        model=model,
        args=grpo_args,
        train_dataset=train_dataset,
        reward_funcs=[
            format_reward_func,
            timestamp_reward_func,
            emotion_reward_func,
            speech_reward_func,
            tone_semantic_reward,
        ],
        processing_class=processor,
        callbacks=[
            RewardDebugCallback(every_n_steps=50),
        ],
    )

    trainer.train()

    trainer.save_model(OUTPUT_DIR)
    processor.save_pretrained(OUTPUT_DIR)

    print(f"Saved GRPO model to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()