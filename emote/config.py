"""Config for audio emotion training."""

import math
import os
import re
from pathlib import Path
from .tracking import wandb_enabled
from .backbones import resolve_backbone

def env_bool(name, default):
    value = os.environ.get(name)
    if value is None:
        return default
    return str(value).strip().lower() in {"1", "true", "yes", "y", "on"}

def env_int(name, default):
    value = os.environ.get(name)
    if value is None or str(value).strip() == "":
        return default
    return int(value)

def env_float(name, default):
    value = os.environ.get(name)
    if value is None or str(value).strip() == "":
        return default
    return float(value)

def env_optional_int(name, default=None):
    value = os.environ.get(name)
    if value is None or str(value).strip().lower() in {"", "none", "null"}:
        return default
    return int(value)

WORK = Path(os.environ.get("WORK", ".")).expanduser()

BACKBONE = os.environ.get("BACKBONE")
BACKBONE_SPEC = resolve_backbone(BACKBONE, os.environ.get("MODEL_ID"))
MODEL_ID = BACKBONE_SPEC.model_id

TRAIN_CONFIG = os.environ.get(
    "TRAIN_CONFIG",
    str(Path(__file__).resolve().parents[1] / "train_datasets.json"),
)

EVAL_CONFIG = os.environ.get(
    "EVAL_CONFIG",
    str(Path(__file__).resolve().parents[1] / "eval_datasets.json"),
)

OUTPUT_DIR = os.environ.get(
    "OUTPUT_DIR",
    str(WORK / "checkpoints" / "qwen2_lora_multiple"),
)

CACHE_AUDIO_DIR = os.environ.get("CACHE_AUDIO_DIR", str(WORK / "cached_audio"))

CACHE_EVAL_AUDIO_DIR = os.environ.get("CACHE_EVAL_AUDIO_DIR", str(WORK / "cached_eval_audio"))

SR = env_int("SR", 16000)

MAX_SECONDS = env_float("MAX_SECONDS", 30.0)

TIMESTAMP_STEP = env_float("TIMESTAMP_STEP", 0.25)

TARGET_MODE = os.environ.get("TARGET_MODE", "speech_emotion").strip().lower()

TIMESTAMP_TARGET_MODES = {
    "speech_timestamp_emotion",
    "speech_timestamp_sentiment_emotion",
    "speech_timestamp_tone_emotion",
    "tone_timestamp_emotion",
    "timestamp_emotion",
}

if TARGET_MODE not in {"speech_emotion", *TIMESTAMP_TARGET_MODES}:
    raise ValueError(
        "TARGET_MODE must be one of: speech_emotion, speech_timestamp_emotion, "
        "speech_timestamp_sentiment_emotion, speech_timestamp_tone_emotion, "
        "tone_timestamp_emotion, timestamp_emotion. "
        f"Got: {TARGET_MODE!r}"
    )

DEFAULT_LOSS_MODE = (
    "sft_emotion"
    if TARGET_MODE == "speech_emotion"
    else "sft_emotion_timestamp"
)

LOSS_MODE = os.environ.get("LOSS_MODE", DEFAULT_LOSS_MODE).strip().lower()

LOSS_MODE = re.sub(r"[+,\s-]+", "_", LOSS_MODE).strip("_")

LOSS_MODE_ALIASES = {
    "all": DEFAULT_LOSS_MODE,
    "full": DEFAULT_LOSS_MODE,
    "default": DEFAULT_LOSS_MODE,
    "sft_only": "sft",
    "emotion_only": "emotion",
    "timestamp_only": "timestamp",
}

LOSS_MODE = LOSS_MODE_ALIASES.get(LOSS_MODE, LOSS_MODE)

LOSS_MODE_COMPONENTS = {
    "sft": frozenset({"sft"}),
    "emotion": frozenset({"emotion"}),
    "timestamp": frozenset({"timestamp"}),
    "sft_emotion": frozenset({"sft", "emotion"}),
    "sft_timestamp": frozenset({"sft", "timestamp"}),
    "emotion_timestamp": frozenset({"emotion", "timestamp"}),
    "sft_emotion_timestamp": frozenset({"sft", "emotion", "timestamp"}),
}

if LOSS_MODE not in LOSS_MODE_COMPONENTS:
    raise ValueError(
        "LOSS_MODE must be one of: sft, emotion, timestamp, sft_emotion, "
        "sft_timestamp, emotion_timestamp, sft_emotion_timestamp. "
        f"Got: {LOSS_MODE!r}"
    )

ACTIVE_LOSSES = LOSS_MODE_COMPONENTS[LOSS_MODE]

USE_SFT_LOSS = "sft" in ACTIVE_LOSSES

USE_EMOTION_LOSS = "emotion" in ACTIVE_LOSSES

USE_TIMESTAMP_LOSS = "timestamp" in ACTIVE_LOSSES

if USE_TIMESTAMP_LOSS and TARGET_MODE not in TIMESTAMP_TARGET_MODES:
    raise ValueError(
        "LOSS_MODE includes timestamp loss, but TARGET_MODE does not contain "
        f"timestamp targets: {TARGET_MODE!r}."
    )

TARGET_TEXT_FIELD = os.environ.get(
    "TARGET_TEXT_FIELD",
    os.environ.get("TRAIN_TARGET_FIELD", "auto"),
).strip()

if not TARGET_TEXT_FIELD:
    TARGET_TEXT_FIELD = "auto"

if TARGET_TEXT_FIELD not in {"auto", "target_text", "alternative_original_timeline_target"}:
    raise ValueError(
        "TARGET_TEXT_FIELD must be one of: auto, target_text, alternative_original_timeline_target. "
        f"Got: {TARGET_TEXT_FIELD!r}"
    )

AUDIO_PATH_MODE = os.environ.get("AUDIO_PATH_MODE", "json_audio_path").strip().lower()

AUDIO_PATH_MODE_ALIASES = {
    "json": "json_audio_path",
    "json_audio_path": "json_audio_path",
    "audio_path": "json_audio_path",
    "original": "original_audio_path",
    "original_path": "original_audio_path",
    "original_audio_path": "original_audio_path",
}

AUDIO_PATH_MODE = AUDIO_PATH_MODE_ALIASES.get(AUDIO_PATH_MODE, AUDIO_PATH_MODE)

if AUDIO_PATH_MODE not in {"json_audio_path", "original_audio_path"}:
    raise ValueError(
        "AUDIO_PATH_MODE must be one of: json_audio_path, original_audio_path. "
        f"Got: {AUDIO_PATH_MODE!r}"
    )

SPEECH_EMOTION_SYSTEM_PROMPT = os.environ.get(
    "SPEECH_EMOTION_SYSTEM_PROMPT",
    (
        "You are an affective audio expert. Follow the requested output format exactly "
        "and base the answer only on audible evidence."
    ),
)

SPEECH_EMOTION_USER_PROMPT = os.environ.get(
    "SPEECH_EMOTION_USER_PROMPT",
    (
        "Analyze the input audio and output the speech followed by its emotion.\n\n"
        "Output exactly in this format:\n"
        "[speech] <speakerX>: \"transcript\", [emotion] emotion label.\n\n"
        "For multiple utterances, output one line per utterance in chronological order. "
        "Do not output timestamps or tone descriptions."
    ),
)

SPEECH_TIMESTAMP_EMOTION_SYSTEM_PROMPT = os.environ.get(
    "SPEECH_TIMESTAMP_EMOTION_SYSTEM_PROMPT",
    (
        "You are an affective audio expert. Follow the requested output format exactly "
        "and base the answer only on audible evidence."
    ),
)

SPEECH_TIMESTAMP_EMOTION_USER_PROMPT = os.environ.get(
    "SPEECH_TIMESTAMP_EMOTION_USER_PROMPT",
    (
        "Analyze the input audio and output timestamped speech followed by its emotion.\n\n"
        "Output exactly in this format:\n"
        "[speech] <speakerX>: \"transcript\" from <|0.00|>s to <|0.25|>s, "
        "[emotion] emotion label.\n\n"
        "For multiple utterances, output one line per utterance in chronological order. "
        "Do not output tone descriptions."
    ),
)

SPEECH_TIMESTAMP_SENTIMENT_EMOTION_SYSTEM_PROMPT = os.environ.get(
    "SPEECH_TIMESTAMP_SENTIMENT_EMOTION_SYSTEM_PROMPT",
    (
        "You are an affective audio expert in emotion recognition.\n\n"
        "Guidelines:\n"
        "- Focus only on the audio.\n"
        "- Infer speech before sentiment and emotion.\n"
        "- Use timestamp tokens exactly as provided.\n"
        "- Follow the requested output format exactly."
    ),
)

SPEECH_TIMESTAMP_SENTIMENT_EMOTION_USER_PROMPT = os.environ.get(
    "SPEECH_TIMESTAMP_SENTIMENT_EMOTION_USER_PROMPT",
    (
        "Analyze the input audio and generate one structured annotation for emotion recognition.\n\n"
        "First determine the speaker's speech, then output the sentiment and final emotion label.\n\n"
        "Output exactly in this format:\n"
        "[speech] <speakerX>: \"transcript\" from <|0.00|>s to <|0.25|>s, "
        "[sentiment] sentiment label, [emotion] emotion label.\n\n"
        "Requirements:\n"
        "- Use valid timestamp tokens such as <|0.00|>, <|0.25|>, <|0.50|>, and so on.\n"
        "- The sentiment label must describe the speaker's expressed polarity.\n"
        "- The emotion label must be the final affective interpretation of the audio.\n"
        "- For multiple utterances, output one line per utterance in chronological order.\n"
        "- Do not output tone descriptions."
    ),
)

SPEECH_TIMESTAMP_TONE_EMOTION_SYSTEM_PROMPT = os.environ.get(
    "SPEECH_TIMESTAMP_TONE_EMOTION_SYSTEM_PROMPT",
    (
        "You are an affective audio expert in emotion recognition.\n\n"
        "Guidelines:\n"
        "- Focus only on the audio.\n"
        "- Infer speech and tone before emotion.\n"
        "- Use timestamp tokens exactly as provided.\n"
        "- Follow the requested output format exactly."
    ),
)

SPEECH_TIMESTAMP_TONE_EMOTION_USER_PROMPT = os.environ.get(
    "SPEECH_TIMESTAMP_TONE_EMOTION_USER_PROMPT",
    (
        "Analyze the input audio and generate one structured annotation for emotion recognition.\n\n"
        "First determine the speaker's speech and tone, then output the final emotion label.\n\n"
        "Output exactly in this format:\n"
        "[speech] <speakerX>: \"transcript\" from <|0.00|>s to <|0.25|>s, "
        "[tone] tone description, [emotion] emotion label.\n\n"
        "Requirements:\n"
        "- Use valid timestamp tokens such as <|0.00|>, <|0.25|>, <|0.50|>, and so on.\n"
        "- The tone description must describe the speaker's audible vocal delivery.\n"
        "- The emotion label must be the final affective interpretation of the audio.\n"
        "- For multiple utterances, output one line per utterance in chronological order.\n"
        "- Do not output sentiment labels."
    ),
)

TONE_TIMESTAMP_EMOTION_SYSTEM_PROMPT = os.environ.get(
    "TONE_TIMESTAMP_EMOTION_SYSTEM_PROMPT",
    (
        "You are an affective audio expert in emotion recognition.\n\n"
        "Guidelines:\n"
        "- Focus only on the audio.\n"
        "- Infer tone before emotion.\n"
        "- Use timestamp tokens exactly as provided.\n"
        "- Follow the requested output format exactly."
    ),
)

TONE_TIMESTAMP_EMOTION_USER_PROMPT = os.environ.get(
    "TONE_TIMESTAMP_EMOTION_USER_PROMPT",
    (
        "Analyze the input audio and generate one structured annotation for emotion recognition.\n\n"
        "First determine the speaker's tone, then output the final emotion label.\n\n"
        "Output exactly in this format:\n"
        "[tone] <speakerX>: \"tone description\" from <|0.00|>s to <|0.25|>s,\n"
        "[emotion] emotion label.\n\n"
        "Requirements:\n"
        "- Use valid timestamp tokens such as <|0.00|>, <|0.25|>, <|0.50|>, and so on.\n"
        "- The emotion label must be the final affective interpretation of the audio."
    ),
)

TIMESTAMP_EMOTION_SYSTEM_PROMPT = os.environ.get(
    "TIMESTAMP_EMOTION_SYSTEM_PROMPT",
    (
        "You are an affective audio expert. Follow the requested output format exactly "
        "and base the answer only on audible evidence."
    ),
)

TIMESTAMP_EMOTION_USER_PROMPT = os.environ.get(
    "TIMESTAMP_EMOTION_USER_PROMPT",
    (
        "Analyze the input audio and output the time span and emotion for each audible segment.\n\n"
        "Output exactly in this format:\n"
        "from <|0.00|>s to <|0.25|>s, [emotion] emotion label.\n\n"
        "For multiple segments, output one line per segment in chronological order. "
        "Do not output speech transcripts or tone descriptions."
    ),
)

for prompt_env_name, prompt_value in (
    ("SPEECH_EMOTION_SYSTEM_PROMPT", SPEECH_EMOTION_SYSTEM_PROMPT),
    ("SPEECH_EMOTION_USER_PROMPT", SPEECH_EMOTION_USER_PROMPT),
    (
        "SPEECH_TIMESTAMP_EMOTION_SYSTEM_PROMPT",
        SPEECH_TIMESTAMP_EMOTION_SYSTEM_PROMPT,
    ),
    (
        "SPEECH_TIMESTAMP_EMOTION_USER_PROMPT",
        SPEECH_TIMESTAMP_EMOTION_USER_PROMPT,
    ),
    (
        "SPEECH_TIMESTAMP_SENTIMENT_EMOTION_SYSTEM_PROMPT",
        SPEECH_TIMESTAMP_SENTIMENT_EMOTION_SYSTEM_PROMPT,
    ),
    (
        "SPEECH_TIMESTAMP_SENTIMENT_EMOTION_USER_PROMPT",
        SPEECH_TIMESTAMP_SENTIMENT_EMOTION_USER_PROMPT,
    ),
    (
        "SPEECH_TIMESTAMP_TONE_EMOTION_SYSTEM_PROMPT",
        SPEECH_TIMESTAMP_TONE_EMOTION_SYSTEM_PROMPT,
    ),
    (
        "SPEECH_TIMESTAMP_TONE_EMOTION_USER_PROMPT",
        SPEECH_TIMESTAMP_TONE_EMOTION_USER_PROMPT,
    ),
    (
        "TONE_TIMESTAMP_EMOTION_SYSTEM_PROMPT",
        TONE_TIMESTAMP_EMOTION_SYSTEM_PROMPT,
    ),
    (
        "TONE_TIMESTAMP_EMOTION_USER_PROMPT",
        TONE_TIMESTAMP_EMOTION_USER_PROMPT,
    ),
    ("TIMESTAMP_EMOTION_SYSTEM_PROMPT", TIMESTAMP_EMOTION_SYSTEM_PROMPT),
    ("TIMESTAMP_EMOTION_USER_PROMPT", TIMESTAMP_EMOTION_USER_PROMPT),
):
    if not prompt_value.strip():
        raise ValueError(f"{prompt_env_name} must not be empty.")

EVAL_FRAME_STEP = env_float("EVAL_FRAME_STEP", 0.25)

SPAN_TOLERANCE_025 = env_float("SPAN_TOLERANCE_025", 0.25)

SPAN_TOLERANCE_050 = env_float("SPAN_TOLERANCE_050", 0.50)

SPAN_TOLERANCE_MAX_FRACTION = env_float("SPAN_TOLERANCE_MAX_FRACTION", 0.25)

SPAN_TOLERANCE_MIN_SEC = env_float("SPAN_TOLERANCE_MIN_SEC", TIMESTAMP_STEP)

SPAN_EVAL_TOLERANCES = (SPAN_TOLERANCE_025, SPAN_TOLERANCE_050)

TIMESTAMP_IOU_THRESHOLD = 0.70

USE_4BIT = env_bool("USE_4BIT", False)

BF16 = env_bool("BF16", True)

WANDB_PROJECT = os.environ.get("WANDB_PROJECT", "qwen2_audio_sft_lumi")

WANDB_RUN_NAME = os.environ.get("WANDB_RUN_NAME", "qwen2_lora_only_multiple_triple")

if wandb_enabled():
    os.environ.setdefault("WANDB_PROJECT", WANDB_PROJECT)

NUM_TRAIN_EPOCHS = env_float("NUM_TRAIN_EPOCHS", 40)

MAX_STEPS = env_int("MAX_STEPS", -1)

LEARNING_RATE = env_float("LEARNING_RATE", 1e-4)

SEED = env_int("SEED", 42)

PER_DEVICE_TRAIN_BATCH_SIZE = env_int("PER_DEVICE_TRAIN_BATCH_SIZE", 1)

PER_DEVICE_EVAL_BATCH_SIZE = env_int("PER_DEVICE_EVAL_BATCH_SIZE", 1)

GRADIENT_ACCUMULATION_STEPS = env_int("GRADIENT_ACCUMULATION_STEPS", 4)

DATALOADER_NUM_WORKERS = env_int("DATALOADER_NUM_WORKERS", 0)

DATALOADER_PIN_MEMORY = env_bool("DATALOADER_PIN_MEMORY", False)

SAVE_STEPS = env_int("SAVE_STEPS", 1000)

LOGGING_STEPS = env_int("LOGGING_STEPS", 10)

EVAL_EVERY_N_STEPS = env_int("EVAL_EVERY_N_STEPS", 500)

RUN_TRAIN_GENERATION = env_bool("RUN_TRAIN_GENERATION", False)

TRAIN_GEN_EVERY_N_STEPS = env_int("TRAIN_GEN_EVERY_N_STEPS", 1500)

EVAL_MAX_SAMPLES_PER_DATASET = env_optional_int("EVAL_MAX_SAMPLES_PER_DATASET", None)

RUN_INITIAL_EVAL = env_bool("RUN_INITIAL_EVAL", False)

RUN_DEVSET_EVAL = env_bool("RUN_DEVSET_EVAL", True)

STRICT_EVAL_CONFIG = env_bool("STRICT_EVAL_CONFIG", False)

SKIP_BAD_EVAL_SAMPLES = env_bool("SKIP_BAD_EVAL_SAMPLES", True)

EVAL_PRINT_FIRST = env_int("EVAL_PRINT_FIRST", 5)

EVAL_MAX_NEW_TOKENS = env_int("EVAL_MAX_NEW_TOKENS", 120)

TRAIN_GEN_MAX_NEW_TOKENS = env_int("TRAIN_GEN_MAX_NEW_TOKENS", 120)

if PER_DEVICE_EVAL_BATCH_SIZE < 1:
    raise ValueError(
        "PER_DEVICE_EVAL_BATCH_SIZE must be at least 1, got "
        f"{PER_DEVICE_EVAL_BATCH_SIZE}."
    )

AUTO_SCALE_MAX_NEW_TOKENS_FOR_CONCAT = env_bool("AUTO_SCALE_MAX_NEW_TOKENS_FOR_CONCAT", True)

GEN_TOKENS_PER_TARGET_SEGMENT = env_int("GEN_TOKENS_PER_TARGET_SEGMENT", 90)

EVAL_MAX_NEW_TOKENS_CAP = env_int("EVAL_MAX_NEW_TOKENS_CAP", 512)

TRAIN_GEN_MAX_NEW_TOKENS_CAP = env_int("TRAIN_GEN_MAX_NEW_TOKENS_CAP", 512)

RUN_SINGLE_SPAN_TRAIN_EVAL = env_bool("RUN_SINGLE_SPAN_TRAIN_EVAL", False)

SINGLE_SPAN_TRAIN_EVAL_EVERY_N_STEPS = env_int("SINGLE_SPAN_TRAIN_EVAL_EVERY_N_STEPS", 5000)

SINGLE_SPAN_TRAIN_EVAL_MAX_SAMPLES = env_optional_int("SINGLE_SPAN_TRAIN_EVAL_MAX_SAMPLES", 400)

SINGLE_SPAN_TRAIN_EVAL_PRINT_FIRST = env_int("SINGLE_SPAN_TRAIN_EVAL_PRINT_FIRST", 3)

SINGLE_SPAN_TRAIN_EVAL_MAX_NEW_TOKENS = env_int("SINGLE_SPAN_TRAIN_EVAL_MAX_NEW_TOKENS", TRAIN_GEN_MAX_NEW_TOKENS)

SINGLE_SPAN_TRAIN_EVAL_MAX_NEW_TOKENS_CAP = env_int("SINGLE_SPAN_TRAIN_EVAL_MAX_NEW_TOKENS_CAP", TRAIN_GEN_MAX_NEW_TOKENS_CAP)

SINGLE_SPAN_TRAIN_EVAL_OUTPUT_DIR = os.environ.get(
    "SINGLE_SPAN_TRAIN_EVAL_OUTPUT_DIR",
    str(Path(OUTPUT_DIR) / "single_span_train_eval"),
)

EMPTY_CACHE_DURING_EVAL = env_bool("EMPTY_CACHE_DURING_EVAL", True)

REPORT_TO = os.environ.get("REPORT_TO", "wandb")
if not wandb_enabled() and REPORT_TO in {"wandb", "all"}:
    REPORT_TO = "none"

SFT_LOSS_WEIGHT = env_float("SFT_LOSS_WEIGHT", 1.0)

TIMESTAMP_LOSS_WEIGHT = env_float("TIMESTAMP_LOSS_WEIGHT", 1.0)

START_TIMESTAMP_LOSS_WEIGHT = env_float("START_TIMESTAMP_LOSS_WEIGHT", TIMESTAMP_LOSS_WEIGHT)

END_TIMESTAMP_LOSS_WEIGHT = env_float("END_TIMESTAMP_LOSS_WEIGHT", TIMESTAMP_LOSS_WEIGHT)

EMOTION_LOSS_WEIGHT = env_float("EMOTION_LOSS_WEIGHT", 1.0)

TIMESTAMP_DISTANCE_COEFF_ENABLED = env_bool("TIMESTAMP_DISTANCE_COEFF_ENABLED", False)

TIMESTAMP_DISTANCE_COEFF_WARMUP_EPOCHS = env_float("TIMESTAMP_DISTANCE_COEFF_WARMUP_EPOCHS", 0.0)

TIMESTAMP_DISTANCE_COEFF_PIVOT_SEC = env_float("TIMESTAMP_DISTANCE_COEFF_PIVOT_SEC", 0.75)

TIMESTAMP_DISTANCE_COEFF_MIN = env_float("TIMESTAMP_DISTANCE_COEFF_MIN", 0.25)

TIMESTAMP_DISTANCE_COEFF_MAX = env_float("TIMESTAMP_DISTANCE_COEFF_MAX", 4.0)

VANILLA_SFT_WARMUP_EPOCHS = env_float("VANILLA_SFT_WARMUP_EPOCHS", 3.0)

TIMESTAMP_LOSS_WARMUP_EPOCHS = env_float(
    "TIMESTAMP_LOSS_WARMUP_EPOCHS",
    VANILLA_SFT_WARMUP_EPOCHS,
)

EMOTION_LOSS_WARMUP_EPOCHS = env_float(
    "EMOTION_LOSS_WARMUP_EPOCHS",
    VANILLA_SFT_WARMUP_EPOCHS,
)

SINGLE_SPAN_DATASET_WARMUP_EPOCHS = env_float("SINGLE_SPAN_DATASET_WARMUP_EPOCHS", 0.0)

EMOTION_SINGLE_SPAN_INITIAL_WEIGHT = env_float(
    "EMOTION_SINGLE_SPAN_INITIAL_WEIGHT",
    0.25,
)

MULTI_SPAN_AUX_LOSS_DISABLED_EPOCHS = env_float(
    "MULTI_SPAN_AUX_LOSS_DISABLED_EPOCHS",
    2.0,
)

MULTI_SPAN_AUX_LOSS_RAMP_EPOCHS = env_float(
    "MULTI_SPAN_AUX_LOSS_RAMP_EPOCHS",
    5.0,
)

EMOTION_MULTI_SPAN_INITIAL_WEIGHT = env_float(
    "EMOTION_MULTI_SPAN_INITIAL_WEIGHT",
    0.5,
)

TIMESTAMP_MULTI_SPAN_INITIAL_WEIGHT = env_float(
    "TIMESTAMP_MULTI_SPAN_INITIAL_WEIGHT",
    0.25,
)

for schedule_name, schedule_value in (
    ("TIMESTAMP_LOSS_WARMUP_EPOCHS", TIMESTAMP_LOSS_WARMUP_EPOCHS),
    ("EMOTION_LOSS_WARMUP_EPOCHS", EMOTION_LOSS_WARMUP_EPOCHS),
    (
        "SINGLE_SPAN_DATASET_WARMUP_EPOCHS",
        SINGLE_SPAN_DATASET_WARMUP_EPOCHS,
    ),
    (
        "EMOTION_SINGLE_SPAN_INITIAL_WEIGHT",
        EMOTION_SINGLE_SPAN_INITIAL_WEIGHT,
    ),
    (
        "MULTI_SPAN_AUX_LOSS_DISABLED_EPOCHS",
        MULTI_SPAN_AUX_LOSS_DISABLED_EPOCHS,
    ),
    (
        "MULTI_SPAN_AUX_LOSS_RAMP_EPOCHS",
        MULTI_SPAN_AUX_LOSS_RAMP_EPOCHS,
    ),
    (
        "EMOTION_MULTI_SPAN_INITIAL_WEIGHT",
        EMOTION_MULTI_SPAN_INITIAL_WEIGHT,
    ),
    (
        "TIMESTAMP_MULTI_SPAN_INITIAL_WEIGHT",
        TIMESTAMP_MULTI_SPAN_INITIAL_WEIGHT,
    ),
):
    if schedule_value < 0.0:
        raise ValueError(
            f"{schedule_name} must be non-negative, got {schedule_value}."
        )

DELAY_LR_SCHEDULE_UNTIL_SINGLE_SPAN_WARMUP = env_bool(
    "DELAY_LR_SCHEDULE_UNTIL_SINGLE_SPAN_WARMUP",
    False,
)

LOG_EMOTION_SOURCE_ATTENTION = env_bool(
    "LOG_EMOTION_SOURCE_ATTENTION",
    True,
)

EMOTION_ATTENTION_LOG_EVERY_N_STEPS = env_int(
    "EMOTION_ATTENTION_LOG_EVERY_N_STEPS",
    LOGGING_STEPS,
)

MODALITY_MASK_PROBABILITY = env_float(
    "MODALITY_MASK_PROBABILITY",
    0.70,
)

MODALITY_MASK_START_EPOCH = env_float(
    "MODALITY_MASK_START_EPOCH",
    0.0,
)

MODALITY_MASK_TONE_ONLY_PROBABILITY = env_float(
    "MODALITY_MASK_TONE_ONLY_PROBABILITY",
    0.50,
)

MODALITY_MASK_TONE_AUDIO_PROBABILITY = env_float(
    "MODALITY_MASK_TONE_AUDIO_PROBABILITY",
    0.0,
)

MODALITY_MASK_TONE_SPEECH_PROBABILITY = env_float(
    "MODALITY_MASK_TONE_SPEECH_PROBABILITY",
    0.50,
)

for probability_name, probability_value in (
    ("MODALITY_MASK_PROBABILITY", MODALITY_MASK_PROBABILITY),
    (
        "MODALITY_MASK_TONE_ONLY_PROBABILITY",
        MODALITY_MASK_TONE_ONLY_PROBABILITY,
    ),
    (
        "MODALITY_MASK_TONE_AUDIO_PROBABILITY",
        MODALITY_MASK_TONE_AUDIO_PROBABILITY,
    ),
    (
        "MODALITY_MASK_TONE_SPEECH_PROBABILITY",
        MODALITY_MASK_TONE_SPEECH_PROBABILITY,
    ),
):
    if not 0.0 <= probability_value <= 1.0:
        raise ValueError(
            f"{probability_name} must be between 0.0 and 1.0, "
            f"got {probability_value}."
        )

if not math.isclose(
    MODALITY_MASK_TONE_AUDIO_PROBABILITY,
    0.0,
    rel_tol=0.0,
    abs_tol=1e-12,
):
    raise ValueError(
        "MODALITY_MASK_TONE_AUDIO_PROBABILITY must be 0.0 because "
        "modality masking always preserves audio."
    )

MODALITY_MASK_CHOICE_PROBABILITY_SUM = (
    MODALITY_MASK_TONE_ONLY_PROBABILITY
    + MODALITY_MASK_TONE_AUDIO_PROBABILITY
    + MODALITY_MASK_TONE_SPEECH_PROBABILITY
)

if not math.isclose(
    MODALITY_MASK_CHOICE_PROBABILITY_SUM,
    1.0,
    rel_tol=1e-6,
    abs_tol=1e-6,
):
    raise ValueError(
        "The conditional modality-mask probabilities must sum to 1.0, got "
        f"{MODALITY_MASK_CHOICE_PROBABILITY_SUM}."
    )

if MODALITY_MASK_START_EPOCH < 0.0:
    raise ValueError(
        "MODALITY_MASK_START_EPOCH must be non-negative, "
        f"got {MODALITY_MASK_START_EPOCH}."
    )

SAVE_BEST_CHECKPOINT = env_bool("SAVE_BEST_CHECKPOINT", False)

BEST_CHECKPOINT_DIR = os.environ.get(
    "BEST_CHECKPOINT_DIR",
    str(Path(OUTPUT_DIR) / "best_checkpoint"),
)

BEST_CHECKPOINT_METRIC = os.environ.get(
    "BEST_CHECKPOINT_METRIC",
    "single_span_emotion_accuracy",
)

BEST_CHECKPOINT_MODE = os.environ.get("BEST_CHECKPOINT_MODE", "max").strip().lower()

BEST_CHECKPOINT_MIN_DELTA = env_float("BEST_CHECKPOINT_MIN_DELTA", 0.0)

DDP_FIND_UNUSED_PARAMETERS = env_bool("DDP_FIND_UNUSED_PARAMETERS", True)

TRAIN_MULTI_MODAL_PROJECTOR = env_bool("TRAIN_MULTI_MODAL_PROJECTOR", True)

FREEZE_MULTI_MODAL_PROJECTOR = env_bool("FREEZE_MULTI_MODAL_PROJECTOR", False)

LORA_PLACEMENT = os.environ.get("LORA_PLACEMENT", "llm_only").strip().lower()

LORA_PLACEMENT_MODES = {"llm_only", "llm_audio_encoder"}

if LORA_PLACEMENT not in LORA_PLACEMENT_MODES:
    raise ValueError(
        "LORA_PLACEMENT must be one of "
        f"{sorted(LORA_PLACEMENT_MODES)}, got {LORA_PLACEMENT!r}."
    )

AUGMENT_EDGE_AUDIO = env_bool("AUGMENT_EDGE_AUDIO", False)

PAD_MIN_SECONDS = env_float("PAD_MIN_SECONDS", 0.5)

PAD_MAX_SECONDS = env_float("PAD_MAX_SECONDS", 2.0)

PAD_MODES = ("silence", "noise")

NOISE_STD = env_float("NOISE_STD", 0.003)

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
    # "frustration": "anger",
    "anger": "anger",
    "angry": "anger",
    "sadness": "sadness",
    "sad": "sadness",
    "happiness": "happiness",
    "happy": "happiness",
    "joy": "happiness",
    # "excitement": "excitement",
    "amused": "happiness",
    "excitement": "happiness",
    "surprise": "surprise",
    "fear": "fear",
    "disgust": "disgust",
    "disgusted": "disgust",
    "other": "other",
    "sleepy": "other",
    "unknown": "unknown",
}

EMOTION_AUXILIARY_LABELS = tuple(
    sorted(set(EMOTION_MAP.values()) - {"other", "unknown"})
)
