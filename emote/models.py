"""Models for audio emotion training."""

import os
import torch
from transformers import AutoProcessor, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from .backbones import (resolve_backbone, model_class_for, is_language_module,
                        projector_modules_for, is_projector_parameter)
from .annotations import (
    make_timestamp_tokens,
)
from .config import (
    BACKBONE,
    SR,
    FREEZE_MULTI_MODAL_PROJECTOR,
    LORA_PLACEMENT,
    MAX_SECONDS,
    TIMESTAMP_STEP,
    TRAIN_MULTI_MODAL_PROJECTOR,
)

def configure_multi_modal_projector_training(model):
    """
    Configure multimodal projector training with PEFT.

    Important PEFT detail:
    when the projector is included in modules_to_save, PEFT can keep an
    unused copy under names containing `.original_module.` and an active trainable
    copy under names containing `.modules_to_save.`. The original copy must remain
    frozen; otherwise DDP may report it as unused, even though the active saved
    module is being trained.
    """
    projector_modules = projector_modules_for(model)
    projector_total = 0
    projector_trainable = 0
    projector_frozen = 0

    for name, param in model.named_parameters():
        if not is_projector_parameter(name, projector_modules):
            continue

        projector_total += param.numel()

        if FREEZE_MULTI_MODAL_PROJECTOR or not TRAIN_MULTI_MODAL_PROJECTOR:
            param.requires_grad = False
        else:
            # Freeze PEFT's unused original copy to avoid DDP unused-parameter errors.
            if ".original_module." in name:
                param.requires_grad = False
            else:
                param.requires_grad = True

        if param.requires_grad:
            projector_trainable += param.numel()
        else:
            projector_frozen += param.numel()

    print(
        "multi_modal_projector params: "
        f"total={projector_total:,}, "
        f"trainable={projector_trainable:,}, "
        f"frozen={projector_frozen:,}, "
        f"TRAIN_MULTI_MODAL_PROJECTOR={TRAIN_MULTI_MODAL_PROJECTOR}, "
        f"FREEZE_MULTI_MODAL_PROJECTOR={FREEZE_MULTI_MODAL_PROJECTOR}"
    )

    printed = 0
    for name, param in model.named_parameters():
        if is_projector_parameter(name, projector_modules) and param.requires_grad:
            print(f"Trainable projector parameter: {name} shape={tuple(param.shape)}")
            printed += 1
            if printed >= 20:
                break

    return model

LANGUAGE_MODEL_LORA_MODULES = {
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
}

AUDIO_ENCODER_LORA_MODULES = {
    "q_proj",
    "k_proj",
    "v_proj",
    "out_proj",
}

def resolve_lora_target_modules(model, placement):
    """
    Resolve full module paths so LoRA placement is explicit and cannot leak
    between the language model and audio encoder through shared leaf names such
    as q_proj, k_proj, and v_proj.
    """
    language_targets = []
    audio_targets = []

    for name, _module in model.named_modules():
        leaf_name = name.rsplit(".", 1)[-1]
        lower_name = name.lower()

        if (
            is_language_module(lower_name)
            and leaf_name in LANGUAGE_MODEL_LORA_MODULES
        ):
            language_targets.append(name)

        if (
            (
                "audio_tower" in lower_name
                or "audio_encoder" in lower_name
            )
            and leaf_name in AUDIO_ENCODER_LORA_MODULES
        ):
            audio_targets.append(name)

    if not language_targets:
        raise ValueError(
            "No language-model LoRA target modules were found. Check the "
            "installed Transformers/Qwen2-Audio module layout."
        )

    if placement == "llm_only":
        selected_targets = language_targets
    elif placement == "llm_audio_encoder":
        if not audio_targets:
            raise ValueError(
                "LORA_PLACEMENT='llm_audio_encoder', but no audio-encoder "
                "LoRA target modules were found."
            )

        if not any(name.endswith(".out_proj") for name in audio_targets):
            raise ValueError(
                "LORA_PLACEMENT='llm_audio_encoder', but the audio encoder's "
                "out_proj modules were not found."
            )

        selected_targets = language_targets + audio_targets
    else:
        raise ValueError(f"Unsupported LoRA placement: {placement!r}.")

    selected_targets = sorted(set(selected_targets))

    print(
        "LoRA placement: "
        f"mode={placement}, "
        f"language_modules={len(language_targets)}, "
        f"audio_modules={len(audio_targets) if placement == 'llm_audio_encoder' else 0}, "
        f"selected_modules={len(selected_targets)}"
    )

    for name in selected_targets:
        print(f"LoRA target module: {name}")

    return selected_targets

def load_model_and_processor(model_id, use_4bit=True, bf16=True):
    backbone = resolve_backbone(BACKBONE, model_id)
    processor = AutoProcessor.from_pretrained(backbone.model_id)

    omni = backbone.model_class == "Qwen2_5OmniThinkerForConditionalGeneration"
    if omni and processor.feature_extractor.sampling_rate != SR:
        raise ValueError(f"Omni expects {processor.feature_extractor.sampling_rate} Hz audio, got {SR} Hz")

    timestamp_tokens = make_timestamp_tokens(
        max_time=MAX_SECONDS,
        step=TIMESTAMP_STEP,
    )
    processor.tokenizer.add_special_tokens(
        {"additional_special_tokens": timestamp_tokens}
    )
    timestamp_token_ids = [
        int(token_id)
        for token_id in processor.tokenizer.convert_tokens_to_ids(timestamp_tokens)
    ]
    if len(set(timestamp_token_ids)) != len(timestamp_tokens):
        raise ValueError("Timestamp tokens did not map to unique tokenizer IDs.")

    if processor.tokenizer.pad_token is None:
        processor.tokenizer.pad_token = processor.tokenizer.eos_token

    quant_config = None

    load_kwargs = {}
    if use_4bit:
        if torch.cuda.is_available():
            rank = int(os.environ.get("LOCAL_RANK", "0"))
            torch.cuda.set_device(rank)
            load_kwargs["device_map"] = {"": rank}
        quant_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16 if bf16 else torch.float16,
            bnb_4bit_use_double_quant=True,
            **({"llm_int8_skip_modules": ["audio_tower.proj", "lm_head", "visual"]} if omni else {}),
        )

    model = model_class_for(backbone).from_pretrained(
        model_id,
        torch_dtype=torch.bfloat16 if bf16 else torch.float16,
        quantization_config=quant_config,
        **load_kwargs,
    )

    if timestamp_tokens:
        model.resize_token_embeddings(len(processor.tokenizer))
    model.config.use_cache = False
    if omni:
        model.config.text_config.use_cache = False
        model.visual.requires_grad_(False)
        if not isinstance(model.audio_tower.proj, torch.nn.Linear):
            raise RuntimeError("Expected a linear Omni audio projector")

    if use_4bit:
        model = prepare_model_for_kbit_training(model)

    lora_target_modules = resolve_lora_target_modules(
        model=model,
        placement=LORA_PLACEMENT,
    )

    lora_kwargs = {}
    if timestamp_token_ids:
        input_embeddings = model.get_input_embeddings()
        output_embeddings = model.get_output_embeddings()
        weights_are_tied = (
            output_embeddings is not None
            and input_embeddings.weight.data_ptr() == output_embeddings.weight.data_ptr()
        )

        if weights_are_tied:
            lora_kwargs["trainable_token_indices"] = timestamp_token_ids
        else:
            # PEFT 0.17 accepts this option but cannot wrap an untied Linear head.
            from importlib.metadata import version
            from packaging.version import Version

            if Version(version("peft")) < Version("0.18.0"):
                raise RuntimeError(
                    "Training timestamp rows in an untied output head requires "
                    "PEFT >= 0.18.0 (use Python >= 3.10)."
                )
            input_names = [
                name
                for name, module in model.named_modules()
                if module is input_embeddings
            ]
            output_names = [
                name
                for name, module in model.named_modules()
                if module is output_embeddings
            ]
            if not input_names or not output_names:
                raise RuntimeError(
                    "Could not resolve the input/output embedding module names needed "
                    "to train the new timestamp-token rows."
                )
            input_key = input_names[0].split(".")[-1]
            output_key = output_names[0].split(".")[-1]
            lora_kwargs["trainable_token_indices"] = {
                input_key: timestamp_token_ids,
                output_key: timestamp_token_ids,
            }

        print(
            f"Training {len(timestamp_token_ids)} timestamp-token rows in both "
            "the input embeddings and output head."
        )

    try:
        lora_config = LoraConfig(
            r=16,
            lora_alpha=32,
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=lora_target_modules,
            # Save the fine-tuned projector alongside the LoRA adapter.
            modules_to_save=(
                list(backbone.projector_modules)
                if TRAIN_MULTI_MODAL_PROJECTOR
                else None
            ),
            **lora_kwargs,
        )
    except TypeError as exc:
        if timestamp_token_ids and "trainable_token_indices" in str(exc):
            raise RuntimeError(
                "This timestamp-output mode requires a PEFT version that "
                "supports LoraConfig(trainable_token_indices=...). Upgrade PEFT "
                "instead of leaving the new timestamp-token rows frozen."
            ) from exc
        raise

    model = get_peft_model(model, lora_config)
    model = configure_multi_modal_projector_training(model)

    model.print_trainable_parameters()
    return model, processor
