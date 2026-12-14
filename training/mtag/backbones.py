"""Backbone selection and architecture-specific audio training details."""

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class Backbone:
    name: str
    model_id: str
    model_class: str
    projector_modules: tuple


BACKBONES = {
    'qwen2-audio': Backbone('qwen2-audio', 'Qwen/Qwen2-Audio-7B-Instruct',
                            'Qwen2AudioForConditionalGeneration', ('multi_modal_projector',)),
    'qwen2.5-omni-3b': Backbone('qwen2.5-omni-3b', 'Qwen/Qwen2.5-Omni-3B',
                               'Qwen2_5OmniThinkerForConditionalGeneration', ('audio_tower.proj',)),
    'qwen2.5-omni-7b': Backbone('qwen2.5-omni-7b', 'Qwen/Qwen2.5-Omni-7B',
                               'Qwen2_5OmniThinkerForConditionalGeneration', ('audio_tower.proj',)),
}


def resolve_backbone(name=None, model_id=None):
    if not name:
        candidate = (model_id or '').lower()
        if 'omni' in candidate:
            name = 'qwen2.5-omni-3b' if '3b' in candidate else 'qwen2.5-omni-7b'
        else:
            name = 'qwen2-audio'
    name = name.strip().lower()
    if name not in BACKBONES:
        raise ValueError(f'Unknown BACKBONE {name!r}; choose from {", ".join(BACKBONES)}')
    spec = BACKBONES[name]
    return Backbone(spec.name, model_id or spec.model_id, spec.model_class, spec.projector_modules)


def model_class_for(backbone):
    import transformers

    cls = getattr(transformers, backbone.model_class, None)
    if cls is None:
        raise ImportError(f'{backbone.name} requires Transformers with {backbone.model_class} support (tested with 4.57.1).')
    return cls


def is_language_module(name):
    # Omni's text decoder is model.layers; audio and vision have separate towers.
    return 'language_model' in name or re.search(r'(?:^|\.)model\.layers\.\d+\.', name) is not None


def projector_modules_for(model):
    model_type = getattr(model.config, 'model_type', '')
    return ('audio_tower.proj',) if 'omni' in model_type else ('multi_modal_projector',)


def is_projector_parameter(name, modules):
    return any(name.startswith(module + '.') or ('.' + module + '.') in name for module in modules)


def audio_token_for(processor):
    return getattr(processor, 'audio_token', '<|AUDIO|>')


def text_rotary_tensor(value, attention_module):
    """Combine Omni's time/height/width RoPE channels as its attention layer does."""
    if value is None or value.dim() != 4 or value.shape[0] != 3:
        return value
    scaling = getattr(attention_module, 'rope_scaling', None) or getattr(
        getattr(attention_module, 'config', None), 'rope_scaling', None
    )
    sections = (scaling or {}).get('mrope_section')
    if sections is None:
        return value
    import torch

    return torch.cat([part[i % 3] for i, part in enumerate(value.split(sections * 2, dim=-1))], dim=-1)
