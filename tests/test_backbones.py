from types import SimpleNamespace

import pytest
import torch

from training.mtag.backbones import (
    audio_token_for,
    is_language_module,
    is_projector_parameter,
    projector_modules_for,
    resolve_backbone,
    text_rotary_tensor,
)
from training.mtag.models import resolve_lora_target_modules


@pytest.mark.parametrize('name,model_id', [
    ('qwen2-audio', 'Qwen/Qwen2-Audio-7B-Instruct'),
    ('qwen2.5-omni-3b', 'Qwen/Qwen2.5-Omni-3B'),
    ('qwen2.5-omni-7b', 'Qwen/Qwen2.5-Omni-7B'),
])
def test_selection(name, model_id):
    assert resolve_backbone(name).model_id == model_id
    assert resolve_backbone(model_id=model_id).name == name


def test_default_and_local_checkpoint():
    assert resolve_backbone().name == 'qwen2-audio'
    assert resolve_backbone('qwen2.5-omni-3b', '/local/checkpoint').model_id == '/local/checkpoint'
    with pytest.raises(ValueError, match='Unknown BACKBONE'):
        resolve_backbone('unknown')


@pytest.mark.parametrize('prefix', ['language_model.model', 'model', 'base_model.model.model'])
def test_adapter_targets_exclude_vision(prefix):
    names = [f'{prefix}.layers.0.self_attn.q_proj',
             'audio_tower.layers.0.self_attn.q_proj',
             'audio_tower.layers.0.self_attn.out_proj',
             'visual.blocks.0.attn.q_proj']
    model = SimpleNamespace(named_modules=lambda: [(n, None) for n in names])
    assert resolve_lora_target_modules(model, 'llm_only') == [names[0]]
    assert set(resolve_lora_target_modules(model, 'llm_audio_encoder')) == set(names[:3])
    assert not is_language_module(names[-1])


def test_projector_and_audio_token():
    model = SimpleNamespace(config=SimpleNamespace(model_type='qwen2_5_omni_thinker'))
    modules = projector_modules_for(model)
    assert modules == ('audio_tower.proj',)
    assert is_projector_parameter('base_model.model.audio_tower.proj.modules_to_save.default.weight', modules)
    assert not is_projector_parameter('visual.proj.weight', modules)
    assert audio_token_for(SimpleNamespace()) == '<|AUDIO|>'
    assert audio_token_for(SimpleNamespace(audio_token='<|audio_pad|>')) == '<|audio_pad|>'


def test_multimodal_rotary_matches_transformers():
    from transformers.models.qwen2_5_omni.modeling_qwen2_5_omni import (
        apply_multimodal_rotary_pos_emb,
    )

    from training.mtag.trainer import WeightedSFTTrainer

    q = torch.randn(2, 4, 5, 12)
    k = torch.randn(2, 2, 5, 12)
    cos, sin = torch.randn(3, 2, 5, 12), torch.randn(3, 2, 5, 12)
    module = SimpleNamespace(rope_scaling={'mrope_section': [2, 2, 2]})
    expected_q, expected_k = apply_multimodal_rotary_pos_emb(q, k, cos, sin, [2, 2, 2])
    c = text_rotary_tensor(cos, module).unsqueeze(1)
    s = text_rotary_tensor(sin, module).unsqueeze(1)
    torch.testing.assert_close(q*c + WeightedSFTTrainer._rotate_half(q)*s, expected_q)
    torch.testing.assert_close(k*c + WeightedSFTTrainer._rotate_half(k)*s, expected_k)
    ordinary = torch.randn(2, 5, 12)
    assert text_rotary_tensor(ordinary, SimpleNamespace()) is ordinary


def test_module_exports_and_default_configuration():
    import train_mtag as entry
    from training.mtag import train as training
    from training.mtag.compat import EXPORT_MODULES

    assert entry.main is training.main
    for name in EXPORT_MODULES:
        assert name in dir(entry)
        getattr(entry, name)
