"""CPU checks with a tiny random Thinker; no pretrained weights are downloaded."""
import torch
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import (
    Qwen2_5OmniThinkerConfig,
    Qwen2_5OmniThinkerForConditionalGeneration,
)

from training.mtag.models import (
    configure_multi_modal_projector_training,
    resolve_lora_target_modules,
)


def tiny_omni():
    config = Qwen2_5OmniThinkerConfig(
        audio_config=dict(num_mel_bins=8, encoder_layers=1, encoder_attention_heads=2,
                          encoder_ffn_dim=32, d_model=16, output_dim=24,
                          max_source_positions=16, n_window=4),
        vision_config=dict(depth=1, hidden_size=32, intermediate_size=32,
                           num_heads=4, out_hidden_size=24, fullatt_block_indexes=[0]),
        text_config=dict(vocab_size=64, hidden_size=24, intermediate_size=32,
                         num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1,
                         rope_scaling={'rope_type': 'default', 'mrope_section': [2, 2, 2]}),
        audio_token_index=4, audio_start_token_id=5, audio_end_token_id=6,
        image_token_index=60, video_token_index=61, vision_start_token_id=62, pad_token_id=0,
    )
    return Qwen2_5OmniThinkerForConditionalGeneration(config)


def audio_batch():
    ids = torch.tensor([[1, 5, 4, 4, 6, 9, 7, 8, 10, 11]])
    labels = ids.clone()
    labels[:, :5] = -100
    return dict(input_ids=ids, labels=labels, attention_mask=torch.ones_like(ids),
                input_features=torch.randn(1, 8, 8),
                feature_attention_mask=torch.ones(1, 8, dtype=torch.long))


def test_audio_lora_backward_and_checkpoint(tmp_path):
    torch.manual_seed(42)
    model = tiny_omni()
    model.resize_token_embeddings(66)
    targets = resolve_lora_target_modules(model, 'llm_audio_encoder')
    model = get_peft_model(model, LoraConfig(
        r=2, lora_alpha=4, target_modules=targets, task_type='CAUSAL_LM',
        modules_to_save=['audio_tower.proj'],
        trainable_token_indices={'embed_tokens': [64, 65], 'lm_head': [64, 65]},
    ))
    model = configure_multi_modal_projector_training(model)
    batch = audio_batch()
    batch['input_ids'][0, -1] = 64
    batch['labels'][0, -1] = 64
    result = model(**batch)
    assert torch.isfinite(result.loss)
    result.loss.backward()
    gradients = [(n, p.grad) for n, p in model.named_parameters() if p.requires_grad]
    assert any('lora_' in n and g is not None for n, g in gradients)
    assert any('trainable_tokens' in n and g is not None for n, g in gradients)
    assert all(p.grad is None for n, p in model.named_parameters() if 'visual.' in n)
    assert all(not p.requires_grad for n, p in model.named_parameters() if '.original_module.' in n)
    model.eval()
    inputs = {k: v for k, v in batch.items() if k != 'labels'}
    generated = model.generate(**inputs, max_new_tokens=2, do_sample=False)
    assert generated.shape[1] > batch['input_ids'].shape[1]
    model.save_pretrained(tmp_path)
    torch.manual_seed(42)
    base = tiny_omni()
    base.resize_token_embeddings(66)
    reloaded = PeftModel.from_pretrained(base, tmp_path)
    reloaded.eval()
    assert torch.isfinite(reloaded(**batch).loss)
    with torch.no_grad():
        torch.testing.assert_close(reloaded(**batch).logits, model(**batch).logits)


def test_weighted_trainer_audio_masking(tmp_path):
    from transformers import TrainingArguments

    from training.mtag.trainer import WeightedSFTTrainer

    model = tiny_omni()
    trainer = WeightedSFTTrainer(
        model=model,
        args=TrainingArguments(output_dir=str(tmp_path), report_to=[], use_cpu=True),
        emotion_token_ids=[11, 12], timestamp_token_id_to_value={7: 0.0, 8: 0.25},
        modality_mask_probability=1.0, log_emotion_source_attention=True,
        emotion_attention_log_every_n_steps=1,
    )
    trainer.state.epoch = 0.5
    batch = audio_batch()
    def mask(*indices):
        value = torch.zeros_like(batch['input_ids'], dtype=torch.bool)
        value[:, list(indices)] = True
        return value
    batch.update(start_timestamp_label_mask=mask(6), end_timestamp_label_mask=mask(7),
                 emotion_label_mask=mask(9), audio_source_mask=mask(2, 3),
                 speech_source_mask=mask(5), tone_source_mask=mask(8),
                 tone_attention_source_mask=mask(8),
                 speech_content_available=torch.tensor([True]))
    loss = trainer.compute_loss(model, batch)
    assert torch.isfinite(loss)
    loss.backward()
    assert model.audio_tower.proj.weight.grad is not None
    assert trainer.log_emotion_source_attention


def test_load_thinker_from_full_omni_checkpoint(tmp_path):
    import json

    from safetensors.torch import save_file

    original = tiny_omni()
    (tmp_path / 'config.json').write_text(json.dumps({
        'model_type': 'qwen2_5_omni',
        'thinker_config': original.config.to_dict(),
    }))
    save_file({'thinker.' + k: v.contiguous() for k, v in original.state_dict().items()},
              str(tmp_path / 'model.safetensors'))
    loaded, info = Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(
        tmp_path, output_loading_info=True,
    )
    assert not info['missing_keys']
    assert not info['unexpected_keys']
    assert torch.isfinite(loaded(**audio_batch()).loss)


def test_training_loader_selects_omni_and_saves_projector(monkeypatch):
    from types import SimpleNamespace

    from training.mtag import models

    class Tokenizer:
        pad_token = None
        eos_token = '<eos>'

        def add_special_tokens(self, values):
            self.tokens = values['additional_special_tokens']

        def convert_tokens_to_ids(self, tokens):
            return [64 + self.tokens.index(t) for t in tokens]

        def __len__(self):
            return 64 + len(self.tokens)

    processor = SimpleNamespace(tokenizer=Tokenizer(), feature_extractor=SimpleNamespace(sampling_rate=16000))
    monkeypatch.setattr(models, 'BACKBONE', 'qwen2.5-omni-3b')
    monkeypatch.setattr(models, 'MAX_SECONDS', 0.5)
    monkeypatch.setattr(models.AutoProcessor, 'from_pretrained', lambda _: processor)
    seen = []
    def load(model_id, **kwargs):
        seen.append(model_id)
        return tiny_omni()
    monkeypatch.setattr(Qwen2_5OmniThinkerForConditionalGeneration, 'from_pretrained', load)
    model, returned_processor = models.load_model_and_processor('Qwen/Qwen2.5-Omni-3B', use_4bit=False)
    assert returned_processor is processor
    assert seen == ['Qwen/Qwen2.5-Omni-3B']
    assert model.get_input_embeddings().weight.shape[0] == 67
    assert 'audio_tower.proj' in model.peft_config['default'].modules_to_save
    assert torch.isfinite(model(**audio_batch()).loss)


def test_default_qwen_audio_backward():
    from transformers import Qwen2AudioConfig, Qwen2AudioForConditionalGeneration
    config = Qwen2AudioConfig(
        audio_config=dict(num_mel_bins=8, encoder_layers=1, encoder_attention_heads=2,
                          encoder_ffn_dim=32, d_model=16, max_source_positions=16),
        text_config=dict(model_type='qwen2', vocab_size=64, hidden_size=24,
                         intermediate_size=32, num_hidden_layers=1,
                         num_attention_heads=2, num_key_value_heads=1),
        audio_token_index=4,
    )
    model = Qwen2AudioForConditionalGeneration(config)
    targets = resolve_lora_target_modules(model, 'llm_audio_encoder')
    model = get_peft_model(model, LoraConfig(r=2, lora_alpha=4, target_modules=targets,
                                           task_type='CAUSAL_LM', modules_to_save=['multi_modal_projector']))
    batch = audio_batch()
    batch['input_features'] = torch.randn(1, 8, 32)
    batch['feature_attention_mask'] = torch.cat([torch.ones(1, 8), torch.zeros(1, 24)], dim=1).long()
    result = model(**batch)
    assert torch.isfinite(result.loss)
    result.loss.backward()
    assert any(p.grad is not None for n, p in model.named_parameters() if 'lora_' in n)
