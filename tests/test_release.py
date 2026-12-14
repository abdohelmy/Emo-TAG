import json
from types import SimpleNamespace

import pytest
import torch

from preprocessing.iemocap.split import split
from preprocessing.join_datasets import merge
from shared.tracking import wandb_enabled
from training.grpo.objective import (
    compute_group_advantages,
    grpo_token_loss,
    token_kl_from_logprobs,
    token_logprobs_and_mask,
)


@pytest.mark.parametrize("key,mode,expected", [
    (None, "online", False), ("", "online", False), ("  ", "offline", False),
    ("test", "disabled", False), ("test", "online", True),
])
def test_tracking_requires_key(monkeypatch, key, mode, expected):
    monkeypatch.delenv("WANDB_API_KEY", raising=False)
    if key is not None:
        monkeypatch.setenv("WANDB_API_KEY", key)
    monkeypatch.setenv("WANDB_MODE", mode)
    assert wandb_enabled() is expected


def test_merge_and_split(tmp_path):
    audio_dir = tmp_path / "clips"
    audio_dir.mkdir()
    (audio_dir / "1.wav").touch()
    source = tmp_path / "source.jsonl"
    train, test = tmp_path / "train", tmp_path / "test"
    source.write_text('{"id":"Ses05_a","audio_path":"1.wav","instruction":"old"}\n'
                      '{"id":"Ses01_b","dataset":"original"}\n')
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps([{"name": "iemocap", "jsonl_path": str(source),
                                     "audio_root": str(audio_dir)}]))
    merged, config = tmp_path / "combined.jsonl", tmp_path / "combined.json"
    assert merge(manifest, tmp_path, merged, config) == 2
    assert json.loads(config.read_text())[0]["jsonl_path"] == str(merged)
    split(merged, train, test)
    assert json.loads(train.read_text()) == {"id": "Ses01_b", "dataset": "original"}
    assert json.loads(test.read_text()) == {
        "id": "Ses05_a", "dataset": "iemocap", "audio_path": "clips/1.wav",
    }
    before = [p.read_bytes() for p in (merged, config, train, test)]
    source.write_text('{"id":"Ses05_a"}\ninvalid\n')
    with pytest.raises(ValueError):
        merge(manifest, tmp_path, merged, config)
    with pytest.raises(ValueError):
        split(source, train, test)
    assert before == [p.read_bytes() for p in (merged, config, train, test)]


def test_grpo_advantages_and_mask():
    _, advantages = compute_group_advantages([0.0, 1.0], "cpu")
    assert advantages.tolist() == [-1.0, 1.0]
    _, tied = compute_group_advantages([0.501, 0.502], "cpu")
    assert tied.tolist() == [0.0, 0.0]
    logits = torch.zeros(1, 4, 3, requires_grad=True)
    inputs = {"input_ids": torch.tensor([[0, 1, 2, 0]]),
              "attention_mask": torch.tensor([[1, 1, 1, 0]])}
    probs, mask = token_logprobs_and_mask(lambda **kw: SimpleNamespace(logits=logits),
                                          inputs, prompt_len=2, completion_token_count=2)
    assert mask.tolist() == [[0, 1, 0]]
    assert token_kl_from_logprobs(probs, probs.detach(), mask)[1].item() == 0
    loss, ratio, fraction = grpo_token_loss(probs, probs.detach(), mask, advantages[1])
    assert (loss.item(), ratio.item(), fraction.item()) == (-1, 1, 0)
    loss.backward()
    assert logits.grad.abs().sum(dim=-1).bool().tolist() == [[False, True, False, False]]


def test_blank_key_skips_all_run_initializers(monkeypatch):
    import builtins

    from evaluation import audio_models as evaluate_audio_models
    from evaluation import baselines as evaluate_baselines
    from evaluation import checkpoints as evaluate_checkpoints
    from training.grpo import train as train_grpo

    monkeypatch.setenv("WANDB_API_KEY", "  ")
    original_import = builtins.__import__
    attempted = []

    def record_import(name, *args, **kwargs):
        if name == "wandb":
            attempted.append(name)
            raise ImportError(name)
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", record_import)
    args = SimpleNamespace(wandb=True)
    assert train_grpo.init_wandb({"wandb": {"enabled": True}}) is None
    assert evaluate_audio_models.wandb_init_for_model(args, {}) is None
    assert evaluate_baselines.init_wandb(args, []) is None
    assert evaluate_checkpoints.init_wandb_run(args) is None
    assert attempted == []


def test_bundled_configs_resolve_from_project_root(monkeypatch):
    from pathlib import Path

    import yaml

    from evaluation import audio_models

    root = Path(__file__).resolve().parents[1]
    monkeypatch.chdir(root)
    for key in ("CODE_DIR", "EVAL_CONFIG", "EVAL_RUN_CONFIG", "MODEL_EVAL_CONFIG"):
        monkeypatch.delenv(key, raising=False)

    config = Path(audio_models.discover_run_config())
    assert config == root / "configs/eval_audio_models_config.json"
    models = audio_models.resolve_runtime_paths(json.loads(config.read_text()))
    grpo = yaml.safe_load((root / "configs/grpo_lumi.yaml").read_text())
    assert Path(models["eval_config"]) == root / grpo["eval"]["config_path"]
    for manifest in (grpo["data"]["train_config"], grpo["eval"]["config_path"]):
        datasets = json.loads(Path(manifest).read_text())
        assert datasets and all("jsonl_path" in row for row in datasets)


def test_training_entry_points():
    import train_grpo
    import train_mtag
    from training.grpo import train as grpo
    from training.mtag import train as mtag

    assert train_mtag.main is mtag.main
    assert train_grpo.main is grpo.main
