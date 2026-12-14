from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from evaluation import checkpoints as evaluate_checkpoints
from shared.prompts import DEFAULT_PROMPTS
from training.grpo import train as train_grpo
from training.grpo.checkpoint import load_training_state, save_checkpoint
from training.mtag import train as training


def test_checkpoint_selection(monkeypatch):
    monkeypatch.delenv("CHECKPOINTS", raising=False)
    assert evaluate_checkpoints.parse_checkpoint_list(None) == []
    monkeypatch.setenv("CHECKPOINTS", "first, second")
    assert evaluate_checkpoints.parse_checkpoint_list(None) == ["first", "second"]
    assert evaluate_checkpoints.parse_checkpoint_list(["base"]) == ["base"]


@pytest.mark.parametrize("enabled", [False, True])
def test_initial_dev_evaluation(monkeypatch, enabled):
    monkeypatch.setattr(training.config, "RUN_TRAIN_GENERATION", False)
    monkeypatch.setattr(training.config, "RUN_SINGLE_SPAN_TRAIN_EVAL", False)
    monkeypatch.setattr(training.config, "RUN_DEVSET_EVAL", True)
    monkeypatch.setattr(training.config, "RUN_INITIAL_EVAL", enabled)
    callbacks = training._build_callbacks(None, [object()], None, None)
    callback = next(c for c in callbacks if isinstance(c, training.JsonlGenerationEvalCallback))
    callback.run_eval = Mock()
    state = SimpleNamespace(is_world_process_zero=False)
    callback.on_train_begin(None, state, None, model=None)
    assert callback.run_eval.call_count == int(enabled)


@pytest.mark.parametrize("mode", DEFAULT_PROMPTS)
def test_grpo_prompt_precedence(monkeypatch, mode):
    prefix = mode.upper()
    monkeypatch.delenv(f"{prefix}_SYSTEM_PROMPT", raising=False)
    monkeypatch.delenv(f"{prefix}_USER_PROMPT", raising=False)
    assert train_grpo.get_sft_prompts(target_mode=mode) == DEFAULT_PROMPTS[mode]

    monkeypatch.setenv(f"{prefix}_SYSTEM_PROMPT", "system from environment")
    monkeypatch.setenv(f"{prefix}_USER_PROMPT", "user from environment")
    overrides = {"sft": {"user_prompt": "user from YAML"}}
    assert train_grpo.get_sft_prompts(overrides, mode) == (
        "system from environment",
        "user from YAML",
    )


def test_grpo_checkpoint_round_trip(tmp_path):
    model = Mock()
    processor = Mock()
    optimizer = torch.optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr=0.1)
    accelerator = Mock(is_main_process=True)
    accelerator.unwrap_model.return_value = model
    save_checkpoint(model, processor, tmp_path, optimizer, {"step": 42}, accelerator)
    model.save_pretrained.assert_called_once_with(tmp_path)
    processor.save_pretrained.assert_called_once_with(tmp_path)
    assert accelerator.wait_for_everyone.call_count == 2

    expected = torch.rand(3)
    optimizer.param_groups[0]["lr"] = 0.2
    assert load_training_state(tmp_path, optimizer) == {"step": 42}
    assert optimizer.param_groups[0]["lr"] == 0.1
    torch.testing.assert_close(torch.rand(3), expected)


def test_grpo_worker_waits_without_writing(tmp_path):
    accelerator = Mock(is_main_process=False)
    save_checkpoint(Mock(), Mock(), tmp_path / "checkpoint", accelerator=accelerator)
    assert accelerator.wait_for_everyone.call_count == 2
    accelerator.unwrap_model.assert_not_called()
    assert not (tmp_path / "checkpoint").exists()


def test_grpo_cache_follows_job_and_rank(monkeypatch, tmp_path):
    monkeypatch.setattr(train_grpo, "get_rank", lambda: 3)
    monkeypatch.delenv("LUMI_PER_RANK_CACHE", raising=False)
    assert train_grpo.rank_cache_dir(tmp_path, per_rank=False) == tmp_path
    assert train_grpo.rank_cache_dir(tmp_path, per_rank=True) == tmp_path / "rank_003"
    monkeypatch.setenv("LUMI_PER_RANK_CACHE", "false")
    assert train_grpo.rank_cache_dir(tmp_path, per_rank=True) == tmp_path


def test_grpo_batch_overrides(tmp_path, monkeypatch):
    from training.grpo.runtime import _JOB_OVERRIDES, load_yaml_config

    for key in _JOB_OVERRIDES:
        monkeypatch.delenv(key, raising=False)
    path = tmp_path / "job.yaml"
    path.write_text("training:\n  num_epochs: 2\nwandb:\n  project: original\n")
    monkeypatch.setenv("WANDB_API_KEY", "test-key")
    monkeypatch.setenv("WANDB_PROJECT", " ")
    assert load_yaml_config(path) == {"training": {"num_epochs": 2}, "wandb": {"project": "original"}}

    monkeypatch.setenv("GRPO_LEARNING_RATE", "5e-7")
    monkeypatch.setenv("GRPO_NUM_EPOCHS", "3")
    monkeypatch.setenv("WANDB_PROJECT", "audio")
    monkeypatch.setenv("WANDB_RUN_NAME", "test")
    assert load_yaml_config(path) == {
        "training": {"num_epochs": 3, "learning_rate": 5e-7},
        "wandb": {"project": "audio", "run_name": "test"},
    }
    monkeypatch.setenv("GRPO_NUM_EPOCHS", "invalid")
    with pytest.raises(ValueError, match="GRPO_NUM_EPOCHS"):
        load_yaml_config(path)
