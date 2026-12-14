"""Save GRPO adapters and restore optimizer, progress, and random generator state."""

import random
from pathlib import Path

import numpy as np
import torch


def capture_rng_state():
    state = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["torch_cuda"] = torch.cuda.get_rng_state_all()
    return state


def restore_rng_state(state):
    if not state:
        return
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch_cpu"])
    if torch.cuda.is_available() and state.get("torch_cuda") is not None:
        torch.cuda.set_rng_state_all(state["torch_cuda"])


def save_checkpoint(
    model,
    processor,
    save_dir,
    optimizer=None,
    training_state=None,
    accelerator=None,
):
    save_dir = Path(save_dir)

    if accelerator is not None:
        accelerator.wait_for_everyone()

    if accelerator is None or accelerator.is_main_process:
        model_to_save = accelerator.unwrap_model(model) if accelerator is not None else model
        save_dir.mkdir(parents=True, exist_ok=True)
        model_to_save.save_pretrained(save_dir)
        processor.save_pretrained(save_dir)
        if optimizer is not None and training_state is not None:
            torch.save(
                {
                    "optimizer_state": optimizer.state_dict(),
                    "training_state": dict(training_state),
                    "rng_state": capture_rng_state(),
                },
                save_dir / "training_state.pt",
            )
        print(f"Saved checkpoint to {save_dir}")

    if accelerator is not None:
        accelerator.wait_for_everyone()


def load_training_state(checkpoint_dir, optimizer):
    state_path = Path(checkpoint_dir) / "training_state.pt"
    if not state_path.exists():
        raise FileNotFoundError(f"Resume checkpoint is missing training_state.pt: {checkpoint_dir}")
    try:
        payload = torch.load(
            state_path,
            map_location="cpu",
            weights_only=False,
        )
    except TypeError:
        payload = torch.load(state_path, map_location="cpu")

    optimizer.load_state_dict(payload["optimizer_state"])
    restore_rng_state(payload.get("rng_state"))
    return dict(payload["training_state"])
