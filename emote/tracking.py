"""Optional experiment tracking shared by training and evaluation."""

import os


def wandb_enabled():
    key = os.getenv("WANDB_API_KEY", "").strip()
    mode = os.getenv("WANDB_MODE", "").strip().lower()
    return bool(key) and mode != "disabled"
