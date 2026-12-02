"""Optional experiment tracking shared by training and evaluation."""
import os


def wandb_enabled():
    return bool(os.environ.get("WANDB_API_KEY", "").strip()) and os.getenv("WANDB_MODE", "").strip().lower() != "disabled"
