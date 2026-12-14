"""Coordinate evaluation and generation across training processes."""

import os

import torch


def is_distributed():
    return torch.distributed.is_available() and torch.distributed.is_initialized()


def distributed_barrier():
    if is_distributed():
        torch.distributed.barrier()


def get_distributed_rank():
    if is_distributed():
        return torch.distributed.get_rank()
    return int(os.environ.get("RANK", "0"))


def get_distributed_world_size():
    if is_distributed():
        return torch.distributed.get_world_size()
    return int(os.environ.get("WORLD_SIZE", "1"))


def gather_object_from_all_ranks(obj):
    if not is_distributed():
        return [obj]
    gathered = [None for _ in range(torch.distributed.get_world_size())]
    torch.distributed.all_gather_object(gathered, obj)
    return gathered


def unwrap_model_for_generation(model):
    # DDP/FSDP wrappers do not always expose .generate directly.
    return model.module if hasattr(model, "module") else model


def get_model_device(model):
    try:
        return next(model.parameters()).device
    except StopIteration:
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def clear_gpu_cache():
    """Release cached GPU memory between eval generation calls.

    On ROCm, PyTorch still exposes this through torch.cuda.*.
    This does not reduce model memory, but it can reduce fragmentation after generation.
    """
    if torch.cuda.is_available():
        try:
            torch.cuda.empty_cache()
        except Exception as e:
            print(f"[WARN] torch.cuda.empty_cache() failed: {repr(e)}")
