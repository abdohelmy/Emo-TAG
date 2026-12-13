"""Build the timestamp vocabulary and keep annotations on the same time grid."""

import math
import re


def make_timestamp_tokens(max_time=30.0, step=0.25):
    return [f"<|{i * step:.2f}|>" for i in range(int(max_time / step) + 1)]


def round_timestamp_half_up(timestamp, step):
    """Round a non-negative timestamp to the nearest bin, with ties upward."""
    if step <= 0.0:
        raise ValueError(f"Timestamp step must be positive, got {step}.")

    return math.floor((timestamp / step) + 0.5) * step


def quantize_timestamps(text, max_time=30.0, step=0.25):
    return shift_timestamp_tokens(text, 0.0, max_time=max_time, step=step)


def shift_timestamp_tokens(text, shift_sec, max_time=30.0, step=0.25):
    if not text:
        return text

    def repl(m):
        t = float(m.group(1))
        t = t + shift_sec
        t = max(0.0, min(t, max_time))
        q = round_timestamp_half_up(t, step)
        q = max(0.0, min(q, max_time))
        return f"<|{q:.2f}|>"

    return re.sub(r"<\|(\d+(?:\.\d+)?)\|>", repl, text)
