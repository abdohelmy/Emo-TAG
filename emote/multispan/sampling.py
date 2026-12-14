"""Sample utterances with optional emotion orders or allowed transitions."""

from __future__ import annotations

import random
from collections import defaultdict
from collections.abc import Sequence
from typing import Any

from .records import extract_emotion


def choose_concat_length_for_remaining(
    rng: random.Random,
    length_choices: Sequence[int],
    length_weights: Sequence[float] | None,
    remaining_count: int,
) -> int | None:
    """Choose a length without creating an avoidable unusable remainder.

    Example with choices [2, 3, 4]: when five records remain, length four is
    excluded because it would strand one record; length two or three is allowed.
    """
    min_len = min(length_choices)
    feasible_indices = [
        i
        for i, k in enumerate(length_choices)
        if k <= remaining_count and (remaining_count - k == 0 or remaining_count - k >= min_len)
    ]
    if not feasible_indices:
        feasible_indices = [i for i, k in enumerate(length_choices) if k <= remaining_count]
    if not feasible_indices:
        return None

    choices = [length_choices[i] for i in feasible_indices]
    weights = None if length_weights is None else [length_weights[i] for i in feasible_indices]
    return rng.choices(choices, weights=weights, k=1)[0]


def build_emotion_index(records: Sequence[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    out: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        out[extract_emotion(rec)].append(rec)
    return out


def sample_one(
    rng: random.Random,
    pool: Sequence[dict[str, Any]],
    used_ids: set,
    allow_repeat_within_concat: bool,
) -> dict[str, Any] | None:
    if not pool:
        return None

    if allow_repeat_within_concat:
        return rng.choice(pool)

    available = [r for r in pool if str(r.get("id", id(r))) not in used_ids]
    if not available:
        return None
    return rng.choice(available)


def choose_random_records(
    rng: random.Random,
    records: Sequence[dict[str, Any]],
    k: int,
    allow_repeat_within_concat: bool,
) -> list[dict[str, Any]] | None:
    if allow_repeat_within_concat:
        return [rng.choice(records) for _ in range(k)]

    if len(records) < k:
        return None
    return rng.sample(records, k)


def order_is_feasible(
    order: Sequence[str],
    by_emotion: dict[str, list[dict[str, Any]]],
    allow_repeat_within_concat: bool,
) -> bool:
    if allow_repeat_within_concat:
        return all(e == "*" or len(by_emotion.get(e, [])) > 0 for e in order)

    needed: dict[str, int] = defaultdict(int)
    for e in order:
        if e != "*":
            needed[e] += 1

    for e, c in needed.items():
        if len(by_emotion.get(e, [])) < c:
            return False

    total_records = sum(len(v) for v in by_emotion.values())
    return total_records >= len(order)


def choose_allowed_order_records(
    rng: random.Random,
    by_emotion: dict[str, list[dict[str, Any]]],
    all_records: Sequence[dict[str, Any]],
    k: int,
    allowed_orders: Sequence[Sequence[str]],
    allow_repeat_within_concat: bool,
) -> list[dict[str, Any]] | None:
    candidates = [
        list(order)
        for order in allowed_orders
        if len(order) == k and order_is_feasible(order, by_emotion, allow_repeat_within_concat)
    ]
    if not candidates:
        return None

    order = rng.choice(candidates)
    chosen: list[dict[str, Any]] = []
    used_ids: set = set()

    for emo in order:
        pool = all_records if emo == "*" else by_emotion.get(emo, [])
        rec = sample_one(rng, pool, used_ids, allow_repeat_within_concat)
        if rec is None:
            return None
        chosen.append(rec)
        used_ids.add(str(rec.get("id", id(rec))))

    return chosen


def transition_allowed(prev_emo: str, next_emo: str, pairs: Sequence[tuple[str, str]]) -> bool:
    for a, b in pairs:
        if (a == "*" or a == prev_emo) and (b == "*" or b == next_emo):
            return True
    return False


def choose_transition_records(
    rng: random.Random,
    by_emotion: dict[str, list[dict[str, Any]]],
    all_records: Sequence[dict[str, Any]],
    k: int,
    transition_pairs: Sequence[tuple[str, str]],
    allow_repeat_within_concat: bool,
) -> list[dict[str, Any]] | None:
    if not all_records:
        return None

    used_ids: set = set()
    first = sample_one(rng, all_records, used_ids, allow_repeat_within_concat)
    if first is None:
        return None

    chosen = [first]
    used_ids.add(str(first.get("id", id(first))))
    prev_emo = extract_emotion(first)

    for _ in range(1, k):
        possible_emotions = [
            emo
            for emo, pool in by_emotion.items()
            if pool and transition_allowed(prev_emo, emo, transition_pairs)
        ]
        rng.shuffle(possible_emotions)

        rec = None
        for emo in possible_emotions:
            rec = sample_one(rng, by_emotion[emo], used_ids, allow_repeat_within_concat)
            if rec is not None:
                break

        if rec is None:
            return None

        chosen.append(rec)
        used_ids.add(str(rec.get("id", id(rec))))
        prev_emo = extract_emotion(rec)

    return chosen


def choose_sources(
    rng, records, lengths, weights, fixed_count=False, repeat=False, orders=None, transitions=None
):
    if fixed_count:
        k = rng.choices(lengths, weights=weights, k=1)[0]
    else:
        k = choose_concat_length_for_remaining(rng, lengths, weights, len(records))
        if k is None:
            return None
    if orders:
        return choose_allowed_order_records(
            rng, build_emotion_index(records), records, k, orders, repeat
        )
    if transitions:
        return choose_transition_records(
            rng, build_emotion_index(records), records, k, transitions, repeat
        )
    return choose_random_records(rng, records, k, repeat)
