"""Combine annotated speech clips into overlapping or sequential WAVs and a training JSONL."""

import argparse
import hashlib
import json
import math
import os
import random
import re
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import soundfile as sf

from preprocessing.common.io import iter_records, write_wav
from preprocessing.multispan.audio import compose, resolve_audio_path, sample_overlaps
from preprocessing.multispan.records import (
    EMOV_DB_DATASET_NAMES,
    attach_speaker_names,
    extract_emotion,
    group_records,
    load_speaker_name_map,
)
from preprocessing.multispan.sampling import choose_sources
from preprocessing.multispan.silence import (
    load_real_silence_pools,
    sample_random_noise_or_silence_gaps,
    sample_real_silence_gaps,
)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument("--input", type=Path, required=True, help="Single-utterance JSONL or JSON")
    parser.add_argument("--output", type=Path, required=True, help="Generated JSONL")
    parser.add_argument("--audio-root", type=Path, help="Base directory for relative source paths")
    parser.add_argument(
        "--audio-dir", type=Path, help="Write WAVs here instead of <output_stem>_audio"
    )
    parser.add_argument("--absolute-paths", action="store_true")
    parser.add_argument("--split", type=str.lower, help="Select one input split, e.g. train")
    parser.add_argument("--datasets", nargs="+", help="Select datasets by name")
    parser.add_argument(
        "--mode",
        choices=["overlap", "concat"],
        default="overlap",
        help="Mix speech or insert pauses",
    )
    parser.add_argument(
        "--sample-rate", type=int, default=16000, help="Output Hz, or 0 for the first clip's rate"
    )
    parser.add_argument(
        "--max-duration", type=float, default=30, help="Maximum output seconds, or 0 for no limit"
    )
    parser.add_argument(
        "--min-duration", type=float, default=2.5, help="Minimum source seconds in overlap mode"
    )
    parser.add_argument(
        "--overlap",
        nargs=2,
        type=float,
        default=(0.5, 1.5),
        metavar=("MIN", "MAX"),
        help="Overlap range in seconds",
    )
    parser.add_argument("--seed", type=int, default=42, help="Sampling seed")
    parser.add_argument(
        "--lengths", nargs="+", type=int, default=[2, 3], help="Numbers of utterances per example"
    )
    parser.add_argument(
        "--weights",
        nargs="+",
        type=float,
        help="Length weights, 0.6 0.4 for default lengths, uniform otherwise",
    )
    parser.add_argument(
        "--count",
        type=int,
        help="Target per dataset and split, allowing reuse across examples. By default use each clip at most once",
    )
    parser.add_argument(
        "--allow-repeat",
        action="store_true",
        help="Allow repeated clips within an example with --count",
    )
    parser.add_argument(
        "--max-tries", type=int, default=200, help="Consecutive attempts before stopping a group"
    )
    order = parser.add_mutually_exclusive_group()
    order.add_argument(
        "--order",
        action="append",
        nargs="+",
        type=str.lower,
        help="Allowed emotion sequence. Repeat to add sequences, '*' matches any label",
    )
    order.add_argument(
        "--transition",
        action="append",
        nargs=2,
        type=str.lower,
        help="Allowed adjacent emotions. Repeat for more pairs",
    )
    parser.add_argument(
        "--speaker-metadata",
        type=Path,
        help="JSONL with speaker_name, e.g. MELD tone debug records",
    )
    parser.add_argument("--overwrite-speaker-names", action="store_true")
    parser.add_argument(
        "--keep-speaker-tags", action="store_true", help="Keep each clip's original speaker number"
    )
    parser.add_argument(
        "--iemocap-speaker-scope",
        choices=["sex", "session", "dialogue"],
        default="sex",
        help="Which IEMOCAP utterances share a speaker tag",
    )
    parser.add_argument(
        "--target-format",
        choices=["original", "structured"],
        default="original",
        help="Shift original targets or rebuild the fields",
    )
    parser.add_argument("--include-alternative-target", action="store_true")
    gaps = parser.add_argument_group("Sequential speech")
    gaps.add_argument(
        "--gap",
        nargs=2,
        type=float,
        default=(0.4, 1.5),
        metavar=("MIN", "MAX"),
        help="Pause range in seconds",
    )
    gaps.add_argument(
        "--gap-source",
        choices=["auto", "real", "synthetic"],
        default="auto",
        help="Auto uses synthetic gaps for EmoV-DB and verified recordings elsewhere",
    )
    gaps.add_argument(
        "--silence-debug",
        type=Path,
        action="append",
        default=[],
        help="Cleaning JSONL with classified silence intervals. Repeat for multiple logs",
    )
    gaps.add_argument(
        "--silence-root", type=Path, help="Base directory for paths in the cleaning JSONL"
    )
    gaps.add_argument(
        "--single-gap-only", action="store_true", help="Require a single verified crop for each gap"
    )
    gaps.add_argument(
        "--noise-probability",
        type=float,
        default=0.5,
        help="Fraction of synthetic gaps with low-level noise",
    )
    gaps.add_argument(
        "--noise-dbfs",
        nargs=2,
        type=float,
        default=(-55, -40),
        help="RMS range for synthetic noise",
    )
    args = parser.parse_args(argv)
    if args.output.resolve() in {
        p.resolve() for p in (args.input, args.speaker_metadata, *args.silence_debug) if p
    }:
        parser.error("Choose an output path distinct from all inputs")
    if args.audio_dir is None:
        args.audio_dir = args.output.with_name(args.output.stem + "_audio")
    if min(args.lengths) < 1 or args.max_tries < 1 or (args.count is not None and args.count < 1):
        parser.error("Lengths, count and max tries must be positive")
    if args.allow_repeat and not args.count:
        parser.error("--allow-repeat requires --count")
    if args.weights is None:
        args.weights = [0.6, 0.4] if args.lengths == [2, 3] else [1.0] * len(args.lengths)
    if len(args.weights) != len(args.lengths) or any(
        w < 0 or not math.isfinite(w) for w in args.weights
    ):
        parser.error("Provide one non-negative weight per length")
    allowed_lengths = {len(order) for order in args.order} if args.order else set(args.lengths)
    choices = [(k, w) for k, w in zip(args.lengths, args.weights) if k in allowed_lengths and w > 0]
    if not choices:
        parser.error("No requested length with a positive weight matches the sampling settings")
    args.lengths, args.weights = zip(*choices)
    if args.sample_rate < 0 or not all(
        math.isfinite(x) and x >= 0 for x in (args.min_duration, args.max_duration)
    ):
        parser.error("Durations and sample rate must be non-negative")
    for low, high in (args.overlap, args.gap):
        if not (0 <= low <= high < math.inf):
            parser.error("Use a non-negative, increasing overlap or gap range")
    if not (
        0 <= args.noise_probability <= 1
        and -math.inf < args.noise_dbfs[0] <= args.noise_dbfs[1] <= 0
    ):
        parser.error("Check noise probability and dBFS limits")
    return args


def prepare_sources(records, args):
    for record in records:
        try:
            if not isinstance(record.get("target_text"), str) or not record["target_text"].strip():
                raise ValueError("Missing target_text")
            if not record.get("audio_path"):
                raise ValueError("Missing audio_path")
            path = resolve_audio_path(record["audio_path"], args.input.parent, args.audio_root)
            info = sf.info(path)
        except (ValueError, KeyError, OSError, RuntimeError) as exc:
            print(f"Skipping {record.get('id')}: {exc}", file=sys.stderr)
            continue
        if args.mode == "overlap" and info.duration < max(args.min_duration, args.overlap[0]):
            continue
        yield {**record, "_path": path, "_sr": info.samplerate, "_duration": info.duration}


def needs_recorded_gaps(dataset, args):
    return args.mode == "concat" and (
        args.gap_source == "real"
        or (args.gap_source == "auto" and dataset.upper() not in EMOV_DB_DATASET_NAMES)
    )


def make_example(sources, rng, args, pool):
    sr = args.sample_rate or sources[0]["_sr"]
    durations = [row["_duration"] for row in sources]
    gaps, gap_secs, metadata, overlaps = [], [], [], []
    count = len(sources) - 1
    if args.mode == "overlap":
        overlaps = sample_overlaps(rng, durations, args.overlap)
    elif pool is not None:
        gaps, gap_secs, metadata = sample_real_silence_gaps(
            rng, pool, count, args.gap, sr, allow_two_parts=not args.single_gap_only
        )
    else:
        gaps, gap_secs, metadata = sample_random_noise_or_silence_gaps(
            rng, count, args.gap, sr, args.noise_probability, args.noise_dbfs
        )

    if args.max_duration and sum(durations) + sum(gap_secs) - sum(overlaps) > args.max_duration:
        return None
    waveform, target, alternative = compose(
        sources,
        sr,
        overlaps,
        gaps,
        speaker_scope=args.iemocap_speaker_scope,
        renumber=not args.keep_speaker_tags,
        structured=args.target_format == "structured",
        alternative=args.include_alternative_target,
    )
    duration = len(waveform) / sr
    if args.max_duration and duration > args.max_duration:
        return None
    row = {
        "target_text": target,
        "composition_mode": args.mode,
        "duration_sec": round(duration, 4),
        "source_ids": [str(s.get("id", "")) for s in sources],
        "source_emotions": [extract_emotion(s) for s in sources],
    }
    if alternative:
        row["alternative_original_timeline_target"] = alternative
    prefix = "overlap" if args.mode == "overlap" else "concat_gap"
    times = overlaps if args.mode == "overlap" else gap_secs
    row[f"{prefix}_secs"] = [round(t, 4) for t in times]
    row[f"{prefix}_sec_mean"] = round(sum(times) / count, 4) if count else 0.0
    if args.mode == "concat":
        row["concat_gap_sources"] = metadata
    return row, waveform, sr


def examples(records, rng, args, pool):
    remaining = list(prepare_sources(records, args))
    made = attempts = 0
    last_error = "No feasible sample under the duration or emotion constraints"
    while len(remaining) >= min(args.lengths) or (args.allow_repeat and remaining):
        if args.count and made >= args.count:
            break
        if attempts >= args.max_tries:
            print(f"Stopped after {attempts} attempts. {last_error}", file=sys.stderr)
            break
        attempts += 1
        sources = choose_sources(
            rng,
            remaining,
            args.lengths,
            args.weights,
            bool(args.count),
            args.allow_repeat,
            args.order,
            args.transition,
        )
        if not sources:
            continue
        try:
            result = make_example(sources, rng, args, pool)
        except (RuntimeError, ValueError, OSError) as exc:
            last_error = str(exc)
            continue
        if result is None:
            continue
        yield result
        attempts = 0
        made += 1
        if not args.count:
            selected = {id(src) for src in sources}
            remaining = [row for row in remaining if id(row) not in selected]


def safe_name(label):
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", label).strip("_.") or "unknown"


def main(argv=None):
    args = parse_args(argv)
    rng = random.Random(args.seed)
    records = list(iter_records(args.input))
    if args.speaker_metadata:
        names = load_speaker_name_map(args.speaker_metadata)
        updated = attach_speaker_names(records, names, args.overwrite_speaker_names)
        print(f"Matched {updated} speaker names")
    groups = group_records(records, args.split, args.datasets)
    if len({split for _, split in groups}) > 1:
        raise ValueError(
            "Input contains multiple splits. Pass --split to create a separate manifest for each."
        )
    pools = {}
    real = [ds for ds, _ in groups if needs_recorded_gaps(ds, args)]
    if real:
        if not args.silence_debug:
            raise ValueError("Provide --silence-debug or use --gap-source synthetic")
        pools = load_real_silence_pools(
            args.silence_debug,
            datasets=real,
            audio_root=args.silence_root,
            min_duration_sec=args.gap[0] if args.single_gap_only else 0.1,
        )
        for dataset, split in groups:
            if dataset in real and not pools.get((dataset, split)):
                raise ValueError(
                    f"No recorded silence found for {dataset}/{split} in {args.silence_debug}"
                )

    args.output.parent.mkdir(exist_ok=True, parents=True)
    total = 0
    with TemporaryDirectory(dir=args.output.parent) as tmp:
        manifest = Path(tmp) / "records.jsonl"
        with manifest.open("w", encoding="utf-8") as file:
            for (dataset, split), rows in sorted(groups.items()):
                pool = pools.get((dataset, split)) if dataset in real else None
                before = total
                for row, waveform, sr in examples(rows, rng, args, pool):
                    names = row["source_ids"]
                    digest = hashlib.md5(
                        "|".join(names).encode(), usedforsecurity=False
                    ).hexdigest()[:10]
                    ds, partition = safe_name(dataset), safe_name(split)
                    key = f"{ds}_{partition}_{args.mode}_{total:06d}_k{len(names)}_{digest}"
                    path = args.audio_dir / ds / partition / f"{key}.wav"
                    write_wav(path, waveform, sr)
                    relative = os.path.relpath(path, args.output.parent)
                    row.update(
                        id=key,
                        dataset=dataset,
                        split=split,
                        audio_path=str(path.resolve()) if args.absolute_paths else relative,
                    )
                    file.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
                    total += 1
                print(
                    f"{dataset}/{split} generated {total - before} examples from {len(rows)} rows"
                )
        if not total:
            raise ValueError(
                "No examples generated. Check source audio, durations and sampling constraints."
            )
        manifest.replace(args.output)
    print(f"Wrote {total} examples to {args.output} (seed {args.seed})")


if __name__ == "__main__":
    main()
