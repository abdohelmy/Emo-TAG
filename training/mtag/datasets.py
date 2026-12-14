"""Load JSONL datasets and manage the single-span training curriculum."""

import json
import re
from collections import defaultdict
from pathlib import Path

from torch.utils.data import Dataset

from .annotations import (
    extract_emotions_from_text,
    extract_timestamp_spans,
    get_gold_emotion,
    get_gold_emotions,
    get_gold_spans,
    get_target_text,
    keep_eval_sample,
    keep_sample,
    normalize_emotions_in_text,
    prepare_target_text,
)
from .audio import (
    add_random_start_end_padding,
    extract_audio,
    load_audio,
    resolve_media_path,
)
from .config import (
    AUDIO_PATH_MODE,
    AUDIO_PATH_MODE_ALIASES,
    CACHE_AUDIO_DIR,
    CACHE_EVAL_AUDIO_DIR,
    NOISE_STD,
    PAD_MAX_SECONDS,
    PAD_MIN_SECONDS,
    PAD_MODES,
    SKIP_BAD_EVAL_SAMPLES,
    STRICT_EVAL_CONFIG,
    TARGET_MODE,
    TIMESTAMP_STEP,
    TIMESTAMP_TARGET_MODES,
)


class AudioJsonlDataset(Dataset):
    def __init__(
        self,
        config_path,
        sr=16000,
        max_seconds=30.0,
        cache_dir=CACHE_AUDIO_DIR,
        augment_edge_audio=False,
        single_span_dataset_warmup_epochs=0.0,
    ):
        self.sr = sr
        self.max_seconds = max_seconds
        self.cache_dir = Path(cache_dir)
        self.augment_edge_audio = augment_edge_audio
        self.single_span_dataset_warmup_epochs = max(
            0.0,
            float(single_span_dataset_warmup_epochs),
        )
        self.current_epoch = 0.0
        self.samples = []

        with open(config_path, "r", encoding="utf-8") as f:
            dataset_configs = json.load(f)

        for cfg in dataset_configs:
            name = cfg["name"]
            skipped = defaultdict(int)
            loaded_before = len(self.samples)
            jsonl_path = Path(cfg["jsonl_path"])
            audio_root = Path(cfg["audio_root"]) if cfg.get("audio_root") else jsonl_path.parent
            video_root = Path(cfg["video_root"]) if cfg.get("video_root") else jsonl_path.parent
            audio_path_mode = cfg.get("audio_path_mode", AUDIO_PATH_MODE)
            audio_path_mode = AUDIO_PATH_MODE_ALIASES.get(
                str(audio_path_mode).strip().lower(),
                str(audio_path_mode).strip().lower(),
            )
            if audio_path_mode not in {"json_audio_path", "original_audio_path"}:
                raise ValueError(
                    f"Invalid audio_path_mode={audio_path_mode!r} for training dataset {name!r}."
                )

            with jsonl_path.open("r", encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue

                    r = json.loads(line)

                    if not keep_sample(r):
                        skipped["invalid_or_filtered_emotion"] += 1
                        continue

                    target = get_target_text(r)

                    if not target:
                        skipped["missing_target"] += 1
                        continue

                    target = prepare_target_text(
                        target,
                        max_time=max_seconds,
                        step=TIMESTAMP_STEP,
                    )

                    if not target:
                        skipped["target_conversion_failed"] += 1
                        continue

                    target_emotions = extract_emotions_from_text(target)
                    if not target_emotions:
                        skipped["missing_converted_emotion"] += 1
                        continue

                    # The dataset curriculum is based on the number of gold
                    # timestamp spans. This directly supports one-, two-, three-,
                    # and four-span concatenated examples.
                    num_spans = len(extract_timestamp_spans(target))
                    if TARGET_MODE in TIMESTAMP_TARGET_MODES:
                        if num_spans <= 0 or num_spans != len(target_emotions):
                            skipped["timestamp_emotion_count_mismatch"] += 1
                            continue
                    else:
                        num_spans = len(target_emotions)

                    media_path, media_type = resolve_media_path(
                        record=r,
                        audio_root=audio_root,
                        video_root=video_root,
                        audio_path_mode=audio_path_mode,
                    )

                    if media_path is None:
                        skipped["missing_media"] += 1
                        continue

                    self.samples.append({
                        "id": r.get("id", media_path.stem),
                        "dataset": r.get("dataset", name),
                        "cache_namespace": name,
                        "media_path": str(media_path),
                        "media_type": media_type,
                        "final_target_text": target,
                        "num_spans": int(num_spans),
                    })

            print(
                f"[{name}] Loaded {len(self.samples) - loaded_before} training samples; "
                f"skipped={dict(skipped)}; audio_path_mode={audio_path_mode}"
            )

        self.single_span_indices = [
            i for i, s in enumerate(self.samples)
            if int(s.get("num_spans", 0)) == 1
        ]

        span_hist = defaultdict(int)
        for s in self.samples:
            span_hist[int(s.get("num_spans", 0))] += 1

        print(f"Loaded {len(self.samples)} training samples.")
        print(f"Training span-count histogram: {dict(sorted(span_hist.items()))}")
        print(
            "Single-span dataset warmup: "
            f"epochs={self.single_span_dataset_warmup_epochs}, "
            f"single_span_samples={len(self.single_span_indices)}, "
            f"full_mixture_samples={len(self.samples)}"
        )
        if (
            self.single_span_dataset_warmup_epochs > 0.0
            and not self.single_span_indices
        ):
            print(
                "[WARN] SINGLE_SPAN_DATASET_WARMUP_EPOCHS > 0, but "
                "no single-span training samples were found. Dataset "
                "warmup will fall back to the full mixture."
            )
        for sample in self.samples[:3]:
            print(
                f"[train-path-check] dataset={sample['dataset']} id={sample['id']} "
                f"media={sample['media_path']}"
            )

    def set_epoch(self, epoch):
        try:
            self.current_epoch = float(epoch) if epoch is not None else 0.0
        except Exception:
            self.current_epoch = 0.0

    def using_single_span_dataset_warmup(self):
        return (
            self.single_span_dataset_warmup_epochs > 0.0
            and self.current_epoch < self.single_span_dataset_warmup_epochs
            and len(self.single_span_indices) > 0
        )

    def _resolve_sample_index(self, idx):
        if self.using_single_span_dataset_warmup():
            return self.single_span_indices[idx % len(self.single_span_indices)]
        return idx

    def __len__(self):
        return len(self.samples)

    def _get_audio_path(self, sample):
        path = Path(sample["media_path"])

        if sample["media_type"] == "audio":
            return path

        safe_id = str(sample["id"]).replace("/", "_")
        wav_path = self.cache_dir / sample["cache_namespace"] / f"{safe_id}.wav"
        return extract_audio(path, wav_path, sr=self.sr)

    def __getitem__(self, idx):
        sample = self.samples[self._resolve_sample_index(idx)]
        audio_path = self._get_audio_path(sample)

        audio = load_audio(
            audio_path,
            sr=self.sr,
            max_seconds=self.max_seconds,
        )

        final_target_text = sample["final_target_text"]

        if self.augment_edge_audio:
            audio, final_target_text = add_random_start_end_padding(
                audio=audio,
                final_target_text=final_target_text,
                sr=self.sr,
                max_seconds=self.max_seconds,
                pad_min=PAD_MIN_SECONDS,
                pad_max=PAD_MAX_SECONDS,
                pad_modes=PAD_MODES,
                noise_std=NOISE_STD,
            )

        return {
            "audio": audio,
            "final_target_text": final_target_text,
            "num_spans": sample.get("num_spans", 1),
        }


class SingleSpanTrainEvalDataset(Dataset):
    """Eval-style view over single-span training samples.

    This is used only for periodic generation monitoring on the training set.
    It intentionally does not apply random edge augmentation, so predictions are
    saved against the stable, unshifted gold target text just like devset eval.
    """

    def __init__(
        self,
        train_dataset,
        name="single-span-train",
        max_samples=None,
    ):
        self.train_dataset = train_dataset
        self.name = name

        indices = list(getattr(train_dataset, "single_span_indices", []))
        if max_samples is not None:
            indices = indices[:max_samples]

        self.indices = indices

        print(
            f"[{self.name}] Loaded {len(self.indices)} single-span training samples "
            f"for periodic generation eval."
        )

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        source_idx = self.indices[idx]
        sample = self.train_dataset.samples[source_idx]
        audio_path = self.train_dataset._get_audio_path(sample)

        audio = load_audio(
            audio_path,
            sr=self.train_dataset.sr,
            max_seconds=self.train_dataset.max_seconds,
        )

        gold_text = sample["final_target_text"]
        record_for_gold = {"final_target_text": gold_text}

        return {
            "index": idx,
            "source_train_index": source_idx,
            "id": sample.get("id", Path(sample["media_path"]).stem),
            "dataset": sample.get("dataset", self.name),
            "dataset_name": self.name,
            "media_path": sample.get("media_path"),
            "media_type": sample.get("media_type"),
            "gold_text": gold_text,
            "gold_emotions": get_gold_emotions(record_for_gold),
            "gold_emotion": get_gold_emotion(record_for_gold),
            "gold_spans": get_gold_spans(record_for_gold),
            "num_spans": sample.get("num_spans", 1),
            "audio": audio,
        }


def safe_name_for_file(name):
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(name)).strip("_") or "dataset"


def warn_or_raise(message, strict=False):
    if strict:
        raise RuntimeError(message)
    print(f"[WARN] {message}")


def is_fatal_eval_exception(exc):
    msg = str(exc).lower()
    fatal_terms = [
        "out of memory",
        "hip out of memory",
        "cuda out of memory",
        "nccl",
        "rccl",
        "collective",
        "distributed",
    ]
    return any(term in msg for term in fatal_terms)


class AudioJsonlEvalDataset(Dataset):
    def __init__(
        self,
        name,
        jsonl_path,
        audio_root=None,
        video_root=None,
        sr=16000,
        max_seconds=30.0,
        cache_dir=CACHE_EVAL_AUDIO_DIR,
        max_samples=None,
        strict_config=STRICT_EVAL_CONFIG,
        skip_bad_samples=SKIP_BAD_EVAL_SAMPLES,
        audio_path_mode=AUDIO_PATH_MODE,
        pair_group=None,
    ):
        self.name = name
        self.jsonl_path = Path(jsonl_path)
        self.audio_root = Path(audio_root) if audio_root else self.jsonl_path.parent
        self.video_root = Path(video_root) if video_root else self.jsonl_path.parent
        self.sr = sr
        self.max_seconds = max_seconds
        self.cache_dir = Path(cache_dir)
        self.pair_group = pair_group
        self.audio_path_mode = AUDIO_PATH_MODE_ALIASES.get(
            str(audio_path_mode).strip().lower(),
            str(audio_path_mode).strip().lower(),
        )
        if self.audio_path_mode not in {"json_audio_path", "original_audio_path"}:
            raise ValueError(
                f"Invalid audio_path_mode={self.audio_path_mode!r} for eval dataset {name!r}."
            )
        self.samples = []
        self.skip_bad_samples = skip_bad_samples

        skipped = defaultdict(int)
        warned_missing_media = 0
        warned_bad_line = 0

        if not self.jsonl_path.exists():
            warn_or_raise(
                f"[{self.name}] Eval JSONL does not exist: {self.jsonl_path}",
                strict=strict_config,
            )
            return

        with self.jsonl_path.open("r", encoding="utf-8") as f:
            for line_idx, line in enumerate(f, start=1):
                if not line.strip():
                    continue

                try:
                    record = json.loads(line)
                except Exception as e:
                    skipped["bad_json"] += 1
                    if warned_bad_line < 5:
                        print(f"[WARN] [{self.name}] Bad JSON at line {line_idx}: {e}")
                        warned_bad_line += 1
                    if not skip_bad_samples:
                        raise
                    continue

                try:
                    if not keep_eval_sample(record):
                        skipped["invalid_gold"] += 1
                        continue

                    media_path, media_type = resolve_media_path(
                        record=record,
                        audio_root=self.audio_root,
                        video_root=self.video_root,
                        audio_path_mode=self.audio_path_mode,
                    )

                    if media_path is None:
                        skipped["missing_media_field"] += 1
                        continue

                    media_path = Path(media_path)
                    if not media_path.exists():
                        skipped["missing_media_file"] += 1
                        if warned_missing_media < 10:
                            print(f"[WARN] [{self.name}] Missing eval media file: {media_path}")
                            warned_missing_media += 1
                        continue

                    gold_text = get_target_text(record)
                    if not gold_text:
                        skipped["empty_gold_text"] += 1
                        continue

                    prepared_gold_text = prepare_target_text(
                        gold_text,
                        max_time=max_seconds,
                        step=TIMESTAMP_STEP,
                    )

                    # Label-only eval datasets may have no speech or timestamps.
                    # Keep the gold emotion text if target conversion returns an empty string.
                    if prepared_gold_text:
                        gold_text = prepared_gold_text
                    else:
                        gold_text = normalize_emotions_in_text(gold_text).strip()

                    record_for_gold = dict(record)
                    record_for_gold["final_target_text"] = gold_text
                    original_gold_spans = get_gold_spans(record)

                    self.samples.append({
                        "id": record.get("id", media_path.stem),
                        "dataset": record.get("dataset", name),
                        "record": record_for_gold,
                        "media_path": str(media_path),
                        "media_type": media_type,
                        "gold_text": gold_text,
                        "gold_emotions": get_gold_emotions(record_for_gold),
                        "gold_emotion": get_gold_emotion(record_for_gold),
                        "gold_spans": (
                            get_gold_spans(record_for_gold)
                            if TARGET_MODE in TIMESTAMP_TARGET_MODES
                            else original_gold_spans
                        ),
                    })

                    if max_samples is not None and len(self.samples) >= max_samples:
                        break

                except Exception as e:
                    skipped["other_load_error"] += 1
                    print(f"[WARN] [{self.name}] Skipping eval line {line_idx} due to error: {repr(e)}")
                    if not skip_bad_samples:
                        raise
                    continue

        print(f"[{self.name}] Loaded {len(self.samples)} eval samples.")
        if skipped:
            print(f"[{self.name}] Skipped eval samples: {dict(skipped)}")
        for sample in self.samples[:3]:
            print(
                f"[eval-path-check] dataset={self.name} id={sample['id']} "
                f"media={sample['media_path']}"
            )

    def __len__(self):
        return len(self.samples)

    def _get_audio_path(self, sample):
        path = Path(sample["media_path"])

        if sample["media_type"] == "audio":
            return path

        safe_id = str(sample["id"]).replace("/", "_")
        wav_path = self.cache_dir / self.name / f"{safe_id}.wav"
        return extract_audio(path, wav_path, sr=self.sr)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        audio_path = self._get_audio_path(sample)

        audio = load_audio(
            audio_path,
            sr=self.sr,
            max_seconds=self.max_seconds,
        )

        return {
            **sample,
            "audio": audio,
        }


def load_eval_datasets(
    config_path,
    sr=16000,
    max_seconds=30.0,
    cache_dir="./cached_eval_audio",
    max_samples_per_dataset=None,
    strict_config=STRICT_EVAL_CONFIG,
    skip_bad_samples=SKIP_BAD_EVAL_SAMPLES,
):
    config_path = Path(config_path)

    if not config_path.exists():
        warn_or_raise(
            f"Eval config does not exist: {config_path}. Devset evaluation will be skipped.",
            strict=strict_config,
        )
        return []

    with config_path.open("r", encoding="utf-8") as f:
        dataset_configs = json.load(f)

    if not isinstance(dataset_configs, list):
        warn_or_raise(
            f"Eval config must be a list of dataset configs, got {type(dataset_configs).__name__}.",
            strict=strict_config,
        )
        return []

    datasets = []

    for cfg_idx, cfg in enumerate(dataset_configs):
        if not isinstance(cfg, dict):
            warn_or_raise(
                f"Eval config item {cfg_idx} is not an object/dict; skipping it.",
                strict=strict_config,
            )
            continue

        if "name" not in cfg or "jsonl_path" not in cfg:
            warn_or_raise(
                f"Eval config item {cfg_idx} must contain at least 'name' and 'jsonl_path'; skipping it. Item={cfg}",
                strict=strict_config,
            )
            continue

        ds = AudioJsonlEvalDataset(
            name=cfg["name"],
            jsonl_path=cfg["jsonl_path"],
            audio_root=cfg.get("audio_root"),
            video_root=cfg.get("video_root"),
            sr=sr,
            max_seconds=max_seconds,
            cache_dir=cache_dir,
            # Paired groups are intersected before an optional cap is applied,
            # so differently ordered raw/clean files still keep identical IDs.
            max_samples=(
                None if cfg.get("pair_group") else max_samples_per_dataset
            ),
            strict_config=strict_config,
            skip_bad_samples=skip_bad_samples,
            audio_path_mode=cfg.get("audio_path_mode", AUDIO_PATH_MODE),
            pair_group=cfg.get("pair_group"),
        )

        if len(ds) == 0:
            warn_or_raise(
                f"Eval dataset '{cfg['name']}' loaded 0 valid samples; skipping callback for this dataset.",
                strict=False,
            )
            continue

        datasets.append(ds)

    pair_groups = defaultdict(list)
    for dataset in datasets:
        if dataset.pair_group:
            pair_groups[str(dataset.pair_group)].append(dataset)

    for pair_group, grouped_datasets in pair_groups.items():
        if len(grouped_datasets) < 2:
            warn_or_raise(
                f"Eval pair_group={pair_group!r} has fewer than two datasets.",
                strict=strict_config,
            )
            continue

        common_ids = set(str(sample["id"]) for sample in grouped_datasets[0].samples)
        for dataset in grouped_datasets[1:]:
            common_ids &= set(str(sample["id"]) for sample in dataset.samples)

        if not common_ids:
            warn_or_raise(
                f"Eval pair_group={pair_group!r} has no common sample IDs.",
                strict=strict_config,
            )
            continue

        ordered_common_ids = []
        seen_ids = set()
        for sample in grouped_datasets[0].samples:
            sample_id = str(sample["id"])
            if sample_id in common_ids and sample_id not in seen_ids:
                ordered_common_ids.append(sample_id)
                seen_ids.add(sample_id)
        if max_samples_per_dataset is not None:
            ordered_common_ids = ordered_common_ids[:max_samples_per_dataset]
        selected_ids = set(ordered_common_ids)

        for dataset in grouped_datasets:
            before = len(dataset.samples)
            dataset.samples = [
                sample
                for sample in dataset.samples
                if str(sample["id"]) in selected_ids
            ]
            print(
                f"[{dataset.name}] pair_group={pair_group!r}: "
                f"kept {len(dataset.samples)}/{before} samples from the shared ID intersection."
            )

    return datasets
