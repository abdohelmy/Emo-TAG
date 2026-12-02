"""Evaluation for audio emotion training."""

import json
import re
import random
from pathlib import Path
from collections import defaultdict
import torch
from transformers import TrainerCallback
from .tracking import wandb_enabled
from .annotations import (
    emotion_f1_averages_from_class_counts,
    eval_metadata_without_audio,
    evaluation_metrics_for_sample,
    extract_emotions_from_text,
    extract_timestamp_spans,
    normalize_emotion_label,
    precision_recall_f1_from_counts,
    scaled_max_new_tokens_for_target,
)
from .config import (
    REPORT_TO,
    BEST_CHECKPOINT_DIR,
    BEST_CHECKPOINT_METRIC,
    BEST_CHECKPOINT_MIN_DELTA,
    BEST_CHECKPOINT_MODE,
    EMOTION_MAP,
    EMPTY_CACHE_DURING_EVAL,
    EVAL_FRAME_STEP,
    MAX_SECONDS,
    SAVE_BEST_CHECKPOINT,
    SPAN_EVAL_TOLERANCES,
    TARGET_MODE,
)
from .datasets import (
    is_fatal_eval_exception,
    safe_name_for_file,
)
from .distributed import (
    clear_gpu_cache,
    distributed_barrier,
    gather_object_from_all_ranks,
    get_distributed_rank,
    get_distributed_world_size,
    get_model_device,
    unwrap_model_for_generation,
)

def weighted_available_metric(summary, single_key, multi_key):
    """Combine single- and multi-span metrics by their sample counts."""
    weighted_sum = 0.0
    total_weight = 0.0

    single_value = summary.get(single_key)
    single_weight = float(summary.get("single_span_num_samples", 0) or 0)
    if single_value is not None and single_weight > 0:
        weighted_sum += float(single_value) * single_weight
        total_weight += single_weight

    multi_value = summary.get(multi_key)
    multi_weight = float(summary.get("multi_span_num_samples", 0) or 0)
    if multi_value is not None and multi_weight > 0:
        weighted_sum += float(multi_value) * multi_weight
        total_weight += multi_weight

    if total_weight <= 0:
        return None
    return weighted_sum / total_weight

def metric_value_from_summary(summary, metric_name):
    """Return the scalar value used to select the best checkpoint."""
    if metric_name == "combined_emotion_duration_f1":
        emotion_value = weighted_available_metric(
            summary,
            single_key="single_span_emotion_accuracy",
            multi_key="multi_span_emotion_segment_f1",
        )
        duration_value = weighted_available_metric(
            summary,
            single_key="single_span_duration_f1",
            multi_key="multi_span_duration_f1",
        )

        available = [
            value
            for value in (emotion_value, duration_value)
            if value is not None
        ]
        if not available:
            return None
        return sum(available) / len(available)

    value = summary.get(metric_name)
    if value is None:
        return None

    try:
        return float(value)
    except Exception:
        return None

def aggregate_best_metric(all_summaries, metric_name):
    """Aggregate a chosen metric across eval datasets, weighted by sample count."""
    weighted_sum = 0.0
    total_weight = 0.0

    for summary in all_summaries:
        value = metric_value_from_summary(summary, metric_name)
        if value is None:
            continue

        weight = float(max(summary.get("num_samples", 1), 1))
        weighted_sum += value * weight
        total_weight += weight

    if total_weight <= 0.0:
        return None

    return weighted_sum / total_weight

def aggregate_single_label_emotion_classification(
    all_summaries,
    step,
    scope_name="all_single_span_eval",
):
    """Pool single-span and label-only emotion counts across eval datasets."""
    totals = {}
    contributing_datasets = 0
    fear_frustration_merged_correct = 0

    for summary in all_summaries:
        if (
            int(summary.get("single_span_num_samples", 0) or 0) > 0
            or int(summary.get("emotion_only_num_samples", 0) or 0) > 0
        ):
            contributing_datasets += 1

        fear_frustration_merged_correct += int(
            summary.get(
                "single_span_emotion_fear_frustration_merged_correct",
                0,
            ) or 0
        )
        fear_frustration_merged_correct += int(
            summary.get(
                "emotion_only_emotion_fear_frustration_merged_correct",
                0,
            ) or 0
        )

        for counts_key in (
            "single_span_emotion_per_class_counts",
            "emotion_only_emotion_per_class_counts",
        ):
            for label, counts in summary.get(counts_key, {}).items():
                if label not in totals:
                    totals[label] = {
                        "true_positive": 0,
                        "predicted": 0,
                        "support": 0,
                    }
                for key in ("true_positive", "predicted", "support"):
                    totals[label][key] += int(counts.get(key, 0) or 0)

    per_emotion = {}
    observed_precisions = []
    observed_recalls = []
    observed_f1_values = []
    weighted_f1_sum = 0.0
    total_true_positive = 0
    total_support = 0

    for label in sorted(totals):
        true_positive = totals[label]["true_positive"]
        predicted = totals[label]["predicted"]
        support = totals[label]["support"]
        false_positive = max(0, predicted - true_positive)
        false_negative = max(0, support - true_positive)
        precision, recall, f1 = precision_recall_f1_from_counts(
            true_positive,
            false_positive,
            false_negative,
        )
        per_emotion[label] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": support,
            "true_positive": true_positive,
            "false_positive": false_positive,
            "false_negative": false_negative,
            "predicted": predicted,
        }
        if support > 0:
            observed_precisions.append(precision)
            observed_recalls.append(recall)
            observed_f1_values.append(f1)
            weighted_f1_sum += support * f1
            total_true_positive += true_positive
            total_support += support

    return {
        "scope": scope_name,
        "step": int(step),
        "num_contributing_datasets": contributing_datasets,
        "total_support": total_support,
        "accuracy": (
            total_true_positive / total_support
            if total_support > 0
            else 0.0
        ),
        "fear_frustration_merged_accuracy": (
            fear_frustration_merged_correct / total_support
            if total_support > 0
            else 0.0
        ),
        "macro_precision": (
            sum(observed_precisions) / len(observed_precisions)
            if observed_precisions
            else 0.0
        ),
        "macro_recall": (
            sum(observed_recalls) / len(observed_recalls)
            if observed_recalls
            else 0.0
        ),
        "macro_f1": (
            sum(observed_f1_values) / len(observed_f1_values)
            if observed_f1_values
            else 0.0
        ),
        "weighted_f1": (
            weighted_f1_sum / total_support
            if total_support > 0
            else 0.0
        ),
        "per_emotion": per_emotion,
    }

def is_better_metric(new_value, best_value, mode="max", min_delta=0.0):
    """Return True if new_value improves over best_value."""
    if best_value is None:
        return True

    if mode == "min":
        return new_value < best_value - min_delta

    return new_value > best_value + min_delta

def save_best_checkpoint(model, processor, best_dir, metadata):
    """Save the current model/adapter and processor as the best checkpoint."""
    best_dir = Path(best_dir)
    best_dir.mkdir(parents=True, exist_ok=True)

    model_to_save = unwrap_model_for_generation(model)
    model_to_save.save_pretrained(best_dir)
    processor.save_pretrained(best_dir)

    metadata_path = best_dir / "best_checkpoint_metrics.json"
    with metadata_path.open("w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)

def load_existing_best_metric(best_dir, metric_name):
    """Allow resumed runs to keep comparing against an existing best checkpoint."""
    metadata_path = Path(best_dir) / "best_checkpoint_metrics.json"
    if not metadata_path.exists():
        return None, None

    try:
        with metadata_path.open("r", encoding="utf-8") as f:
            metadata = json.load(f)
    except Exception as e:
        print(f"[WARN] Could not read existing best-checkpoint metadata: {repr(e)}")
        return None, None

    if metadata.get("metric") != metric_name:
        return None, None

    value = metadata.get("metric_value")
    step = metadata.get("step")

    try:
        value = float(value)
    except Exception:
        return None, None

    return value, step

class EmotionTokenConfidenceProcessor:
    """Record full-vocabulary probabilities for valid emotion tokens after [emotion]."""

    def __init__(
        self,
        tokenizer,
        emotion_label_to_token_id,
        batch_size=1,
        suffix_token_window=32,
    ):
        self.tokenizer = tokenizer
        self.emotion_label_to_token_id = dict(emotion_label_to_token_id)
        self.batch_size = max(1, int(batch_size))
        self.suffix_token_window = max(8, int(suffix_token_window))
        self.candidate_probabilities = [
            [] for _ in range(self.batch_size)
        ]

    def __call__(self, input_ids, scores):
        if (
            input_ids.ndim != 2
            or input_ids.shape[0] != self.batch_size
            or scores.ndim != 2
            or scores.shape[0] != self.batch_size
        ):
            return scores

        for batch_idx in range(self.batch_size):
            suffix_ids = (
                input_ids[
                    batch_idx,
                    -self.suffix_token_window:
                ]
                .detach()
                .cpu()
                .tolist()
            )
            suffix_text = self.tokenizer.decode(
                suffix_ids,
                skip_special_tokens=False,
                clean_up_tokenization_spaces=False,
            )
            if not re.search(
                r"\[emotion\]\s*$",
                suffix_text,
                flags=re.IGNORECASE,
            ):
                continue

            next_token_scores = scores[batch_idx].float()
            log_normalizer = torch.logsumexp(next_token_scores, dim=-1)
            probabilities = {}
            for label, token_id in self.emotion_label_to_token_id.items():
                log_probability = next_token_scores[int(token_id)] - log_normalizer
                probabilities[label] = float(
                    torch.exp(log_probability).detach().cpu().item()
                )
            self.candidate_probabilities[batch_idx].append(probabilities)

        return scores

@torch.no_grad()
def generate_predictions(
    model,
    processor,
    collator,
    audios,
    sr=16000,
    max_new_tokens=200,
):
    audios = list(audios)
    if not audios:
        return [], []

    prompt_text = processor.apply_chat_template(
        collator.build_prompt_only(),
        add_generation_prompt=True,
        tokenize=False,
    )

    # Decoder-only batched generation must use left padding so the final input
    # position for every row is a real prompt token rather than padding.
    tokenizer = processor.tokenizer
    original_padding_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    try:
        inputs = processor(
            text=[prompt_text] * len(audios),
            audio=audios,
            sampling_rate=sr,
            return_tensors="pt",
            padding=True,
            padding_side="left",
        )
    finally:
        tokenizer.padding_side = original_padding_side

    gen_model = unwrap_model_for_generation(model)
    device = get_model_device(gen_model)

    inputs = {
        k: v.to(device) if hasattr(v, "to") else v
        for k, v in inputs.items()
    }

    input_len = inputs["input_ids"].shape[1]

    emotion_confidence_processor = EmotionTokenConfidenceProcessor(
        processor.tokenizer,
        collator.emotion_label_to_first_token_id,
        batch_size=len(audios),
    )

    output_ids = gen_model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        logits_processor=[emotion_confidence_processor],
    )

    # Decode only the completion. Prompt timestamps such as <|0.00|> and
    # <|0.25|> would otherwise be counted as predicted spans.
    gen_ids = output_ids[:, input_len:]

    predictions = processor.batch_decode(
        gen_ids,
        skip_special_tokens=False,
    )

    predictions = [prediction.strip() for prediction in predictions]

    if len(predictions) != len(audios):
        raise ValueError(
            "Batched generation returned a different number of predictions "
            f"than inputs: {len(predictions)} != {len(audios)}."
        )

    return (
        predictions,
        emotion_confidence_processor.candidate_probabilities,
    )

@torch.no_grad()
def generate_prediction(
    model,
    processor,
    collator,
    audio,
    sr=16000,
    max_new_tokens=200,
    return_emotion_candidate_probabilities=False,
):
    """Backward-compatible single-sample wrapper around batched generation."""
    predictions, confidence_probabilities = generate_predictions(
        model=model,
        processor=processor,
        collator=collator,
        audios=[audio],
        sr=sr,
        max_new_tokens=max_new_tokens,
    )
    if return_emotion_candidate_probabilities:
        return predictions[0], confidence_probabilities[0]
    return predictions[0]

class GenerateFromTrainCallback(TrainerCallback):
    def __init__(
        self,
        processor,
        dataset,
        collator,
        num_samples=3,
        every_n_steps=200,
        max_new_tokens=180,
        max_new_tokens_cap=None,
        sr=16000,
    ):
        self.processor = processor
        self.dataset = dataset
        self.collator = collator
        self.num_samples = num_samples
        self.every_n_steps = every_n_steps
        self.max_new_tokens = max_new_tokens
        self.max_new_tokens_cap = max_new_tokens_cap
        self.sr = sr

    def on_step_end(self, args, state, control, model=None, **kwargs):
        if state.global_step == 0 or state.global_step % self.every_n_steps != 0:
            return

        # Generate and print on rank 0. Other ranks wait so they do not start
        # the next all-reduce early.
        if not state.is_world_process_zero:
            distributed_barrier()
            return

        print("\n" + "=" * 80)
        print(f"Training generation samples at step {state.global_step}")
        print("=" * 80)

        model.eval()

        indices = random.sample(
            range(len(self.dataset)),
            k=min(self.num_samples, len(self.dataset)),
        )

        for i, idx in enumerate(indices):
            ex = self.dataset[idx]

            sample_max_new_tokens = scaled_max_new_tokens_for_target(
                base_max_new_tokens=self.max_new_tokens,
                target_text=ex.get("final_target_text", ""),
                cap=self.max_new_tokens_cap,
                tokenizer=self.processor.tokenizer,
            )

            pred = generate_prediction(
                model=model,
                processor=self.processor,
                collator=self.collator,
                audio=ex["audio"],
                sr=self.sr,
                max_new_tokens=sample_max_new_tokens,
            )

            print(f"\n--- Train sample {i} ---")
            print("TARGET:")
            print(ex["final_target_text"])
            print("\nPRED:")
            print(pred)

        model.train()
        distributed_barrier()

class JsonlGenerationEvalCallback(TrainerCallback):
    """Generation-based JSONL devset evaluation that is safe for DDP/LUMI.

    Important design choice:
    - All ranks participate in evaluation.
    - Each rank evaluates only indices where i % world_size == rank.
    - At the end of each dataset, ranks briefly all_gather Python objects.
    - Only rank 0 writes prediction/summary files and logs W&B metrics.

    This avoids the unsafe pattern where rank 0 spends a long time generating
    while every other rank sits in a barrier and can hit a process-group timeout.
    """

    def __init__(
        self,
        processor,
        eval_datasets,
        collator,
        every_n_steps=500,
        max_samples_per_dataset=None,
        max_new_tokens=200,
        max_new_tokens_cap=None,
        eval_batch_size=1,
        sr=16000,
        output_dir="./eval_outputs",
        print_first=3,
        run_initial_eval=True,
        save_best_checkpoint=None,
    ):
        self.processor = processor
        self.eval_datasets = eval_datasets
        self.collator = collator
        self.every_n_steps = every_n_steps
        self.max_samples_per_dataset = max_samples_per_dataset
        self.max_new_tokens = max_new_tokens
        self.max_new_tokens_cap = max_new_tokens_cap
        self.eval_batch_size = max(1, int(eval_batch_size))
        self.sr = sr
        self.output_dir = Path(output_dir)
        self.print_first = print_first
        self.run_initial_eval = run_initial_eval

        self.save_best_checkpoint = SAVE_BEST_CHECKPOINT if save_best_checkpoint is None else bool(save_best_checkpoint)
        self.best_checkpoint_dir = Path(BEST_CHECKPOINT_DIR)
        self.best_checkpoint_metric = BEST_CHECKPOINT_METRIC
        self.best_checkpoint_mode = BEST_CHECKPOINT_MODE
        self.best_checkpoint_min_delta = BEST_CHECKPOINT_MIN_DELTA
        self.best_metric_value, self.best_metric_step = load_existing_best_metric(
            self.best_checkpoint_dir,
            self.best_checkpoint_metric,
        )

        if self.best_checkpoint_mode not in {"max", "min"}:
            print(
                f"[WARN] Invalid BEST_CHECKPOINT_MODE={self.best_checkpoint_mode!r}; "
                "falling back to 'max'."
            )
            self.best_checkpoint_mode = "max"

    def _maybe_save_best_checkpoint(self, state, model, all_summaries):
        if not self.save_best_checkpoint:
            return

        current_value = aggregate_best_metric(
            all_summaries,
            self.best_checkpoint_metric,
        )

        if current_value is None:
            print(
                f"[WARN] Could not compute best-checkpoint metric "
                f"{self.best_checkpoint_metric!r}; best checkpoint not updated."
            )
            return

        if not is_better_metric(
            new_value=current_value,
            best_value=self.best_metric_value,
            mode=self.best_checkpoint_mode,
            min_delta=self.best_checkpoint_min_delta,
        ):
            print(
                f"Best checkpoint unchanged: "
                f"{self.best_checkpoint_metric}={current_value:.6f}; "
                f"best={self.best_metric_value:.6f} at step {self.best_metric_step}."
            )
            return

        previous_best = self.best_metric_value
        self.best_metric_value = current_value
        self.best_metric_step = state.global_step

        metadata = {
            "step": state.global_step,
            "metric": self.best_checkpoint_metric,
            "metric_value": current_value,
            "previous_best": previous_best,
            "mode": self.best_checkpoint_mode,
            "min_delta": self.best_checkpoint_min_delta,
            "summaries": all_summaries,
        }

        print("\n" + "*" * 80)
        print(
            f"New best checkpoint at step {state.global_step}: "
            f"{self.best_checkpoint_metric}={current_value:.6f}"
        )
        print(f"Saving best checkpoint to: {self.best_checkpoint_dir}")
        print("*" * 80)

        save_best_checkpoint(
            model=model,
            processor=self.processor,
            best_dir=self.best_checkpoint_dir,
            metadata=metadata,
        )

    def _num_eval_items(self, dataset):
        if self.max_samples_per_dataset is None:
            return len(dataset)
        return len(dataset)
        # return min(self.max_samples_per_dataset, len(dataset)) #BANG


    def _local_eval_records(self, dataset, state, model, n, rank, world_size):
        records = []

        local_indices = list(range(rank, n, world_size))
        loaded_metadata = {}
        load_errors = {}
        generation_predictions = {}
        generation_confidences = {}
        generation_errors = {}
        indices_by_generation_budget = defaultdict(list)

        # Shard by modulo so every rank gets approximately the same number of
        # samples. Generation is then batched independently on each rank.
        for i in local_indices:
            metadata = eval_metadata_without_audio(dataset, i)
            loaded_metadata[i] = metadata
            sample_max_new_tokens = scaled_max_new_tokens_for_target(
                base_max_new_tokens=self.max_new_tokens,
                target_text=metadata["gold_text"],
                cap=self.max_new_tokens_cap,
                tokenizer=self.processor.tokenizer,
            )
            indices_by_generation_budget[
                sample_max_new_tokens
            ].append(i)

        # Keep examples with the same generation budget together so batching
        # does not change the per-sample max_new_tokens policy.
        for generation_budget, budget_indices in sorted(
            indices_by_generation_budget.items()
        ):
            for batch_start in range(
                0,
                len(budget_indices),
                self.eval_batch_size,
            ):
                batch_indices = budget_indices[
                    batch_start:batch_start + self.eval_batch_size
                ]
                batch_examples = {}

                for i in batch_indices:
                    try:
                        ex = dataset[i]
                        batch_examples[i] = ex
                        loaded_metadata[i] = {
                            "id": ex["id"],
                            "dataset": ex["dataset"],
                            "gold_text": ex["gold_text"],
                            "gold_emotions": ex.get("gold_emotions")
                            or [ex.get("gold_emotion", "unknown")],
                            "gold_spans": ex["gold_spans"],
                        }
                    except Exception as e:
                        if is_fatal_eval_exception(e):
                            raise
                        load_errors[i] = repr(e)
                        print(
                            f"[WARN] rank {rank} [{dataset.name}] eval index "
                            f"{i} could not be loaded and will count as an "
                            f"empty prediction: {load_errors[i]}"
                        )

                valid_batch_indices = [
                    i for i in batch_indices
                    if i in batch_examples
                ]

                if not valid_batch_indices:
                    continue

                batch_audios = [
                    batch_examples[i]["audio"]
                    for i in valid_batch_indices
                ]

                try:
                    batch_predictions, batch_confidences = (
                        generate_predictions(
                            model=model,
                            processor=self.processor,
                            collator=self.collator,
                            audios=batch_audios,
                            sr=self.sr,
                            max_new_tokens=generation_budget,
                        )
                    )
                    if (
                        len(batch_predictions) != len(valid_batch_indices)
                        or len(batch_confidences) != len(valid_batch_indices)
                    ):
                        raise ValueError(
                            "Batched generation output count does not match "
                            f"the requested batch: predictions="
                            f"{len(batch_predictions)}, confidences="
                            f"{len(batch_confidences)}, inputs="
                            f"{len(valid_batch_indices)}."
                        )

                    for i, prediction, confidences in zip(
                        valid_batch_indices,
                        batch_predictions,
                        batch_confidences,
                    ):
                        generation_predictions[i] = prediction
                        generation_confidences[i] = confidences
                except Exception as e:
                    if is_fatal_eval_exception(e):
                        raise

                    # A malformed sample should not invalidate otherwise valid
                    # examples in its batch. Retry non-fatal batch failures one
                    # sample at a time to identify the failing row.
                    if len(valid_batch_indices) > 1:
                        print(
                            f"[WARN] rank {rank} [{dataset.name}] eval batch "
                            f"{valid_batch_indices} failed; retrying "
                            "individually: "
                            f"{repr(e)}"
                        )
                        for i in valid_batch_indices:
                            try:
                                prediction, confidences = generate_prediction(
                                    model=model,
                                    processor=self.processor,
                                    collator=self.collator,
                                    audio=batch_examples[i]["audio"],
                                    sr=self.sr,
                                    max_new_tokens=generation_budget,
                                    return_emotion_candidate_probabilities=True,
                                )
                                generation_predictions[i] = prediction
                                generation_confidences[i] = confidences
                            except Exception as single_error:
                                if is_fatal_eval_exception(single_error):
                                    raise
                                generation_errors[i] = repr(single_error)
                                print(
                                    f"[WARN] rank {rank} [{dataset.name}] "
                                    f"eval index {i} generation failed and "
                                    "will count as an empty prediction: "
                                    f"{generation_errors[i]}"
                                )
                    else:
                        i = valid_batch_indices[0]
                        generation_errors[i] = repr(e)
                        print(
                            f"[WARN] rank {rank} [{dataset.name}] eval index "
                            f"{i} generation failed and will count as an "
                            f"empty prediction: {generation_errors[i]}"
                        )

                if EMPTY_CACHE_DURING_EVAL:
                    clear_gpu_cache()

        for i in local_indices:
            metadata = loaded_metadata[i]
            pred_text = generation_predictions.get(i, "")
            emotion_candidate_probabilities = (
                generation_confidences.get(i, [])
            )
            emotion_token_confidences = []
            eval_error = load_errors.get(i) or generation_errors.get(i)

            gold_emotions = metadata.get("gold_emotions") or []
            gold_spans = metadata.get("gold_spans") or []
            pred_emotions = extract_emotions_from_text(pred_text)
            pred_spans = extract_timestamp_spans(pred_text)

            sample_metrics = evaluation_metrics_for_sample(
                gold_emotions=gold_emotions,
                gold_spans=gold_spans,
                pred_emotions=pred_emotions,
                pred_spans=pred_spans,
                frame_step=EVAL_FRAME_STEP,
                max_time=MAX_SECONDS,
            )

            # Confidence is the full-vocabulary probability assigned to the
            # correct/gold emotion token at each generated [emotion] position.
            if sample_metrics["sample_type"] == "emotion_only":
                if gold_emotions and emotion_candidate_probabilities:
                    confidence = emotion_candidate_probabilities[0].get(
                        normalize_emotion_label(gold_emotions[0])
                    )
                    if confidence is not None:
                        emotion_token_confidences.append(float(confidence))
            elif TARGET_MODE == "speech_emotion":
                # This ablation intentionally has no timestamp output, so use
                # ordered gold/predicted emotion positions for confidence.
                for idx in range(
                    min(len(gold_emotions), len(emotion_candidate_probabilities))
                ):
                    confidence = emotion_candidate_probabilities[idx].get(
                        normalize_emotion_label(gold_emotions[idx])
                    )
                    if confidence is not None:
                        emotion_token_confidences.append(float(confidence))
            else:
                # Timestamp-producing modes use the same temporal matching as
                # the primary metrics so extra generated spans do not shift
                # gold/prediction alignment.
                for gold_idx, pred_idx in sample_metrics["matched_segment_pairs"]:
                    if (
                        gold_idx >= len(gold_emotions)
                        or pred_idx >= len(emotion_candidate_probabilities)
                    ):
                        continue
                    confidence = emotion_candidate_probabilities[pred_idx].get(
                        normalize_emotion_label(gold_emotions[gold_idx])
                    )
                    if confidence is not None:
                        emotion_token_confidences.append(float(confidence))

            record = {
                "index": i,
                "rank": rank,
                "id": metadata.get("id", str(i)),
                "dataset": metadata.get("dataset", dataset.name),
                "dataset_name": dataset.name,
                "sample_type": sample_metrics["sample_type"],
                "temporal_evaluation": sample_metrics["temporal_evaluation"],
                "gold_emotions": gold_emotions,
                "pred_emotions": pred_emotions,
                "gold_spans": gold_spans,
                "pred_spans": pred_spans,
                "matching_policy": sample_metrics["matching_policy"],
                "matched_segment_pairs": sample_metrics["matched_segment_pairs"],
                "selected_pred_segment_indices": sample_metrics[
                    "selected_pred_segment_indices"
                ],
                "unmatched_pred_segment_indices": sample_metrics[
                    "unmatched_pred_segment_indices"
                ],
                "total_predicted_segments": sample_metrics[
                    "total_predicted_segments"
                ],
                "selected_predicted_segments": sample_metrics[
                    "selected_predicted_segments"
                ],
                "unmatched_predicted_segments": sample_metrics[
                    "unmatched_predicted_segments"
                ],
                "duration_tp": sample_metrics["duration_tp"],
                "duration_fp": sample_metrics["duration_fp"],
                "duration_fn": sample_metrics["duration_fn"],
                "duration_precision": sample_metrics["duration_precision"],
                "duration_recall": sample_metrics["duration_recall"],
                "duration_f1": sample_metrics["duration_f1"],
                "timestamp_iou_sum": sample_metrics["timestamp_iou_sum"],
                "timestamp_iou_hits_at_0.70": sample_metrics[
                    "timestamp_iou_hits_at_0.70"
                ],
                "timestamp_iou_gold": sample_metrics["timestamp_iou_gold"],
                "timestamp_mean_iou": sample_metrics["timestamp_mean_iou"],
                "timestamp_iou_at_0.70": sample_metrics[
                    "timestamp_iou_at_0.70"
                ],
                "span_metrics": sample_metrics["span_metrics"],
                "prediction": pred_text,
                "gold_text": metadata.get("gold_text", ""),
                "emotion_token_confidences": emotion_token_confidences,
                "emotion_token_confidence_mean": (
                    sum(emotion_token_confidences) / len(emotion_token_confidences)
                    if emotion_token_confidences
                    else None
                ),
            }

            if sample_metrics["sample_type"] in {"single_span", "emotion_only"}:
                record["gold_emotion"] = sample_metrics["gold_emotion"]
                record["primary_pred_emotion"] = sample_metrics[
                    "primary_pred_emotion"
                ]
                record["emotion_accuracy"] = bool(
                    sample_metrics["emotion_correct"]
                )
                record["emotion_accuracy_fear_frustration_merged"] = bool(
                    sample_metrics[
                        "emotion_fear_frustration_merged_correct"
                    ]
                )
                record["emotion_hit_accuracy"] = bool(
                    sample_metrics["emotion_hit_correct"]
                )
            else:
                record["emotion_segment_precision"] = sample_metrics[
                    "emotion_segment_precision"
                ]
                record["emotion_segment_recall"] = sample_metrics[
                    "emotion_segment_recall"
                ]
                record["emotion_segment_f1"] = sample_metrics[
                    "emotion_segment_f1"
                ]
                record["emotion_tp"] = sample_metrics["emotion_tp"]
                record["emotion_gold"] = sample_metrics["emotion_gold"]
                record["emotion_pred"] = sample_metrics["emotion_pred"]
                record["emotion_per_class_counts"] = sample_metrics[
                    "emotion_per_class_counts"
                ]

            if eval_error is not None:
                record["eval_error"] = eval_error

            records.append(record)

        return records


    def _summarize_records(self, dataset_name, state, records, pred_path):
        """Aggregate generation metrics without mixing emotion-only rows into time metrics."""

        def empty_class_counts():
            return {
                label: {
                    "true_positive": 0,
                    "predicted": 0,
                    "support": 0,
                }
                for label in sorted(
                    set(EMOTION_MAP.values()) - {"other", "unknown"}
                )
            }

        def empty_single_label_bucket():
            return {
                "samples": 0,
                "emotion_correct": 0,
                "emotion_fear_frustration_merged_correct": 0,
                "emotion_hit_correct": 0,
                "emotion_per_class_counts": empty_class_counts(),
                "temporal_samples": 0,
                "total_predicted_segments": 0,
                "selected_predicted_segments": 0,
                "unmatched_predicted_segments": 0,
                "duration_tp": 0,
                "duration_fp": 0,
                "duration_fn": 0,
                "timestamp_iou_sum": 0.0,
                "timestamp_iou_hits_at_0.70": 0,
                "timestamp_iou_gold": 0,
                "emotion_token_confidence_sum": 0.0,
                "emotion_token_confidence_count": 0,
                "span": {
                    f"{tolerance:.2f}": {
                        "correct": 0,
                        "gold": 0,
                        "pred": 0,
                    }
                    for tolerance in SPAN_EVAL_TOLERANCES
                },
            }

        single = empty_single_label_bucket()
        emotion_only = empty_single_label_bucket()
        multi = {
            "samples": 0,
            "emotion_tp": 0,
            "emotion_gold": 0,
            "emotion_pred": 0,
            "emotion_per_class_counts": empty_class_counts(),
            "temporal_samples": 0,
            "total_predicted_segments": 0,
            "selected_predicted_segments": 0,
            "unmatched_predicted_segments": 0,
            "duration_tp": 0,
            "duration_fp": 0,
            "duration_fn": 0,
            "timestamp_iou_sum": 0.0,
            "timestamp_iou_hits_at_0.70": 0,
            "timestamp_iou_gold": 0,
            "emotion_token_confidence_sum": 0.0,
            "emotion_token_confidence_count": 0,
            "span": {
                f"{tolerance:.2f}": {
                    "correct": 0,
                    "gold": 0,
                    "pred": 0,
                }
                for tolerance in SPAN_EVAL_TOLERANCES
            },
        }

        def add_class_counts(target_counts, source_counts):
            for label, counts in (source_counts or {}).items():
                if label not in target_counts:
                    target_counts[label] = {
                        "true_positive": 0,
                        "predicted": 0,
                        "support": 0,
                    }
                for key in ("true_positive", "predicted", "support"):
                    target_counts[label][key] += int(
                        counts.get(key, 0) or 0
                    )

        def accumulate_single_label(target, item):
            target["samples"] += 1
            target["emotion_correct"] += int(
                item.get("emotion_accuracy", False)
            )
            target["emotion_fear_frustration_merged_correct"] += int(
                item.get(
                    "emotion_accuracy_fear_frustration_merged",
                    False,
                )
            )
            target["emotion_hit_correct"] += int(
                item.get("emotion_hit_accuracy", False)
            )

            gold_emotion = normalize_emotion_label(
                item.get("gold_emotion")
            )
            pred_emotion = normalize_emotion_label(
                item.get("primary_pred_emotion")
            )
            for label in (gold_emotion, pred_emotion):
                if (
                    label not in {"unknown", "other"}
                    and label not in target["emotion_per_class_counts"]
                ):
                    target["emotion_per_class_counts"][label] = {
                        "true_positive": 0,
                        "predicted": 0,
                        "support": 0,
                    }

            if gold_emotion in target["emotion_per_class_counts"]:
                target["emotion_per_class_counts"][gold_emotion][
                    "support"
                ] += 1
            if pred_emotion in target["emotion_per_class_counts"]:
                target["emotion_per_class_counts"][pred_emotion][
                    "predicted"
                ] += 1
            if (
                gold_emotion == pred_emotion
                and gold_emotion in target["emotion_per_class_counts"]
            ):
                target["emotion_per_class_counts"][gold_emotion][
                    "true_positive"
                ] += 1

        def accumulate_confidence(target, item):
            values = item.get("emotion_token_confidences", []) or []
            target["emotion_token_confidence_sum"] += sum(
                float(value) for value in values
            )
            target["emotion_token_confidence_count"] += len(values)

        def accumulate_temporal(target, item):
            if not item.get("temporal_evaluation", False):
                return
            target["temporal_samples"] += 1
            target["duration_tp"] += int(item.get("duration_tp", 0) or 0)
            target["duration_fp"] += int(item.get("duration_fp", 0) or 0)
            target["duration_fn"] += int(item.get("duration_fn", 0) or 0)
            target["timestamp_iou_sum"] += float(
                item.get("timestamp_iou_sum", 0.0) or 0.0
            )
            target["timestamp_iou_hits_at_0.70"] += int(
                item.get("timestamp_iou_hits_at_0.70", 0) or 0
            )
            target["timestamp_iou_gold"] += int(
                item.get("timestamp_iou_gold", 0) or 0
            )
            target["total_predicted_segments"] += int(
                item.get("total_predicted_segments", 0) or 0
            )
            target["selected_predicted_segments"] += int(
                item.get("selected_predicted_segments", 0) or 0
            )
            target["unmatched_predicted_segments"] += int(
                item.get("unmatched_predicted_segments", 0) or 0
            )
            for tolerance_key, counts in item.get(
                "span_metrics",
                {},
            ).items():
                if tolerance_key not in target["span"]:
                    target["span"][tolerance_key] = {
                        "correct": 0,
                        "gold": 0,
                        "pred": 0,
                    }
                target["span"][tolerance_key]["correct"] += int(
                    counts.get("correct", 0) or 0
                )
                target["span"][tolerance_key]["gold"] += int(
                    counts.get("gold", 0) or 0
                )
                target["span"][tolerance_key]["pred"] += int(
                    counts.get("pred", 0) or 0
                )

        eval_errors = 0
        for item in records:
            if item.get("eval_error"):
                eval_errors += 1

            sample_type = item.get("sample_type")
            if sample_type == "single_span":
                accumulate_single_label(single, item)
                accumulate_confidence(single, item)
                accumulate_temporal(single, item)
            elif sample_type == "emotion_only":
                accumulate_single_label(emotion_only, item)
            else:
                multi["samples"] += 1
                multi["emotion_tp"] += int(item.get("emotion_tp", 0) or 0)
                multi["emotion_gold"] += int(
                    item.get("emotion_gold", 0) or 0
                )
                multi["emotion_pred"] += int(
                    item.get("emotion_pred", 0) or 0
                )
                add_class_counts(
                    multi["emotion_per_class_counts"],
                    item.get("emotion_per_class_counts", {}),
                )
                accumulate_confidence(multi, item)
                accumulate_temporal(multi, item)

        total_predicted_segments = (
            single["total_predicted_segments"]
            + multi["total_predicted_segments"]
        )
        selected_predicted_segments = (
            single["selected_predicted_segments"]
            + multi["selected_predicted_segments"]
        )
        unmatched_predicted_segments = (
            single["unmatched_predicted_segments"]
            + multi["unmatched_predicted_segments"]
        )
        timestamp_iou_sum = (
            single["timestamp_iou_sum"]
            + multi["timestamp_iou_sum"]
        )
        timestamp_iou_hits_at_070 = (
            single["timestamp_iou_hits_at_0.70"]
            + multi["timestamp_iou_hits_at_0.70"]
        )
        timestamp_iou_gold = (
            single["timestamp_iou_gold"]
            + multi["timestamp_iou_gold"]
        )
        temporal_num_samples = (
            single["temporal_samples"] + multi["temporal_samples"]
        )

        summary = {
            "dataset": dataset_name,
            "step": state.global_step,
            "num_samples": len(records),
            "num_successful_generations": len(records) - eval_errors,
            "eval_errors": eval_errors,
            "single_span_num_samples": single["samples"],
            "multi_span_num_samples": multi["samples"],
            "emotion_only_num_samples": emotion_only["samples"],
            "temporal_num_samples": temporal_num_samples,
            "predictions_path": str(pred_path),
        }

        if temporal_num_samples > 0:
            summary["matching_policy"] = "gold_anchored_maximum_overlap"
            summary["total_predicted_segments"] = total_predicted_segments
            summary[
                "selected_predicted_segments"
            ] = selected_predicted_segments
            summary[
                "unmatched_predicted_segments"
            ] = unmatched_predicted_segments
            summary["unmatched_prediction_rate"] = (
                unmatched_predicted_segments / total_predicted_segments
                if total_predicted_segments > 0
                else 0.0
            )
            summary["timestamp_mean_iou"] = (
                timestamp_iou_sum / timestamp_iou_gold
                if timestamp_iou_gold > 0
                else 0.0
            )
            summary["timestamp_iou_at_0.70"] = (
                timestamp_iou_hits_at_070 / timestamp_iou_gold
                if timestamp_iou_gold > 0
                else 0.0
            )
        else:
            summary["matching_policy"] = (
                "not_applicable_no_timestamp_output"
                if TARGET_MODE == "speech_emotion"
                else "not_applicable_emotion_only"
            )

        def add_single_label_summary(prefix, bucket):
            summary[f"{prefix}_emotion_accuracy"] = (
                bucket["emotion_correct"] / bucket["samples"]
            )
            summary[
                f"{prefix}_emotion_accuracy_fear_frustration_merged"
            ] = (
                bucket["emotion_fear_frustration_merged_correct"]
                / bucket["samples"]
            )
            summary[
                f"{prefix}_emotion_fear_frustration_merged_correct"
            ] = bucket["emotion_fear_frustration_merged_correct"]
            summary[f"{prefix}_emotion_hit_accuracy"] = (
                bucket["emotion_hit_correct"] / bucket["samples"]
            )
            summary[
                f"{prefix}_emotion_per_class_counts"
            ] = bucket["emotion_per_class_counts"]
            f1_metrics = emotion_f1_averages_from_class_counts(
                bucket["emotion_per_class_counts"]
            )
            summary[f"{prefix}_emotion_macro_f1"] = f1_metrics[
                "macro_f1"
            ]
            summary[f"{prefix}_emotion_weighted_f1"] = f1_metrics[
                "weighted_f1"
            ]

        if single["samples"] > 0:
            add_single_label_summary("single_span", single)
            if single["emotion_token_confidence_count"] > 0:
                summary["single_span_avg_emotion_token_confidence"] = (
                    single["emotion_token_confidence_sum"]
                    / single["emotion_token_confidence_count"]
                )

        if emotion_only["samples"] > 0:
            add_single_label_summary("emotion_only", emotion_only)

        if multi["samples"] > 0:
            precision, recall, f1 = precision_recall_f1_from_counts(
                multi["emotion_tp"],
                multi["emotion_pred"] - multi["emotion_tp"],
                multi["emotion_gold"] - multi["emotion_tp"],
            )
            summary["multi_span_emotion_segment_precision"] = precision
            summary["multi_span_emotion_segment_recall"] = recall
            summary["multi_span_emotion_segment_f1"] = f1
            summary["multi_span_emotion_per_class_counts"] = multi[
                "emotion_per_class_counts"
            ]
            multi_f1 = emotion_f1_averages_from_class_counts(
                multi["emotion_per_class_counts"]
            )
            summary["multi_span_emotion_macro_f1"] = multi_f1[
                "macro_f1"
            ]
            summary["multi_span_emotion_weighted_f1"] = multi_f1[
                "weighted_f1"
            ]
            if multi["emotion_token_confidence_count"] > 0:
                summary["multi_span_avg_emotion_token_confidence"] = (
                    multi["emotion_token_confidence_sum"]
                    / multi["emotion_token_confidence_count"]
                )

        if single["temporal_samples"] > 0:
            precision, recall, f1 = precision_recall_f1_from_counts(
                single["duration_tp"],
                single["duration_fp"],
                single["duration_fn"],
            )
            summary["single_span_duration_precision"] = precision
            summary["single_span_duration_recall"] = recall
            summary["single_span_duration_f1"] = f1
            summary["single_span_timestamp_mean_iou"] = (
                single["timestamp_iou_sum"]
                / single["timestamp_iou_gold"]
                if single["timestamp_iou_gold"] > 0
                else 0.0
            )
            summary["single_span_timestamp_iou_at_0.70"] = (
                single["timestamp_iou_hits_at_0.70"]
                / single["timestamp_iou_gold"]
                if single["timestamp_iou_gold"] > 0
                else 0.0
            )
            for tolerance_key, counts in single["span"].items():
                precision, recall, f1 = precision_recall_f1_from_counts(
                    counts["correct"],
                    counts["pred"] - counts["correct"],
                    counts["gold"] - counts["correct"],
                )
                summary[
                    f"single_span_span_precision_at_{tolerance_key}"
                ] = precision
                summary[
                    f"single_span_span_recall_at_{tolerance_key}"
                ] = recall
                summary[
                    f"single_span_span_f1_at_{tolerance_key}"
                ] = f1

        if multi["temporal_samples"] > 0:
            precision, recall, f1 = precision_recall_f1_from_counts(
                multi["duration_tp"],
                multi["duration_fp"],
                multi["duration_fn"],
            )
            summary["multi_span_duration_precision"] = precision
            summary["multi_span_duration_recall"] = recall
            summary["multi_span_duration_f1"] = f1
            summary["multi_span_timestamp_mean_iou"] = (
                multi["timestamp_iou_sum"]
                / multi["timestamp_iou_gold"]
                if multi["timestamp_iou_gold"] > 0
                else 0.0
            )
            summary["multi_span_timestamp_iou_at_0.70"] = (
                multi["timestamp_iou_hits_at_0.70"]
                / multi["timestamp_iou_gold"]
                if multi["timestamp_iou_gold"] > 0
                else 0.0
            )
            for tolerance_key, counts in multi["span"].items():
                precision, recall, f1 = precision_recall_f1_from_counts(
                    counts["correct"],
                    counts["pred"] - counts["correct"],
                    counts["gold"] - counts["correct"],
                )
                summary[
                    f"multi_span_span_precision_at_{tolerance_key}"
                ] = precision
                summary[
                    f"multi_span_span_recall_at_{tolerance_key}"
                ] = recall
                summary[
                    f"multi_span_span_f1_at_{tolerance_key}"
                ] = f1

        return summary


    def evaluate_one_dataset(self, dataset, state, model):
        rank = get_distributed_rank()
        world_size = get_distributed_world_size()
        n = self._num_eval_items(dataset)

        if n == 0:
            if rank == 0:
                print(f"[WARN] Eval dataset {dataset.name} has zero valid samples; skipping.")
            return None

        if rank == 0:
            print("\n" + "#" * 80)
            print(f"Evaluating: {dataset.name}")
            print(f"Eval samples: {n}; world_size: {world_size}; sharded generation across ranks")
            print("#" * 80)

        local_records = self._local_eval_records(
            dataset=dataset,
            state=state,
            model=model,
            n=n,
            rank=rank,
            world_size=world_size,
        )

        # Gather after all ranks finish their shards; there are no collectives
        # during generation.
        gathered = gather_object_from_all_ranks(local_records)

        if rank != 0:
            return None

        all_records = []
        for rank_records in gathered:
            if rank_records:
                all_records.extend(rank_records)
        all_records.sort(key=lambda x: x.get("index", -1))

        pred_dir = self.output_dir / "predictions"
        pred_dir.mkdir(parents=True, exist_ok=True)
        pred_path = pred_dir / f"{safe_name_for_file(dataset.name)}_step_{state.global_step}.jsonl"

        with pred_path.open("w", encoding="utf-8") as f_pred:
            for item in all_records:
                f_pred.write(json.dumps(item, ensure_ascii=False) + "\n")

        printed = 0
        for item in all_records:
            if printed >= self.print_first:
                break
            if item.get("eval_error"):
                continue
            print("\n" + "-" * 80)
            print(f"[{dataset.name}] sample {item['index']}: {item['id']}  (rank {item['rank']})")
            print("-" * 80)
            print("SAMPLE TYPE:", item["sample_type"])
            print("GOLD EMOTIONS:", item["gold_emotions"])
            print("PRED EMOTIONS:", item["pred_emotions"])
            if item["sample_type"] in {"single_span", "emotion_only"}:
                print("EMOTION ACCURACY:", item["emotion_accuracy"])
                print(
                    "EMOTION ACCURACY (FEAR=FRUSTRATION):",
                    item["emotion_accuracy_fear_frustration_merged"],
                )
                print("EMOTION HIT ACCURACY:", item["emotion_hit_accuracy"])
            else:
                print("EMOTION SEGMENT PRECISION:", item["emotion_segment_precision"])
                print("EMOTION SEGMENT RECALL:", item["emotion_segment_recall"])
                print("EMOTION SEGMENT F1:", item["emotion_segment_f1"])

            if item.get("temporal_evaluation", False):
                print(
                    "DURATION P/R/F1:",
                    item["duration_precision"],
                    item["duration_recall"],
                    item["duration_f1"],
                )
                print("TIMESTAMP MEAN IOU:", item["timestamp_mean_iou"])
                print("TIMESTAMP IOU@0.70:", item["timestamp_iou_at_0.70"])
                print("SPAN METRICS:", item["span_metrics"])
                print("GOLD SPANS:", item["gold_spans"])
                print("PRED SPANS:", item["pred_spans"])
                print("MATCHED SEGMENT PAIRS:", item["matched_segment_pairs"])
                print(
                    "SELECTED/UNMATCHED PREDICTED SEGMENTS:",
                    item["selected_pred_segment_indices"],
                    item["unmatched_pred_segment_indices"],
                )

            print("\nPRED TEXT:")
            print(item["prediction"])
            print("\nGOLD TEXT:")
            print(item["gold_text"])
            printed += 1

        summary = self._summarize_records(
            dataset_name=dataset.name,
            state=state,
            records=all_records,
            pred_path=pred_path,
        )

        print("\n" + "#" * 80)
        print(f"SUMMARY: {dataset.name}")
        print("#" * 80)
        print(json.dumps(summary, indent=2, ensure_ascii=False))

        return summary


    def run_eval(self, state, model):
        rank = get_distributed_rank()
        model.eval()

        if EMPTY_CACHE_DURING_EVAL:
            clear_gpu_cache()

        try:
            if rank == 0:
                print("\n" + "=" * 80)
                print(
                    f"JSONL devset {TARGET_MODE} evaluation "
                    f"at step {state.global_step}"
                )
                print("=" * 80)

            all_summaries = []

            for dataset in self.eval_datasets:
                summary = self.evaluate_one_dataset(
                    dataset=dataset,
                    state=state,
                    model=model,
                )
                if rank == 0 and summary is not None:
                    all_summaries.append(summary)

            if rank == 0:
                if not all_summaries:
                    print("[WARN] No eval summaries were produced at this step.")
                    distributed_barrier()
                    return

                summary_dir = self.output_dir / "summaries"
                summary_dir.mkdir(parents=True, exist_ok=True)
                summary_path = summary_dir / f"eval_step_{state.global_step}.json"
                pooled_emotion_path = (
                    summary_dir
                    / f"eval_step_{state.global_step}_single_label_emotion_per_class.json"
                )

                with summary_path.open("w", encoding="utf-8") as f:
                    json.dump(all_summaries, f, indent=2, ensure_ascii=False)

                pooled_single_label_emotion = (
                    aggregate_single_label_emotion_classification(
                        all_summaries=all_summaries,
                        step=state.global_step,
                        scope_name="all_single_span_eval",
                    )
                )
                with pooled_emotion_path.open("w", encoding="utf-8") as f:
                    json.dump(
                        pooled_single_label_emotion,
                        f,
                        indent=2,
                        ensure_ascii=False,
                    )

                print(
                    "[pooled-single-label] all_single_span_eval: "
                    + json.dumps(
                        {
                            "accuracy": pooled_single_label_emotion[
                                "accuracy"
                            ],
                            "macro_precision": pooled_single_label_emotion[
                                "macro_precision"
                            ],
                            "macro_recall": pooled_single_label_emotion[
                                "macro_recall"
                            ],
                            "macro_f1": pooled_single_label_emotion[
                                "macro_f1"
                            ],
                            "weighted_f1": pooled_single_label_emotion[
                                "weighted_f1"
                            ],
                            "fear_frustration_merged_accuracy": (
                                pooled_single_label_emotion[
                                    "fear_frustration_merged_accuracy"
                                ]
                            ),
                            "total_support": pooled_single_label_emotion[
                                "total_support"
                            ],
                        },
                        ensure_ascii=False,
                    )
                )

                self._maybe_save_best_checkpoint(
                    state=state,
                    model=model,
                    all_summaries=all_summaries,
                )

                if wandb_enabled() and REPORT_TO in {"wandb", "all"}:
                    try:
                        import wandb

                        if wandb.run is not None:
                            log_data = {}

                            # Keep W&B focused on headline evaluation metrics. Error
                            # counters and detailed diagnostics remain in local JSON.
                            metric_keys = [
                                "timestamp_mean_iou",
                                "timestamp_iou_at_0.70",
                                "single_span_emotion_accuracy",
                                "single_span_emotion_accuracy_fear_frustration_merged",
                                "single_span_emotion_hit_accuracy",
                                "single_span_emotion_macro_f1",
                                "single_span_emotion_weighted_f1",
                                "single_span_avg_emotion_token_confidence",
                                "single_span_duration_f1",
                                "single_span_span_f1_at_0.25",
                                "single_span_span_f1_at_0.50",
                                "emotion_only_emotion_accuracy",
                                "emotion_only_emotion_accuracy_fear_frustration_merged",
                                "emotion_only_emotion_hit_accuracy",
                                "emotion_only_emotion_macro_f1",
                                "emotion_only_emotion_weighted_f1",
                                "multi_span_emotion_segment_f1",
                                "multi_span_emotion_macro_f1",
                                "multi_span_emotion_weighted_f1",
                                "multi_span_avg_emotion_token_confidence",
                                "multi_span_duration_f1",
                                "multi_span_span_f1_at_0.25",
                                "multi_span_span_f1_at_0.50",
                            ]

                            for summary in all_summaries:
                                prefix = summary["dataset"]
                                for metric_key in metric_keys:
                                    value = summary.get(metric_key)
                                    if value is not None:
                                        log_data[
                                            f"{prefix}/{metric_key}"
                                        ] = value

                                log_data[f"{prefix}/num_samples"] = summary[
                                    "num_samples"
                                ]
                                log_data[
                                    f"{prefix}/single_span_num_samples"
                                ] = summary["single_span_num_samples"]
                                log_data[
                                    f"{prefix}/multi_span_num_samples"
                                ] = summary["multi_span_num_samples"]
                                log_data[
                                    f"{prefix}/emotion_only_num_samples"
                                ] = summary["emotion_only_num_samples"]
                                log_data[
                                    f"{prefix}/temporal_num_samples"
                                ] = summary["temporal_num_samples"]

                            pooled_prefix = "all_single_span_eval"
                            log_data[f"{pooled_prefix}/emotion/accuracy"] = (
                                pooled_single_label_emotion["accuracy"]
                            )
                            log_data[
                                f"{pooled_prefix}/emotion/macro_precision"
                            ] = pooled_single_label_emotion["macro_precision"]
                            log_data[
                                f"{pooled_prefix}/emotion/macro_recall"
                            ] = pooled_single_label_emotion["macro_recall"]
                            log_data[f"{pooled_prefix}/emotion/macro_f1"] = (
                                pooled_single_label_emotion["macro_f1"]
                            )
                            log_data[
                                f"{pooled_prefix}/emotion/weighted_f1"
                            ] = pooled_single_label_emotion["weighted_f1"]
                            log_data[
                                f"{pooled_prefix}/emotion/"
                                "fear_frustration_merged_accuracy"
                            ] = pooled_single_label_emotion[
                                "fear_frustration_merged_accuracy"
                            ]
                            log_data[
                                f"{pooled_prefix}/emotion/total_support"
                            ] = pooled_single_label_emotion["total_support"]

                            for label, class_metrics in pooled_single_label_emotion[
                                "per_emotion"
                            ].items():
                                label_key = safe_name_for_file(label)
                                class_prefix = (
                                    f"{pooled_prefix}/emotion/{label_key}"
                                )
                                log_data[
                                    f"{class_prefix}/precision"
                                ] = class_metrics["precision"]
                                log_data[
                                    f"{class_prefix}/recall"
                                ] = class_metrics["recall"]
                                log_data[
                                    f"{class_prefix}/support"
                                ] = class_metrics["support"]

                            wandb.log(log_data, step=state.global_step)

                    except Exception as e:
                        print(f"WandB logging failed during eval: {e}")

            # Wait for rank 0 to finish writing eval results and any best checkpoint
            # before the other ranks resume training.
            distributed_barrier()

        finally:
            if EMPTY_CACHE_DURING_EVAL:
                clear_gpu_cache()
            model.train()

    def _run_eval_all_ranks(self, state, model):
        # All ranks run eval on their own shard. Do not put nonzero ranks in a
        # long barrier while rank 0 generates, because that can timeout on LUMI.
        self.run_eval(state, model)

    def on_train_begin(self, args, state, control, model=None, **kwargs):
        if not self.run_initial_eval:
            return

        if state.is_world_process_zero:
            print("\nRunning initial sharded JSONL devset evaluation before training...")

        self._run_eval_all_ranks(state, model)

    def on_step_end(self, args, state, control, model=None, **kwargs):
        if state.global_step == 0:
            return

        if state.global_step % self.every_n_steps != 0:
            return

        self._run_eval_all_ranks(state, model)
